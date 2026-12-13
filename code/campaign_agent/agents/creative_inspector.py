"""Creative Inspector agent: multimodal (VLM) inspection of the creatives that matter for a case.

Only ads that can change the decision are inspected: fundable candidates, A/B arms and
videos with segment metrics, at most ``max_ads`` per case. Results are cached per
(ad, required/forbidden features), so the same creative is not re-analysed across cases.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..data.repository import DataRepository
from ..llm.client import LLMClient
from ..llm.media import image_blocks, video_blocks, video_info, fmt_ts
from ..schemas import CreativeFinding, RequestDirectives

PROMPT = (Path(__file__).resolve().parent.parent / "prompts" / "creative_inspector.md").read_text(encoding="utf-8")


def _medium(files: List[Path]) -> str:
    if not files:
        return "text"
    return "video" if files[0].suffix.lower() in (".mp4", ".mov", ".webm") else "image"


def inspect_ads(llm: LLMClient, repo: DataRepository, case_id: str, ad_ids: Iterable[str], directives: RequestDirectives,
                segment_bounds: Dict[str, List[float]], n_frames: int = 6, max_ads: int = 4,
                request_text: str = "", placement_rules: Optional[Dict[str, Dict[str, str]]] = None) -> List[CreativeFinding]:
    placement_rules = placement_rules or {}
    findings: List[CreativeFinding] = []
    for ad_id in list(dict.fromkeys(ad_ids))[:max_ads]:
        ad = repo.ads.get(ad_id)
        if not ad:
            continue
        files = repo.media_files(ad_id)
        medium = _medium(files)
        base = _text_only_finding(ad, files, medium)
        base.satisfies_required_features = _text_feature_match(ad, files, directives.required_creative_features)
        forb = _text_feature_match(ad, files, directives.forbidden_creative_features)
        base.violates_forbidden_features = forb
        if not llm.enabled:
            findings.append(base)
            continue
        content: List[Dict[str, Any]] = [{"type": "text", "text": json.dumps({
            "ad_id": ad_id, "brand": ad["brand"], "copy": ad["ad_copy"], "cta": ad["cta"], "medium": medium,
            "asset_files": [p.name for p in files],
            "required_features": directives.required_creative_features,
            "forbidden_features": directives.forbidden_creative_features,
            "request": request_text if (directives.required_creative_features or directives.forbidden_creative_features) else "",
            "placement_rules_at_cutoff": placement_rules.get(ad_id, {}),
        }, ensure_ascii=False)}]
        try:
            if medium == "video":
                content += video_blocks(files[0], n_frames=n_frames, extra_ms=segment_bounds.get(ad_id, []))
            elif medium == "image":
                for f in files[:4]:
                    content += image_blocks(f)
        except Exception as e:  # unreadable media: inspect copy only
            content.append({"type": "text", "text": f"(media could not be decoded: {type(e).__name__})"})
        res = llm.structured(role="vision", schema=CreativeFinding, system=PROMPT, content=content,
                             case_id=case_id, node="creative_inspector")
        if res is None:
            findings.append(base)
        else:
            res.ad_id, res.medium = ad_id, medium  # type: ignore[assignment]
            findings.append(res)
    return findings


def _text_only_finding(ad: Dict[str, Any], files: List[Path], medium: str) -> CreativeFinding:
    details = [f'Copy: "{(ad["ad_copy"] or "").splitlines()[0][:200]}"'] if ad.get("ad_copy") else []
    if ad.get("cta"):
        details.append(f'CTA button: "{ad["cta"]}"')
    if medium == "video" and files:
        try:
            details.append(f"Video length {fmt_ts(video_info(files[0])['duration_ms'])}")
        except Exception:
            pass
    return CreativeFinding(ad_id=ad["ad_id"], medium=medium,  # type: ignore[arg-type]
                           description=f"{medium} creative from {ad['brand']} ({', '.join(p.name for p in files[:2]) or 'text only'})",
                           key_details=details)


_GENERIC = {"creative", "the", "a", "an", "of", "use", "uses", "show", "shows", "with", "and", "in", "to", "ad"}


def _text_feature_match(ad: Dict[str, Any], files: List[Path], features: List[str]) -> Optional[bool]:
    """Offline fallback: a feature matches when all its distinctive words appear in the copy or media file name."""
    if not features:
        return None
    hay = ((ad.get("ad_copy") or "") + " " + " ".join(p.stem.replace("-", " ") for p in files)).lower()
    for feat in features:
        words = [w for w in feat.lower().replace("-", " ").split() if w not in _GENERIC]
        if words and not all(w in hay for w in words):
            return False
    return True


def apply_feature_gates(findings: List[CreativeFinding], directives: RequestDirectives) -> Dict[str, str]:
    """Ads that fail a stated creative requirement become ineligible for funding."""
    blocked: Dict[str, str] = {}
    for f in findings:
        if directives.required_creative_features and f.satisfies_required_features is False:
            blocked[f.ad_id] = f"creative does not meet requirement: {', '.join(directives.required_creative_features)}"
        if directives.forbidden_creative_features and f.violates_forbidden_features:
            blocked[f.ad_id] = f"creative shows a disallowed element: {', '.join(directives.forbidden_creative_features)}"
    return blocked
