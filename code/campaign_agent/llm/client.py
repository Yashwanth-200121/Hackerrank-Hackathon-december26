"""Provider-agnostic LLM/VLM client with structured output, usage accounting and caching.

* Providers: Anthropic, OpenAI, Google Gemini (via LangChain chat models) or
  ``offline``. Offline uses the deterministic fallbacks in each agent, so the
  pipeline stays runnable in CI without network access or keys.
* Every call is recorded in a thread-safe ``UsageLedger`` (model, node,
  input/output tokens) that feeds ``evaluation/usage_report.md``.
* Responses are cached on disk by a hash of (model, schema, messages), so
  reruns are cheap and reproducible. Delete ``code/.cache`` to force fresh calls.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel

from ..config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

# Public list prices (USD per 1M tokens) used only to *estimate* cost in the
# usage report. Override with PRICE_INPUT_PER_MTOK / PRICE_OUTPUT_PER_MTOK.
DEFAULT_PRICES = {
    "claude-sonnet": (3.0, 15.0),
    "claude-haiku": (1.0, 5.0),
    "claude-opus": (5.0, 25.0),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4o": (2.5, 10.0),
    "gemini-2.5-flash": (0.3, 2.5),
    "gemini-2.5-pro": (1.25, 10.0),
}


@dataclass
class CallRecord:
    case_id: str
    node: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool
    ok: bool
    error: Optional[str] = None


@dataclass
class UsageLedger:
    records: List[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, rec: CallRecord) -> None:
        with self._lock:
            self.records.append(rec)

    def for_case(self, case_id: str) -> List[CallRecord]:
        with self._lock:
            return [r for r in self.records if r.case_id == case_id]


def price_for(model: str, settings: Settings) -> tuple:
    if settings.price_input_per_mtok is not None and settings.price_output_per_mtok is not None:
        return settings.price_input_per_mtok, settings.price_output_per_mtok
    for prefix, p in sorted(DEFAULT_PRICES.items(), key=lambda kv: -len(kv[0])):
        if model.startswith(prefix):
            return p
    return (0.0, 0.0)


class LLMClient:
    def __init__(self, settings: Optional[Settings] = None, ledger: Optional[UsageLedger] = None):
        self.settings = settings or get_settings()
        self.ledger = ledger or UsageLedger()
        self.provider = self.settings.llm_provider
        self._models: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.cache_dir = Path(self.settings.cache_dir) / "llm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.provider != "offline" and not self._api_key():
            raise RuntimeError(
                f"LLM_PROVIDER={self.provider} but no API key is configured. Set it in code/.env "
                "(see .env.example) or run with --provider offline."
            )

    @property
    def enabled(self) -> bool:
        return self.provider != "offline"

    def _api_key(self) -> Optional[str]:
        return {
            "anthropic": self.settings.anthropic_api_key,
            "openai": self.settings.openai_api_key,
            "google": self.settings.google_api_key,
        }.get(self.provider)

    def model_name(self, role: str) -> str:
        return self.settings.model_for(role)  # type: ignore[arg-type]

    def _chat(self, role: str):
        name = self.model_name(role)
        with self._lock:
            if name in self._models:
                return self._models[name]
            s = self.settings
            common = dict(temperature=s.llm_temperature, max_retries=s.llm_max_retries)
            if self.provider == "anthropic":
                from langchain_anthropic import ChatAnthropic
                m = ChatAnthropic(model=name, api_key=s.anthropic_api_key, max_tokens=s.llm_max_output_tokens, **common)
            elif self.provider == "openai":
                from langchain_openai import ChatOpenAI
                oa = dict(common)
                # GPT-5+/o-series reasoning models reject a non-default temperature.
                if name.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
                    oa.pop("temperature", None)
                m = ChatOpenAI(model=name, api_key=s.openai_api_key, max_tokens=s.llm_max_output_tokens, **oa)
            elif self.provider == "google":
                from langchain_google_genai import ChatGoogleGenerativeAI
                m = ChatGoogleGenerativeAI(model=name, google_api_key=s.google_api_key, max_output_tokens=s.llm_max_output_tokens, **common)
            else:  # pragma: no cover
                raise RuntimeError("offline provider has no chat model")
            self._models[name] = m
            return m

    # ------------------------------------------------------------------ API
    def structured(self, *, role: str, schema: Type[T], system: str, content: List[Dict[str, Any]] | str,
                   case_id: str, node: str) -> Optional[T]:
        """Return a validated ``schema`` instance, or None when offline or on failure
        (callers then use their deterministic fallback, so a bad call does not block a case)."""
        if not self.enabled:
            return None
        model = self.model_name(role)
        user_content = content if isinstance(content, list) else [{"type": "text", "text": content}]
        key = hashlib.sha256(
            json.dumps({"m": model, "s": schema.model_json_schema(), "sys": system, "u": user_content}, sort_keys=True).encode()
        ).hexdigest()
        cpath = self.cache_dir / f"{key}.json"
        if cpath.exists():
            data = json.loads(cpath.read_text(encoding="utf-8"))
            self.ledger.add(CallRecord(case_id, node, self.provider, model, data.get("in", 0), data.get("out", 0), 0.0, True, True))
            try:
                return schema.model_validate(data["parsed"])
            except Exception:  # stale cache entry
                cpath.unlink(missing_ok=True)

        from langchain_core.messages import HumanMessage, SystemMessage

        t0 = time.time()
        try:
            runnable = self._chat(role).with_structured_output(schema, include_raw=True)
            res = runnable.invoke([SystemMessage(content=system), HumanMessage(content=user_content)])
            raw, parsed, err = res.get("raw"), res.get("parsed"), res.get("parsing_error")
            usage = getattr(raw, "usage_metadata", None) or {}
            tin, tout = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            ok = parsed is not None
            self.ledger.add(CallRecord(case_id, node, self.provider, model, tin, tout, time.time() - t0, False, ok,
                                       None if ok else str(err)[:300]))
            if not ok:
                return None
            if isinstance(parsed, dict):
                parsed = schema.model_validate(parsed)
            cpath.write_text(json.dumps({"parsed": parsed.model_dump(mode="json"), "in": tin, "out": tout}), encoding="utf-8")
            return parsed
        except Exception as e:  # network/quota/validation: degrade gracefully
            self.ledger.add(CallRecord(case_id, node, self.provider, model, 0, 0, time.time() - t0, False, False, f"{type(e).__name__}: {e}"[:300]))
            return None
