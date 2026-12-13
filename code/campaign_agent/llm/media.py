"""Turn local creatives into vision-model content blocks.

Images are downscaled to keep token use low. Videos are sampled with OpenCV
(no system ffmpeg needed) at evenly spaced times plus any segment boundaries
of interest. Each frame is labelled with its mm:ss timestamp, measured from
the start of the original linked video, so the model can cite exact moments.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Dict, Iterable, List, Optional

MAX_SIDE = 512


def _encode_pil(img) -> str:
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def _block(b64: str) -> Dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def fmt_ts(ms: float) -> str:
    s = int(round(ms / 1000.0))
    return f"{s // 60:02d}:{s % 60:02d}"


def image_blocks(path: Path) -> List[Dict]:
    from PIL import Image
    with Image.open(path) as im:
        return [_block(_encode_pil(im))]


def video_info(path: Path) -> Dict[str, float]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        return {"fps": fps, "frames": n, "duration_ms": (n / fps * 1000.0) if fps else 0.0}
    finally:
        cap.release()


def video_blocks(path: Path, n_frames: int = 6, extra_ms: Optional[Iterable[float]] = None) -> List[Dict]:
    import cv2
    from PIL import Image

    info = video_info(path)
    dur = info["duration_ms"]
    if dur <= 0:
        return []
    times = {round(dur * (i + 0.5) / n_frames) for i in range(n_frames)}
    for t in extra_ms or []:
        if 0 <= t < dur:
            times.add(round(t + 200))  # just after a segment boundary
    blocks: List[Dict] = [{"type": "text", "text": f"Video duration {fmt_ts(dur)} ({dur/1000:.1f}s). Frames follow, each labelled with its timestamp."}]
    cap = cv2.VideoCapture(str(path))
    try:
        for t in sorted(times)[: n_frames + 6]:
            cap.set(cv2.CAP_PROP_POS_MSEC, t)
            ok, frame = cap.read()
            if not ok:
                continue
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            blocks.append({"type": "text", "text": f"[frame at {fmt_ts(t)} / {t/1000:.1f}s]"})
            blocks.append(_block(_encode_pil(img)))
    finally:
        cap.release()
    return blocks
