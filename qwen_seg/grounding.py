"""Qwen3-VL grounding for the "Qwen box + points -> SAM 3 mask" pipeline (scripts/qwen_sam3_grounding.py).

Per image and class, Qwen3-VL gets the image + that class's definition and returns a JSON list of
{"bbox_2d": [x1, y1, x2, y2], "points": [[x, y], ...]}. Qwen3-VL's grounding coordinates are relative, 0-1000
(coords="rel1000", default); coords="abs" treats them as pixels of the image as given. The pure helpers
(prompt building, answer parsing, coordinate conversion) need no model and are unit-tested.
"""
from __future__ import annotations

import json
import re

import numpy as np

# MVP class -> section header in the definitions text
CLASS_HEADERS = {"Cracks": "CRACK", "Spalling": "SPALLING", "Efflorescence": "EFFLORESCENCE", "Rust": "RUST",
                 "Wetspot": "WETSPOT"}
_HEADER = re.compile(r"^([A-Z][A-Z -]+):", re.M)


def split_sections(definitions: str) -> tuple[str, dict[str, str]]:
    """(preamble, {HEADER: section text}) - sections start with an all-caps 'HEADER:' line."""
    starts = [(m.start(), m.group(1)) for m in _HEADER.finditer(definitions)]
    preamble = definitions[: starts[0][0]] if starts else definitions
    sections = {}
    for k, (pos, name) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(definitions)
        sections[name] = definitions[pos:end].strip()
    return preamble.strip(), sections


def build_grounding_prompt(definitions: str, cls: str) -> str:
    """Task preamble + the class's own definition + the NOT DAMAGE / LOOK-ALIKES rules + the output format."""
    preamble, sec = split_sections(definitions)
    header = CLASS_HEADERS.get(cls, cls.upper())
    parts = [preamble, sec.get(header, ""), sec.get("NOT DAMAGE", ""), sec.get("LOOK-ALIKES", "")]
    ctx = "\n\n".join(p for p in parts if p)
    return (f"{ctx}\n\nLocate every visible instance of {header} ({cls}) in this image. Output only a JSON list "
            'with one object per instance: {"bbox_2d": [x1, y1, x2, y2], "points": [[x, y], [x, y]]}, where the '
            "1-2 points lie on the damage itself. Output [] if there is none.")


def _numbers(v, n: int | None = None) -> list[float] | None:
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    return out if n is None or len(out) == n else None


def parse_grounding(text: str) -> list[dict]:
    """Model answer -> [{"bbox": [x1, y1, x2, y2], "points": [[x, y], ...]}] in the model's coordinates.
    Accepts ```json fences, `point_2d` for a single point, and falls back to a regex over bbox_2d lists when the
    JSON is cut off (e.g. by max_new_tokens). Invalid entries are skipped."""
    body = re.sub(r"```(?:json)?", "", text).strip()
    items = None
    m = re.search(r"\[.*\]", body, re.S)
    if m:
        try:
            items = json.loads(m.group(0))
        except json.JSONDecodeError:
            items = None
    if not isinstance(items, list):  # truncated / malformed: recover the complete boxes
        items = [{"bbox_2d": g.split(",")} for g in re.findall(r'"bbox_2d"\s*:\s*\[([^\]]*)\]', body)]
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        box = _numbers(it.get("bbox_2d", it.get("bbox")), 4)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        pts = it.get("points", [])
        if "point_2d" in it:
            pts = [it["point_2d"]]
        pts = [p for p in (_numbers(q, 2) for q in (pts if isinstance(pts, list) else [])) if p is not None]
        out.append({"bbox": box, "points": pts})
    return out


def to_pixels(items: list[dict], width: int, height: int, coords: str = "rel1000",
              drop_points_outside_box: bool = True) -> list[dict]:
    """Model coordinates -> pixel coordinates of a width x height image, clipped; degenerate boxes dropped;
    points outside their box dropped (they would pull SAM elsewhere)."""
    if coords not in ("rel1000", "abs"):
        raise ValueError(f"coords must be rel1000/abs, got {coords!r}")
    sx, sy = (width / 1000.0, height / 1000.0) if coords == "rel1000" else (1.0, 1.0)
    out = []
    for it in items:
        x1, y1, x2, y2 = it["bbox"]
        b = [float(np.clip(x1 * sx, 0, width)), float(np.clip(y1 * sy, 0, height)),
             float(np.clip(x2 * sx, 0, width)), float(np.clip(y2 * sy, 0, height))]
        if b[2] - b[0] < 1 or b[3] - b[1] < 1:
            continue
        pts = [[float(np.clip(x * sx, 0, width - 1)), float(np.clip(y * sy, 0, height - 1))] for x, y in it["points"]]
        if drop_points_outside_box:
            pts = [p for p in pts if b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]]
        out.append({"bbox": b, "points": pts})
    return out


class QwenGrounder:
    """Qwen3-VL-Instruct (default 4B, bf16), greedy decoding. max_pixels limits the image size Qwen sees
    (relative coordinates make the answer independent of it)."""

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-4B-Instruct", device: str = "cuda",
                 max_new_tokens: int = 1024, max_pixels: int | None = None) -> None:
        import torch
        from transformers import AutoProcessor
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        kw = {"max_pixels": max_pixels} if max_pixels else {}
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.device, self.max_new_tokens = device, max_new_tokens

    def ask(self, image_rgb: np.ndarray, prompt: str) -> str:
        import torch
        from PIL import Image

        messages = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(image_rgb)},
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
