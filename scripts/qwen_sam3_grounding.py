"""Zero-shot pipeline B: Qwen3-VL finds each damage (box + 1-2 interior points) -> SAM 3 turns it into a mask.

Per image and class, Qwen3-VL (default Qwen/Qwen3-VL-4B-Instruct) gets the image + that class's definition
(qwen_seg/grounding.py) and answers with a JSON list of boxes + points; SAM 3's interactive predictor
(model.predict_inst, as in sam3_postprocess.py stage 2) turns each box (+ points) into a mask; masks of a class are
united. No training. Uses the same per-image folders as sam3_postprocess.py / score_predictions.py (MVP_clean
infer_orthophoto outputs: run_info.json gives the image and the classes), so the result is scored against the
same ground truth and next to the SegFormer prediction ("base").

Run from the SAM3_LoRA repo root (sam3 import + bpe path), env sam3_lora_env:
    python ../scripts/qwen_sam3_grounding.py --pred_root <mvp outputs> --images_dir <images>
    python ../scripts/qwen_sam3_grounding.py --out_root <new results folder> --images_dir <images>   # standalone
Writes <image folder>/<--output_name, default qwen_sam3>/: predictions.coco.json (RLE), qwen_answers.json (raw
answers, reused with --reuse_qwen to re-run only SAM 3), qwen_sam3_info.json, overlay.jpg (masks, boxes, points).
Score: python ../scripts/score_predictions.py ... --variants base qwen_sam3=qwen_sam3/predictions.coco.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # VLM_test root (qwen_seg)
from qwen_seg.grounding import QwenGrounder, build_grounding_prompt, parse_grounding, to_pixels  # noqa: E402
from sam3_postprocess import export_coco, load_image, overlay  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

DEFAULT_DEFINITIONS = Path(__file__).resolve().parent.parent / "configs" / "qwen3vl" / "bridge_damage_definitions.txt"
COLORS = {"Cracks": [255, 0, 0], "Wetspot": [0, 128, 255], "Spalling": [255, 160, 0], "Rust": [160, 60, 0],
          "Efflorescence": [255, 0, 255]}


def ask_qwen(grounder, img: np.ndarray, classes: list[str], definitions: str) -> dict:
    return {c: grounder.ask(img, build_grounding_prompt(definitions, c)) for c in classes}


def sam3_masks(proc, model, img: np.ndarray, boxes: dict, mode: str, bf16: bool) -> tuple[dict, dict]:
    """boxes: {class: [{"bbox": [x1,y1,x2,y2], "points": [[x,y],...]}]} in pixels -> per-class union mask and a
    score map (SAM 3 quality of the instance covering each pixel)."""
    h, w = img.shape[:2]
    masks = {c: np.zeros((h, w), bool) for c in boxes}
    scores = {c: np.zeros((h, w), np.float32) for c in boxes}
    if not any(boxes.values()):
        return masks, scores
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        state = proc.set_image(Image.fromarray(img))
        for c, items in boxes.items():
            for it in items:
                pts = np.array(it["points"], dtype=np.float64) if mode != "box" and it["points"] else None
                if mode == "points" and pts is None:
                    continue
                cand, quality, _ = model.predict_inst(
                    state,
                    point_coords=pts,
                    point_labels=np.ones(len(pts)) if pts is not None else None,
                    box=np.array(it["bbox"], dtype=np.float64) if mode != "points" else None,
                    multimask_output=False,
                )
                m = np.asarray(cand[0]) > 0.5
                masks[c] |= m
                scores[c][m] = np.maximum(scores[c][m], float(quality[0]))
    return masks, scores


def draw_prompts(img: np.ndarray, boxes: dict) -> np.ndarray:
    out = img.copy()
    for c, items in boxes.items():
        col = tuple(int(v) for v in COLORS.get(c, [255, 255, 255]))
        for it in items:
            x1, y1, x2, y2 = (int(round(v)) for v in it["bbox"])
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            for x, y in it["points"]:
                cv2.circle(out, (int(x), int(y)), 5, col, -1)
                cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred_root", type=Path, help="folder with one MVP_clean output folder per image (run_info.json)")
    src.add_argument("--out_root", type=Path,
                     help="standalone mode (no MVP_clean outputs needed): every image in --images_dir gets a folder "
                          "<out_root>/<image name>/ with a minimal run_info.json; results go there")
    p.add_argument("--images_dir", required=True, type=Path, help="folder with the original images")
    p.add_argument("--definitions", type=Path, default=DEFAULT_DEFINITIONS)
    p.add_argument("--classes", nargs="+", default=None,
                   help="classes to ground (default: the run's classes); others get empty masks")
    p.add_argument("--model_id", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--coords", choices=["rel1000", "abs"], default="rel1000",
                   help="Qwen3-VL grounding coordinates: relative 0-1000 (default) or pixels")
    p.add_argument("--max_pixels", type=int, default=1024 * 1024, help="largest image size Qwen sees (pixels)")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--sam_prompt", choices=["box_points", "box", "points"], default="box_points")
    p.add_argument("--bpe_path", default="sam3/assets/bpe_simple_vocab_16e6.txt.gz", help="relative to SAM3_LoRA root")
    p.add_argument("--no_bf16", action="store_true", help="SAM 3 in fp32 (more memory)")
    p.add_argument("--reuse_qwen", action="store_true", help="re-use saved qwen_answers.json (Qwen is not loaded)")
    p.add_argument("--answers_from", default=None,
                   help="with --reuse_qwen: output folder name whose qwen_answers.json to reuse (default: --output_name)")
    p.add_argument("--output_name", default="qwen_sam3")
    p.add_argument("--max_images", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.out_root is not None:  # standalone: create one folder + minimal run_info.json per image
        classes = args.classes or list(COLORS)
        for img_path in sorted(args.images_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            d = args.out_root / img_path.stem
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "run_info.json").exists():
                (d / "run_info.json").write_text(json.dumps(
                    {"image": str(img_path.resolve()), "thresholds": {c: 0.5 for c in classes},
                     "note": "standalone qwen_sam3_grounding folder (no MVP_clean prediction here)"}, indent=2))
        args.pred_root = args.out_root

    dirs = sorted(d for d in args.pred_root.iterdir() if (d / "run_info.json").exists())
    if not args.overwrite:
        dirs = [d for d in dirs if not (d / args.output_name / "qwen_sam3_info.json").exists()]
    dirs = dirs[: args.max_images] if args.max_images else dirs
    if not dirs:
        raise SystemExit(f"no (unprocessed) image folder with run_info.json in {args.pred_root}")
    definitions = args.definitions.read_text()

    sys.path.insert(0, os.getcwd())  # SAM3_LoRA root
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    grounder = None if args.reuse_qwen else QwenGrounder(args.model_id, max_new_tokens=args.max_new_tokens,
                                                         max_pixels=args.max_pixels)
    model = build_sam3_image_model(bpe_path=args.bpe_path, device="cuda", eval_mode=True, load_from_HF=True,
                                   enable_inst_interactivity=True)
    proc = Sam3Processor(model)
    print(f"[qwen_sam3] {len(dirs)} image folders, sam_prompt={args.sam_prompt}, coords={args.coords}")

    for k, d in enumerate(dirs, start=1):
        t0 = time.time()
        info = json.loads((d / "run_info.json").read_text())  # only image + class names are used
        run_classes = list(info["thresholds"])
        classes = args.classes or run_classes
        img = load_image(info, args.images_dir)
        h, w = img.shape[:2]
        dst = d / args.output_name
        dst.mkdir(parents=True, exist_ok=True)
        answers_path = dst / "qwen_answers.json"
        if args.reuse_qwen:
            answers = json.loads((d / (args.answers_from or args.output_name) / "qwen_answers.json").read_text())
            answers_path.write_text(json.dumps(answers, indent=2))  # keep a copy next to this variant's outputs
        else:
            answers = ask_qwen(grounder, img, classes, definitions)
            answers_path.write_text(json.dumps(answers, indent=2))
        t_qwen = time.time() - t0
        boxes = {c: to_pixels(parse_grounding(answers.get(c, "")), w, h, args.coords) for c in classes}
        masks, scores = sam3_masks(proc, model, img, boxes, args.sam_prompt, bf16=not args.no_bf16)
        all_masks = {c: masks.get(c, np.zeros((h, w), bool)) for c in run_classes}  # same classes as the run
        all_scores = {c: scores.get(c, np.zeros((h, w), np.float32)) for c in run_classes}
        coco = export_coco(all_masks, all_scores, Path(info["image"]).name, h, w, min_area=0)
        (dst / "predictions.coco.json").write_text(json.dumps(coco))
        vis = draw_prompts(overlay(img, all_masks, None, COLORS), boxes)
        cv2.imwrite(str(dst / "overlay.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        log = {"input_dir": str(d), "model_id": args.model_id, "coords": args.coords, "sam_prompt": args.sam_prompt,
               "max_pixels": args.max_pixels, "definitions": str(args.definitions), "classes": classes,
               "seconds_qwen": round(t_qwen, 1), "seconds_total": round(time.time() - t0, 1),
               "boxes_px": boxes, "mask_pixels": {c: int(m.sum()) for c, m in masks.items()}}
        (dst / "qwen_sam3_info.json").write_text(json.dumps(log, indent=2))
        n = ", ".join(f"{c}: {len(b)}" for c, b in boxes.items())
        print(f"[qwen_sam3] ({k}/{len(dirs)}) {d.name}: {log['seconds_total']}s (qwen {log['seconds_qwen']}s), "
              f"boxes {n}", flush=True)


if __name__ == "__main__":
    main()
