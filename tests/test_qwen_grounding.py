"""qwen_seg/grounding.py pure helpers (no model, no download). Run from VLM_test:
    python -m pytest tests/test_qwen_grounding.py -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qwen_seg.grounding import build_grounding_prompt, parse_grounding, split_sections, to_pixels  # noqa: E402

DEFS = (ROOT / "configs" / "qwen3vl" / "bridge_damage_definitions.txt").read_text()


def test_sections_found_in_the_real_definitions():
    pre, sec = split_sections(DEFS)
    assert pre.startswith("Task:")
    assert {"SPALLING", "CRACK", "EFFLORESCENCE", "RUST", "WETSPOT", "NOT DAMAGE", "LOOK-ALIKES"} <= set(sec)


def test_prompt_has_only_the_asked_class_definition():
    p = build_grounding_prompt(DEFS, "Rust")
    assert "RUST:" in p and "LOOK-ALIKES:" in p and "NOT DAMAGE:" in p
    assert "SPALLING:" not in p and "CRACK:" not in p
    assert "instance of RUST (Rust)" in p and '"bbox_2d"' in p


def test_parse_json_with_fences_points_and_point_2d():
    text = '```json\n[{"bbox_2d": [100, 200, 50, 400], "points": [[70, 300], [80, 310]], "label": "rust"},' \
           ' {"bbox_2d": [1, 2, 3, 4], "point_2d": [2, 3]}, {"bbox_2d": [1, 2]}]\n```'
    out = parse_grounding(text)
    assert out == [{"bbox": [50, 200, 100, 400], "points": [[70, 300], [80, 310]]},  # x1/x2 re-ordered
                   {"bbox": [1, 2, 3, 4], "points": [[2, 3]]}]                      # bad 3rd box skipped


def test_parse_truncated_answer_recovers_complete_boxes_and_empty_list():
    text = '[{"bbox_2d": [10, 20, 30, 40], "points": [[15, 25]]}, {"bbox_2d": [50, 60, 70, 80]}, {"bbox_2d": [9'
    assert [o["bbox"] for o in parse_grounding(text)] == [[10, 20, 30, 40], [50, 60, 70, 80]]
    assert parse_grounding("[]") == [] and parse_grounding("no damage visible") == []


def test_to_pixels_rel1000_clips_and_drops_bad_boxes_and_outside_points():
    items = [{"bbox": [100, 500, 600, 1100], "points": [[200, 600], [900, 900]]},
             {"bbox": [10, 10, 10.1, 500], "points": []}]                     # < 1 px wide at w=200 -> dropped
    out = to_pixels(items, width=200, height=100, coords="rel1000")
    assert out == [{"bbox": [20.0, 50.0, 120.0, 100.0], "points": [[40.0, 60.0]]}]


def test_to_pixels_abs_and_bad_mode():
    assert to_pixels([{"bbox": [1, 2, 30, 40], "points": []}], 100, 100, "abs")[0]["bbox"] == [1, 2, 30, 40]
    with pytest.raises(ValueError):
        to_pixels([], 10, 10, "bogus")
