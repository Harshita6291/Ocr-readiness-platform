"""Evaluate the four-factor refinement pipeline on baseline and defect images."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from factors import DISPLAY_NAMES, WEIGHTS, run_all_factors
from refinement import REFINABLE_FACTORS, refine_selected_factors, _projection_skew, _deskew_candidate
from debug_factors import compare_images

ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / "baseline_scores.json"
OUTPUT_ROOT = ROOT / "debug_output" / "refinement"
TARGETS = ("matra_continuity_score", "zone_integrity_score", "connected_component_stability_score", "skew_penalty_score")
STRUCTURAL = ("matra_continuity_score", "zone_integrity_score", "connected_component_stability_score")

def score_values(scores):
    return {k: float(v["score"]) for k, v in scores.items() if isinstance(v, dict) and "score" in v}

def verify_rotation_direction():
    clean = cv2.imread(str(ROOT / "images" / "test_defects" / "01_clean_base.png"), cv2.IMREAD_COLOR)
    h, w = clean.shape[:2]
    for applied in (3.0, -3.0):
        rot = cv2.warpAffine(clean, cv2.getRotationMatrix2D((w / 2, h / 2), applied, 1.0), (w, h),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        estimated = _projection_skew(rot)
        restored = _deskew_candidate(rot, estimated)
        before = run_all_factors(rot)["skew_penalty_score"]["score"]
        after = run_all_factors(restored)["skew_penalty_score"]["score"]
        print(f"Synthetic rotation {applied:+.1f} degrees: correction {estimated:+.1f} degrees, skew {before:.1f} -> {after:.1f}")
        if after < 98.0 or after <= before:
            raise AssertionError(f"Deskew direction failed for synthetic {applied:+.1f} degree rotation")

def main():
    verify_rotation_direction()
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    paths = [ROOT / "images" / "1.png", *sorted((ROOT / "images" / "test_defects").glob("*.png"))]
    failures = []
    for path in paths:
        name = path.stem
        src = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if src is None: raise FileNotFoundError(path)
        before = run_all_factors(src)
        outcome = refine_selected_factors(src, REFINABLE_FACTORS, before, run_all_factors)
        after_img = outcome.final_image
        after = run_all_factors(after_img)
        entry = baseline.get(path.relative_to(ROOT).as_posix(), {})
        before_values, after_values = score_values(before), score_values(after)
        print(f"\n{'='*160}\n{name} | {outcome.message} | baseline readiness={entry.get('ocr_readiness_score', 'N/A')} | image shape {src.shape} -> {after_img.shape}")
        print(f"{'Factor':<39} {'Before':>8} {'After':>8} {'Delta':>8} {'Baseline':>10} {'Diff vs base':>10}")
        for key in (*DISPLAY_NAMES.keys(), "ocr_readiness_score"):
            b = float(before[key]["score"]) if key != "ocr_readiness_score" else float(before[key])
            a = float(after[key]["score"]) if key != "ocr_readiness_score" else float(after[key])
            base_entry = entry.get(key)
            base = float(base_entry["score"]) if isinstance(base_entry, dict) else float(base_entry) if base_entry is not None and key == "ocr_readiness_score" else float("nan")
            label = DISPLAY_NAMES.get(key, "OCR Readiness")
            print(f"{label:<39} {b:>8.1f} {a:>8.1f} {a-b:>+8.1f} {base:>10.1f} {b-base:>+10.1f}")
        if src.shape != after_img.shape: failures.append(f"{name}: image dimensions changed")
        if name == "01_clean_base" and not np.array_equal(src, after_img): failures.append(f"{name}: clean baseline image changed")
        structural_steps = [s for s in outcome.steps if s.target_factor in STRUCTURAL and s.target_improvement >= 10.0]
        relaxed_cap = max(2.0, max((float(s.parameters.get("relaxed_cap_used") or 0.0) for s in structural_steps), default=0.0))
        changes = {key: float(after[key]["score"]) - float(before[key]["score"]) for key in DISPLAY_NAMES}
        if structural_steps:
            for key in ("noise_score", "contrast_score"):
                if changes[key] < -2.0: failures.append(f"{name}: {key} dropped {changes[key]:+.1f}")
            relaxed = {"blur_score", "stroke_width_score", "text_density_score", "connected_component_stability_score", "matra_continuity_score", "zone_integrity_score"}
            for key, delta in changes.items():
                if key not in relaxed | {"noise_score", "contrast_score", "resolution_score"} and delta < -2.0:
                    failures.append(f"{name}: {key} dropped {delta:+.1f} beyond 2.0")
                if key in relaxed and delta < -relaxed_cap:
                    failures.append(f"{name}: {key} dropped {delta:+.1f} beyond measured cap {relaxed_cap:.1f}")
            if any(after[k]["score"] < 41.0 and before[k]["score"] >= 41.0 for k in DISPLAY_NAMES):
                failures.append(f"{name}: a factor fell below 41.0")
            target = structural_steps[-1].target_factor
            weighted_drops = sum((-delta) * WEIGHTS[key] for key, delta in changes.items() if delta < 0 and key != target)
            weighted_gains = sum(delta * WEIGHTS[key] for key, delta in changes.items() if delta > 0)
            if weighted_drops > 0.5 * weighted_gains:
                failures.append(f"{name}: weighted drops {weighted_drops:.2f} exceed half of gains {weighted_gains:.2f}")
        else:
            for key, delta in changes.items():
                if delta < -2.0: failures.append(f"{name}: {key} dropped {delta:+.1f} beyond 2.0")
        if after["resolution_score"]["score"] != before["resolution_score"]["score"]: failures.append(f"{name}: resolution score changed")
        if after["ocr_readiness_score"] < before["ocr_readiness_score"]: failures.append(f"{name}: OCR readiness decreased")
        gray = cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY)
        if np.isin(np.unique(gray), [0, 255]).all(): failures.append(f"{name}: output is binary")
        folder = OUTPUT_ROOT / name
        folder.mkdir(parents=True, exist_ok=True)
        before_path, after_path = folder / "before.png", folder / "after.png"
        cv2.imwrite(str(before_path), src); cv2.imwrite(str(after_path), after_img)
        compare_images(str(before_path), str(after_path), str(folder / "comparison"))
        print("Accepted steps:", ", ".join(f"{s.target_factor} ({s.method})" for s in outcome.steps) or "none")
    if failures:
        print("\nASSERTION FAILURES:")
        for item in failures: print(" -", item)
        raise SystemExit(1)
    print("\nAll refinement evaluation assertions passed.")

if __name__ == "__main__": main()

