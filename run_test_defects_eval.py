"""
Runs evaluation of all controlled test defects through the 4 factors and full suite.
"""

import os
import cv2
import pandas as pd
import numpy as np
from factors import (
    run_all_factors,
    matra_continuity_score,
    zone_integrity_score,
    connected_component_stability_score,
    skew_penalty_score,
)
from debug_factors import (
    debug_matra_continuity,
    debug_zone_integrity,
    debug_cc_stability,
    debug_skew_penalty,
)

test_dir = os.path.join("images", "test_defects")
out_dir = os.path.join("debug_output", "defect_eval")
os.makedirs(out_dir, exist_ok=True)

test_files = [
    ("01_clean_base.png", "Clean Baseline"),
    ("02_broken_matra.png", "Broken Matra (Headline Gaps)"),
    ("03_eroded_marks.png", "Eroded Upper/Lower Marks"),
    ("04_speckle_and_merged.png", "Random Speckle + Merged Chars"),
    ("05_rot_1deg.png", "Rotated 1.0 deg"),
    ("06_rot_3deg.png", "Rotated 3.0 deg"),
    ("07_rot_5deg.png", "Rotated 5.0 deg"),
]

rows = []

print(f"{'='*95}")
print(f" CONTROLLED DEFECT EVALUATION RESULTS (FOUR TARGET FACTORS + READINESS)")
print(f"{'='*95}")
print(f" {'Image / Defect Case':<32} | {'Matra (8%)':<11} | {'Zone (5%)':<11} | {'CC Stab(10%)':<12} | {'Skew (10%)':<11} | {'OCR Readiness'}")
print(f"{'-'*95}")

for fname, desc in test_files:
    fpath = os.path.join(test_dir, fname)
    img = cv2.imread(fpath)
    res = run_all_factors(img)

    matra_s = res["matra_continuity_score"]["score"]
    zone_s = res["zone_integrity_score"]["score"]
    cc_s = res["connected_component_stability_score"]["score"]
    skew_s = res["skew_penalty_score"]["score"]
    readiness = res["ocr_readiness_score"]

    # Also generate the visual debug images for each test defect
    sub_out = os.path.join(out_dir, os.path.splitext(fname)[0])
    os.makedirs(sub_out, exist_ok=True)
    c_m, _ = debug_matra_continuity(img)
    cv2.imwrite(os.path.join(sub_out, "matra.png"), c_m)
    c_z, _ = debug_zone_integrity(img)
    cv2.imwrite(os.path.join(sub_out, "zone.png"), c_z)
    c_c, _ = debug_cc_stability(img)
    cv2.imwrite(os.path.join(sub_out, "cc.png"), c_c)
    c_s, _ = debug_skew_penalty(img)
    cv2.imwrite(os.path.join(sub_out, "skew.png"), c_s)

    print(f" {desc:<32} | {matra_s:<11.1f} | {zone_s:<11.1f} | {cc_s:<12.1f} | {skew_s:<11.1f} | {readiness:<6.1f} ({res['ocr_readiness_status']})")

    rows.append({
        "Image": fname,
        "Description": desc,
        "Matra Continuity": matra_s,
        "Zone Integrity": zone_s,
        "CC Stability": cc_s,
        "Skew Penalty": skew_s,
        "OCR Readiness": readiness,
    })

print(f"{'='*95}\n")
