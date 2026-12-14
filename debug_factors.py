"""
Standalone Visual Debug & Analysis Tool for OCR Readiness Factors.

Focuses on:
  1. Matra Continuity Score
  2. Zone Integrity Score
  3. Connected Component Stability Score
  4. Skew Penalty Score

Usage:
  # Single-image visual debug:
  python debug_factors.py <image_path> [--output-dir <dir>]

  # Before / After comparative analysis:
  python debug_factors.py --before <img1> --after <img2> [--output-dir <dir>]
"""

import os
import sys
import math
import argparse
from typing import Dict, Any, Tuple, List, Optional
import cv2
import numpy as np

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from factors import (
    run_all_factors,
    matra_continuity_score,
    zone_integrity_score,
    connected_component_stability_score,
    skew_penalty_score,
    DISPLAY_NAMES,
    WEIGHTS,
)

FACTOR_KEYS = tuple(DISPLAY_NAMES.keys())


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("Image is None")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


# ─────────────────────────────────────────────────────────────────────────────
# 1. MATRA CONTINUITY VISUALIZER
# ─────────────────────────────────────────────────────────────────────────────

def debug_matra_continuity(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Renders what matra_continuity_score sees:
      - Detected text line bands (yellow boxes)
      - Search zone (dotted lines)
      - Detected headline / shirorekha strip
      - Continuous headline segments (GREEN)
      - Breaks / gaps in shirorekha over word columns (RED)
      - Word column coverage indicator
    """
    bgr = _ensure_bgr(img_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape

    # Replicate band detection from factors.py
    row_sums = np.sum(binary > 0, axis=1).astype(float)
    thresh_row = row_sums.max() * 0.05 if row_sums.max() > 0 else 1.0
    in_band = row_sums > thresh_row

    raw_bands = []
    start = None
    for i, val in enumerate(in_band):
        if val and start is None:
            start = i
        elif not val and start is not None:
            raw_bands.append((start, i))
            start = None
    if start is not None:
        raw_bands.append((start, h))

    bands = []
    if raw_bands:
        merged = [raw_bands[0]]
        for b in raw_bands[1:]:
            last_start, last_end = merged[-1]
            cur_start, cur_end = b
            if cur_start - last_end <= 15:
                merged[-1] = (last_start, cur_end)
            else:
                merged.append(b)
        bands = [b for b in merged if (b[1] - b[0]) >= 12]

    # Create visualization canvas: start from dimmed original for high contrast
    vis = cv2.addWeighted(bgr, 0.5, np.full_like(bgr, 255), 0.5, 0)
    band_metrics = []

    for idx, (r0, r1) in enumerate(bands):
        band_h = r1 - r0
        if band_h < 8:
            continue

        band_patch = binary[r0:r1, :]
        search_top = int(band_h * 0.15)
        search_bot = max(search_top + 1, int(band_h * 0.45))
        row_proj = np.sum(band_patch[search_top:search_bot, :] > 0, axis=1)
        if len(row_proj) == 0:
            continue
        peak_y = search_top + int(np.argmax(row_proj))

        y1 = max(0, peak_y - 2)
        y2 = min(band_h, peak_y + 3)
        shiro_zone = band_patch[y1:y2, :]

        upper_zone  = band_patch[:search_top, :]
        middle_zone = band_patch[search_bot:max(search_bot + 1, int(band_h * 0.70)), :]
        lower_zone  = band_patch[max(search_bot, int(band_h * 0.70)):, :]

        # Draw band outline (Yellow)
        cv2.rectangle(vis, (0, r0), (w - 1, r1), (0, 200, 255), 1)

        # SCS calculation & visualization
        scs = 50.0
        coverage = 0.0
        mean_run = 0.0
        if shiro_zone.size > 0:
            shiro_strip = (shiro_zone > 0).any(axis=0)
            body_strip = (middle_zone > 0).any(axis=0)
            word_mask = cv2.dilate(body_strip.astype(np.uint8)[None, :], np.ones((1, 5), np.uint8))[0] > 0
            word_cols = np.where(word_mask)[0]

            abs_y1 = r0 + y1
            abs_y2 = r0 + y2

            if len(word_cols) >= 5:
                shiro_in_words = shiro_strip[word_cols]
                coverage = float(shiro_in_words.mean())
                runs = []
                curr = 0
                for val in shiro_strip:
                    if val:
                        curr += 1
                    else:
                        if curr > 0:
                            runs.append(curr)
                        curr = 0
                if curr > 0:
                    runs.append(curr)
                mean_run = float(np.mean(runs)) if runs else 0.0
                run_factor = min(1.0, mean_run / 18.0)
                scs = float(np.clip(coverage * 60.0 * run_factor + min(40.0, mean_run * 1.5), 0, 100))

            # Overlay continuous vs breaks along the shirorekha strip
            for col in range(w):
                in_word = word_mask[col]
                has_shiro = shiro_strip[col]
                if in_word:
                    if has_shiro:
                        # Continuous shirorekha (Bright Green)
                        vis[abs_y1:abs_y2, col] = [0, 220, 0]
                    else:
                        # Broken shirorekha inside word bounds (Bright Red)
                        vis[abs_y1:abs_y2, col] = [0, 0, 255]
                        # Extend red gap tick marker
                        tick_top = max(0, abs_y1 - 3)
                        tick_bot = min(h, abs_y2 + 3)
                        vis[tick_top:tick_bot, col] = [0, 0, 255]
                else:
                    if has_shiro:
                        # Inter-word or solitary shirorekha (Light Cyan)
                        vis[abs_y1:abs_y2, col] = [200, 200, 0]

        # MVS calculation
        def calc_mvs(zone):
            if zone.size == 0:
                return 50.0
            n, _, stats, _ = cv2.connectedComponentsWithStats(zone, connectivity=8)
            if n <= 1:
                return 100.0
            valid = sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4)
            total = n - 1
            return float(np.clip((valid / max(1, total)) * 100, 0, 100))

        mvs_up = calc_mvs(upper_zone)
        mvs_low = calc_mvs(lower_zone)

        # RLR calculation
        full_line = band_patch
        runs = []
        for row in range(full_line.shape[0]):
            in_run = False
            length = 0
            for px in full_line[row]:
                if px > 0:
                    length += 1
                    in_run = True
                else:
                    if in_run and length >= 2:
                        runs.append(length)
                    length = 0
                    in_run = False
            if in_run and length >= 2:
                runs.append(length)

        if runs:
            runs_arr = np.array(runs, dtype=np.float32)
            mean_r = runs_arr.mean()
            cov = runs_arr.std() / mean_r if mean_r > 0 else 1.0
            rlr = float(np.clip(100.0 * np.exp(-cov * 0.5), 0, 100))
        else:
            rlr = 0.0

        # BS calculation
        if middle_zone.size > 0:
            ink = (middle_zone > 0).astype(np.float32)
            col_sum = ink.sum(axis=0) + 1e-6
            row_idx = np.arange(middle_zone.shape[0], dtype=np.float32)
            coms = (ink * row_idx[:, None]).sum(axis=0) / col_sum
            var = float(coms.var())
            bs = float(np.clip(100.0 * np.exp(-var / 30.0), 0, 100))
        else:
            bs = 50.0

        line_mcs = (0.65 * scs + 0.15 * mvs_up + 0.10 * mvs_low + 0.05 * bs + 0.05 * rlr)
        band_metrics.append({
            "line": idx + 1,
            "y_range": (r0, r1),
            "scs": round(scs, 1),
            "coverage": round(coverage, 2),
            "mean_run": round(mean_run, 1),
            "mvs_up": round(mvs_up, 1),
            "mvs_low": round(mvs_low, 1),
            "rlr": round(rlr, 1),
            "bs": round(bs, 1),
            "line_mcs": round(line_mcs, 1),
        })

        # Draw line badge on left
        cv2.putText(vis, f"L{idx+1}", (5, r0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1)

    overall_res = matra_continuity_score(img_bgr)
    overall_score = overall_res["score"]

    # Header canvas
    header_h = 70
    canvas = np.full((h + header_h, w, 3), 245, dtype=np.uint8)
    canvas[header_h:, :] = vis

    # Render Header
    cv2.rectangle(canvas, (0, 0), (w, header_h), (20, 20, 20), -1)
    status_col = (0, 220, 0) if overall_score >= 81 else (0, 200, 255) if overall_score >= 61 else (0, 100, 255) if overall_score >= 41 else (0, 0, 255)
    cv2.putText(canvas, f"MATRA CONTINUITY: {overall_score:.1f}/100 ({overall_res['status']})", (15, 26),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, status_col, 1)

    legend_text = "[GREEN: Continuous Shirorekha | RED: Broken Headline Gap | YELLOW: Band Box]"
    cv2.putText(canvas, legend_text, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    stats_summary = f"Lines: {len(bands)} | Sub-factors: SCS(65%), MVS_up(15%), MVS_low(10%), BS(5%), RLR(5%)"
    cv2.putText(canvas, stats_summary, (15, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    return canvas, {
        "score": overall_score,
        "status": overall_res["status"],
        "lines": band_metrics,
        "raw_result": overall_res,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. ZONE INTEGRITY VISUALIZER
# ─────────────────────────────────────────────────────────────────────────────

def debug_zone_integrity(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Renders what zone_integrity_score sees:
      - 4 zones partitioned per text band:
        * Upper Zone: 0% - 22% (matras/ascenders)
        * Shirorekha Zone: 22% - 36% (headline)
        * Middle Zone: 36% - 72% (character bodies)
        * Lower Zone: 72% - 100% (descenders/matras)
      - Zone divider boundaries (Cyan, Yellow, Magenta)
      - Noise specks (< 6px area) in RED
      - In-between fragments (6-7px area) in ORANGE
      - Valid components (>= 8px area) in GREEN
    """
    bgr = _ensure_bgr(img_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape

    row_sums = np.sum(binary > 0, axis=1).astype(float)
    thresh_row = row_sums.max() * 0.05 if row_sums.max() > 0 else 1.0
    in_band = row_sums > thresh_row

    raw_bands = []
    start = None
    for i, val in enumerate(in_band):
        if val and start is None:
            start = i
        elif not val and start is not None:
            raw_bands.append((start, i))
            start = None
    if start is not None:
        raw_bands.append((start, h))

    bands = []
    if raw_bands:
        merged = [raw_bands[0]]
        for b in raw_bands[1:]:
            last_start, last_end = merged[-1]
            cur_start, cur_end = b
            if cur_start - last_end <= 15:
                merged[-1] = (last_start, cur_end)
            else:
                merged.append(b)
        bands = [b for b in merged if (b[1] - b[0]) >= 12]

    vis = cv2.addWeighted(bgr, 0.45, np.full_like(bgr, 255), 0.55, 0)
    line_details = []

    def score_and_color_zone(patch, offset_y, is_modifier=False):
        if patch.size == 0 or patch.sum() == 0:
            return 80.0 if is_modifier else 40.0, 1.0, 0.0, 0.4, 0

        n, labels, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8)
        if n <= 1:
            return 80.0 if is_modifier else 40.0, 1.0, 0.0, 0.4, 0

        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = np.sum(areas >= 8)
        noise = np.sum(areas < 6)
        total = len(areas)

        clean_ratio = valid / max(1, total)
        noise_ratio = noise / max(1, total)

        dist = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
        nz = dist[dist > 0]
        cov = (nz.std() / nz.mean()) if len(nz) >= 5 and nz.mean() > 0 else 0.4

        score = 100.0 * clean_ratio - (noise_ratio * 40.0) - max(0.0, (cov - 0.4) * 50.0)
        score = float(np.clip(score, 10.0, 100.0))

        # Color the components
        for lbl in range(1, n):
            a = stats[lbl, cv2.CC_STAT_AREA]
            mask = (labels == lbl)
            py, px = np.where(mask)
            abs_py = py + offset_y
            if a < 6:
                # Noise speck (Bright Red)
                vis[abs_py, px] = [0, 0, 255]
            elif a < 8:
                # Ambiguous small fragment (Orange)
                vis[abs_py, px] = [0, 140, 255]
            else:
                # Valid structural component (Teal / Green)
                vis[abs_py, px] = [0, 180, 0]

        return score, clean_ratio, noise_ratio, cov, total

    for idx, (r0, r1) in enumerate(bands):
        bh = r1 - r0
        patch = binary[r0:r1, :]

        y_up_end  = r0 + max(1, int(bh * 0.22))
        y_sh_end  = r0 + int(bh * 0.36)
        y_mid_end = r0 + int(bh * 0.72)

        # Zone slices
        p_up  = patch[:max(1, int(bh * 0.22)), :]
        p_sh  = patch[int(bh * 0.22):int(bh * 0.36), :]
        p_mid = patch[int(bh * 0.36):int(bh * 0.72), :]
        p_low = patch[int(bh * 0.72):, :]

        z_up, cr_up, nr_up, cov_up, tot_up = score_and_color_zone(p_up, r0, is_modifier=True)
        z_sh, cr_sh, nr_sh, cov_sh, tot_sh = score_and_color_zone(p_sh, y_up_end, is_modifier=False)
        z_mid, cr_mid, nr_mid, cov_mid, tot_mid = score_and_color_zone(p_mid, y_sh_end, is_modifier=False)
        z_low, cr_low, nr_low, cov_low, tot_low = score_and_color_zone(p_low, y_mid_end, is_modifier=True)

        lz = 0.25 * z_up + 0.30 * z_sh + 0.30 * z_mid + 0.15 * z_low

        # Draw zone boundary divider lines across image width
        cv2.line(vis, (0, r0), (w, r0), (200, 200, 200), 1)
        cv2.line(vis, (0, y_up_end), (w, y_up_end), (255, 255, 0), 1)    # Cyan: Upper / Shirorekha
        cv2.line(vis, (0, y_sh_end), (w, y_sh_end), (0, 255, 255), 1)    # Yellow: Shirorekha / Middle
        cv2.line(vis, (0, y_mid_end), (w, y_mid_end), (255, 0, 255), 1)  # Magenta: Middle / Lower
        cv2.line(vis, (0, r1), (w, r1), (200, 200, 200), 1)

        # Draw zone labels on right margin
        cv2.putText(vis, "UP", (w - 30, (r0 + y_up_end) // 2 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 180, 0), 1)
        cv2.putText(vis, "SH", (w - 30, (y_up_end + y_sh_end) // 2 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 180, 200), 1)
        cv2.putText(vis, "MD", (w - 30, (y_sh_end + y_mid_end) // 2 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 0, 180), 1)
        cv2.putText(vis, "LW", (w - 30, (y_mid_end + r1) // 2 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 100, 200), 1)

        line_details.append({
            "line": idx + 1,
            "z_up": round(z_up, 1),
            "z_sh": round(z_sh, 1),
            "z_mid": round(z_mid, 1),
            "z_low": round(z_low, 1),
            "clean_ratios": (round(cr_up, 2), round(cr_sh, 2), round(cr_mid, 2), round(cr_low, 2)),
            "noise_ratios": (round(nr_up, 2), round(nr_sh, 2), round(nr_mid, 2), round(nr_low, 2)),
            "covs": (round(cov_up, 2), round(cov_sh, 2), round(cov_mid, 2), round(cov_low, 2)),
            "lz": round(lz, 1),
        })

    overall_res = zone_integrity_score(img_bgr)
    overall_score = overall_res["score"]

    header_h = 70
    canvas = np.full((h + header_h, w, 3), 245, dtype=np.uint8)
    canvas[header_h:, :] = vis

    cv2.rectangle(canvas, (0, 0), (w, header_h), (20, 20, 20), -1)
    status_col = (0, 220, 0) if overall_score >= 81 else (0, 200, 255) if overall_score >= 61 else (0, 100, 255) if overall_score >= 41 else (0, 0, 255)
    cv2.putText(canvas, f"ZONE INTEGRITY: {overall_score:.1f}/100 ({overall_res['status']})", (15, 26),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, status_col, 1)

    legend_text = "[DIVIDERS: Cyan=Up/Shiro | Yellow=Shiro/Mid | Magenta=Mid/Low]  [COMPONENTS: Red=Noise <6px | Green=Valid >=8px]"
    cv2.putText(canvas, legend_text, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    weights_text = "Zone Weights: Shirorekha(30%), Middle(30%), Upper(25%), Lower(15%) | Formula: 100*clean - 40*noise - 50*cov_pen"
    cv2.putText(canvas, weights_text, (15, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    return canvas, {
        "score": overall_score,
        "status": overall_res["status"],
        "lines": line_details,
        "raw_result": overall_res,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. CONNECTED COMPONENT STABILITY VISUALIZER
# ─────────────────────────────────────────────────────────────────────────────

def debug_cc_stability(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Renders what connected_component_stability_score sees:
      - All connected components color-coded by area tier:
        * Specks / noise (< 8px or invalid): RED
        * Small valid glyphs / marks (8px - 40px): CYAN
        * Normal glyph components (40px - 3*mean): GREEN
        * Oversized / merged characters (> 3*mean or > 500px): YELLOW / ORANGE
      - Built-in OpenCV histogram panel displaying the CC area distribution,
        mean area, std area, and coefficient of variation (CV).
    """
    bgr = _ensure_bgr(img_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    all_areas = stats[1:, cv2.CC_STAT_AREA]
    all_heights = stats[1:, cv2.CC_STAT_HEIGHT]
    all_widths = stats[1:, cv2.CC_STAT_WIDTH]

    # Valid mask as defined in factors.py
    valid_mask = (all_areas >= 8) | ((all_heights >= 3) & (all_widths >= 3) & (all_areas >= 4))
    valid_areas = all_areas[valid_mask]

    mean_area = float(np.mean(valid_areas)) if len(valid_areas) >= 2 else 0.0
    std_area = float(np.std(valid_areas)) if len(valid_areas) >= 2 else 0.0
    cv_val = std_area / mean_area if mean_area > 0 else 0.0

    score = float(np.clip(100.0 - max(0.0, cv_val - 0.35) * 45.0, 0, 100))
    status = "Excellent" if score >= 81 else "Good" if score >= 61 else "Average" if score >= 41 else "Poor"

    # Colorize components
    vis = cv2.addWeighted(bgr, 0.4, np.full_like(bgr, 255), 0.6, 0)
    specks_count = 0
    small_count = 0
    normal_count = 0
    oversized_count = 0

    oversized_thresh = max(150.0, mean_area * 2.5)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        is_valid = valid_mask[i - 1]
        mask = (labels == i)

        if not is_valid:
            # Noise speck (Red)
            vis[mask] = [0, 0, 255]
            specks_count += 1
        elif area < 35:
            # Small mark / matra / bindu (Cyan)
            vis[mask] = [220, 200, 0]
            small_count += 1
        elif area > oversized_thresh:
            # Oversized / merged blob (Orange / Yellow)
            vis[mask] = [0, 140, 255]
            oversized_count += 1
        else:
            # Standard glyph component (Green)
            vis[mask] = [0, 190, 0]
            normal_count += 1

    # Draw CC Area Histogram Panel
    histo_w = max(380, int(w * 0.45))
    histo_h = max(h, 280)
    panel = np.full((histo_h, histo_w, 3), 30, dtype=np.uint8)

    # Title
    cv2.putText(panel, "CC Area Distribution", (15, 28), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    # Statistics text
    stats_y = 52
    cv2.putText(panel, f"Total CCs: {num_labels - 1}  (Valid: {len(valid_areas)})", (15, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    stats_y += 20
    cv2.putText(panel, f"Mean Area: {mean_area:.1f} px | Std: {std_area:.1f} px", (15, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    stats_y += 20
    cv_color = (0, 220, 0) if cv_val < 0.8 else (0, 200, 255) if cv_val < 1.4 else (0, 0, 255)
    cv2.putText(panel, f"Size CV (std/mean): {cv_val:.2f}", (15, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cv_color, 1)
    stats_y += 20
    cv2.putText(panel, f"Score: {score:.1f}/100 [100 - max(0, CV-0.35)*45]", (15, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1)

    # Histogram graph
    if len(valid_areas) >= 2:
        graph_top = stats_y + 25
        graph_bottom = histo_h - 40
        graph_left = 35
        graph_right = histo_w - 20
        graph_h = graph_bottom - graph_top
        graph_w = graph_right - graph_left

        # Define 10 logarithmically or linearly spaced area bins up to 95th percentile
        max_p = np.percentile(valid_areas, 95) if len(valid_areas) > 10 else np.max(valid_areas)
        max_p = max(50.0, float(max_p))
        bins = np.linspace(0, max_p, 12)
        counts, _ = np.histogram(valid_areas, bins=bins)
        max_c = max(1, np.max(counts))

        cv2.line(panel, (graph_left, graph_bottom), (graph_right, graph_bottom), (150, 150, 150), 1)
        cv2.line(panel, (graph_left, graph_top), (graph_left, graph_bottom), (150, 150, 150), 1)

        bin_w = graph_w // len(counts)
        for b_idx, count in enumerate(counts):
            bar_h = int((count / max_c) * (graph_h - 15))
            x0 = graph_left + b_idx * bin_w + 2
            y0 = graph_bottom - bar_h
            x1 = x0 + bin_w - 4
            y1 = graph_bottom - 1

            # Color bars according to area threshold
            bin_mid = 0.5 * (bins[b_idx] + bins[b_idx + 1])
            col = (220, 200, 0) if bin_mid < 35 else (0, 140, 255) if bin_mid > oversized_thresh else (0, 190, 0)
            cv2.rectangle(panel, (x0, y0), (x1, y1), col, -1)
            if count > 0:
                cv2.putText(panel, str(count), (x0, max(graph_top + 10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (200, 200, 200), 1)

        cv2.putText(panel, "0px", (graph_left, graph_bottom + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 150, 150), 1)
        cv2.putText(panel, f"Area ~ {int(max_p)}px", (graph_right - 65, graph_bottom + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 150, 150), 1)

    # Combine image + histogram panel side by side
    combined_h = max(h, histo_h)
    combined_w = w + histo_w
    combined_body = np.full((combined_h, combined_w, 3), 30, dtype=np.uint8)
    combined_body[:h, :w] = vis
    combined_body[:histo_h, w:] = panel

    header_h = 70
    canvas = np.full((combined_h + header_h, combined_w, 3), 20, dtype=np.uint8)
    canvas[header_h:, :] = combined_body

    # Header
    status_col = (0, 220, 0) if score >= 81 else (0, 200, 255) if score >= 61 else (0, 100, 255) if score >= 41 else (0, 0, 255)
    cv2.putText(canvas, f"CC STABILITY: {score:.1f}/100 ({status})", (15, 26), cv2.FONT_HERSHEY_DUPLEX, 0.65, status_col, 1)

    legend_text = f"[TIERS: Red=Noise speck ({specks_count}) | Cyan=Small modifier ({small_count}) | Green=Normal ({normal_count}) | Orange=Merged ({oversized_count})]"
    cv2.putText(canvas, legend_text, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    details_text = f"Evaluates size variation across {len(valid_areas)} characters: ideal CV ~0.35. Higher CV indicates broken fragments or touching glyphs."
    cv2.putText(canvas, details_text, (15, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 160, 160), 1)

    return canvas, {
        "score": score,
        "status": status,
        "cv": round(cv_val, 3),
        "mean_area": round(mean_area, 1),
        "std_area": round(std_area, 1),
        "total_ccs": num_labels - 1,
        "valid_ccs": len(valid_areas),
        "tier_counts": {
            "noise_specks": specks_count,
            "small_modifiers": small_count,
            "normal_glyphs": normal_count,
            "oversized_merged": oversized_count,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. SKEW PENALTY VISUALIZER
# ─────────────────────────────────────────────────────────────────────────────

def debug_skew_penalty(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Renders what skew_penalty_score sees:
      - Canny edge map
      - Detected Hough line segments (colored by angle proximity to median)
      - Computed median orientation ray / protractor
      - Detected angle distribution & penalty computation
    """
    bgr = _ensure_bgr(img_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=25, maxLineGap=10)
    if lines is None or len(lines) == 0:
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=15, maxLineGap=5)

    angles = []
    line_records = []

    # Get true skew angle using robust projection profile variance
    try:
        from factors import _detect_skew_angle
        true_angle = _detect_skew_angle(bgr)
    except Exception:
        true_angle = 0.0

    skew_deg = abs(true_angle)
    if skew_deg > 45:
        skew_deg = 90 - skew_deg

    if lines is not None and len(lines) > 0:
        for l in lines:
            x1, y1, x2, y2 = l.flatten()[:4]
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if dx == 0 and dy == 0:
                continue
            deg = math.degrees(math.atan2(dy, dx))
            # Normalize to [-45, 45]
            if abs(deg) <= 45:
                norm_deg = deg
            elif deg > 45:
                norm_deg = deg - 90
            elif deg < -45:
                norm_deg = deg + 90
            angles.append(norm_deg)
            line_records.append((x1, y1, x2, y2, norm_deg))

    score = float(np.clip(100.0 - skew_deg * 6.0, 0, 100))
    status = "Excellent" if score >= 81 else "Good" if score >= 61 else "Average" if score >= 41 else "Poor"

    # Overlay: combine dimmed image with Canny edges in dark gray
    vis = cv2.addWeighted(bgr, 0.55, np.full_like(bgr, 255), 0.45, 0)
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    # Tint edges
    edge_mask = edges > 0
    vis[edge_mask] = [80, 80, 80]

    # Draw Hough lines
    med_angle = true_angle if abs(true_angle) > 0.05 else (float(np.median(angles)) if angles else 0.0)
    for x1, y1, x2, y2, norm_deg in line_records:
        dev = abs(norm_deg - med_angle)
        if dev <= 2.5:
            col = (0, 220, 0)    # Consistent with median (Green)
            thick = 2
        elif dev <= 7.0:
            col = (0, 220, 255)  # Slight deviation (Yellow)
            thick = 1
        else:
            col = (255, 100, 0)  # High deviation / vertical stem (Blue/Cyan)
            thick = 1
        cv2.line(vis, (x1, y1), (x2, y2), col, thick)

    # Draw Protractor / Skew Ray in the bottom-left corner
    proto_cx = 90
    proto_cy = h - 60
    proto_r = 45
    cv2.circle(vis, (proto_cx, proto_cy), proto_r, (230, 230, 230), -1)
    cv2.circle(vis, (proto_cx, proto_cy), proto_r, (100, 100, 100), 1)
    # Horizontal zero line
    cv2.line(vis, (proto_cx - proto_r, proto_cy), (proto_cx + proto_r, proto_cy), (120, 120, 120), 1)

    # Skew angle indicator ray
    rad = math.radians(med_angle)
    rx = int(proto_cx + proto_r * math.cos(rad))
    ry = int(proto_cy + proto_r * math.sin(rad))
    cv2.line(vis, (proto_cx, proto_cy), (rx, ry), (0, 0, 255), 2)
    cv2.putText(vis, f"{med_angle:+.1f} deg", (proto_cx - 30, proto_cy + proto_r + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 200), 1)

    header_h = 70
    canvas = np.full((h + header_h, w, 3), 20, dtype=np.uint8)
    canvas[header_h:, :] = vis

    status_col = (0, 220, 0) if score >= 81 else (0, 200, 255) if score >= 61 else (0, 100, 255) if score >= 41 else (0, 0, 255)
    cv2.putText(canvas, f"SKEW PENALTY: {score:.1f}/100 ({status})", (15, 26), cv2.FONT_HERSHEY_DUPLEX, 0.65, status_col, 1)

    legend_text = f"[HOUGH LINES: {len(line_records)} detected | GREEN: Near median (+-2.5 deg) | YELLOW: Moderate dev | BLUE: Off-axis]"
    cv2.putText(canvas, legend_text, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    skew_text = f"Measured Skew Angle = {skew_deg:.2f} deg  (Penalty: -{skew_deg*6.0:.1f} pts) | Formula: 100 - skew_deg * 6.0"
    cv2.putText(canvas, skew_text, (15, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    return canvas, {
        "score": score,
        "status": status,
        "skew_deg": round(skew_deg, 2),
        "median_signed_deg": round(med_angle, 2),
        "hough_lines_count": len(line_records),
        "angles_count": len(angles),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. BEFORE / AFTER COMPARISON GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def compare_images(before_path: str, after_path: str, output_dir: str) -> None:
    """
    Renders side-by-side visual overlays for the 4 factors, and outputs
    a comprehensive table comparing ALL 10 factors plus OCR Readiness.
    """
    os.makedirs(output_dir, exist_ok=True)

    img_before = cv2.imread(before_path)
    img_after = cv2.imread(after_path)

    if img_before is None:
        raise FileNotFoundError(f"Could not load --before image from: {before_path}")
    if img_after is None:
        raise FileNotFoundError(f"Could not load --after image from: {after_path}")

    print(f"\n{'='*80}")
    print(f" OCR READINESS PLATFORM — BEFORE / AFTER COMPARATIVE FACTOR ANALYSIS")
    print(f"{'='*80}")
    print(f" Before Image : {before_path} ({img_before.shape[1]}x{img_before.shape[0]})")
    print(f" After Image  : {after_path} ({img_after.shape[1]}x{img_after.shape[0]})")
    print(f" Output Dir   : {output_dir}\n")

    # Run the 4 visualizers for both
    vis_generators = [
        ("Matra Continuity", "comparison_matra.png", debug_matra_continuity),
        ("Zone Integrity", "comparison_zone.png", debug_zone_integrity),
        ("CC Stability", "comparison_cc.png", debug_cc_stability),
        ("Skew Penalty", "comparison_skew.png", debug_skew_penalty),
    ]

    for factor_name, filename, func in vis_generators:
        canvas_b, stats_b = func(img_before)
        canvas_a, stats_a = func(img_after)

        # Match heights if images have different sizes
        hb, wb = canvas_b.shape[:2]
        ha, wa = canvas_a.shape[:2]
        target_h = max(hb, ha)

        def pad_to_h(c, th):
            if c.shape[0] < th:
                pad = np.full((th - c.shape[0], c.shape[1], 3), 20, dtype=np.uint8)
                return np.vstack([c, pad])
            return c

        canvas_b_padded = pad_to_h(canvas_b, target_h)
        canvas_a_padded = pad_to_h(canvas_a, target_h)

        # Sub-header tags
        tag_h = 32
        def add_tag(c, tag):
            tagged = np.vstack([np.full((tag_h, c.shape[1], 3), 40, dtype=np.uint8), c])
            cv2.putText(tagged, tag, (15, 22), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1)
            return tagged

        tagged_b = add_tag(canvas_b_padded, f"BEFORE REFINEMENT: {factor_name} = {stats_b['score']}")
        tagged_a = add_tag(canvas_a_padded, f"AFTER REFINEMENT: {factor_name} = {stats_a['score']}")

        # Divider line
        div = np.full((tagged_b.shape[0], 6, 3), 80, dtype=np.uint8)
        side_by_side = np.hstack([tagged_b, div, tagged_a])

        out_path = os.path.join(output_dir, filename)
        cv2.imwrite(out_path, side_by_side)
        print(f"  [SAVED] {out_path} ({side_by_side.shape[1]}x{side_by_side.shape[0]})")

    # Authoritative scoring for ALL 10 factors
    res_before = run_all_factors(img_before)
    res_after = run_all_factors(img_after)

    readiness_before = res_before["ocr_readiness_score"]
    readiness_after = res_after["ocr_readiness_score"]
    readiness_delta = readiness_after - readiness_before

    print(f"\n{'-'*80}")
    print(f" ALL 10 FACTORS COMPARISON TABLE")
    print(f"{'-'*80}")
    print(f" {'Factor':<25} | {'Weight':<6} | {'Before':<7} | {'After':<7} | {'Delta':<7} | {'Status Before':<13} | {'Status After'}")
    print(f"{'-'*80}")

    for key in FACTOR_KEYS:
        name = DISPLAY_NAMES.get(key, key)
        weight_pct = f"{int(WEIGHTS.get(key, 0)*100)}%"
        sc_b = res_before.get(key, {}).get("score", 0.0)
        sc_a = res_after.get(key, {}).get("score", 0.0)
        st_b = res_before.get(key, {}).get("status", "N/A")
        st_a = res_after.get(key, {}).get("status", "N/A")
        delta = sc_a - sc_b
        delta_str = f"{delta:+.1f}" if abs(delta) >= 0.05 else " 0.0"

        # Highlight changes
        flag = " [CHANGED]" if abs(delta) >= 0.1 else ""
        print(f" {name:<25} | {weight_pct:<6} | {sc_b:<7.1f} | {sc_a:<7.1f} | {delta_str:<7} | {st_b:<13} | {st_a}{flag}")

    print(f"{'-'*80}")
    delta_r_str = f"{readiness_delta:+.1f}"
    print(f" {'OVERALL OCR READINESS':<25} | {'100%':<6} | {readiness_before:<7.1f} | {readiness_after:<7.1f} | {delta_r_str:<7} | {res_before['ocr_readiness_status']:<13} | {res_after['ocr_readiness_status']}")
    print(f"{'='*80}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 6. SINGLE-IMAGE DEBUG WORKFLOW
# ─────────────────────────────────────────────────────────────────────────────

def run_single_image_debug(image_path: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")

    print(f"\n{'='*80}")
    print(f" OCR READINESS PLATFORM — 4-FACTOR VISUAL DEBUGGER")
    print(f"{'='*80}")
    print(f" Target Image : {image_path} ({img.shape[1]}x{img.shape[0]})")
    print(f" Output Dir   : {output_dir}\n")

    # 1. Matra Continuity
    canvas_m, info_m = debug_matra_continuity(img)
    p_m = os.path.join(output_dir, "debug_matra_continuity.png")
    cv2.imwrite(p_m, canvas_m)
    print(f"1. MATRA CONTINUITY SCORE: {info_m['score']:.1f}/100 ({info_m['status']})")
    print(f"   Saved overlay: {p_m}")
    for line in info_m["lines"]:
        print(f"   -> Line {line['line']} (y={line['y_range'][0]}..{line['y_range'][1]}): "
              f"Line MCS={line['line_mcs']} | SCS={line['scs']} (cov={line['coverage']}, run={line['mean_run']}px) | "
              f"MVS_up={line['mvs_up']} | MVS_low={line['mvs_low']} | RLR={line['rlr']} | BS={line['bs']}")

    # 2. Zone Integrity
    print()
    canvas_z, info_z = debug_zone_integrity(img)
    p_z = os.path.join(output_dir, "debug_zone_integrity.png")
    cv2.imwrite(p_z, canvas_z)
    print(f"2. ZONE INTEGRITY SCORE: {info_z['score']:.1f}/100 ({info_z['status']})")
    print(f"   Saved overlay: {p_z}")
    for line in info_z["lines"]:
        print(f"   -> Line {line['line']}: Line ZIS={line['lz']} | "
              f"Z_sh={line['z_sh']} (clean={line['clean_ratios'][1]}, noise={line['noise_ratios'][1]}, cov={line['covs'][1]}) | "
              f"Z_mid={line['z_mid']} (clean={line['clean_ratios'][2]}, noise={line['noise_ratios'][2]}, cov={line['covs'][2]}) | "
              f"Z_up={line['z_up']} | Z_low={line['z_low']}")

    # 3. CC Stability
    print()
    canvas_c, info_c = debug_cc_stability(img)
    p_c = os.path.join(output_dir, "debug_cc_stability.png")
    cv2.imwrite(p_c, canvas_c)
    print(f"3. CONNECTED COMPONENT STABILITY SCORE: {info_c['score']:.1f}/100 ({info_c['status']})")
    print(f"   Saved overlay & histogram: {p_c}")
    print(f"   -> Total CCs: {info_c['total_ccs']} | Valid Text CCs: {info_c['valid_ccs']}")
    print(f"   -> Mean Area: {info_c['mean_area']} px | Std Area: {info_c['std_area']} px")
    print(f"   -> Size CV (std/mean): {info_c['cv']:.3f} (Ideal: ~0.35)")
    print(f"   -> Breakdown: {info_c['tier_counts']['normal_glyphs']} normal, "
          f"{info_c['tier_counts']['small_modifiers']} modifiers, "
          f"{info_c['tier_counts']['oversized_merged']} merged, "
          f"{info_c['tier_counts']['noise_specks']} noise specks")

    # 4. Skew Penalty
    print()
    canvas_s, info_s = debug_skew_penalty(img)
    p_s = os.path.join(output_dir, "debug_skew_penalty.png")
    cv2.imwrite(p_s, canvas_s)
    print(f"4. SKEW PENALTY SCORE: {info_s['score']:.1f}/100 ({info_s['status']})")
    print(f"   Saved overlay: {p_s}")
    print(f"   -> Hough Lines Detected: {info_s['hough_lines_count']}")
    print(f"   -> Measured Skew Angle : {info_s['skew_deg']:.2f} deg (median signed: {info_s['median_signed_deg']:+.2f} deg)")
    print(f"   -> Penalty Deducted    : -{info_s['skew_deg']*6.0:.1f} pts from 100.0")

    print(f"\n{'='*80}")
    print(f" All 4 debug visualizations successfully generated in: {output_dir}")
    print(f"{'='*80}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="OCR Readiness Platform — 4-Factor Visual Debugger")
    parser.add_argument("image", nargs="?", help="Path to input image for single-image debug")
    parser.add_argument("--image", dest="img_opt", help="Alternative flag for input image path")
    parser.add_argument("--before", help="Path to 'before' image for comparative mode")
    parser.add_argument("--after", help="Path to 'after' image for comparative mode")
    parser.add_argument("--output-dir", default="debug_output", help="Directory where debug artifacts will be stored")

    args = parser.parse_args()

    if args.before and args.after:
        compare_images(args.before, args.after, args.output_dir)
    else:
        target_img = args.image or args.img_opt
        if not target_img:
            parser.print_help()
            print("\nError: Please provide an image path or use --before <img1> --after <img2>.")
            sys.exit(1)
        run_single_image_debug(target_img, args.output_dir)


if __name__ == "__main__":
    main()
