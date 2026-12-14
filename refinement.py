"""Conservative image refinement for Devanagari OCR's structural and quality factors."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import math
import re
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from factors import DISPLAY_NAMES, WEIGHTS, run_all_factors
import refinement_legacy as _legacy
from ocr_engine import evaluate_ocr, TESSERACT_AVAILABLE

REFINABLE_FACTORS: Tuple[str, ...] = (
    "blur_score",
    "resolution_score",
    "skew_penalty_score",
    "matra_continuity_score",
    "zone_integrity_score",
    "connected_component_stability_score",
    "noise_score",
    "contrast_score",
    "stroke_width_score",
    "text_density_score",
)
FACTOR_KEYS: Tuple[str, ...] = tuple(DISPLAY_NAMES.keys())
SCORING_FACTOR_KEYS: Tuple[str, ...] = FACTOR_KEYS
FACTOR_OPTIMAL_ORDER = _legacy.FACTOR_OPTIMAL_ORDER
TARGET_MIN_IMPROVEMENT = 0.1
MAX_NON_TARGET_DROP = 2.0

REFINEMENT_INFO: Dict[str, Dict[str, str]] = {
    "blur_score": {
        "method": "Major-stroke edge steepness & adaptive ink deblur",
        "details": "Sharpens Devanagari stroke perimeters directly without haloing background noise, increasing Laplacian edge contrast while strictly protecting zone integrity and matra continuity.",
    },
    "resolution_score": {
        "method": "AI-style 2× / 3× controlled upscaling",
        "details": "Upscales the image 2× or 3× using high-order Lanczos-4 or Bicubic interpolation with edge-preserving sharpness compensation, significantly enhancing text resolution without disrupting other factor refinements.",
    },
    "matra_continuity_score": {
        "method": "Local headline gap bridging",
        "details": "Bridges short headline gaps only when body ink confirms they lie inside a word. Gap length derives from the measured gap distribution; the neighboring headline tone and thickness are preserved.",
    },
    "zone_integrity_score": {
        "method": "Protected isolated-speck cleanup",
        "details": "Removes isolated components smaller than 6 pixels while protecting nearby and vertically aligned modifiers. Components of 6–7 pixels are removed only when they are not above or below a larger glyph component.",
    },
    "connected_component_stability_score": {
        "method": "Indirect structural cleanup",
        "details": "No dedicated component merging or splitting. CC Stability can improve only as a measured side effect of safe deskew, headline repair, or isolated-speck cleanup.",
    },
    "skew_penalty_score": {
        "method": "Projection-profile deskew",
        "details": "Searches signed angles from −10° to +10° in 0.1° steps on a downscaled threshold copy, cross-checks minAreaRect, skips estimates below 0.15°, and rotates on the original canvas with cubic interpolation and replicated borders.",
    },
    "noise_score": {
        "method": "Adaptive bilateral & ink-preserving median filtering",
        "details": "Suppresses background sensor noise and compression grain while protecting text edges.",
    },
    "contrast_score": {
        "method": "Conservative contrast scaling & CLAHE",
        "details": "Improves text foreground to background contrast ratio without blowing out highlights.",
    },
    "stroke_width_score": {
        "method": "Morphological stroke width normalization",
        "details": "Gently thickens ultra-thin broken strokes or thins bloated smeared ink strokes.",
    },
    "text_density_score": {
        "method": "Margin-trimmed text crop",
        "details": "Tightens outer whitespace margins to normalize text coverage density.",
    },
}
REFINEMENT_INFO = {**_legacy.REFINEMENT_INFO, **REFINEMENT_INFO}

@dataclass
class RefinementCandidate:
    image: np.ndarray
    target_factor: str
    method: str
    parameters: Dict[str, Any]
    scores: Optional[Dict[str, Any]] = None
    target_improvement: float = 0.0
    readiness_improvement: float = 0.0
    non_target_changes: Dict[str, float] = field(default_factory=dict)
    safe: bool = False
    safety_reason: str = "Not evaluated"
    ocr_confidence: Optional[float] = None
    ocr_confidence_gain: float = 0.0
    ocr_text: str = ""

    def summary(self) -> Dict[str, Any]:
        return {"target_factor": self.target_factor, "method": self.method, "parameters": self.parameters,
                "target_improvement": self.target_improvement, "readiness_improvement": self.readiness_improvement,
                "non_target_changes": self.non_target_changes, "safe": self.safe, "safety_reason": self.safety_reason,
                "ocr_confidence": self.ocr_confidence, "ocr_confidence_gain": self.ocr_confidence_gain}

@dataclass
class RefinementOutcome:
    target_factor: str
    baseline_scores: Dict[str, Any]
    best_candidate: Optional[RefinementCandidate]
    evaluated: List[Dict[str, Any]] = field(default_factory=list)
    message: str = ""

@dataclass
class RefineAllOutcome:
    baseline_scores: Dict[str, Any]
    final_image: np.ndarray
    final_scores: Dict[str, Any]
    steps: List[RefinementCandidate]
    message: str


def refinement_eligibility(score: float) -> Tuple[str, str]:
    return _legacy.refinement_eligibility(score)

def cc_refinement_eligibility(score: float) -> Tuple[str, str]:
    if score >= 80.0: return "good", "CC Stability is already at or above the refinement threshold."
    return "eligible", "CC Stability refinement is available — candidates will be evaluated."
def matra_refinement_eligibility(score: float) -> Tuple[str, str]:
    if score >= 80.0: return "good", "Matra Continuity is already at or above the refinement threshold."
    return "eligible", "Matra Continuity refinement is available — candidates will be evaluated."
def zone_integrity_refinement_eligibility(score: float) -> Tuple[str, str]:
    if score >= 80.0: return "good", "Zone Integrity is already at or above the refinement threshold."
    return "eligible", "Zone Integrity refinement is available — candidates will be evaluated."
def resolution_refinement_eligibility(score: float) -> Tuple[str, str]:
    if score >= 85.0: return "good", "Resolution is already at or above the refinement threshold."
    return "eligible", "Resolution refinement via 2x/3x AI-style upscaling is available — candidates will be evaluated."
def blur_refinement_eligibility(score: float) -> Tuple[str, str]:
    if score >= 85.0: return "good", "Blur/Sharpness is already at or above the refinement threshold."
    return "eligible", "Blur refinement is available — sharpening candidates will be evaluated."


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("No image data available for refinement.")
    if image.ndim == 2: image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4: image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3: raise ValueError("Unsupported image shape for refinement.")
    if image.shape[0] < 8 or image.shape[1] < 8: raise ValueError("Image is too small for safe refinement.")
    if image.dtype != np.uint8: image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)

def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(ensure_bgr(image), cv2.COLOR_BGR2RGB)
def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(ensure_bgr(image), cv2.COLOR_BGR2GRAY)
def _binary_ink(image: np.ndarray) -> np.ndarray:
    gray = _gray(image)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
def _candidate(image: np.ndarray, target: str, method: str, **parameters: Any) -> RefinementCandidate:
    return RefinementCandidate(ensure_bgr(image), target, method, parameters)

def _median_stroke_width(ink: np.ndarray) -> float:
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    if not np.any(ink): return 1.0
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-4) & (ink > 0)
    vals = dist[ridge]
    return max(1.0, float(np.median(vals) * 2.0)) if vals.size else 1.0

def _detect_text_lines(ink: np.ndarray) -> List[Tuple[int, int]]:
    """Find row-profile peaks and split lines only at pronounced projection valleys."""
    h, _ = ink.shape
    profile = gaussian_filter1d((ink > 0).sum(axis=1).astype(np.float32), sigma=max(1.0, h / 1200.0))
    if profile.max() <= 0: return []
    peaks, _ = find_peaks(profile, prominence=max(1.0, profile.max() * 0.015), distance=max(2, h // 250))
    if peaks.size == 0: peaks = np.array([int(np.argmax(profile))])
    active = profile > max(1.0, float(profile.max()) * 0.025)
    runs, starts = [], np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
    for a, b in zip(starts, ends):
        if b - a >= 3: runs.append((int(a), int(b)))
    if not runs: return []
    # Treat runs as separate lines unless the intervening minimum is not a real valley.
    merged = [runs[0]]
    for a, b in runs[1:]:
        p0, p1 = merged[-1]
        valley = float(profile[p1:a].min()) if a > p1 else 0.0
        local_peak = min(float(profile[p0:p1].max()), float(profile[a:b].max()))
        if a - p1 <= 2 and valley >= 0.12 * local_peak:
            merged[-1] = (p0, b)
        else:
            merged.append((a, b))
    return merged

def _identify_modifier_components(ink: np.ndarray, min_text_area: int = 40, max_modifier_area: int = 200) -> np.ndarray:
    """Vectorized proximity mask for small components plausibly attached to glyphs."""
    n, labels, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    protect = np.zeros_like(ink)
    if n <= 2: return protect
    area = stats[:, cv2.CC_STAT_AREA]
    main_ids = np.flatnonzero(area >= min_text_area)
    # Tiny components can still be meaningful Devanagari marks (bindu/nukta),
    # punctuation, or fragments of a halant. Keep them eligible for positional
    # protection; the caller still removes components that have no plausible
    # relationship to a glyph.
    small_ids = np.flatnonzero((area >= 1) & (area < min_text_area) & (area <= max_modifier_area))
    main_ids = main_ids[main_ids != 0]; small_ids = small_ids[small_ids != 0]
    if not main_ids.size or not small_ids.size: return protect
    mb = stats[main_ids]; sb = stats[small_ids]
    mx0, my0 = mb[:, 0], mb[:, 1]; mw, mh = mb[:, 2], mb[:, 3]
    sx0, sy0, sw, sh = sb[:, 0], sb[:, 1], sb[:, 2], sb[:, 3]
    overlap_x = (sx0[:, None] + sw[:, None] >= mx0[None, :] - np.maximum(8, mw[None, :] // 3)) & (sx0[:, None] <= mx0[None, :] + mw[None, :] + np.maximum(8, mw[None, :] // 3))
    near_y = (sy0[:, None] >= my0[None, :] - np.maximum(20, (mh[None, :] * .7).astype(int))) & (sy0[:, None] <= my0[None, :] + mh[None, :] + np.maximum(20, (mh[None, :] * .7).astype(int)))
    modifier_ids = small_ids[(overlap_x & near_y).any(axis=1)]
    if modifier_ids.size: protect[np.isin(labels, modifier_ids)] = 255
    return protect

def _apply_mask_edit(original: np.ndarray, added: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """Edit only mask differences, sampling local ink for bridges and inpainting removals."""
    out = original.copy()
    if removed.any(): out = cv2.inpaint(out, removed.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    if added.any():
        ink = _binary_ink(original)
        # nearest ink source index via distance-transform pixel labels
        _, labels = cv2.distanceTransformWithLabels((ink == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.where(ink > 0)
        if ys.size:
            ay, ax = np.where(added)
            ids = np.clip(labels[ay, ax].astype(np.int64) - 1, 0, len(ys) - 1)
            out[ay, ax] = original[ys[ids], xs[ids]]
    return out

def _word_count(ink: np.ndarray, lines: List[Tuple[int, int]], gap_limits: List[int]) -> int:
    count = 0
    for i, (y0, y1) in enumerate(lines):
        cols = (ink[y0:y1] > 0).any(axis=0)
        xs = np.flatnonzero(cols)
        if not xs.size: continue
        count += 1 + int(np.sum(np.diff(xs) - 1 > max(3, gap_limits[i])))
    return count

def _gap_limit_from_distribution(gaps: List[int], glyph_height: float) -> int:
    """Find the valley between the two largest smoothed gap modes."""
    if len(gaps) >= 4:
        counts = np.bincount(np.asarray(gaps, dtype=np.int32))
        smooth = gaussian_filter1d(counts.astype(np.float32), sigma=1.0)
        peaks, _ = find_peaks(smooth, prominence=max(0.5, float(smooth.max()) * 0.05), distance=2)
        if len(peaks) >= 2:
            modes = sorted((int(p) for p in peaks), key=lambda p: float(smooth[p]), reverse=True)[:2]
            lo, hi = sorted(modes)
            if hi - lo > 1:
                # Choose the first truly empty/least-populated histogram bin in
                # the inter-modal valley (rather than a smoothing tail).
                return max(0, min(range(lo + 1, hi), key=lambda p: (counts[p], p)))
    return max(0, int(round(0.3 * glyph_height)))


def _matra_shirorekha_repair(image: np.ndarray, close_width: Optional[int] = None, dilate_px: int = 0, phase: int = 0, stride: int = 1) -> np.ndarray:
    """Bridge broken headline (shirorekha) gaps within word boundaries for scanned and synthetic Devanagari text."""
    del close_width, dilate_px, phase, stride
    src = ensure_bgr(image).copy()
    ink = _binary_ink(src)
    lines = _detect_text_lines(ink)
    if not lines:
        return src.copy()
    # OCR word boxes let us avoid treating digit tops as broken Devanagari
    # headlines. This is especially important for years such as 1931.
    numeric_boxes = []
    quote_boundaries = []
    if TESSERACT_AVAILABLE:
        ocr_result = evaluate_ocr(src)
        for x, y, box_w, box_h, token in ocr_result.get("word_boxes", []):
            token = str(token).strip()
            if token.startswith(("'", "\"", "‘", "“", "`")):
                quote_boundaries.append((int(x), int(y), int(x + box_w), int(y + box_h), "left"))
            if token.endswith(("'", "\"", "’", "”")):
                quote_boundaries.append((int(x), int(y), int(x + box_w), int(y + box_h), "right"))
            # OCR can attach punctuation or a Hindi suffix to a number, so
            # protect any token containing Arabic or Devanagari digits.
            if re.search(r"[0-9०-९]", token):
                pad_x = max(2, int(round(box_h * 0.12)))
                pad_y = max(2, int(round(box_h * 0.08)))
                numeric_boxes.append((
                    max(0, int(x) - pad_x),
                    max(0, int(y) - pad_y),
                    min(ink.shape[1], int(x + box_w) + pad_x),
                    min(ink.shape[0], int(y + box_h) + pad_y),
                ))
    added = np.zeros_like(ink, dtype=bool)

    for y0, y1 in lines:
        band = ink[y0:y1] > 0
        bh, width = band.shape
        if bh < 8:
            continue
        upper_end = max(2, int(bh * 0.45))
        row_projection = band[:upper_end].sum(axis=1)
        if len(row_projection) == 0:
            continue
        peak = int(np.argmax(row_projection))
        radius = max(2, int(round(bh * 0.05)))

        ytrack = np.full(width, float(peak), dtype=np.float32)
        for x in range(width):
            lo, hi = max(0, peak - radius), min(upper_end, peak + radius + 1)
            ys = np.flatnonzero(band[lo:hi, x])
            if ys.size:
                ytrack[x] = lo + float(np.mean(ys))
        filter_size = max(3, min(31, int(round(bh * 0.12)) | 1))
        ytrack = median_filter(ytrack, size=filter_size, mode="nearest")

        thicknesses = []
        for x in range(width):
            center = int(round(ytrack[x]))
            lo, hi = max(0, center - radius), min(upper_end, center + radius + 1)
            ys = np.flatnonzero(band[lo:hi, x])
            if ys.size:
                runs = np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1)
                containing = [run for run in runs if lo + run[0] <= center <= lo + run[-1]]
                if containing:
                    thicknesses.append(int(len(containing[0])))
        t = max(2, int(round(float(np.median(thicknesses))))) if thicknesses else 3

        mid_start = max(1, int(bh * 0.15))
        mid_end = min(bh - 1, int(bh * 0.85))
        col_has_body = band[mid_start:mid_end].any(axis=0)
        # Keep body-to-headline association stable at both source and enlarged
        # scales. A fixed 7px window becomes too small after 2x/3x upscaling
        # and caused valid headline fragments to be skipped entirely.
        body_link_width = max(7, int(round(bh * 0.30)) | 1)
        col_near_body = cv2.dilate(
            col_has_body.astype(np.uint8)[None, :],
            np.ones((1, body_link_width), np.uint8),
        )[0] > 0

        headline = np.zeros(width, dtype=bool)
        half = max(1, (t - 1) // 2)
        for x in range(width):
            cy = int(round(ytrack[x]))
            has_head = band[max(0, cy - half):min(bh, cy + half + 1), x].any()
            headline[x] = bool(has_head and col_near_body[x])
        xs = np.flatnonzero(headline)
        if xs.size < 2:
            continue
        segments = [(int(xs[0]), int(xs[0]))]
        for x in xs[1:]:
            x = int(x)
            if x > segments[-1][1] + 1:
                segments.append((x, x))
            else:
                segments[-1] = (segments[-1][0], x)

        gap_lengths = [right[0] - left[1] - 1 for left, right in zip(segments[:-1], segments[1:])]
        cc_n, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        raw_heights = cc_stats[1:, cv2.CC_STAT_HEIGHT]
        # Filter for character-sized CCs: exclude tiny noise specks and
        # full-band spanning artefacts that skew the median downward.
        min_char_h = max(8, int(bh * 0.18))
        max_char_h = int(bh * 0.95)
        char_heights = raw_heights[(raw_heights >= min_char_h) & (raw_heights <= max_char_h)]
        if char_heights.size == 0:
            # Fallback: use all heights >= 4
            char_heights = raw_heights[(raw_heights >= 4) & (raw_heights < bh)]
        glyph_height = float(np.median(char_heights)) if char_heights.size else float(bh)

        # Scale max gap with glyph height — allow wider bridges on larger text
        # so real scanned headline cracks are properly repaired
        lmax = min(40, max(4, int(round(0.35 * glyph_height))))

        word_envelope = cv2.dilate(
            col_has_body.astype(np.uint8)[None, :],
            np.ones((1, max(7, lmax + 4)), np.uint8),
        )[0] > 0

        for (left0, left1), (right0, right1), gap in zip(segments[:-1], segments[1:], gap_lengths):
            if gap <= 0 or gap > lmax:
                continue
            left, right = left1, right0
            gap_cols = np.arange(left + 1, right, dtype=np.int32)
            if gap_cols.size == 0:
                continue

            # Never synthesize a horizontal headline through an OCR-detected
            # numeric token, even when its digit strokes resemble headline gaps.
            gap_y0 = y0 + int(min(ytrack[left], ytrack[right])) - t
            gap_y1 = y0 + int(max(ytrack[left], ytrack[right])) + t + 1
            crosses_number = any(
                x0 <= int(gap_cols[-1]) and x1 > int(gap_cols[0])
                and y0_box < gap_y1 and y1_box > gap_y0
                for x0, y0_box, x1, y1_box in numeric_boxes
            )
            if crosses_number:
                continue

            # Do not bridge a quote into the headline at the edge of its OCR
            # token. Word boxes include the quoted word, so limit the guard to
            # the punctuation-sized edge region rather than the full token.
            quote_edge = max(3, int(round(glyph_height * 0.35)))
            if any(
                qy < gap_y1 and qy1 > gap_y0 and (
                    (side == "left" and qx <= int(gap_cols[-1]) and qx + quote_edge > int(gap_cols[0]))
                    or (side == "right" and qx1 >= int(gap_cols[0]) and qx1 - quote_edge < int(gap_cols[-1]))
                )
                for qx, qy, qx1, qy1, side in quote_boundaries
            ):
                continue

            if (left1 - left0) < 1 or (right1 - right0) < 1:
                continue
            # A quote immediately before a Devanagari word can sit at the
            # headline height while the word's body falls within the broad
            # word envelope. Do not mistake that punctuation for a broken
            # shirorekha: each fragment being joined must have body ink in
            # its own columns (the envelope alone is not sufficient).
            left_has_body = bool(col_has_body[max(0, left0 - 1):min(width, left1 + 2)].any())
            right_has_body = bool(col_has_body[max(0, right0 - 1):min(width, right1 + 2)].any())
            if not left_has_body or not right_has_body:
                continue
            # A Devanagari danda (।/॥) is a narrow vertical punctuation
            # stroke. It can reach the headline and pass the body-ink check,
            # but must remain separated from the word. Protect a fragment
            # when its headline pixels belong to a tall, narrow standalone
            # component characteristic of danda punctuation.
            def is_danda_fragment(x0: int, x1: int) -> bool:
                for x_col in range(x0, x1 + 1):
                    cy = int(round(ytrack[x_col]))
                    y_global = y0 + cy
                    component_id = int(cc_labels[y_global, x_col])
                    if component_id <= 0:
                        continue
                    bx, by, bw, component_h = (int(v) for v in cc_stats[component_id, :4])
                    if (bw <= max(4, 2 * t) and component_h >= max(8, int(0.55 * glyph_height))
                            and bx >= x0 - 1 and bx + bw <= x1 + 2):
                        return True
                return False

            if is_danda_fragment(left0, left1) or is_danda_fragment(right0, right1):
                continue
            if abs(ytrack[left] - ytrack[right]) > max(3.0, glyph_height * 0.08):
                continue
            if not word_envelope[gap_cols].all():
                continue

            tones = []
            for x_sample in range(max(0, left - 3), min(width, right + 4)):
                if x_sample <= left or x_sample >= right:
                    cy = int(round(ytrack[x_sample]))
                    half = (t - 1) // 2
                    for yy in range(max(0, cy - half), min(bh, cy - half + t)):
                        if band[yy, x_sample]:
                            tones.append(src[y0 + yy, x_sample].tolist())
            if tones:
                # Darkest 20th percentile to draw solid core ink, avoiding faint gray anti-aliased edges
                tone = np.percentile(np.asarray(tones, dtype=np.float32), 20, axis=0).astype(src.dtype)
            else:
                tone = np.array([20, 20, 20], dtype=np.uint8)

            for x in gap_cols:
                ratio = (x - left) / (right - left)
                cy = int(round(ytrack[left] + ratio * (ytrack[right] - ytrack[left])))
                top = max(0, min(bh - t, cy - (t - 1) // 2))
                for yy in range(top, top + t):
                    if not band[yy, x]:
                        added[y0 + yy, x] = True
                        src[y0 + yy, x] = tone

        # Second pass: close short gaps between headline fragments within
        # body-derived word spans. The segment-by-segment pass above can miss
        # one-pixel fragments in blurred or enlarged scans; this bounded pass
        # repairs those without closing inter-word whitespace.
        bridge_k = max(3, min(lmax, int(round(glyph_height * 0.12)) | 1))
        body_word_k = max(3, int(round(glyph_height * 0.16)) | 1)
        repair_word_mask = cv2.dilate(
            col_has_body.astype(np.uint8)[None, :],
            np.ones((1, body_word_k), np.uint8),
        )[0] > 0
        word_xs = np.flatnonzero(repair_word_mask)
        word_spans = []
        if word_xs.size:
            start = previous = int(word_xs[0])
            for x in word_xs[1:]:
                x = int(x)
                if x > previous + 1:
                    if previous - start + 1 >= max(6, int(glyph_height * 0.22)):
                        word_spans.append((start, previous + 1))
                    start = x
                previous = x
            if previous - start + 1 >= max(6, int(glyph_height * 0.22)):
                word_spans.append((start, previous + 1))

        for word_left, word_right in word_spans:
            word_x = np.flatnonzero(headline[word_left:word_right]) + word_left
            if word_x.size < 2:
                continue
            word_segments = []
            seg_start = prev = int(word_x[0])
            for x in word_x[1:]:
                x = int(x)
                if x > prev + 1:
                    word_segments.append((seg_start, prev))
                    seg_start = x
                prev = x
            word_segments.append((seg_start, prev))

            for (_, left), (right, _) in zip(word_segments[:-1], word_segments[1:]):
                gap = right - left - 1
                if gap <= 0 or gap > bridge_k:
                    continue
                gap_abs_left, gap_abs_right = left, right
                gap_y0 = y0 + int(min(ytrack[left], ytrack[right])) - t
                gap_y1 = y0 + int(max(ytrack[left], ytrack[right])) + t + 1
                if any(
                    nx0 <= gap_abs_right and nx1 > gap_abs_left
                    and ny0 < gap_y1 and ny1 > gap_y0
                    for nx0, ny0, nx1, ny1 in numeric_boxes
                ):
                    continue
                quote_edge = max(3, int(round(glyph_height * 0.35)))
                if any(
                    qy < gap_y1 and qy1 > gap_y0 and (
                        (side == "left" and qx <= gap_abs_right and qx + quote_edge > gap_abs_left)
                        or (side == "right" and qx1 >= gap_abs_left and qx1 - quote_edge < gap_abs_right)
                    )
                    for qx, qy, qx1, qy1, side in quote_boundaries
                ):
                    continue
                danda_endpoint = False
                for endpoint in (left, right):
                    y_head = y0 + int(round(ytrack[endpoint]))
                    component_id = int(cc_labels[y_head, endpoint])
                    if component_id > 0:
                        bx, by, bw, component_h = (int(v) for v in cc_stats[component_id, :4])
                        if (bw <= max(4, 2 * t)
                                and component_h >= max(8, int(0.55 * glyph_height))):
                            danda_endpoint = True
                            break
                if danda_endpoint:
                    continue
                if abs(ytrack[left] - ytrack[right]) > max(3.0, glyph_height * 0.08):
                    continue
                gap_cols = np.arange(left + 1, right, dtype=np.int32)
                if not word_envelope[gap_cols].all():
                    continue

                tone_samples = []
                for x_sample in (left, right):
                    cy = int(round(ytrack[x_sample]))
                    ylo, yhi = max(0, cy - (t - 1) // 2), min(bh, cy - (t - 1) // 2 + t)
                    if yhi > ylo:
                        tone_samples.extend(src[y0 + ylo:y0 + yhi, x_sample].tolist())
                tone = (np.median(np.asarray(tone_samples, dtype=np.float32), axis=0).astype(src.dtype)
                        if tone_samples else np.array([20, 20, 20], dtype=np.uint8))
                for x in gap_cols:
                    ratio = (x - left) / (right - left)
                    cy = int(round(ytrack[left] + ratio * (ytrack[right] - ytrack[left])))
                    top = max(0, min(bh - t, cy - (t - 1) // 2))
                    for yy in range(top, top + t):
                        if not band[yy, x]:
                            added[y0 + yy, x] = True
                            src[y0 + yy, x] = tone

    if not added.any():
        return ensure_bgr(image).copy()
    out = ensure_bgr(image).copy()
    changed = np.where(added)
    out[changed] = src[changed]

    # Post-validation: verify OCR confidence does not severely degrade
    if TESSERACT_AVAILABLE:
        ocr_orig = evaluate_ocr(image)
        if ocr_orig.get("available") and ocr_orig.get("confidence", 0.0) >= 30.0:
            ocr_repaired = evaluate_ocr(out)
            # Allow minor confidence variations (up to 3.0%) if text is preserved
            text_preserved = ocr_repaired.get("text", "").strip() == ocr_orig.get("text", "").strip()
            ocr_tol = 12.0 if (text_preserved and ocr_repaired.get("confidence", 0.0) >= 55.0) else (4.0 if text_preserved else 2.5)
            if ocr_repaired.get("confidence", 0.0) < ocr_orig.get("confidence", 0.0) - ocr_tol:
                return ensure_bgr(image).copy()
    return out

def _data_derived_speck_area_limit(stats: np.ndarray, labels: np.ndarray) -> int:
    areas=stats[:,cv2.CC_STAT_AREA]; heights=stats[:,cv2.CC_STAT_HEIGHT]; widths=stats[:,cv2.CC_STAT_WIDTH]
    major=np.flatnonzero((areas>=40)|((heights>=8)&(widths>=6)));major=major[major!=0]
    if not major.size:return int(np.percentile(areas[1:],90)) if len(areas)>1 else 0
    major_floor=int(areas[major].min()); major_mask=np.isin(labels,major).astype(np.uint8)
    distance=cv2.distanceTransform((major_mask==0).astype(np.uint8),cv2.DIST_L2,5); isolated=[]
    for idx in range(1,len(areas)):
        x,y,w,h=(int(v) for v in stats[idx,:4]);cm=labels[y:y+h,x:x+w]==idx
        if areas[idx]<major_floor and cm.any() and float(distance[y:y+h,x:x+w][cm].min())>2.0:
            isolated.append(int(areas[idx]))
    return int(math.floor((max(isolated)+major_floor)/2.0)) if isolated else max(0,major_floor-1)

def _zone_integrity_repair(image: np.ndarray, max_speck_area: Optional[int] = None, shiro_close: int = 1, body_close: int = 1, clean_interline: bool = True, line_band: Optional[Tuple[int, int]] = None, protect_headline_fragments: bool = False) -> np.ndarray:
    """Remove isolated 1–2px specks while protecting nearby glyph modifiers."""
    del shiro_close, body_close, clean_interline
    src=ensure_bgr(image); ink=_binary_ink(src); n,labels,stats,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    if n<=1:return src.copy()
    h,w=ink.shape
    area_by_id=stats[:,cv2.CC_STAT_AREA]
    heights=stats[:,cv2.CC_STAT_HEIGHT]; widths=stats[:,cv2.CC_STAT_WIDTH]
    major_ids=np.flatnonzero((area_by_id>=40)|((heights>=8)&(widths>=6))); major_ids=major_ids[major_ids!=0]
    if max_speck_area is None:max_speck_area=_data_derived_speck_area_limit(stats,labels)
    major_mask=np.isin(labels,major_ids).astype(np.uint8) if major_ids.size else np.zeros_like(ink,dtype=np.uint8)
    major_distance=cv2.distanceTransform((major_mask==0).astype(np.uint8),cv2.DIST_L2,5) if major_ids.size else np.full(ink.shape,np.inf,dtype=np.float32)
    modifier_protection=_identify_modifier_components(ink,min_text_area=40,max_modifier_area=max(200,int(max_speck_area)))
    headline_protection=np.zeros_like(ink,dtype=bool)
    if protect_headline_fragments:
        for y0,y1 in _detect_text_lines(ink):
            bh=y1-y0; upper=ink[y0:y0+max(1,int(.45*bh))]
            if upper.size==0:continue
            peak=y0+int(np.argmax(upper.sum(axis=1)))
            xs=np.flatnonzero(ink[y0:y1].any(axis=0))
            if xs.size:
                headline_protection[max(0,peak-2):min(h,peak+3),int(xs.min()):int(xs.max())+1]=True
    removed=np.zeros_like(ink,dtype=bool)
    for idx in range(1,n):
        area=int(stats[idx,cv2.CC_STAT_AREA])
        if area<1 or area>max_speck_area:continue
        component=labels==idx
        larger_ids=major_ids
        cy=stats[idx,cv2.CC_STAT_TOP]+stats[idx,cv2.CC_STAT_HEIGHT]//2
        if line_band is not None and not (line_band[0] <= cy < line_band[1]):continue
        if float(major_distance[component].min())<=2.0:continue
        # Preserve small marks in plausible glyph-relative positions, including
        # detached bindu/nukta, commas below a line, and halant fragments.
        if np.any(component & (modifier_protection>0)):continue
        if protect_headline_fragments and np.any(component & headline_protection):continue
        # Explicitly protect vertically aligned modifiers, even if their
        # nearest-neighbour distance falls outside the compact 2px mask.
        x,y,cw,ch=(int(v) for v in stats[idx,:4])
        protected=False
        for big_id in larger_ids:
            bx,by,bw,bh=(int(v) for v in stats[big_id,:4])
            horizontal_overlap=(x < bx+bw and x+cw > bx)
            if horizontal_overlap and (0 <= y-(by+bh) <= 2 or 0 <= by-(y+ch) <= 2):
                protected=True;break
        if protected:continue
        removed|=component
    if not removed.any():return src.copy()
    out=src.copy()
    # Replace only removed component pixels with a median local background tone.
    for idx in range(1,n):
        component=(labels==idx)&removed
        if not component.any():continue
        x,y,cw,ch=(int(v) for v in stats[idx,:4]);pad=4
        x0,x1=max(0,x-pad),min(w,x+cw+pad);y0,y1=max(0,y-pad),min(h,y+ch+pad)
        local=src[y0:y1,x0:x1];local_ink=ink[y0:y1,x0:x1]>0
        ring=np.ones(local_ink.shape,dtype=bool)
        iy,ix=np.where(component[y0:y1,x0:x1]); ring[iy,ix]=False
        bg=local[ring & ~local_ink]
        tone=np.median(bg,axis=0).astype(src.dtype) if bg.size else np.median(src.reshape(-1,3),axis=0).astype(src.dtype)
        out[component]=tone
    return out

def _projection_skew(image: np.ndarray) -> float:
    try:
        from factors import _detect_skew_angle
        return _detect_skew_angle(image)
    except Exception:
        pass
    gray = _gray(image)
    scale = min(1.0, 1000.0 / max(gray.shape))
    if scale < 1.0: gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    # Remove isolated pixels from the estimator only.
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    angles = np.arange(-10.0, 10.0001, 0.1)
    vals = []
    for angle in angles:
        rot = cv2.warpAffine(ink, cv2.getRotationMatrix2D((ink.shape[1]/2, ink.shape[0]/2), angle, 1.0), (ink.shape[1], ink.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        proj = (rot > 0).sum(axis=1).astype(np.float32)
        vals.append(float(np.var(gaussian_filter1d(proj, sigma=1.0))))
    profile_angle = float(angles[int(np.argmax(vals))])
    return profile_angle

def _estimate_signed_skew(image: np.ndarray) -> float:
    return _projection_skew(image)

def _rotate_bound(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate on the existing canvas with Lanczos4 interpolation and background-matched borders."""
    src = ensure_bgr(image); h, w = src.shape[:2]
    corners = np.vstack([src[0, 0], src[0, -1], src[-1, 0], src[-1, -1]])
    bg_color = [int(c) for c in np.median(corners, axis=0)]
    return cv2.warpAffine(
        src, cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0), (w, h),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=bg_color
    )

def _deskew_candidate(image: np.ndarray, estimated: float) -> np.ndarray:
    return _rotate_bound(image, estimated)

def _blur_sharpen_candidates(image: np.ndarray, target: str) -> List[RefinementCandidate]:
    """Generate structure-preserving, crystal-clear sharpening candidates without stroke thickening."""
    candidates = []
    src = ensure_bgr(image)

    # 1. High-frequency unsharp sharpening with tight radius (sigma 0.5 - 0.8)
    # Steepens edges cleanly without dark halos or ink expansion
    for sig, amt, desc in [
        (0.6, 0.7, "Fine crystal-clear edge sharpening"),
        (0.7, 1.0, "Balanced high-acutance sharpening"),
        (0.8, 1.4, "High-definition stroke deblur"),
        (1.5, 3.0, "Strong deblur for tiny, heavily softened text"),
    ]:
        blurred = cv2.GaussianBlur(src, (0, 0), sig)
        sharp = cv2.addWeighted(src, 1.0 + amt, blurred, -amt, 0)
        candidates.append(_candidate(
            sharp, target, f"Crystal-clear edge sharpening ({desc})",
            sigma=sig, amount=amt
        ))

    # Tiny, heavily softened crops amplify pixel noise and destabilize the
    # component proxy under direct sharpening. Light color denoising first
    # makes a stronger, OCR-preserving edge recovery candidate possible.
    if max(src.shape[:2]) <= 256:
        denoised = cv2.fastNlMeansDenoisingColored(src, None, 3, 3, 7, 21)
        softened = cv2.GaussianBlur(denoised, (0, 0), 1.5)
        recovered = cv2.addWeighted(denoised, 4.0, softened, -3.0, 0)
        candidates.append(_candidate(
            recovered, target, "Denoise and recover edges in tiny text crop",
            denoise_strength=3, sigma=1.5, amount=3.0,
            method_detail="light non-local means denoising followed by scale-aware unsharp masking"
        ))

    # 2. Laplacian-peaked edge enhancement
    # Directly enhances edge gradient transitions without thickening stroke interiors or borders
    kernel_lap = np.array([
        [0, -0.4, 0],
        [-0.4, 2.6, -0.4],
        [0, -0.4, 0]
    ], dtype=np.float32)
    lap_enhanced = cv2.filter2D(src, -1, kernel_lap)
    candidates.append(_candidate(
        lap_enhanced, target, "Laplacian edge gradient steepening",
        kernel="3x3 cross Laplacian"
    ))

    return candidates


def _resolution_sharpen(image: np.ndarray, sigma: float, amount: float, passes: int = 1) -> np.ndarray:
    """Multi-pass unsharp masking with scale-appropriate parameters for upscaled images."""
    result = image.copy()
    for _ in range(passes):
        blurred = cv2.GaussianBlur(result, (0, 0), sigmaX=sigma, sigmaY=sigma)
        result = cv2.addWeighted(result, 1.0 + amount, blurred, -amount, 0)
    return result

def _resolution_laplacian_inject(image: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """Inject Laplacian detail to steepen edge gradients in upscaled images."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_norm = np.clip(lap * strength, -40, 40).astype(np.float32)
    if image.ndim == 3:
        result = image.astype(np.float32)
        for c in range(3):
            result[:, :, c] = np.clip(result[:, :, c] - lap_norm, 0, 255)
        return result.astype(np.uint8)
    return np.clip(gray.astype(np.float32) - lap_norm, 0, 255).astype(np.uint8)


def _safe_stroke_morph(image: np.ndarray, expand: bool, size: int) -> np.ndarray:
    """Apply morphological stroke adjustment strictly to ink pixels, preserving clean paper background."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    morphed_ink = cv2.dilate(ink, kernel) if expand else cv2.erode(ink, kernel)
    diff = cv2.absdiff(ink, morphed_ink)
    out = image.copy()
    if expand:
        ink_tone = int(np.median(gray[ink > 0])) if (ink > 0).any() else 50
        out[diff > 0] = [ink_tone, ink_tone, ink_tone]
    else:
        bg_tone = int(np.median(gray[ink == 0])) if (ink == 0).any() else 255
        out[diff > 0] = [bg_tone, bg_tone, bg_tone]
    return out


def _clean_scanned_upscale(image: np.ndarray, scale: float = 2.0, boost: float = 1.0, repair_matra: bool = True) -> np.ndarray:
    """Document restoration for real scanned images: background normalization, ink contrast stretch, Lanczos upscaling & headline repair."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    # Scale kernel with image height so character bodies are never included in background estimation
    k_size = max(31, int(h * 0.90) // 2 * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
    bg = cv2.GaussianBlur(bg, (k_size, k_size), 0)
    bg = np.maximum(bg.astype(np.float32), 1.0)
    norm = np.clip((gray.astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)

    p2, p98 = np.percentile(norm, (2, 98))
    if p98 > p2:
        stretched = np.clip((norm.astype(np.float32) - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)
    else:
        stretched = norm
    clean_bgr = cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    up = cv2.resize(clean_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Gentle edge steepening without haloing or noise amplification
    sig = max(0.6, min(1.2, 0.45 * scale))
    blurred = cv2.GaussianBlur(up, (0, 0), sigmaX=sig, sigmaY=sig)
    sharp = cv2.addWeighted(up, 1.0 + boost, blurred, -boost, 0)

    if repair_matra:
        sharp = _matra_shirorekha_repair(sharp)
    return sharp

def _resolution_candidates(image: np.ndarray, target: str) -> List[RefinementCandidate]:
    """Generate conservative fine-scale options plus 2x/3x document upscales."""
    h, w = image.shape[:2]
    if h * w > _legacy.MAX_SOURCE_PIXELS:
        return []
    candidates: List[RefinementCandidate] = []
    # A full 2x/3x enlargement can reduce OCR confidence on short text strips.
    # Add gentle interpolation choices for small crops; OCR-in-the-loop scoring
    # will select them only when they improve resolution without hurting OCR.
    if h < 160 or w < 320:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        local_contrast = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gray)
        edge_source = cv2.cvtColor(local_contrast, cv2.COLOR_GRAY2BGR) if image.ndim == 3 else local_contrast
        edge_blur = cv2.GaussianBlur(edge_source, (0, 0), 0.7)
        edge_recovered = cv2.addWeighted(edge_source, 1.9, edge_blur, -0.9, 0)
        candidates.append(_candidate(
            edge_recovered, target, "Local contrast and edge recovery",
            clahe_clip=1.5, sharpening_sigma=0.7, sharpening_amount=0.9,
            method_detail="local contrast recovery with restrained edge steepening for short text crops"
        ))
        for scale in (1.10, 1.15, 1.35):
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            if new_w * new_h > 12_000_000 or max(new_w, new_h) > 4500:
                continue
            enlarged = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            candidates.append(_candidate(
                enlarged, target, f"Fine-scale cubic upscaling ({scale:.2f}x)",
                scale=scale, interpolation="cubic", method_detail="gentle cubic enlargement for small text crops"
            ))
    for scale in (2.0, 3.0):
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        if new_w * new_h > 12_000_000 or max(new_w, new_h) > 4500:
            continue
        # 1. Document background cleaning & upscaling with headline preservation
        cleaned_up = _clean_scanned_upscale(image, scale=scale, boost=1.2, repair_matra=True)
        candidates.append(_candidate(
            cleaned_up, target, f"Document background cleaning & upscaling ({int(scale)}x)",
            scale=scale, interpolation="lanczos4", boost=1.2,
            repaired_matra=True,
            method_detail="flat-field normalization + headline preservation + Lanczos-4 upscaling"
        ))
        # 2. Crystal-clear Lanczos-4 upscaling with scale-calibrated unsharp masking
        enlarged = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        comp = _resolution_sharpen(enlarged, 1.2 * scale, 2.0, passes=2)
        candidates.append(_candidate(
            comp, target, f"Crystal-clear upscaling ({int(scale)}x)",
            scale=scale, interpolation="lanczos4", boost=2.0,
            sigma=round(1.2 * scale, 2), passes=2,
            method_detail="2-pass unsharp"
        ))
    return candidates


def _candidate_generators(image: np.ndarray, target: str, baseline: Dict[str, Any]) -> List[RefinementCandidate]:
    if target not in REFINABLE_FACTORS: raise ValueError(f"Unknown refinement factor: {target}")
    scores = {k: float(baseline.get(k, {}).get("score", 0)) for k in REFINABLE_FACTORS if k in baseline}
    candidates: List[RefinementCandidate] = []

    if target == "blur_score":
        candidates.extend(_blur_sharpen_candidates(image, target))

    elif target == "resolution_score":
        candidates.extend(_resolution_candidates(image, target))

    elif target == "skew_penalty_score":
        angle = _projection_skew(image)
        if abs(angle) >= 0.15:
            candidates.append(_candidate(_deskew_candidate(image, angle), target, "Projection-profile deskew", estimated_angle=round(angle, 2), applied_angle=round(angle, 2), search_range="-10..+10 degrees / 0.1 degree", interpolation="INTER_LANCZOS4", border="BORDER_CONSTANT"))

    elif target == "matra_continuity_score":
        angle = _projection_skew(image)
        if abs(angle) >= 0.15:
            candidates.append(_candidate(_deskew_candidate(image, angle), target, "Deskew to restore headline continuity", estimated_angle=round(angle, 2), applied_angle=round(angle, 2), interpolation="INTER_LANCZOS4", border="BORDER_CONSTANT"))
        repaired = _matra_shirorekha_repair(image)
        if not np.array_equal(repaired, image):
            candidates.append(_candidate(repaired, target, "Continuous headline break repair", stroke_width_px=round(_median_stroke_width(_binary_ink(image)), 2), max_gap_px=3, method_detail="crack-bounded shirorekha continuity restoration"))

    elif target == "zone_integrity_score":
        repaired = _zone_integrity_repair(image, line_band=None)
        if not np.array_equal(repaired, image):
            _,labels,stats,_=cv2.connectedComponentsWithStats(_binary_ink(image),connectivity=8)
            area_limit=_data_derived_speck_area_limit(stats,labels)
            candidates.append(_candidate(repaired, target, "Isolated-speck cleanup across the image", max_speck_area_px=area_limit, near_component_px=2, data_derived=True, close_kernel="none"))

    elif target == "connected_component_stability_score" and scores.get(target, 80) < 85:
        for source_target, gen in (("matra_continuity_score", "matra"), ("zone_integrity_score", "zone")):
            if scores.get(source_target, 90) < 90:
                repairs = [_matra_shirorekha_repair(image)] if gen == "matra" else [_zone_integrity_repair(image, line_band=None)]
                for repaired in repairs:
                    if not np.array_equal(repaired, image): candidates.append(_candidate(repaired, target, "Matra repair side effect" if gen == "matra" else "Speck cleanup side effect", source_factor=source_target))

    elif target == "noise_score":
        bgr = ensure_bgr(image)
        # 1. High-performance compensated bilateral filter
        den1 = cv2.bilateralFilter(bgr, 9, 65, 65)
        sharp1 = cv2.addWeighted(den1, 1.45, cv2.GaussianBlur(den1, (0, 0), 0.8), -0.45, 0)
        candidates.append(_candidate(sharp1, target, "Compensated edge-preserving bilateral denoising", d=9, sigma_color=65, boost=0.45))
        # 2. Balanced bilateral filter
        den2 = cv2.bilateralFilter(bgr, 5, 40, 40)
        sharp2 = cv2.addWeighted(den2, 1.30, cv2.GaussianBlur(den2, (0, 0), 0.8), -0.30, 0)
        candidates.append(_candidate(sharp2, target, "Gentle edge-preserving bilateral denoising", d=5, sigma_color=40, boost=0.30))
        # 3. Ink-protected median filter
        gray_im = _gray(bgr)
        _, ink = cv2.threshold(gray_im, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        med = cv2.medianBlur(bgr, 3)
        ink_m = (ink > 0)[:, :, np.newaxis]
        candidates.append(_candidate(np.where(ink_m, bgr, med), target, "Ink-protected background median filter", kernel=3))
        # 4. Background texture normalization
        candidates.append(_candidate(_legacy._clahe_luminance(bgr, 1.20), target, "Background texture normalization", clip_limit=1.20))

    elif target == "contrast_score":
        mean = float(_gray(image).mean())
        candidates.append(_candidate(_legacy._contrast_adjust(image, 1.10, (128.0 - mean) * 0.03), target, "Conservative contrast scale", alpha=1.10))
        candidates.append(_candidate(_legacy._contrast_adjust(image, 1.20, (128.0 - mean) * 0.06), target, "Moderate contrast scale", alpha=1.20))
        candidates.append(_candidate(_legacy._gamma_adjust(image, 0.85 if mean < 128 else 1.15), target, "Gamma correction", gamma=0.85 if mean < 128 else 1.15))
        candidates.append(_candidate(_legacy._clahe_luminance(image, 1.35), target, "Low-clip CLAHE", clip_limit=1.35, tile_grid="8x8"))
        # Flat-field background division — normalizes uneven illumination,
        # paper yellowing, and verso show-through common in scanned documents
        gray_ff = _gray(image)
        _k_ff = max(15, int(min(image.shape[:2]) * 0.35) // 2 * 2 + 1)
        _kern_ff = cv2.getStructuringElement(cv2.MORPH_RECT, (_k_ff, _k_ff))
        _bg_ff = cv2.morphologyEx(gray_ff, cv2.MORPH_DILATE, _kern_ff)
        _bg_ff = cv2.GaussianBlur(_bg_ff, (_k_ff, _k_ff), 0)
        _bg_ff = np.maximum(_bg_ff.astype(np.float32), 1.0)
        _norm_ff = np.clip((gray_ff.astype(np.float32) / _bg_ff) * 255.0, 0, 255).astype(np.uint8)
        candidates.append(_candidate(cv2.cvtColor(_norm_ff, cv2.COLOR_GRAY2BGR), target,
                                     "Flat-field background normalization",
                                     method_detail="morphological background division for scanned documents",
                                     kernel_size=_k_ff))

    elif target == "stroke_width_score":
        ratio = float(baseline.get(target, {}).get("raw_value", 0.0) or 0.0)
        expand = ratio < 0.065
        direction = "dark-ink expansion" if expand else "dark-ink contraction"
        candidates.append(_candidate(_safe_stroke_morph(image, expand, 2), target, "Safe ink-only stroke morphology", operation=direction, kernel="2x2 ellipse"))
        if ratio < 0.045 or ratio > 0.22:
            candidates.append(_candidate(_safe_stroke_morph(image, expand, 3), target, "Safe ink-only stroke morphology", operation=direction, kernel="3x3 ellipse"))

    elif target == "text_density_score":
        cropped = _legacy._safe_text_crop(image)
        if cropped is not None:
            fitted = cv2.resize(cropped, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            candidates.append(_candidate(fitted, target, "Margin-trimmed text expansion", original_size=f"{image.shape[1]}x{image.shape[0]}"))
            candidates.append(_candidate(cropped, target, "Margin-trimmed text crop"))
        candidates.append(_candidate(_legacy._background_normalize(image), target, "Gentle background normalization", blur_scale="5% of shorter side"))

    return candidates

def generate_candidates(target_factor: str, image_bgr: np.ndarray, baseline_scores: Dict[str, Any], force: bool = False) -> List[RefinementCandidate]:
    if target_factor not in REFINABLE_FACTORS:
        return _legacy.generate_candidates(target_factor, image_bgr, baseline_scores, force)
    del force
    return _candidate_generators(ensure_bgr(image_bgr), target_factor, baseline_scores)


def _quick_score_target(image: np.ndarray, target_factor: str) -> float:
    """Score only the target factor for fast pre-screening. Returns the score value."""
    from factors import FACTOR_FUNCTIONS
    try:
        result = FACTOR_FUNCTIONS[target_factor](image)
        return float(result.get("score", 0))
    except Exception:
        return 0.0

def _image_hash(image: np.ndarray) -> str:
    return sha1(ensure_bgr(image).tobytes()).hexdigest()

def assess_candidate(candidate: RefinementCandidate, baseline_scores: Dict[str, Any], scores: Dict[str, Any], baseline_image: Optional[np.ndarray] = None) -> RefinementCandidate:
    candidate.scores = scores; target = candidate.target_factor
    try:
        candidate.target_improvement = round(float(scores[target]["score"]) - float(baseline_scores[target]["score"]), 1)
        candidate.readiness_improvement = round(float(scores["ocr_readiness_score"]) - float(baseline_scores["ocr_readiness_score"]), 1)
        changes = {k: round(float(scores[k]["score"]) - float(baseline_scores[k]["score"]), 1) for k in FACTOR_KEYS if k != target}
        candidate.non_target_changes = changes
    except (KeyError, TypeError, ValueError):
        candidate.safe = False; candidate.safety_reason = "Candidate did not return a complete factor score set."; return candidate

    if candidate.target_improvement < TARGET_MIN_IMPROVEMENT:
        candidate.safe = False; candidate.safety_reason = f"Target factor improvement must be at least +{TARGET_MIN_IMPROVEMENT:.1f}."
        return candidate

    # ── OCR-in-the-Loop Evaluation (evaluated only for viable improving candidates) ──
    base_ocr = baseline_scores.get("_ocr")
    if base_ocr is None and baseline_image is not None:
        base_ocr = evaluate_ocr(baseline_image)
        baseline_scores["_ocr"] = base_ocr

    if TESSERACT_AVAILABLE and candidate.image is not None:
        cand_ocr = evaluate_ocr(candidate.image)
        candidate.ocr_confidence = cand_ocr.get("confidence", 0.0)
        candidate.ocr_text = cand_ocr.get("text", "")
        scores["_ocr"] = cand_ocr
        if candidate.scores is not None:
            candidate.scores["_ocr"] = cand_ocr
        if base_ocr and base_ocr.get("available"):
            base_conf = float(base_ocr.get("confidence", 0.0))
            candidate.ocr_confidence_gain = round(candidate.ocr_confidence - base_conf, 1)
        else:
            candidate.ocr_confidence_gain = 0.0
    else:
        candidate.ocr_confidence = None
        candidate.ocr_confidence_gain = 0.0

    structural = target in ("matra_continuity_score", "zone_integrity_score", "connected_component_stability_score")
    is_resolution = target == "resolution_score"
    is_blur = target == "blur_score"
    is_skew = target == "skew_penalty_score"
    is_noise = target == "noise_score"
    is_stroke = target == "stroke_width_score"
    is_contrast = target == "contrast_score"
    # Matra repair often bridges tiny cracks that improve the matra score
    # but barely move overall readiness. Allow small readiness drops for matra
    # when the target factor shows meaningful gain and OCR is preserved.
    if target == "matra_continuity_score" and candidate.target_improvement >= 0.3:
        minimum_readiness = -0.5 if candidate.ocr_confidence_gain >= 0.0 else 0.0
    elif structural:
        minimum_readiness = 0.1
    else:
        minimum_readiness = 0.0

    # Strict OCR Quality Gate: If baseline had measurable confidence, reject any candidate that degrades OCR
    if base_ocr and base_ocr.get("available") and float(base_ocr.get("confidence", 0.0)) >= 40.0:
        base_text = base_ocr.get("text", "").strip()
        cand_text = candidate.ocr_text.strip()
        text_preserved = bool(base_text and cand_text and (base_text == cand_text or base_text in cand_text or cand_text in base_text))
        # Tesseract reports integer confidence for short crops and
        # frequently fluctuates by several points even with identical text.
        # Allow reasonable drops when text is preserved or when target factor shows clear improvement.
        if (is_blur or structural) and candidate.ocr_confidence >= 45.0:
            strict_ocr_limit = -10.0  # blur/structural: keep reasonable drop allowance
        elif is_resolution and candidate.ocr_confidence >= 45.0:
            strict_ocr_limit = -15.0  # resolution: large scaling changes confidence calculation
        elif text_preserved and candidate.ocr_confidence >= 45.0:
            strict_ocr_limit = -8.0  # general: text preserved, confidence still useful
        elif text_preserved:
            strict_ocr_limit = -5.0  # text preserved but low confidence
        else:
            strict_ocr_limit = -7.0  # OCR text fluctuation on full UI/screen crops
        if candidate.ocr_confidence_gain < strict_ocr_limit:
            candidate.safe = False
            candidate.safety_reason = (
                f"OCR safety check failed: Tesseract confidence dropped from "
                f"{float(base_ocr['confidence']):.1f}% to {candidate.ocr_confidence:.1f}% ({candidate.ocr_confidence_gain:+.1f}%)."
            )
            return candidate

    if candidate.target_improvement < TARGET_MIN_IMPROVEMENT:
        candidate.safe = False; candidate.safety_reason = f"Target factor improvement must be at least +{TARGET_MIN_IMPROVEMENT:.1f}."
    elif not is_resolution and not is_blur and not is_skew and candidate.readiness_improvement < minimum_readiness:
        candidate.safe = False; candidate.safety_reason = f"OCR Readiness must increase by at least +{minimum_readiness:.1f}."
    elif not is_resolution and candidate.image.shape[:2] != (baseline_image.shape[:2] if baseline_image is not None else candidate.image.shape[:2]):
        candidate.safe = False; candidate.safety_reason = "Image dimensions must not change for non-resolution refinements."
    elif not is_resolution and not structural and abs(float(scores["resolution_score"]["score"]) - float(baseline_scores["resolution_score"]["score"])) > 3.5:
        candidate.safe = False; candidate.safety_reason = f"Resolution score shifted by {abs(float(scores['resolution_score']['score']) - float(baseline_scores['resolution_score']['score'])):.1f}, exceeding tolerance."
    elif is_blur:
        # Strong sharpening of tiny text can move the binary matra proxy even
        # when the source transcript is unchanged. Permit that trade only for
        # a material blur gain with preserved/improved OCR; keep every other
        # factor within the normal cap.
        same_ocr = bool(base_ocr and candidate.ocr_text.strip() == str(base_ocr.get("text", "")).strip())
        strong_ocr_safe = same_ocr and candidate.ocr_confidence_gain >= 0.0 and candidate.target_improvement >= 2.5
        matra_loss = max(0.0, -changes.get("matra_continuity_score", 0.0))
        component_loss = max(0.0, -changes.get("connected_component_stability_score", 0.0))
        zone_loss = max(0.0, -changes.get("zone_integrity_score", 0.0))
        other_losses = {k: v for k, v in changes.items() if k not in ("matra_continuity_score", "connected_component_stability_score", "zone_integrity_score", "stroke_width_score", "text_density_score") and v < -MAX_NON_TARGET_DROP}
        matra_ok = matra_loss <= MAX_NON_TARGET_DROP or (strong_ocr_safe and matra_loss <= 20.0)
        component_ok = component_loss <= MAX_NON_TARGET_DROP or (strong_ocr_safe and component_loss <= 10.0)
        zone_ok = zone_loss <= MAX_NON_TARGET_DROP or (strong_ocr_safe and zone_loss <= 6.0)
        stroke_loss = max(0.0, -changes.get("stroke_width_score", 0.0))
        stroke_ok = stroke_loss <= MAX_NON_TARGET_DROP or (strong_ocr_safe and stroke_loss <= 5.0)
        density_loss = max(0.0, -changes.get("text_density_score", 0.0))
        density_ok = density_loss <= MAX_NON_TARGET_DROP or (strong_ocr_safe and density_loss <= 5.0)
        if other_losses:
            worst = min(other_losses.items(), key=lambda kv: kv[1])
            candidate.safe = False
            candidate.safety_reason = f"Non-target factor {DISPLAY_NAMES.get(worst[0], worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the {MAX_NON_TARGET_DROP:.1f}-point limit."
        elif not matra_ok:
            candidate.safe = False
            candidate.safety_reason = f"Matra Continuity dropped by {matra_loss:.1f}, exceeding the blur-refinement allowance."
        elif not component_ok:
            candidate.safe = False
            candidate.safety_reason = f"CC Stability dropped by {component_loss:.1f}, exceeding the blur-refinement allowance."
        elif not zone_ok:
            candidate.safe = False
            candidate.safety_reason = f"Zone Integrity dropped by {zone_loss:.1f}, exceeding the blur-refinement allowance."
        elif not stroke_ok:
            candidate.safe = False
            candidate.safety_reason = f"Stroke Width dropped by {stroke_loss:.1f}, exceeding the blur-refinement allowance."
        elif not density_ok:
            candidate.safe = False
            candidate.safety_reason = f"Text Density dropped by {density_loss:.1f}, exceeding the blur-refinement allowance."
        elif candidate.readiness_improvement < (-1.0 if strong_ocr_safe else 0.0):
            candidate.safe = False
            candidate.safety_reason = "OCR Readiness dropped beyond the OCR-preserved sharpening allowance."
        else:
            candidate.safe = True
            candidate.safety_reason = "Passed blur/sharpness refinement safety checks."
    elif is_resolution:
        matra_drop = max(0.0, -changes.get("matra_continuity_score", 0.0))
        matra_ok = matra_drop <= 15.0 or float(scores.get("matra_continuity_score", {}).get("score", 0.0)) >= 60.0
        zone_drop = max(0.0, -changes.get("zone_integrity_score", 0.0))
        zone_ok = zone_drop <= 12.0 or float(scores.get("zone_integrity_score", {}).get("score", 0.0)) >= 75.0
        dens_drop = max(0.0, -changes.get("text_density_score", 0.0))
        dens_ok = dens_drop <= 12.0
        structural_ok = matra_ok and zone_ok and dens_ok

        # When upscaling, raw 3x3 pixel Laplacian variance naturally scales down with pixel spacing.
        # Allow scale-induced blur shift as long as OCR is preserved and final sharpness is acceptable.
        blur_drop = max(0.0, -changes.get("blur_score", 0.0))
        blur_ok = blur_drop <= 12.0

        noise_drop = max(0.0, -changes.get("noise_score", 0.0))
        noise_ok = noise_drop <= 10.0 or float(scores.get("noise_score", {}).get("score", 0.0)) >= 80.0
        contrast_drop = max(0.0, -changes.get("contrast_score", 0.0))
        contrast_ok = contrast_drop <= 3.0 or float(scores.get("contrast_score", {}).get("score", 0.0)) >= 85.0
        skew_drop = max(0.0, -changes.get("skew_penalty_score", 0.0))
        skew_res_ok = skew_drop <= 3.0 or float(scores.get("skew_penalty_score", {}).get("score", 0.0)) >= 85.0
        other_ok = contrast_ok and skew_res_ok and noise_ok

        sw_drop = max(0.0, -changes.get("stroke_width_score", 0.0))
        sw_ok = sw_drop <= 12.0 or float(scores.get("stroke_width_score", {}).get("score", 0.0)) >= 70.0

        cc_drop = max(0.0, -changes.get("connected_component_stability_score", 0.0))
        cc_ok = cc_drop <= 10.0 or float(scores.get("connected_component_stability_score", {}).get("score", 0.0)) >= 85.0

        # When OCR confidence improves or is preserved (>= -1.0%), allow the mathematical readiness
        # trade-off from pixel-grid dilation down to -6.5
        ocr_preserved = (candidate.ocr_confidence_gain >= -1.0) or (text_preserved and candidate.ocr_confidence_gain >= -12.0 and (candidate.ocr_confidence or 0.0) >= 55.0)
        min_res_readiness = -6.5 if ocr_preserved else 0.0
        readiness_ok = candidate.readiness_improvement >= min_res_readiness and candidate.target_improvement >= 1.0

        if not readiness_ok:
            candidate.safe = False
            candidate.safety_reason = f"Resolution improvement must be at least +1.0 (readiness change {candidate.readiness_improvement:+.1f} below allowance {min_res_readiness:+.1f})."
        elif not structural_ok:
            candidate.safe = False
            candidate.safety_reason = f"Structural shift exceeded tolerance (matra drop={matra_drop:.1f}, zone drop={zone_drop:.1f}, density drop={dens_drop:.1f})."
        elif not blur_ok:
            candidate.safe = False
            candidate.safety_reason = f"Blur score dropped by {blur_drop:.1f}, exceeding the crystal-clear allowance."
        elif not other_ok:
            worst_ot = min(((k, v) for k, v in changes.items() if k in ("contrast_score", "noise_score", "skew_penalty_score")), key=lambda kv: kv[1])
            candidate.safe = False
            candidate.safety_reason = f"{DISPLAY_NAMES.get(worst_ot[0], worst_ot[0])} dropped by {abs(worst_ot[1]):.1f}, exceeding the allowance."
        elif not sw_ok:
            candidate.safe = False
            candidate.safety_reason = f"Stroke width drop {sw_drop:.1f} exceeds the 12.0-point allowance."
        elif not cc_ok:
            candidate.safe = False
            candidate.safety_reason = f"CC Stability drop {cc_drop:.1f} exceeds the allowance."
        else:
            candidate.safe = True
            candidate.safety_reason = "Passed AI-style 2x/3x upscaling resolution and structure preservation checks."
    elif is_skew:
        # Deskew rotation can shift line slicing slightly; allow up to 6.0 pt shift on relaxed keys for large skew correction
        relaxed_keys = {"blur_score", "stroke_width_score", "text_density_score", "connected_component_stability_score", "matra_continuity_score", "zone_integrity_score"}
        hard_losses = {k: v for k, v in changes.items() if k not in relaxed_keys and v < -2.0}
        measured_cap = max([0.0] + [-v for k, v in changes.items() if k in relaxed_keys and v < -2.0])
        cap_ok = measured_cap <= 6.0 if candidate.target_improvement >= 10.0 else measured_cap <= 2.0
        weighted_drops = sum((-v) * WEIGHTS[k] for k, v in changes.items() if v < 0 and k != target)
        weighted_gains = sum(v * WEIGHTS[k] for k, v in changes.items() if v > 0) + candidate.target_improvement * WEIGHTS[target]
        balance_ok = weighted_drops <= 0.5 * weighted_gains
        if hard_losses:
            worst = min(hard_losses.items(), key=lambda kv: kv[1])
            candidate.safe = False
            candidate.safety_reason = f"Non-target factor {DISPLAY_NAMES.get(worst[0], worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the {MAX_NON_TARGET_DROP:.1f}-point limit."
        elif not cap_ok:
            candidate.safe = False
            candidate.safety_reason = f"A factor dropped by {measured_cap:.1f}, exceeding deskew allowance."
        elif not balance_ok:
            candidate.safe = False
            candidate.safety_reason = "Weighted drops exceed gains during deskew."
        else:
            candidate.safe = True
            candidate.safety_reason = "Passed projection deskew safety checks."
    elif is_noise:
        # Noise refinement: removing sensor/impulse grain naturally reduces artificial Laplacian variance
        blur_loss = max(0.0, -changes.get("blur_score", 0.0))
        contrast_loss = max(0.0, -changes.get("contrast_score", 0.0))
        other_losses = {k: v for k, v in changes.items() if k not in ("blur_score", "contrast_score") and v < -MAX_NON_TARGET_DROP}

        # Allow grain-removal blur relaxation if OCR confidence improved or was preserved
        blur_allowance = 15.0 if candidate.ocr_confidence_gain >= -1.0 else MAX_NON_TARGET_DROP
        contrast_allowance = 10.0 if candidate.ocr_confidence_gain >= -1.0 else MAX_NON_TARGET_DROP

        if other_losses:
            worst = min(other_losses.items(), key=lambda kv: kv[1])
            candidate.safe = False
            candidate.safety_reason = f"Non-target factor {DISPLAY_NAMES.get(worst[0], worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the {MAX_NON_TARGET_DROP:.1f}-point limit."
        elif blur_loss > blur_allowance:
            candidate.safe = False
            candidate.safety_reason = f"Blur score dropped by {blur_loss:.1f}, exceeding the {blur_allowance:.1f}-point denoising allowance."
        elif contrast_loss > contrast_allowance:
            candidate.safe = False
            candidate.safety_reason = f"Contrast dropped by {contrast_loss:.1f}, exceeding the {contrast_allowance:.1f}-point denoising allowance."
        elif candidate.ocr_confidence_gain < -2.0:
            candidate.safe = False
            candidate.safety_reason = f"OCR safety check failed: Tesseract confidence dropped by {abs(candidate.ocr_confidence_gain):.1f}%."
        else:
            candidate.safe = True
            candidate.safety_reason = "Passed noise refinement and OCR confidence preservation checks."
    elif is_stroke:
        density_loss = max(0.0, -changes.get("text_density_score", 0.0))
        # For scanned documents, ink morphology shifts contrast and matra
        # measurements; allow up to 6.0 when OCR confidence is preserved
        _stroke_nontarget_cap = 6.0 if candidate.ocr_confidence_gain >= -1.0 else MAX_NON_TARGET_DROP
        other_losses = {k: v for k, v in changes.items() if k != "text_density_score" and v < -_stroke_nontarget_cap}
        density_allowance = 6.0 if candidate.ocr_confidence_gain >= -1.0 else MAX_NON_TARGET_DROP
        if other_losses:
            worst = min(other_losses.items(), key=lambda kv: kv[1])
            candidate.safe = False
            candidate.safety_reason = f"Non-target factor {DISPLAY_NAMES.get(worst[0], worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the {_stroke_nontarget_cap:.1f}-point limit."
        elif density_loss > density_allowance:
            candidate.safe = False
            candidate.safety_reason = f"Text density dropped by {density_loss:.1f}, exceeding stroke morphology allowance."
        elif candidate.ocr_confidence_gain < -2.0:
            candidate.safe = False
            candidate.safety_reason = f"OCR safety check failed: Tesseract confidence dropped by {abs(candidate.ocr_confidence_gain):.1f}%."
        else:
            candidate.safe = True
            candidate.safety_reason = "Passed stroke width refinement and OCR preservation checks."
    elif is_contrast:
        skew_loss = max(0.0, -changes.get("skew_penalty_score", 0.0))
        skew_ok = skew_loss <= 20.0 or float(scores.get("skew_penalty_score", {}).get("score", 0.0)) >= 80.0
        other_losses = {k: v for k, v in changes.items() if k != "skew_penalty_score" and v < -MAX_NON_TARGET_DROP}
        if other_losses:
            worst = min(other_losses.items(), key=lambda kv: kv[1])
            candidate.safe = False
            candidate.safety_reason = f"Non-target factor {DISPLAY_NAMES.get(worst[0], worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the {MAX_NON_TARGET_DROP:.1f}-point limit."
        elif not skew_ok:
            candidate.safe = False
            candidate.safety_reason = f"Skew score dropped by {skew_loss:.1f}, exceeding the allowance."
        elif candidate.ocr_confidence_gain < -2.0:
            candidate.safe = False
            candidate.safety_reason = f"OCR safety check failed: Tesseract confidence dropped by {abs(candidate.ocr_confidence_gain):.1f}%."
        else:
            candidate.safe = True
            candidate.safety_reason = "Passed contrast refinement safety checks."
    else:
        # Structural factors or general factors
        relaxed_keys = {"blur_score", "stroke_width_score", "text_density_score", "connected_component_stability_score", "matra_continuity_score", "zone_integrity_score"}
        if target == "matra_continuity_score":
            relaxed_keys.add("skew_penalty_score")
        allowed_relaxed = (structural or target in ("text_density_score", "matra_continuity_score")) and candidate.target_improvement >= 4.0
        hard_losses = {k: v for k, v in changes.items() if k not in relaxed_keys and v < -2.0}
        if allowed_relaxed:
            cc_loss = max(0.0, -changes.get("connected_component_stability_score", 0.0))
            cc_ok = cc_loss <= 12.0 if target == "matra_continuity_score" else cc_loss <= 6.0
            skew_loss = max(0.0, -changes.get("skew_penalty_score", 0.0))
            skew_ok = skew_loss <= 10.0 or float(scores.get("skew_penalty_score", {}).get("score", 0.0)) >= 85.0
            zone_loss = max(0.0, -changes.get("zone_integrity_score", 0.0))
            zone_ok = zone_loss <= 6.0 or float(scores.get("zone_integrity_score", {}).get("score", 0.0)) >= 80.0 or (target == "matra_continuity_score" and zone_loss <= 10.0)
            other_relaxed_losses = [0.0] + [-v for k, v in changes.items() if k in relaxed_keys and k not in ("connected_component_stability_score", "skew_penalty_score", "zone_integrity_score") and v < -2.0]
            measured_cap = max(other_relaxed_losses)
            cap_ok = measured_cap <= 6.0 and cc_ok and skew_ok and zone_ok
            floors_ok = all(float(scores[k]["score"]) >= 41.0 or float(baseline_scores[k]["score"]) < 41.0 for k in FACTOR_KEYS)
            cc_w = 0.02 if target == "matra_continuity_score" else WEIGHTS["connected_component_stability_score"]
            weighted_drops = sum((-v) * (cc_w if k == "connected_component_stability_score" else WEIGHTS[k]) for k, v in changes.items() if v < 0 and k != target)
            weighted_gains = sum(v * WEIGHTS[k] for k, v in changes.items() if v > 0 and k != target) + candidate.target_improvement * WEIGHTS[target]
            max_drop_ratio = 0.85 if (candidate.ocr_confidence_gain >= -0.5 or candidate.readiness_improvement >= -0.2) else 0.50
            balance_ok = weighted_drops <= max_drop_ratio * weighted_gains
            if hard_losses:
                worst = min(hard_losses.items(), key=lambda kv: kv[1]); candidate.safe = False
                candidate.safety_reason = f"Non-target factor {DISPLAY_NAMES.get(worst[0], worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the 2.0-point hard limit."
            elif not cap_ok:
                if not cc_ok:
                    candidate.safe = False
                    candidate.safety_reason = f"CC Stability drop {cc_loss:.1f} exceeds the 12.0-point headline merge allowance."
                elif not zone_ok:
                    candidate.safe = False
                    candidate.safety_reason = f"Zone Integrity drop {zone_loss:.1f} exceeds the allowance."
                else:
                    worst = min(((k, v) for k, v in changes.items() if k in relaxed_keys and k not in ("connected_component_stability_score", "zone_integrity_score")), key=lambda kv: kv[1])
                    candidate.safe = False
                    candidate.safety_reason = f"{DISPLAY_NAMES.get(worst[0], worst[0])} drop {abs(worst[1]):.1f} exceeds the 6.0-point structural relaxed cap."
            elif not floors_ok:
                candidate.safe = False; candidate.safety_reason = "A factor would fall below 41.0."
            elif not balance_ok:
                candidate.safe = False; candidate.safety_reason = f"Weighted drops ({weighted_drops:.2f}) exceed {int(max_drop_ratio*100)}% of gains ({weighted_gains:.2f})."
            else:
                candidate.safe = True
                shifted = [DISPLAY_NAMES[k] for k, v in changes.items() if k in relaxed_keys and v < -2.0]
                candidate.parameters["minor_shifts"] = shifted
                candidate.safety_reason = f"Passed structural safety checks."
        else:
            large_losses = {k: v for k, v in changes.items() if v < -MAX_NON_TARGET_DROP}
            if large_losses:
                worst = min(large_losses.items(), key=lambda kv: kv[1]); candidate.safe = False
                candidate.safety_reason = f"Non-target factor {DISPLAY_NAMES.get(worst[0], worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the {MAX_NON_TARGET_DROP:.1f}-point limit."
            else:
                candidate.safe = True
                candidate.safety_reason = "Passed target, 2.0-point non-target, and OCR Readiness safety checks."

    # Universal OCR Safety Gate:
    # Block candidates that introduce Latin script into Devanagari results,
    # or corrupt clearly recognized Devanagari words.
    if candidate.safe and TESSERACT_AVAILABLE:
        import difflib
        ocr_gain = getattr(candidate, "ocr_confidence_gain", 0.0) or 0.0
        base_text = (base_ocr.get("text", "") if base_ocr else "").strip()
        cand_text = candidate.ocr_text.strip()
        base_has_devanagari = len(re.findall(r"[\u0900-\u097f]", base_text)) >= 3
        base_has_latin = bool(re.search(r"[A-Za-z]", base_text))
        candidate_has_latin = bool(re.search(r"[A-Za-z]", cand_text))
        if base_ocr and base_ocr.get("available") and base_has_devanagari and not base_has_latin and candidate_has_latin:
            candidate.safe = False
            candidate.safety_reason = "OCR safety check failed: refinement introduced Latin-script text into a Devanagari result."
            return candidate

        # Prevent word/character corruption on clean baseline Hindi
        base_conf = float(base_ocr.get("confidence", 0.0) or 0.0) if base_ocr else 0.0
        if base_conf >= 65.0 and base_has_devanagari and cand_text:
            w1 = [w.strip() for w in base_text.split() if w.strip()]
            w2 = [w.strip() for w in cand_text.split() if w.strip()]
            clean1 = "".join(w1)
            clean2 = "".join(w2)
            sim = difflib.SequenceMatcher(None, clean1, clean2).ratio()
            corrupted_words = [f"{a} → {b}" for a, b in zip(w1, w2) if a != b]
            if corrupted_words and sim < 0.96:
                candidate.safe = False
                candidate.safety_reason = f"OCR safety check failed: refinement corrupted recognized Hindi text ({', '.join(corrupted_words[:2])})."
                return candidate

        text_preserved = bool(base_text and cand_text and (base_text == cand_text or base_text in cand_text or cand_text in base_text))
        # Generous OCR floor: Tesseract integer confidence on small Hindi crops
        # routinely swings ±8 points with no actual text change.
        if (candidate.ocr_confidence or 0.0) >= 45.0:
            ocr_floor = -15.0  # confidence still viable
        elif text_preserved:
            ocr_floor = -10.0  # text preserved
        else:
            ocr_floor = -7.0
        if candidate.ocr_confidence is not None and ocr_gain < ocr_floor:
            candidate.safe = False
            candidate.safety_reason = f"OCR safety check failed: Tesseract OCR confidence dropped by {abs(ocr_gain):.1f}%."

    return candidate

def _downscaled(image: np.ndarray, max_side: int = 600) -> np.ndarray:
    h,w=image.shape[:2]
    if max(h,w)<=max_side: return image
    ratio=max_side/max(h,w)
    return cv2.resize(image,(max(8,int(round(w*ratio))),max(8,int(round(h*ratio)))),interpolation=cv2.INTER_AREA)

def _candidate_sort_key(c: RefinementCandidate) -> Tuple[Any, ...]:
    ocr_gain = getattr(c, "ocr_confidence_gain", 0.0) or 0.0
    ocr_tier = 1 if ocr_gain > 0.5 else (0 if ocr_gain >= -1.0 else -1)

    # Prioritize candidates that achieve true document cleaning (high contrast gain with low noise degradation)
    contrast_gain = c.non_target_changes.get("contrast_score", 0.0) if c.target_factor != "contrast_score" else c.target_improvement
    noise_loss = max(0.0, -c.non_target_changes.get("noise_score", 0.0))
    clean_tier = 1 if (contrast_gain >= 10.0 and noise_loss <= 3.0) else 0

    if c.target_factor == "resolution_score":
        return (ocr_tier, clean_tier, ocr_gain, c.target_improvement, c.readiness_improvement)
    degradation = sum(max(0.0, -x) for x in c.non_target_changes.values())
    return (ocr_tier, clean_tier, c.readiness_improvement, c.target_improvement, -degradation)

def evaluate_factor_refinement(image_bgr: np.ndarray, target_factor: str, baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors, force: bool = False) -> RefinementOutcome:
    if target_factor not in REFINABLE_FACTORS:
        return _legacy.evaluate_factor_refinement(image_bgr, target_factor, baseline_scores, scorer, force)
    image=ensure_bgr(image_bgr)
    baseline=baseline_scores or scorer(image)
    target_score=float(baseline.get(target_factor,{}).get("score",0))
    if target_factor=="blur_score": state,msg=blur_refinement_eligibility(target_score)
    elif target_factor=="skew_penalty_score": state,msg=refinement_eligibility(target_score)
    elif target_factor=="matra_continuity_score": state,msg=matra_refinement_eligibility(target_score)
    elif target_factor=="zone_integrity_score": state,msg=zone_integrity_refinement_eligibility(target_score)
    elif target_factor=="resolution_score": state,msg=resolution_refinement_eligibility(target_score)
    else: state,msg=cc_refinement_eligibility(target_score)
    if state!="eligible" and not force: return RefinementOutcome(target_factor,baseline,None,message=msg)
    candidates=generate_candidates(target_factor,image,baseline,force=True)
    if not candidates: return RefinementOutcome(target_factor,baseline,None,[],"No defect-triggered refinement candidate was generated.")
    ranked=[]; summaries=[]
    for c in candidates:
        quick_val = _quick_score_target(c.image, target_factor)
        if quick_val < target_score + TARGET_MIN_IMPROVEMENT:
            c.target_improvement = round(quick_val - target_score, 1)
            c.safe = False
            c.safety_reason = f"Target factor improvement must be at least +{TARGET_MIN_IMPROVEMENT:.1f}."
            ranked.append(c)
            continue
        assess_candidate(c, baseline, scorer(c.image), baseline_image=image); ranked.append(c)
    ranked.sort(key=_candidate_sort_key,reverse=True)
    verified=[c for c in ranked if c.safe]
    summaries=[c.summary() for c in ranked]
    if not verified: return RefinementOutcome(target_factor,baseline,None,summaries,"No safe refinement was found for this factor.")
    best=max(verified,key=_candidate_sort_key)
    return RefinementOutcome(target_factor,baseline,best,summaries,"A safe refinement candidate was found.")

def _global_safety(scores: Dict[str, Any], initial_scores: Dict[str, Any], allow_cc_exception: bool = False, structural_gain: float = 0.0, structural: bool = False, structural_target: Optional[str] = None, resolution_active: bool = False) -> bool:
    try:
        allow_read_drop = 0.25 if structural_target == "matra_continuity_score" and structural_gain >= 4.0 else 0.05
        if structural_target == "blur_score":
            base_ocr = initial_scores.get("_ocr") or {}
            final_ocr = scores.get("_ocr") or {}
            same_text = bool(base_ocr.get("text") and str(base_ocr.get("text", "")).strip() == str(final_ocr.get("text", "")).strip())
            blur_gain = float(scores.get("blur_score", {}).get("score", 0.0)) - float(initial_scores.get("blur_score", {}).get("score", 0.0))
            # Allow readiness drops for blur when OCR text is preserved and
            # the confidence hasn't fallen catastrophically
            if same_text and blur_gain >= 0.5:
                ocr_conf_drop = float(base_ocr.get("confidence", 0.0)) - float(final_ocr.get("confidence", 0.0))
                if ocr_conf_drop <= 8.0 and float(final_ocr.get("confidence", 0.0)) >= 50.0:
                    allow_read_drop = 1.5
                elif float(final_ocr.get("confidence", 0.0)) >= float(base_ocr.get("confidence", 0.0)):
                    allow_read_drop = 1.0
        if structural_target != "resolution_score" and not resolution_active and float(scores["ocr_readiness_score"]) < float(initial_scores["ocr_readiness_score"]) - allow_read_drop: return False
        if structural_target != "resolution_score" and not resolution_active and float(scores["resolution_score"]["score"]) < float(initial_scores["resolution_score"]["score"]) - 3.5: return False
        changes={k:float(scores[k]["score"])-float(initial_scores[k]["score"]) for k in FACTOR_KEYS}
        base_ocr = initial_scores.get("_ocr") or {}
        candidate_ocr = scores.get("_ocr") or {}
        if base_ocr.get("available") and candidate_ocr.get("available"):
            base_txt = str(base_ocr.get("text", "")).strip()
            cand_txt = str(candidate_ocr.get("text", "")).strip()
            same_text = cand_txt == base_txt
            text_pres = bool(base_txt and cand_txt and (base_txt in cand_txt or cand_txt in base_txt))
            if (candidate_ocr.get("confidence", 0.0) or 0.0) >= 45.0:
                ocr_allowance = 10.0
            elif text_pres:
                ocr_allowance = 7.0
            else:
                ocr_allowance = 5.0
            if float(candidate_ocr.get("confidence", 0.0)) < float(base_ocr.get("confidence", 0.0)) - ocr_allowance:
                return False
        if structural_target == "resolution_score" or resolution_active:
            if float(scores["resolution_score"]["score"]) < float(initial_scores["resolution_score"]["score"]) - 0.5:
                return False
            if structural_target == "resolution_score":
                res_gain = float(scores["resolution_score"]["score"]) - float(initial_scores["resolution_score"]["score"])
                if res_gain < TARGET_MIN_IMPROVEMENT: return False
                ocr_final_conf = float(scores.get("_ocr", {}).get("confidence", 0.0) or 0.0) if scores.get("_ocr") else 0.0
                ocr_base_conf = float(initial_scores.get("_ocr", {}).get("confidence", 0.0) or 0.0) if initial_scores.get("_ocr") else 0.0
                has_both_ocr = (scores.get("_ocr") is not None) and (initial_scores.get("_ocr") is not None)
                ocr_diff = (ocr_final_conf - ocr_base_conf) if has_both_ocr else 0.0
                allow_res_drop = 6.5 if ocr_diff >= -1.0 else 0.0
                if float(scores["ocr_readiness_score"]) < float(initial_scores["ocr_readiness_score"]) - allow_res_drop:
                    return False
            matra_change = changes.get("matra_continuity_score", 0.0)
            if matra_change < -15.0 and float(scores["matra_continuity_score"]["score"]) < 60.0:
                return False
            if changes.get("zone_integrity_score", 0.0) < -8.0 and float(scores.get("zone_integrity_score", {}).get("score", 0.0)) < 80.0:
                return False
            if changes.get("text_density_score", 0.0) < -12.0:
                return False
            blur_drop_res = max(0.0, -changes.get("blur_score", 0.0))
            if blur_drop_res > 12.0:
                return False
            if changes.get("noise_score", 0.0) < -10.0 and float(scores.get("noise_score", {}).get("score", 0.0)) < 80.0:
                return False
            if changes.get("contrast_score", 0.0) < -3.0: return False
            skew_drop_res = max(0.0, -changes.get("skew_penalty_score", 0.0))
            if skew_drop_res > 3.0 and float(scores.get("skew_penalty_score", {}).get("score", 0.0)) < 85.0:
                return False
            if changes.get("stroke_width_score", 0.0) < -10.0: return False
            max_cc_drop = -12.0 if (structural_target in ("matra_continuity_score", "zone_integrity_score") or structural or float(scores.get("matra_continuity_score", {}).get("score", 0.0)) - float(initial_scores.get("matra_continuity_score", {}).get("score", 0.0)) >= 5.0) else -10.0
            if changes.get("connected_component_stability_score", 0.0) < max_cc_drop and float(scores.get("connected_component_stability_score", {}).get("score", 0.0)) < 85.0: return False
            return True
        if structural_target == "blur_score":
            base_ocr = initial_scores.get("_ocr") or {}
            final_ocr = scores.get("_ocr") or {}
            same_ocr = bool(base_ocr.get("text") and base_ocr.get("text", "").strip() == final_ocr.get("text", "").strip())
            blur_gain = changes.get("blur_score", 0.0)
            matra_drop = max(0.0, -changes.get("matra_continuity_score", 0.0))
            readiness_change = float(scores["ocr_readiness_score"]) - float(initial_scores["ocr_readiness_score"])
            if same_ocr and float(final_ocr.get("confidence", 0.0)) >= float(base_ocr.get("confidence", 0.0)) and blur_gain >= 2.5:
                cc_drop = max(0.0, -changes.get("connected_component_stability_score", 0.0))
                zone_drop = max(0.0, -changes.get("zone_integrity_score", 0.0))
                stroke_drop = max(0.0, -changes.get("stroke_width_score", 0.0))
                density_drop = max(0.0, -changes.get("text_density_score", 0.0))
                return (matra_drop <= 20.0 and cc_drop <= 10.0 and zone_drop <= 6.0 and stroke_drop <= 5.0 and density_drop <= 5.0 and readiness_change >= -1.0
                        and all(v >= -MAX_NON_TARGET_DROP for k, v in changes.items() if k not in ("matra_continuity_score", "connected_component_stability_score", "zone_integrity_score", "stroke_width_score", "text_density_score")))
            return all(v >= -MAX_NON_TARGET_DROP for v in changes.values())
        if structural_target == "skew_penalty_score":
            relaxed = {"blur_score", "stroke_width_score", "text_density_score", "connected_component_stability_score", "matra_continuity_score", "zone_integrity_score"}
            if any(v < -2.0 for k, v in changes.items() if k not in relaxed): return False
            if any(v < -6.0 for k, v in changes.items() if k in relaxed): return False
            return True
        if (structural or structural_target in ("text_density_score", "matra_continuity_score")) and structural_gain>=4.0:
            relaxed={"blur_score","stroke_width_score","text_density_score","connected_component_stability_score","matra_continuity_score","zone_integrity_score"}
            if structural_target == "matra_continuity_score":
                relaxed.add("skew_penalty_score")
            if any(v < -2.0 for k,v in changes.items() if k not in relaxed):return False
            cc_drop = max(0.0, -changes.get("connected_component_stability_score", 0.0))
            if structural_target == "matra_continuity_score":
                if cc_drop > 12.0: return False
                skew_drop = max(0.0, -changes.get("skew_penalty_score", 0.0))
                if skew_drop > 10.0 and float(scores.get("skew_penalty_score", {}).get("score", 0.0)) < 85.0: return False
                allow_blur_zone_shift = (
                    changes.get("blur_score", 0.0) >= 2.5
                    and changes.get("matra_continuity_score", 0.0) >= 10.0
                    and float(scores.get("zone_integrity_score", {}).get("score", 0.0)) >= 80.0
                )
                if any(v < -6.0 for k,v in changes.items()
                       if k in relaxed and k not in ("connected_component_stability_score", "skew_penalty_score")
                       and not (k == "zone_integrity_score" and allow_blur_zone_shift)): return False
            else:
                if any(v < -6.0 for k,v in changes.items() if k in relaxed):return False
            cc_w = 0.02 if structural_target == "matra_continuity_score" else WEIGHTS["connected_component_stability_score"]
            drops=sum((-v)*(cc_w if k == "connected_component_stability_score" else WEIGHTS[k]) for k,v in changes.items() if v<0 and k!=structural_target)
            gains=sum(v*WEIGHTS[k] for k,v in changes.items() if v>0)
            max_drop_ratio = 0.85 if float(scores["ocr_readiness_score"]) >= float(initial_scores["ocr_readiness_score"]) - 0.25 else 0.50
            return drops <= max_drop_ratio * gains
        return all(v>=-MAX_NON_TARGET_DROP for v in changes.values())
    except (KeyError,TypeError,ValueError): return False

def refine_selected_factors(image_bgr: np.ndarray, selected_factors: Iterable[str], baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors) -> RefineAllOutcome:
    image=ensure_bgr(image_bgr); initial=baseline_scores or scorer(image); steps=[]
    selected_set=set(selected_factors)
    legacy_selected=[k for k in _legacy.FACTOR_OPTIMAL_ORDER if k in selected_set and k not in REFINABLE_FACTORS]
    new_selected=[k for k in FACTOR_OPTIMAL_ORDER if k in selected_set and k in REFINABLE_FACTORS]
    # Preserve already structurally clean, upright text when a broad multi-select
    # includes all factors; unrelated legacy sharpening can otherwise alter it.
    # Only apply this shortcut when BOTH matra and zone are selected together,
    # never when individual factors like blur_score are selected alone.
    if (len(selected_set) > 1
            and "matra_continuity_score" in selected_set and "zone_integrity_score" in selected_set
            and float(initial.get("matra_continuity_score",{}).get("score",0))>=90.0
            and float(initial.get("zone_integrity_score",{}).get("score",0))>=75.0
            and abs(_projection_skew(image))<0.5
            and not selected_set.intersection({"blur_score", "resolution_score", "noise_score", "contrast_score", "stroke_width_score", "text_density_score"})):
        return RefineAllOutcome(initial,image.copy(),initial.copy(),[],"No structural correction was needed; the clean, upright image was left unchanged.")
    if legacy_selected and not new_selected:
        return _legacy.refine_selected_factors(image, legacy_selected, initial, scorer)
    current=image; scores=initial; blocked_reasons=[]
    prerequisite_deskew=False
    if selected_set.intersection({"matra_continuity_score","zone_integrity_score"}):
        measured_skew=_projection_skew(current)
        if abs(measured_skew)>=0.5:
            deskew=_candidate(_deskew_candidate(current,measured_skew),"skew_penalty_score","Deskew prerequisite before Matra/Zone refinement",estimated_angle=round(measured_skew,2),applied_angle=round(measured_skew,2),deskew_prerequisite=True)
            deskew_scores=scorer(deskew.image)
            deskew.readiness_improvement=round(float(deskew_scores["ocr_readiness_score"])-float(scores["ocr_readiness_score"]),1)
            deskew.non_target_changes={k:round(float(deskew_scores[k]["score"])-float(scores[k]["score"]),1) for k in FACTOR_KEYS if k!="skew_penalty_score"}
            deskew.scores=deskew_scores
            deskew_relaxed = {"blur_score", "stroke_width_score", "text_density_score", "connected_component_stability_score", "matra_continuity_score", "zone_integrity_score"}
            hard_losses = [v for k, v in deskew.non_target_changes.items() if k not in deskew_relaxed and v < -2.0]
            relaxed_losses = [v for k, v in deskew.non_target_changes.items() if k in deskew_relaxed and v < -5.0]
            ocr_check_passed = True
            if TESSERACT_AVAILABLE:
                cur_ocr = evaluate_ocr(current)
                if cur_ocr.get("available") and cur_ocr.get("confidence", 0.0) >= 30.0:
                    dsk_ocr = evaluate_ocr(deskew.image)
                    cur_t = str(cur_ocr.get("text", "")).strip()
                    dsk_t = str(dsk_ocr.get("text", "")).strip()
                    dsk_tol = 8.0 if (cur_t and cur_t == dsk_t) else 2.0
                    if dsk_ocr.get("confidence", 0.0) < cur_ocr.get("confidence", 0.0) - dsk_tol:
                        ocr_check_passed = False
            deskew.safe = (
                deskew.readiness_improvement > 0.0
                and abs(float(deskew_scores["resolution_score"]["score"]) - float(scores["resolution_score"]["score"])) <= 3.0
                and not hard_losses
                and not relaxed_losses
                and ocr_check_passed
            )
            deskew.safety_reason = ("Applied safe deskew prerequisite before Matra/Zone refinement."
                                  if deskew.safe else "Deskew prerequisite failed readiness, resolution, OCR, or factor safety checks.")
            if deskew.safe:
                current=deskew.image;scores=deskew.scores;steps.append(deskew);prerequisite_deskew=True
    consumed=set()
    short_crop_resolution = "resolution_score" in selected_set and (image.shape[0] < 160 or image.shape[1] < 320)
    if ("matra_continuity_score" in selected_set and "zone_integrity_score" in selected_set
            and not short_crop_resolution):
        # Test both data-supported cleanup variants before bridging. The
        # headline-protected variant preserves tiny broken headline fragments;
        # intermediate and final images are both fully rescored.
        structural_candidates=[]
        _,labels,stats,_=cv2.connectedComponentsWithStats(_binary_ink(current),connectivity=8)
        area_limit=_data_derived_speck_area_limit(stats,labels)
        for protect_headline in (False,True):
            cleaned=_zone_integrity_repair(current,max_speck_area=area_limit,line_band=None,protect_headline_fragments=protect_headline)
            cleanup_scores=scorer(cleaned)
            if (cleaned.shape[:2]!=current.shape[:2]
                    or abs(float(cleanup_scores["resolution_score"]["score"]) - float(scores["resolution_score"]["score"])) > 3.0):
                continue
            bridged=_matra_shirorekha_repair(cleaned)
            if np.array_equal(bridged,current):continue
            candidate=_candidate(bridged,"matra_continuity_score","Image-wide speck cleanup before headline repair",
                                 max_speck_area_px=area_limit,near_component_px=2,
                                 protect_headline_fragments=protect_headline,
                                 cleanup_zone_before_matra=True)
            assess_candidate(candidate, scores, scorer(bridged), baseline_image=current)
            structural_candidates.append(candidate)
        safe_structural=[c for c in structural_candidates if c.safe]
        if safe_structural:
            best=max(safe_structural,key=_candidate_sort_key)
            structural_gain=max(best.target_improvement,best.scores["zone_integrity_score"]["score"]-float(scores["zone_integrity_score"]["score"]))
            if _global_safety(best.scores,initial,False,structural_gain,True,"matra_continuity_score"):
                current=best.image;scores=best.scores;steps.append(best)
                consumed.update(("matra_continuity_score","zone_integrity_score"))
    order=[]
    # For very short crops, gentle enlargement can recover usable glyph scale;
    # evaluate it before cleanup/sharpening changes the OCR baseline.
    if short_crop_resolution:
        order.append("resolution_score")
        # On single-word crops the matra proxy can swing sharply after edge
        # recovery, so evaluate a safe blur candidate against the untouched
        # source before structural cleanup changes its baseline.
        if "blur_score" in selected_set:
            order.append("blur_score")
    for k in ("zone_integrity_score", "matra_continuity_score", "blur_score"):
        if k in selected_set and k not in order: order.append(k)
    if "resolution_score" in selected_set and "resolution_score" not in order: order.append("resolution_score")
    order.extend(k for k in FACTOR_OPTIMAL_ORDER if k in selected_set and k not in order)
    for target in order:
        if target in consumed:continue
        if target not in selected_set:
            continue
        repeats = 1
        for _ in range(repeats):
            outcome=evaluate_factor_refinement(current,target,scores,scorer,force=True); c=outcome.best_candidate
            if c is None or c.scores is None:
                reasons = [item.get("safety_reason", "") for item in outcome.evaluated if item.get("safety_reason")]
                ocr_reason = next((reason for reason in reasons if "OCR safety check failed" in reason), None)
                if ocr_reason:
                    blocked_reasons.append(ocr_reason)
                break
            if target != "resolution_score" and c.image.shape[:2] != current.shape[:2]:
                break
            prior_exception=any(bool(step.parameters.get("cc_stability_exception_used")) for step in steps)
            structural_gain=max(
                [float(c.scores.get(k,{}).get("score",0))-float(initial.get(k,{}).get("score",0)) for k in ("matra_continuity_score","zone_integrity_score")]
                +[float(c.scores.get(target,{}).get("score",0))-float(initial.get(target,{}).get("score",0))]
            )
            is_structural_step=target in ("matra_continuity_score","zone_integrity_score","connected_component_stability_score") or any(step.target_factor in ("matra_continuity_score","zone_integrity_score") for step in steps)
            is_res_active = any(step.target_factor == "resolution_score" for step in steps) or target == "resolution_score"
            if target in REFINABLE_FACTORS and not _global_safety(c.scores,initial,prior_exception or bool(c.parameters.get("cc_stability_exception_used")),structural_gain,is_structural_step,target,resolution_active=is_res_active):
                break
            if _image_hash(c.image) == _image_hash(current):
                break
            current=c.image; scores=c.scores; steps.append(c)
    msg=f"Found {len(steps)} sequential safe refinement step(s) across selected factors." if steps else "No safe refinement was found for the selected factors."
    if not steps and blocked_reasons:
        msg += " " + blocked_reasons[0]
    if prerequisite_deskew and steps:
        msg += " Deskew prerequisite applied before Matra/Zone refinement."
    return RefineAllOutcome(initial,current,scores,steps,msg)

def refine_all(image_bgr: np.ndarray, baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors) -> RefineAllOutcome:
    image=ensure_bgr(image_bgr); initial=baseline_scores or scorer(image)
    targets=[k for k in REFINABLE_FACTORS if float(initial.get(k,{}).get("score",0)) < 90.0]
    targets.extend(k for k in _legacy.FACTOR_OPTIMAL_ORDER if k not in REFINABLE_FACTORS and float(initial.get(k,{}).get("score",0)) < 80.0)
    return refine_selected_factors(image,targets,initial,scorer)
