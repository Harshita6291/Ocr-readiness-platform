"""
OCR Readiness Evaluation Platform
Factor computation engine — all 8 quality factors.

Each function accepts a numpy BGR image (OpenCV format) and returns
a dict with: score (0-100), status, description, details.

Team API integration notes:
  - Vivek  → stroke_width_score, text_density_score
  - Mansi  → blur_score, contrast_score
  - Krish  → matra_continuity_score, zone_integrity_score
  - Yash   → noise_score, resolution_score  (+ integration)
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from ocr_engine import evaluate_ocr, TESSERACT_AVAILABLE


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _classify(score: float) -> str:
    if score >= 81:
        return "Excellent"
    elif score >= 61:
        return "Good"
    elif score >= 41:
        return "Average"
    return "Poor"


def _clamp(v: float, lo=0.0, hi=100.0) -> float:
    return float(max(lo, min(hi, v)))


# ──────────────────────────────────────────────
# YASH — Noise Score (OCR Calibrated)
# ──────────────────────────────────────────────

def _noise_text_background_mask(gray_u8: np.ndarray) -> np.ndarray:
    """
    Boolean mask of BACKGROUND (non-ink) pixels, for noise measurement only.

    Uses Otsu binarization (ink vs. paper) instead of Canny. Canny fires on
    isolated noise pixels just as readily as on stroke edges, so under
    impulse/salt-and-pepper noise its dilated exclusion mask can swallow
    95%+ of the image -- leaving a measurement made on the quietest handful
    of surviving pixels rather than the actual background. Otsu targets the
    ink/paper bimodal split directly, so it stays stable under that noise.
    """
    h, w = gray_u8.shape
    diag = (h ** 2 + w ** 2) ** 0.5

    den = cv2.medianBlur(gray_u8, 3)  # only to locate ink; not used for measurement
    _, ink = cv2.threshold(den, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k = max(3, int(round(diag * 0.006)) | 1)  # scale-adaptive, odd kernel size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    ink_dilated = cv2.dilate(ink, kernel)
    flat = ink_dilated == 0

    frac_bg = flat.mean()
    ink_mean = gray_u8[ink > 0].mean() if (ink > 0).any() else 0
    bg_mean = gray_u8[~(ink_dilated > 0)].mean() if (~(ink_dilated > 0)).any() else 255
    separated = abs(bg_mean - ink_mean) > 15

    if frac_bg < 0.05 or frac_bg > 0.98 or not separated:
        # Otsu failed to find a stable ink/paper split (near-blank or very
        # dense image) -- fall back to the brightest 40% of pixels as a
        # background proxy rather than trusting a broken segmentation.
        flat = gray_u8 >= np.percentile(gray_u8, 60)
    return flat


def _noise_robust_sigma(residual: np.ndarray) -> float:
    """MAD-based robust std -- resistant to leftover impulse spikes that
    would dominate a plain np.std."""
    if residual.size == 0:
        return 0.0
    med = np.median(residual)
    mad = np.median(np.abs(residual - med))
    return float(1.4826 * mad)


def noise_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Estimates image noise via two SEPARATE components -- impulse
    (salt-and-pepper) density and continuous (Gaussian/sensor/JPEG-type)
    grain -- rather than a single blended residual std. A single Gaussian-
    residual std cannot represent both regimes: heavy impulse noise
    corrupts a plain std estimate, and it corrupts it more, not less, the
    harder an edge-based mask tries to exclude "busy" areas (see
    _noise_text_background_mask). Measuring them separately and combining
    afterward keeps the score responsive to whichever noise type is
    actually present.

    Method:
      1. Separate background from ink using Otsu, not Canny (stable under
         impulse noise -- see _noise_text_background_mask).
      2. impulse_frac: fraction of background pixels that differ sharply
         from their local median (adaptive threshold, robust to the
         image's own contrast).
      3. gaussian_sigma: robust (MAD-based) sigma of the Gaussian-blur
         residual on background pixels, excluding pixels already flagged
         as impulse spikes so they don't inflate the estimate.
      4. noise_index = gaussian_sigma + 140 * impulse_frac (impulse
         density expressed as an equivalent-sigma contribution).

    Score = clamp(100 * exp(-(noise_index / 22) ** 1.05), 2, 98).
    Calibration: clean images -> noise_index ~0-2 -> 95+;
    moderate noise -> ~10-15 -> 55-75; heavy noise (Gaussian or impulse or
    both) -> ~25-40+ -> under 30.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "factor_name": "noise_score",
            "score": 0,
            "status": "Poor",
            "description": "No image data available.",
            "raw_value": 0,
            "unit": "Noise level"
        }

    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        gray = img_bgr.astype(np.float32)
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)

    flat_mask = _noise_text_background_mask(gray_u8)
    bg_count = int(flat_mask.sum())

    med3 = cv2.medianBlur(gray_u8, 3).astype(np.float32)
    diff = np.abs(gray - med3)
    diff_bg = diff[flat_mask] if bg_count >= 200 else diff.ravel()

    base_mad = _noise_robust_sigma(diff_bg)
    impulse_threshold = max(20.0, 6.0 * max(base_mad, 1e-3))
    impulse_frac = float(np.mean(diff_bg > impulse_threshold))

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray - blurred
    residual_bg = residual[flat_mask] if bg_count >= 200 else residual.ravel()
    diff_bg_full = diff[flat_mask] if bg_count >= 200 else diff.ravel()
    clean_bg_residual = residual_bg[diff_bg_full <= impulse_threshold]
    gaussian_sigma = _noise_robust_sigma(
        clean_bg_residual if clean_bg_residual.size >= 50 else residual_bg
    )

    noise_index = gaussian_sigma + 140.0 * impulse_frac
    score = 100.0 * float(np.exp(-(noise_index / 22.0) ** 1.05))
    score = _clamp(score, lo=2.0, hi=98.0)

    return {
        "factor_name": "noise_score",
        "score": round(score, 1),
        "status": _classify(score),
        "description": f"Estimated background noise σ = {noise_index:.2f} "
                       f"(continuous grain σ={gaussian_sigma:.2f}, impulse spikes={impulse_frac * 100:.1f}%). "
                       + ("Low noise — good OCR candidate." if score >= 70
                          else "Moderate noise detected." if score >= 45
                          else "High noise — apply denoising filter."),
        "raw_value": round(noise_index, 3),
        "unit": "σ (composite noise index, background regions only)",
        "gaussian_sigma": round(gaussian_sigma, 3),
        "impulse_frac": round(impulse_frac, 4),
    }


# ──────────────────────────────────────────────
# YASH — Resolution Score
# ──────────────────────────────────────────────

def resolution_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Evaluates image resolution for OCR.
    Combines:
      1. Character/glyph height (pixels per glyph) & stroke sampling density.
         Essential for document scans, word images, and line crops so smaller
         images are not unfairly penalized by overall width/height.
      2. Page-level megapixels for full-page document scans.
    """

    if img_bgr is None or img_bgr.size == 0:
        return {
            "factor_name": "resolution_score",
            "score": 0,
            "status": "Poor",
            "description": "No image data available.",
            "raw_value": 0,
            "unit": "Megapixels"
        }

    height, width = img_bgr.shape[:2]
    megapixels = (height * width) / 1_000_000.0

    # Page-level MP score curve (for full pages)
    mp_pow = max(0.001, megapixels) ** 0.8
    k_pow = 0.55 ** 0.8
    mp_score = 18.0 + 78.0 * (mp_pow / (mp_pow + k_pow))
    mp_score = _clamp(mp_score, lo=16.0, hi=96.5)

    # Character/glyph resolution (vital for text crops and document snippets)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    valid_heights = []
    for i in range(1, num_labels):
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        carea = stats[i, cv2.CC_STAT_AREA]
        if cw >= 0.98 * width and ch >= 0.98 * height:
            continue
        if ch < 3 or cw < 2 or carea < 6:
            continue
        aspect = cw / float(ch)
        if aspect > 25.0 or aspect < 0.04:
            continue
        valid_heights.append(ch)

    if not valid_heights:
        pts = cv2.findNonZero(binary)
        if pts is not None:
            _, _, _, bh = cv2.boundingRect(pts)
            if bh > 4:
                valid_heights.append(bh)

    med_glyph_h = 0.0
    if valid_heights:
        med_glyph_h = float(np.median(valid_heights))
        # OCR Typographic Resolution Curve:
        # Calibrated to Tesseract / ISO OCR standard recommendations:
        #   h < 12 px:   Undersampled (score 25-45)
        #   h ~ 16 px:   Marginal/Low (score 50-60)
        #   h ~ 24 px:   Adequate/Good (score 70-80)
        #   h ~ 32-40px: Ideal OCR resolution (score 85-92)
        #   h >= 48 px:  Optimal detail (score 92-96)
        h_eff = max(1.0, med_glyph_h)
        h_norm = h_eff / 22.0
        glyph_score = 25.0 + 71.0 * (h_norm ** 1.6 / (h_norm ** 1.6 + 1.0))
        glyph_score = float(np.clip(glyph_score, 20.0, 96.0))

        # Check stroke sampling (minimum stroke width)
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(dist, kernel)
        skeleton_mask = (dist == dilated) & (binary > 0)
        stroke_radii = dist[skeleton_mask]
        if len(stroke_radii) > 0:
            med_stroke_w = float(np.median(stroke_radii)) * 2.0
            if med_stroke_w >= 2.5:
                glyph_score = min(96.0, glyph_score + 2.0)
            elif med_stroke_w < 1.2:
                glyph_score = max(20.0, glyph_score - 5.0)

        # For text crops / snippets (MP < 0.25), glyph resolution is the primary metric.
        # For full page scans (MP >= 0.25), combine glyph resolution and MP score.
        if megapixels < 0.25:
            final_score = glyph_score
        else:
            w_mp = min(0.4, (megapixels - 0.25) / 1.0)
            final_score = (1.0 - w_mp) * glyph_score + w_mp * mp_score
    else:
        final_score = mp_score

    final_score = _clamp(final_score, lo=16.0, hi=96.5)
    score_rounded = round(float(final_score), 1)

    if med_glyph_h > 0:
        desc = (
            f"Glyph height = {med_glyph_h:.0f} px ({width} × {height} px, {megapixels:.3f} MP). " +
            (
                "High resolution with crisp character details."
                if score_rounded >= 75 else
                "Moderate resolution; sufficient for OCR."
                if score_rounded >= 55 else
                "Low character resolution; upscaling recommended."
            )
        )
    else:
        desc = (
            f"Image size = {width} × {height} pixels ({megapixels:.2f} MP). " +
            (
                "High resolution with sufficient text details."
                if score_rounded >= 70 else
                "Moderate resolution. OCR may have minor issues."
                if score_rounded >= 35 else
                "Low resolution. Capture a higher-quality image."
            )
        )

    return {
        "factor_name": "resolution_score",
        "score": score_rounded,
        "status": _classify(score_rounded),
        "description": desc,
        "raw_value": round(megapixels, 3),
        "unit": "Megapixels"
    }


# ──────────────────────────────────────────────
# MANSI — Blur Score (OCR calibrated)
# ──────────────────────────────────────────────
def blur_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Measure text sharpness using Laplacian variance.
    Higher score = sharper text.
    """

    if img_bgr is None or img_bgr.size == 0:
        return {
            "factor_name": "blur_score",
            "score": 0,
            "status": "Poor",
            "description": "No image data available.",
            "raw_value": 0,
            "unit": "Laplacian variance"
        }

    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr.copy()

    # Measure sharpness at a consistent image scale. Raw Laplacian variance
    # falls sharply when an image is upscaled, even when the interpolation
    # preserves the same text edges. Resolution is scored separately, so that
    # scale change should not masquerade as increased blur.
    h, w = gray.shape[:2]
    metric_side = 1200
    scale = metric_side / float(max(h, w))
    if abs(scale - 1.0) > 0.01:
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        gray = cv2.resize(
            gray,
            (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
            interpolation=interpolation,
        )

    # Slight denoising to avoid noise creating fake edges
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Realistic sigmoidal sharpness curve:
    # Sharp document (lap_var > 300) -> 88-95 (never flat 100)
    # Moderate sharpness (lap_var ~ 80-150) -> 70-82
    # Defocus / blur (lap_var ~ 20-50) -> 45-60
    # Heavy blur (lap_var < 8) -> 16-28 (never flat 0.0)
    log_v = float(np.log1p(max(0.0, lap_var)))
    score = 15.0 + 81.0 / (1.0 + float(np.exp(-(log_v - 4.1) / 0.85)))
    score = _clamp(score, lo=14.0, hi=95.5) 

    return {
        "factor_name": "blur_score",
        "score": round(score, 1),
        "status": _classify(score),
        "description": (
            f"Laplacian variance = {lap_var:.2f}. " +
            (
                "Text edges are sharp and OCR readability is high."
                if score >= 70 else
                "Some blur is present. OCR may have minor errors."
                if score >= 35 else
                "Heavy blur detected. OCR accuracy may be poor."
            )
        ),
        "raw_value": round(lap_var, 2),
        "unit": "Laplacian variance"
    }


# ──────────────────────────────────────────────
# MANSI — Contrast Score (OCR calibrated)
# ──────────────────────────────────────────────
import cv2
import numpy as np
from typing import Dict, Any


def _classify(score: float) -> str:
    if score >= 81:
        return "Excellent"
    elif score >= 61:
        return "Good"
    elif score >= 41:
        return "Average"
    else:
        return "Poor"


def contrast_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    OCR-aware contrast score (Otsu foreground/background separation).
    Higher score = better OCR readability.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "factor_name": "contrast_score",
            "score": 0,
            "status": "Poor",
            "description": "No image data available.",
            "raw_value": 0,
            "unit": "Intensity difference",
        }

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    h, w = gray.shape
    pixels = h * w

    # Otsu splits pixels into text (foreground) and page (background)
    # classes automatically, regardless of what fraction of the image
    # each class occupies — this is what fixes the sparse-text bug.
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_pixels = gray[mask == 0]
    bg_pixels = gray[mask == 255]

    if fg_pixels.size == 0 or bg_pixels.size == 0:
        contrast = 0.0
    else:
        contrast = float(bg_pixels.mean() - fg_pixels.mean())

    # Realistic logistic contrast curve:
    # High contrast (contrast > 180) -> 92-96 (never flat 100)
    # Good separation (contrast ~ 130-160) -> 80-88
    # Average separation (contrast ~ 80-110) -> 55-70
    # Low contrast / faded (contrast < 40) -> 20-35 (never flat 0.0 or 5.0)
    score = 16.0 + 80.0 / (1.0 + float(np.exp(-(contrast - 95.0) / 28.0)))
    final_score = _clamp(score, lo=15.0, hi=96.0)

    return {
        "factor_name": "contrast_score",
        "score": round(final_score, 1),
        "status": _classify(final_score),
        "description": (
            f"Foreground/background separation = {contrast:.1f}. "
            + ("Excellent text/background separation." if final_score >= 81 else
               "Good contrast, suitable for OCR." if final_score >= 61 else
               "Average contrast; may need enhancement (e.g. CLAHE)." if final_score >= 41 else
               "Low contrast; OCR accuracy is likely to suffer.")
        ),
        "raw_value": round(contrast, 2),
        "unit": "Intensity difference",
    }

# ──────────────────────────────────────────────
# VIVEK — Stroke Width Score
# ──────────────────────────────────────────────

def stroke_width_score(img_bgr: np.ndarray) -> Dict[str, Any]:   
    """   
    Estimates stroke width relative to character height using:   
      1. Distance transform on Otsu binarized text (stroke radius via skeleton).   
      2. Connected components to estimate median character height (H_char).   
      3. Stroke-to-character-height ratio: R = W_stroke / H_char.   
       
    OCR Typographic Calibration:   
      - Ideal R is ~0.10 to 0.12 (stroke width ~11% of character height).   
      - R < 0.05: Stroke too thin / broken characters (under-inking/erosion).   
      - R > 0.20: Stroke too thick / loops fill in (over-inking/dilation).   
    """   
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)   
    h_img, w_img = gray.shape[:2]   
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)   
    valid_heights = []   
    for i in range(1, num_labels):   
        w = stats[i, cv2.CC_STAT_WIDTH]   
        h = stats[i, cv2.CC_STAT_HEIGHT]   
        area = stats[i, cv2.CC_STAT_AREA]   
   
        # Ignore outer page borders (box filling practically entire image)   
        if w >= 0.98 * w_img and h >= 0.98 * h_img:   
            continue   
        # Ignore tiny dust speckles   
        if h < 4 or w < 3 or area < 8:   
            continue   
        # Ignore extreme line separators / underlines   
        aspect = w / float(h)   
        if aspect > 25.0 or aspect < 0.04:   
            continue   
        valid_heights.append(h)   
   
    # Fallback for single large characters or tight crops where component occupies > 50%   
    if len(valid_heights) == 0:   
        for i in range(1, num_labels):   
            w = stats[i, cv2.CC_STAT_WIDTH]   
            h = stats[i, cv2.CC_STAT_HEIGHT]   
            if not (w >= 0.98 * w_img and h >= 0.98 * h_img) and h >= 4:   
                valid_heights.append(h)   
   
    # Ultimate fallback: bounding box of all non-zero binary pixels   
    if len(valid_heights) == 0:   
        pts = cv2.findNonZero(binary)   
        if pts is not None:   
            _, _, _, bh = cv2.boundingRect(pts)   
            if bh > 0:   
                valid_heights.append(bh)   
   
    # 3. Distance transform on text pixels for stroke radii   
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)   
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))   
    dilated = cv2.dilate(dist, kernel)   
    skeleton_mask = (dist == dilated) & (binary > 0)   
    stroke_radii = dist[skeleton_mask]   
   
    if len(stroke_radii) == 0 or len(valid_heights) == 0:   
        return {   
            "factor_name": "stroke_width_score",   
            "score": 50.0,   
            "status": "Average",   
            "description": "Could not detect distinct text strokes or character glyphs.",   
            "raw_value": 0.0,   
            "unit": "ratio",   
            "details": {   
                "median_stroke_width_px": 0.0,   
                "median_char_height_px": 0.0,   
                "stroke_to_height_ratio": 0.0   
            }   
        }   
   
    median_sw = float(np.median(stroke_radii)) * 2.0  # radius -> width   
    median_char_h = float(np.median(valid_heights))   
   
    # Guard against division by zero   
    ratio = median_sw / max(median_char_h, 1.0)

    # 4. Calibrated Score Calculation (Realistic typographic bounds ~20 to 95.5)
    if ratio <= 0.0:
        score = 45.0
    elif 0.08 <= ratio <= 0.15:
        score = 88.0 + 7.5 * (1.0 - abs(ratio - 0.115) / 0.035)
    elif ratio < 0.08:
        score = 22.0 + 66.0 * float((max(0.001, ratio) / 0.08) ** 1.3)
    else:
        score = 22.0 + 66.0 * float(np.exp(-0.5 * ((ratio - 0.15) / 0.11) ** 1.6))
    score = _clamp(score, lo=20.0, hi=95.5)

    # Description generator
    if ratio < 0.06:
        desc = f"Strokes are too thin ({median_sw:.1f} px, ratio {ratio:.2f}) — risk of broken character strokes."
    elif ratio > 0.22:
        desc = f"Strokes are heavy/bold ({median_sw:.1f} px, ratio {ratio:.2f}) — risk of character loops filling in."
    elif score >= 80:
        desc = f"Optimal stroke width ({median_sw:.1f} px, ~{ratio*100:.1f}% of char height {median_char_h:.1f} px)."
    else:
        desc = f"Acceptable stroke width ({median_sw:.1f} px, ratio {ratio:.2f})."

    return {   
        "factor_name": "stroke_width_score",   
        "score": round(score, 1),   
        "status": _classify(score),   
        "description": desc,   
        "raw_value": round(ratio, 3),   
        "unit": "stroke/height ratio",   
        "details": {   
            "median_stroke_width_px": round(median_sw, 2),   
            "median_char_height_px": round(median_char_h, 2),   
            "stroke_to_height_ratio": round(ratio, 3)   
        }   
    }   

# ──────────────────────────────────────────────
# VIVEK — Text Density Score
# ──────────────────────────────────────────────

def text_density_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Ratio of text pixels (dark foreground) to total image pixels.
    Uses Otsu thresholding.
    Ideal range for a text document: 5–35 % text pixel coverage.
    Score peaks at 20 % coverage and falls off towards 0 or 100 %.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    text_pixels = int(np.sum(binary > 0))
    total_pixels = binary.size
    density_pct = 100.0 * text_pixels / total_pixels
    # Realistic continuous curve peaked at 20% coverage (~22 to 95.0, never flat 100)
    score = 22.0 + 73.0 * float(np.exp(-0.5 * ((density_pct - 20.0) / 14.0) ** 2))
    score = _clamp(score, lo=22.0, hi=95.0)
    return {
        "factor_name": "text_density_score",
        "score": round(score, 1),
        "status": _classify(score),
        "description": f"Text coverage = {density_pct:.1f}% of image. "
                       + ("Optimal text coverage for OCR candidate." if score >= 80
                          else "Good text density, suitable for OCR." if score >= 60
                          else "Text is sparse or very dense." if score >= 40
                          else "Extremely sparse text coverage."),
        "raw_value": round(density_pct, 2),
        "unit": "% text pixel coverage",
    }


# ──────────────────────────────────────────────
# KRISH — Matra Continuity Score
# ──────────────────────────────────────────────

def matra_continuity_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Scale-normalized MCS using the same logic as the full pipeline.
    Fixed for handwriting and printed Hindi text, including 2x/3x refinements.
    """
    # Several measurements below use pixel-sized kernels and minimum component
    # areas. Without normalization, an otherwise identical 3x upscale can
    # change the score sharply. Score at a consistent line scale instead.
    h0, w0 = img_bgr.shape[:2]
    score_height = 350
    if h0 != score_height and h0 > 0:
        score_width = max(1, int(round(w0 * score_height / h0)))
        interpolation = cv2.INTER_AREA if h0 > score_height else cv2.INTER_CUBIC
        img_bgr = cv2.resize(img_bgr, (score_width, score_height), interpolation=interpolation)

    # Digits have no Devanagari headline. Exclude recognized numeric spans
    # from word-level Shirorekha scoring so years such as 1957 are not treated
    # as broken Hindi words and dragged into the continuity penalty.
    numeric_boxes = []
    ocr_word_boxes = []
    if TESSERACT_AVAILABLE:
        try:
            numeric_ocr = evaluate_ocr(img_bgr)
            ocr_word_boxes = numeric_ocr.get("word_boxes", [])
            for x, y, box_w, box_h, token in ocr_word_boxes:
                if any(ch.isdigit() for ch in str(token)):
                    left_pad = max(2, int(round(box_h * 0.9)))
                    right_pad = max(2, int(round(box_h * 0.12)))
                    numeric_boxes.append((
                        max(0, int(x) - left_pad),
                        max(0, int(y) - int(round(box_h * 0.2))),
                        min(img_bgr.shape[1], int(x + box_w) + right_pad),
                        min(img_bgr.shape[0], int(y + box_h + round(box_h * 0.2))),
                    ))
        except Exception:
            numeric_boxes = []

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape

    row_sums = np.sum(binary > 0, axis=1).astype(float)
    threshold_row = row_sums.max() * 0.05

    in_band = row_sums > threshold_row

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

    # Merge bands close together to keep upper/lower matras united with the text line
    # Dynamic merge gap: 0.3 × median raw band height instead of fixed 15px
    bands = []
    if raw_bands:
        raw_heights = [b[1] - b[0] for b in raw_bands]
        median_bh = float(np.median(raw_heights)) if raw_heights else 30.0
        merge_gap = max(8, int(0.3 * median_bh))
        merged = [raw_bands[0]]
        for b in raw_bands[1:]:
            last_start, last_end = merged[-1]
            cur_start, cur_end = b
            if cur_start - last_end <= merge_gap:
                merged[-1] = (last_start, cur_end)
            else:
                merged.append(b)
        bands = [b for b in merged if (b[1] - b[0]) >= 12]

    if not bands:
        return {
            "factor_name": "matra_continuity_score",
            "score": 50.0,
            "status": "Average",
            "description": "No text bands detected.",
            "raw_value": 0,
            "unit": "MCS (0-100)",
        }

    band_scores = []
    for (r0, r1) in bands:
        band_h = r1 - r0
        if band_h < 8:
            continue

        band_patch = binary[r0:r1, :]
        search_top = int(band_h * 0.15)
        search_bot = max(search_top + 1, int(band_h * 0.45))
        # Locate the headline from horizontal evidence instead of raw ink.
        # Raw projection can select vertical glyph strokes, shifting the
        # scoring band away from the actual Shirorekha in blurred scans.
        search_patch = (band_patch[search_top:search_bot, :] > 0).astype(np.uint8)
        support_k = max(3, int(round(band_h * 0.025)))
        horizontal_search = cv2.morphologyEx(
            search_patch,
            cv2.MORPH_OPEN,
            np.ones((1, support_k), np.uint8),
        )
        row_proj = np.sum(horizontal_search, axis=1)
        if len(row_proj) == 0:
            continue
        peak_y = search_top + int(np.argmax(row_proj))

        # Keep the headline zone narrow. A broad band includes upper glyph
        # strokes and can make a genuinely broken Shirorekha look continuous.
        h_rad = max(3, int(band_h * 0.08))
        y1 = max(0, peak_y - h_rad)
        y2 = min(band_h, peak_y + h_rad + 1)
        shiro_zone = band_patch[y1:y2, :]

        upper_zone   = band_patch[:search_top, :]
        lower_zone   = band_patch[max(search_bot, int(band_h * 0.70)):, :]
        middle_zone  = band_patch[search_bot:max(search_bot + 1, int(band_h * 0.70)), :]
        full_line    = band_patch

        # ── SCS: Shirorekha Continuity Score (Word-Aware & Scale-Invariant) ──
        if shiro_zone.size > 0:
            # Retain horizontal headline strokes and reject isolated vertical
            # glyph ink that happens to cross the headline row. This is what
            # previously masked breaks inside words in small/blurred scans.
            horizontal_k = max(3, int(round(band_h * 0.02)))
            horizontal_ink = cv2.morphologyEx(
                (shiro_zone > 0).astype(np.uint8),
                cv2.MORPH_OPEN,
                np.ones((1, horizontal_k), np.uint8),
            )
            shiro_strip = (horizontal_ink > 0).any(axis=0)
            # Do not close gaps before scoring: even one-pixel breaks should
            # remain measurable after refinement. The soft gap penalty below
            # keeps isolated scan noise from overwhelming the overall score.
            body_strip = (middle_zone > 0).any(axis=0)

            # Adaptive word dilation proportional to line height —
            # connects glyph body columns into word-level regions
            # Bridge small inter-glyph body gaps within words while keeping
            # the larger blanks between words out of the scored spans.
            _k_word = max(3, int(band_h * 0.18))
            word_mask = cv2.dilate(body_strip.astype(np.uint8)[None, :],
                                   np.ones((1, _k_word), np.uint8))[0] > 0

            # Segment word regions from dilated body mask
            _in_w = False; _ws = 0; _words = []
            for _x in range(w):
                if word_mask[_x] and not _in_w:
                    _in_w = True; _ws = _x
                elif not word_mask[_x] and _in_w:
                    _in_w = False
                    if _x - _ws >= 8:
                        _words.append((_ws, _x))
            if _in_w and (w - _ws) >= 8:
                _words.append((_ws, w))

            # Morphological dilation can merge neighboring Hindi words, which
            # makes the blank word spaces look like Shirorekha breaks. Prefer
            # Tesseract's per-word boxes when available, while omitting digits.
            measured_words = []
            for x, y, box_w, box_h, token in ocr_word_boxes:
                if any(ch.isdigit() for ch in str(token)):
                    continue
                if y >= r1 or y + box_h <= r0:
                    continue
                word_left = max(0, int(x))
                word_right = min(w, int(x + box_w))
                token = str(token).strip()
                punct_pad = max(2, int(round(box_h * 0.30)))
                if token.startswith(("'", '"', "‘", "“", "`")):
                    word_left = min(word_right, word_left + punct_pad)
                if token.endswith(("'", '"', "’", "”")):
                    word_right = max(word_left, word_right - punct_pad)
                if word_right - word_left >= 8:
                    measured_words.append((word_left, word_right))
            if measured_words:
                _words = measured_words

            # Drop any detected word span that overlaps a numeric token. This
            # also handles a number joined to nearby punctuation by OCR layout.
            _words = [
                (_ws, _we) for _ws, _we in _words
                if not any(
                    ny0 < r1 and ny1 > r0
                    and nx0 < _we and nx1 > _ws
                    for nx0, ny0, nx1, ny1 in numeric_boxes
                )
            ]

            if not _words:
                scs = 50.0
            else:
                _word_scs = []
                for _ws, _we in _words:
                    # Score only the actual text extent. Spaces, OCR box
                    # padding, and detached punctuation are not missing
                    # Shirorekha and must not count as continuity failures.
                    _text_cols = body_strip[_ws:_we]
                    if not _text_cols.any():
                        continue
                    _local_text_x = np.flatnonzero(_text_cols)
                    _word_left = _ws + int(_local_text_x[0])
                    _word_right = _ws + int(_local_text_x[-1]) + 1
                    _word_head = shiro_strip[_word_left:_word_right]
                    _coverage_score = float(_word_head.mean() * 100.0)

                    # Count sustained empty spans between horizontal headline
                    # fragments within a word. These are exactly the breaks
                    # that body-column-only coverage can miss when the gap is
                    # between glyph strokes. Word bounds exclude inter-word
                    # spaces; tiny threshold dips are tolerated.
                    _headline_x = np.flatnonzero(_word_head)
                    _gap_lengths = np.diff(_headline_x) - 1 if _headline_x.size > 1 else np.array([], dtype=np.int32)
                    _gap_min = max(3, int(round(band_h * 0.03)))
                    _broken_gaps = [int(gap_len) for gap_len in _gap_lengths if gap_len >= _gap_min]
                    _break_penalty = sum(5.0 + min(10.0, gap_len * 0.4) for gap_len in _broken_gaps)
                    _word_scs.append(float(np.clip(_coverage_score - min(20.0, _break_penalty), 0.0, 100.0)))
                if not _word_scs:
                    scs = 50.0
                else:
                    scs = float(np.mean(_word_scs))
        else:
            scs = 50.0

        # ── MVS: Matra Visibility Score ──────────────────────────────
        def mvs(zone):
            if zone.size == 0:
                return 50.0
            n, _, stats, _ = cv2.connectedComponentsWithStats(
                zone, connectivity=8)
            if n <= 1:
                return 100.0
            min_area = 4
            valid = sum(1 for i in range(1, n)
                        if stats[i, cv2.CC_STAT_AREA] >= min_area)
            total = n - 1
            if total == 0:
                return 100.0                                       
            return float(np.clip((valid / total) * 100, 0, 100))

        mvs_upper = mvs(upper_zone)
        mvs_lower = mvs(lower_zone)

        # ── RLR: Run-Length Regularity ───────────────────────────────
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
            if mean_r > 0:
                cov = runs_arr.std() / mean_r
                rlr = float(np.clip(100.0 * np.exp(-cov * 0.5), 0, 100))
            else:
                rlr = 0.0
        else:
            rlr = 0.0

        # ── BS: Baseline Stability ───────────────────────────────────
        if middle_zone.size > 0:
            ink = (middle_zone > 0).astype(np.float32)
            col_sum = ink.sum(axis=0) + 1e-6
            row_idx = np.arange(middle_zone.shape[0], dtype=np.float32)
            coms = (ink * row_idx[:, None]).sum(axis=0) / col_sum
            var = float(coms.var())
            bs = float(np.clip(100.0 * np.exp(-var / 30.0), 0, 100))
        else:
            bs = 50.0

        # ── MCS formula — Devanagari OCR weighted ────────────────────
        # Matra continuity is specifically the Shirorekha above text. Keep
        # unrelated lower/upper-zone visibility and baseline/run metrics out
        # of this factor so numerals, whitespace, and other marks do not
        # lower the continuity score.
        line_mcs = scs
        band_scores.append(float(np.clip(line_mcs, 0, 100)))

    if not band_scores:
        score = 50.0
    else:
        score = float(np.mean(band_scores))
        score = float(np.clip(score, 0, 100))

    status = ("Excellent" if score >= 81 else "Good" if score >= 61
              else "Average" if score >= 41 else "Poor")
    return {
        "factor_name": "matra_continuity_score",
        "score": round(score, 1),
        "status": status,
        "description": f"Shirorekha continuity and matra visibility = {score:.1f}/100. "
                       + ("Matra well-preserved." if score >= 70
                          else "Matra continuity acceptable." if score >= 45
                          else "Significant matra breaks — poor Devanagari OCR expected."),
        "raw_value": round(score, 2),
        "unit": "MCS (0-100)",
    }


# ──────────────────────────────────────────────
# KRISH — Zone Integrity Score (self-contained)
# ──────────────────────────────────────────────

def zone_integrity_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Evaluates the three-zone structural integrity of Devanagari text
    (Upper zone: matras/ascenders, Shirorekha: headline, Middle zone: character bodies,
    Lower zone: descenders/matras).
    Clean text has distinct, well-separated modifiers without heavy fragmentation or smear.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "factor_name": "zone_integrity_score",
            "score": 50.0,
            "status": "Average",
            "description": "No image data available.",
            "raw_value": 0,
            "unit": "ZIS (0-100)",
        }

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape

    # Detect text lines
    row_sums = np.sum(binary > 0, axis=1).astype(float)
    if row_sums.max() == 0:
        return {
            "factor_name": "zone_integrity_score",
            "score": 50.0,
            "status": "Average",
            "description": "No ink detected in image.",
            "raw_value": 0,
            "unit": "ZIS (0-100)",
        }

    threshold_row = row_sums.max() * 0.05
    raw_bands = []
    start = None
    for i, val in enumerate(row_sums > threshold_row):
        if val and start is None:
            start = i
        elif not val and start is not None:
            raw_bands.append((start, i))
            start = None
    if start is not None:
        raw_bands.append((start, h))

    # Merge nearby bands — dynamic gap based on median band height
    raw_heights_z = [b[1] - b[0] for b in raw_bands] if raw_bands else [30]
    median_bh_z = float(np.median(raw_heights_z))
    merge_gap_z = max(8, int(0.3 * median_bh_z))
    merged = [raw_bands[0]] if raw_bands else []
    for b in raw_bands[1:]:
        if b[0] - merged[-1][1] <= merge_gap_z:
            merged[-1] = (merged[-1][0], b[1])
        else:
            merged.append(b)
    bands = [b for b in merged if (b[1] - b[0]) >= 12]

    if not bands:
        return {
            "factor_name": "zone_integrity_score",
            "score": 50.0,
            "status": "Average",
            "description": "No text bands found for zone analysis.",
            "raw_value": 0,
            "unit": "ZIS (0-100)",
        }

    def score_zone(patch, is_modifier=False):
        if patch.size == 0 or patch.sum() == 0:
            return 80.0 if is_modifier else 40.0
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8)
        if n <= 1:
            return 80.0 if is_modifier else 40.0

        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = np.sum(areas >= 8)

        # Stem connectivity check: a sub-6px CC that is vertically adjacent
        # to a larger CC is a severed stem fragment, not noise.
        patch_h, patch_w = patch.shape
        noise_count = 0
        for ci in range(1, n):
            if stats[ci, cv2.CC_STAT_AREA] >= 6:
                continue
            # Check if this tiny CC touches the top or bottom edge of the zone
            # (meaning it's a stem severed by the horizontal partition)
            cy = stats[ci, cv2.CC_STAT_TOP]
            ch = stats[ci, cv2.CC_STAT_HEIGHT]
            touches_edge = (cy <= 1) or (cy + ch >= patch_h - 1)
            if touches_edge:
                continue  # likely a severed stem, not noise
            noise_count += 1

        total = len(areas)
        clean_ratio = valid / max(1, total)
        noise_ratio = noise_count / max(1, total)

        dist = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
        nz = dist[dist > 0]
        cov = (nz.std() / nz.mean()) if len(nz) >= 5 and nz.mean() > 0 else 0.4

        # Softened noise penalty: 20× instead of 40× to prevent catastrophic drops
        score = 100.0 * clean_ratio - (noise_ratio * 20.0) - max(0.0, (cov - 0.4) * 50.0)
        return float(np.clip(score, 10.0, 100.0))

    line_scores = []
    for (r0, r1) in bands:
        bh = r1 - r0
        patch = binary[r0:r1, :]
        p_up  = patch[:max(1, int(bh * 0.22)), :]
        p_sh  = patch[int(bh * 0.22):int(bh * 0.36), :]
        p_mid = patch[int(bh * 0.36):int(bh * 0.72), :]
        p_low = patch[int(bh * 0.72):, :]

        z_up  = score_zone(p_up, is_modifier=True)
        z_sh  = score_zone(p_sh, is_modifier=False)
        z_mid = score_zone(p_mid, is_modifier=False)
        z_low = score_zone(p_low, is_modifier=True)

        lz = 0.25 * z_up + 0.30 * z_sh + 0.30 * z_mid + 0.15 * z_low
        line_scores.append(lz)

    score = float(np.mean(line_scores)) if line_scores else 50.0
    score = _clamp(score)
    status = _classify(score)

    return {
        "factor_name": "zone_integrity_score",
        "score": round(score, 1),
        "status": status,
        "description": f"Devanagari zone structural integrity = {score:.1f}/100. "
                       + ("All zones intact." if score >= 70
                          else "Some zone degradation." if score >= 45
                          else "Significant zone damage detected."),
        "raw_value": round(score, 2),
        "unit": "ZIS (0-100)",
    }


# ──────────────────────────────────────────────
# TANUSHA — Connected Component Stability Score
# ──────────────────────────────────────────────

def connected_component_stability_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Measures how uniform/stable the detected character (connected
    component) sizes are.

    Devanagari-aware approach:
      1. Binarise (Otsu), find connected components.
      2. Compute median character height from all valid CCs.
      3. Classify CCs into body-class (height >= 40% of median) and
         modifier-class (matras, bindus, small marks).
      4. Compute CV only on body-class CC areas — this avoids penalising
         the natural size variation between character bodies and small
         modifiers that is inherent to Devanagari typography.
      5. A small penalty is added if the modifier-to-body ratio is
         abnormally high (suggesting fragmentation/damage).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h_img, w_img = binary.shape

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    widths = stats[1:, cv2.CC_STAT_WIDTH]

    # Filter out isolated 1-3px noise dots while retaining real text glyphs and matras
    valid_mask = (areas >= 8) | ((heights >= 3) & (widths >= 3) & (areas >= 4))

    # Also filter out page-spanning borders
    border_mask = (widths >= 0.95 * w_img) & (heights >= 0.95 * h_img)
    valid_mask = valid_mask & ~border_mask

    valid_areas = areas[valid_mask]
    valid_heights = heights[valid_mask]

    if len(valid_areas) < 1:
        return {
            "factor_name": "connected_component_stability_score",
            "score": 50.0,
            "status": "Average",
            "description": "Not enough text components detected to evaluate stability.",
            "raw_value": 0,
            "unit": "components",
        }
    if len(valid_areas) == 1:
        return {
            "factor_name": "connected_component_stability_score",
            "score": 95.0,
            "status": "Excellent",
            "description": "Single unified word component under intact headline.",
            "raw_value": 1,
            "unit": "components",
        }

    # Separate body-class from modifier-class using height
    median_h = float(np.median(valid_heights))
    body_threshold = max(4.0, 0.40 * median_h)

    body_mask = valid_heights >= body_threshold
    body_areas = valid_areas[body_mask]
    modifier_areas = valid_areas[~body_mask]

    if len(body_areas) < 2:
        # Not enough body CCs — fall back to all valid
        body_areas = valid_areas

    mean_area = float(np.mean(body_areas))
    std_area = float(np.std(body_areas))
    cv_val = std_area / mean_area if mean_area > 0 else 0

    # Base score from body-class CV
    score = 100.0 - max(0.0, cv_val - 0.35) * 45.0

    # Small penalty for abnormally high modifier-to-body ratio
    # (suggests fragmentation / damage rather than natural modifiers)
    if len(body_areas) > 0 and len(modifier_areas) > 0:
        mod_ratio = len(modifier_areas) / len(body_areas)
        if mod_ratio > 3.0:
            # Too many tiny fragments relative to body CCs
            frag_penalty = min(15.0, (mod_ratio - 3.0) * 3.0)
            score -= frag_penalty

    score = _clamp(score)
    return {
        "factor_name": "connected_component_stability_score",
        "score": round(score, 1),
        "status": _classify(score),
        "description": f"{len(valid_areas)} components ({len(body_areas)} body, "
                       f"{len(modifier_areas)} modifier), body CV = {cv_val:.2f}. "
                       + ("Character sizes very consistent — clean segmentation." if score >= 70
                          else "Moderate variation in character sizes." if score >= 45
                          else "Highly inconsistent character sizes — likely noise or broken glyphs."),
        "raw_value": round(cv_val, 3),
        "unit": "coefficient of variation (body-class only)",
    }



# ──────────────────────────────────────────────
# TANUSHA — Skew Penalty Score
# ──────────────────────────────────────────────

def _detect_skew_angle(img_bgr: np.ndarray, search_range: float = 20.0) -> float:
    """
    Robust document skew angle detector using projection profile variance
    on morphologically connected text baselines/shirorekha with margin trimming
    and adaptive binarization fallback.
    Returns angle in degrees (positive or negative, magnitude <= search_range).
    """
    if img_bgr is None or img_bgr.size == 0:
        return 0.0

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    h, w = gray.shape[:2]

    if h < 15 or w < 15:
        return 0.0

    # 1. Margin trimming: exclude outer 3% (min 4px, max 25px) to eliminate scanner/box/canvas borders
    pad_y = max(4, min(25, int(h * 0.03)))
    pad_x = max(4, min(25, int(w * 0.03)))
    if h > 2 * pad_y + 10 and w > 2 * pad_x + 10:
        crop = gray[pad_y:h - pad_y, pad_x:w - pad_x]
    else:
        crop = gray
    ch, cw = crop.shape[:2]

    # 2. Rescale for fast and robust angle search if crop is large
    scale = min(1.0, 600.0 / max(ch, cw))
    if scale < 1.0:
        proc = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        proc = crop.copy()
    ph, pw = proc.shape[:2]

    # 3. Robust Binarization:
    _, bin_otsu = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu_ratio = np.mean(bin_otsu > 0)

    # If Otsu ratio is outside standard text ratio [0.02, 0.45], fallback to adaptive threshold
    if 0.02 <= otsu_ratio <= 0.45:
        bin_img = bin_otsu
    else:
        bin_adapt = cv2.adaptiveThreshold(
            proc, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
        )
        adapt_ratio = np.mean(bin_adapt > 0)
        if adapt_ratio > 0.5:
            bin_adapt = cv2.bitwise_not(bin_adapt)
        bin_img = bin_adapt

    # 4. Clean isolated noise specks (area < 4)
    nb_components, output, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
    if nb_components > 1:
        sizes = stats[1:, -1]
        cleaned = np.zeros(output.shape, dtype=np.uint8)
        for i in range(len(sizes)):
            if sizes[i] >= 4:
                cleaned[output == i + 1] = 255
    else:
        cleaned = bin_img

    # 5. Connect text horizontally (words & Shirorekha)
    k_w = max(9, int(pw * 0.03))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 2))
    morphed = cv2.dilate(cleaned, kernel, iterations=1)

    # 6. Projection Profile Variance search
    s_range = max(15.0, min(30.0, search_range))

    def profile_score(angle):
        M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
        rot = cv2.warpAffine(morphed, M, (pw, ph), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        proj = np.sum(rot > 0, axis=1, dtype=np.float64)
        diffs = np.diff(proj)
        return float(np.sum(diffs ** 2))

    # Coarse search: 0.5° steps
    angles_coarse = np.arange(-s_range, s_range + 0.5, 0.5)
    best_coarse = 0.0
    max_score = -1.0
    for a in angles_coarse:
        sc = profile_score(a)
        if sc > max_score:
            max_score = sc
            best_coarse = a

    # Fine search: 0.1° steps around best_coarse
    angles_fine = np.arange(best_coarse - 0.6, best_coarse + 0.61, 0.1)
    best_angle = best_coarse
    for a in angles_fine:
        sc = profile_score(a)
        if sc > max_score:
            max_score = sc
            best_angle = a

    # For straight images where variance is virtually flat around 0 (within 0.2°), snap to 0.0
    if abs(best_angle) <= 0.2:
        score_0 = profile_score(0.0)
        if max_score > 0 and score_0 / max_score >= 0.98:
            best_angle = 0.0

    return float(round(best_angle, 2))


def skew_penalty_score(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Estimates the skew (rotation) angle of text lines using projection profile
    variance on morphologically connected text baselines/shirorekha.
    If no skew is detected, skew is 0.0°.
    Score = clamp(100 − skew_deg * 6, 0, 100).
    """
    if img_bgr is None or img_bgr.size == 0:
        return {
            "factor_name": "skew_penalty_score",
            "score": 50.0,
            "status": "Average",
            "description": "No image data available to estimate skew.",
            "raw_value": 0,
            "unit": "° skew angle",
        }

    signed_angle = float(_detect_skew_angle(img_bgr))
    skew_deg = float(abs(signed_angle))

    if skew_deg > 45:
        skew_deg = 90 - skew_deg

    score = _clamp(100.0 - skew_deg * 6.0)
    return {
        "factor_name": "skew_penalty_score",
        "score": round(score, 1),
        "status": _classify(score),
        "description": f"Estimated skew = {skew_deg:.2f}°. "
                       + ("Image is well-aligned." if score >= 80
                          else "Slight tilt detected." if score >= 60
                          else "Moderate skew — deskew recommended." if score >= 40
                          else "Significant skew — deskew before OCR."),
        "raw_value": round(skew_deg, 2),
        "signed_angle": round(signed_angle, 2),
        "unit": "° skew angle",
    }


# ──────────────────────────────────────────────
# Master scorer
# ──────────────────────────────────────────────

WEIGHTS = {
    "noise_score":                       0.12,
    "resolution_score":                  0.12,
    "blur_score":                        0.15,
    "contrast_score":                    0.12,
    "stroke_width_score":                0.08,
    "text_density_score":                0.08,
    "matra_continuity_score":            0.08,
    "zone_integrity_score":              0.05,
    "connected_component_stability_score": 0.10,
    "skew_penalty_score":                0.10,
}

FACTOR_FUNCTIONS = {
    "noise_score":            noise_score,
    "resolution_score":       resolution_score,
    "blur_score":             blur_score,
    "contrast_score":         contrast_score,
    "stroke_width_score":     stroke_width_score,
    "text_density_score":     text_density_score,
    "matra_continuity_score": matra_continuity_score,
    "zone_integrity_score":   zone_integrity_score,
    "connected_component_stability_score": connected_component_stability_score,
    "skew_penalty_score":     skew_penalty_score,
}

DISPLAY_NAMES = {
    "noise_score":            "Noise",
    "resolution_score":       "Resolution",
    "blur_score":             "Blur",
    "contrast_score":         "Contrast",
    "stroke_width_score":     "Stroke Width",
    "text_density_score":     "Text Density",
    "matra_continuity_score": "Matra Continuity",
    "zone_integrity_score":   "Zone Integrity",
    "connected_component_stability_score": "CC Stability",
    "skew_penalty_score":     "Skew Penalty",
}


def run_all_factors(img_bgr: np.ndarray) -> Dict[str, Any]:
    results = {}
    for key, fn in FACTOR_FUNCTIONS.items():
        try:
            results[key] = fn(img_bgr)
        except Exception as e:
            results[key] = {
                "factor_name": key,
                "score": 50.0,
                "status": "Error",
                "description": f"Computation error: {e}",
                "raw_value": None,
                "unit": "",
            }

    # OCR Readiness Score
    ocr_readiness = sum(
        results[k]["score"] * w for k, w in WEIGHTS.items()
    )
    ocr_readiness = round(_clamp(ocr_readiness), 1)
    results["ocr_readiness_score"] = ocr_readiness
    results["ocr_readiness_status"] = _classify(ocr_readiness)
    return results


# ──────────────────────────────────────────────
# Smarter Recommendations Engine
# ──────────────────────────────────────────────

RECOMMENDATIONS_CONFIG = {
    "noise_score": {
        "threshold": 50,
        "raw_name": "background noise σ",
        "units": "",
        "advice_ranges": [
            (20.0, "critically high", "The background noise is extremely severe. Hand-held capture artifacts or scanning dust detected. Try running a strong bilateral filter or scan the document again in better light."),
            (40.0, "moderately high", "Noise levels will probably corrupt punctuation marks and small text characters. We recommend running a median blur filter or Gaussian denoising."),
            (60.0, "noticeable", "Background noise is present. If OCR fails, consider applying a mild denoising filter."),
            (80.0, "mild", "Noise is low and mostly negligible for OCR. Minor optimization is possible but not critical."),
            (100.0, "mostly optimal", "The background is clean and noise is well within safe margins.")
        ],
        "positive": "background is clean and noise-free."
    },
    "resolution_score": {
        "threshold": 50,
        "raw_name": "dimensions",
        "units": " MP",
        "advice_ranges": [
            (20.0, "critically low", "The letter dimensions are too small in pixels (characters are pixelated). Capture the document at a minimum of 300 DPI or use a higher-resolution camera."),
            (40.0, "suboptimal", "Image details are lacking. OCR accuracy might drop on smaller footnotes. Upscale the image or scan closer."),
            (60.0, "acceptable but low", "The image size is barely sufficient. You could crop tighter around the text area to maximize pixel utilization."),
            (80.0, "good", "Resolution is sufficient for standard OCR. Minor details are well resolved."),
            (100.0, "mostly optimal", "Resolution is excellent, capturing character fine details cleanly.")
        ],
        "positive": "image provides generous details and megapixels for high character fidelity."
    },
    "blur_score": {
        "threshold": 50,
        "raw_name": "Laplacian variance",
        "units": "",
        "advice_ranges": [
            (20.0, "heavily blurred", "The document is completely out of focus or suffered from camera shake. Clean the lens and hold the camera steady, or use a scanner."),
            (40.0, "moderately blurred", "Text edges are soft and fuzzy, which will cause character confusion. Apply a sharpening/unsharp mask filter."),
            (60.0, "slightly blurred", "OCR should proceed but might fail on complex strokes or thin characters. Use a sharpening filter."),
            (80.0, "mildly soft", "Slight softness detected. Standard text will recognize fine, but fine prints might require sharpening."),
            (100.0, "mostly optimal", "Text edges are sharp and text transitions are well-defined.")
        ],
        "positive": "text edges are incredibly sharp and well-defined."
    },
    "contrast_score": {
        "threshold": 50,
        "raw_name": "intensity difference",
        "units": "",
        "advice_ranges": [
            (20.0, "critically low", "The text color is faded and nearly identical to the background. Apply local/adaptive binarization or manual thresholding."),
            (40.0, "low", "Text is hard to distinguish. Readability is compromised. Try increasing contrast or adjusting levels."),
            (60.0, "mediocre", "Contrast is acceptable but not optimal. Boost contrast settings slightly."),
            (80.0, "good", "Contrast is strong, text-background thresholding will separate characters well."),
            (100.0, "mostly optimal", "Contrast separation is pristine.")
        ],
        "positive": "text stands out boldly against the background."
    },
    "stroke_width_score": {
        "threshold": 50,
        "raw_name": "stroke-to-height ratio",
        "units": "",
        "advice_ranges": [
            (20.0, "heavily distorted", "Strokes are either extremely thin (< 5% char height) or merged (> 22% char height). OCR characters will bleed. Check the scan DPI setting or binarization threshold."),
            (40.0, "suboptimal", "Text strokes are outside the ideal 10-12% character height range. Adjust the print size or scale of the capture."),
            (60.0, "marginal", "Strokes are marginally thin or thick relative to character height. OCR might suffer minor errors."),
            (80.0, "good", "Strokes are within optimal ratio limits for clean character contours."),
            (100.0, "mostly optimal", "Strokes match standard typographic proportions (~10-12% of character height).")
        ],
        "positive": "character strokes are perfectly proportioned relative to character height."
    },
    "text_density_score": {
        "threshold": 40,
        "raw_name": "text coverage",
        "units": "%",
        "advice_ranges": [
            (20.0, "highly unusual", "The text coverage indicates the image is mostly blank margins or overly packed. Crop tightly around the content block to exclude blank spaces."),
            (40.0, "imbalanced", "Text layout density is slightly off. Check if the region has large blank backgrounds or borders."),
            (60.0, "marginal", "Slight imbalance in text distribution. Consider cropping out empty outer borders."),
            (80.0, "good", "Balanced text distribution across the document surface."),
            (100.0, "mostly optimal", "Optimal text to background ratio.")
        ],
        "positive": "text layout and spacing are perfectly balanced."
    },
    "matra_continuity_score": {
        "threshold": 50,
        "raw_name": "MCS score",
        "units": "",
        "advice_ranges": [
            (20.0, "critically fragmented", "Severe fragmentation of Devanagari shirorekha (headline). Tesseract will missegment words. Ensure the document is clean, flat, and free of creases."),
            (40.0, "compromised", "Shirorekha lines have frequent breaks. The text might be hand-written/cursive or scanned poorly. Apply morphological closing to bridge gaps."),
            (60.0, "minor gaps", "Some matra breaks are present. A clean binarized version of the document will improve alignment."),
            (80.0, "good", "Headline alignment is mostly steady with minor gaps."),
            (100.0, "mostly optimal", "Shirorekha line exhibits near perfect continuity.")
        ],
        "positive": "headlines and upper Devanagari lines are continuous and intact."
    },
    "zone_integrity_score": {
        "threshold": 50,
        "raw_name": "ZIS score",
        "units": "",
        "advice_ranges": [
            (20.0, "critically degraded", "The Devanagari three-zone structure is broken. Modifiers (matras) are clipped or merged with the character bodies. Avoid clipping text boundaries."),
            (40.0, "poorly preserved", "Modifiers are poorly separated from characters. OCR mapping of vowels will fail. Check resolution and thresholding."),
            (60.0, "fair", "Modifiers are mostly separated, but zone transitions are noisy. Use adaptive thresholding to clean zone boundaries."),
            (80.0, "good", "Zone separation is clear. Upper and lower modifiers are easily locatable."),
            (100.0, "mostly optimal", "Zone partitioning is exceptionally clean.")
        ],
        "positive": "upper, middle, and lower text modifier zones are structurally intact and distinct."
    },
    "connected_component_stability_score": {
        "threshold": 50,
        "raw_name": "size CV",
        "units": "",
        "advice_ranges": [
            (20.0, "critically unstable", "Extremely high variance in character component sizes. Likely caused by heavy pepper/speckle noise or fragmented words. Clean small components."),
            (40.0, "unstable", "Inconsistent glyph sizes. Character segmentation will fail. Check for spelling/font variations or scanner artifacts."),
            (60.0, "moderately uniform", "Some size variance is present. Character structure is mostly readable."),
            (80.0, "good", "Glyph sizes are reasonably uniform across the document."),
            (100.0, "mostly optimal", "Component size distribution is exceptionally stable.")
        ],
        "positive": "character sizes are highly uniform, providing clean character boundaries."
    },
    "skew_penalty_score": {
        "threshold": 50,
        "raw_name": "skew angle",
        "units": "°",
        "advice_ranges": [
            (20.0, "severely skewed", "The document has a large rotation. Tesseract cannot segment lines correctly. Rotate/deskew the image before running OCR."),
            (40.0, "moderately tilted", "Some line overlapping may cause OCR line skips. Deskew the image."),
            (60.0, "slightly tilted", "A slight angle is present. Deskewing is recommended for maximum accuracy."),
            (80.0, "well-aligned", "Very minor tilt. Safe for standard OCR engines."),
            (100.0, "mostly optimal", "Text lines are perfectly level.")
        ],
        "positive": "document orientation is perfectly aligned."
    }
}


def generate_recommendations(results: Dict[str, Any]) -> list:
    recs = []
    
    # ── 1. Cross-factor Rules ──
    blur_score = results.get("blur_score", {}).get("score", 100.0)
    noise_score = results.get("noise_score", {}).get("score", 100.0)
    res_score = results.get("resolution_score", {}).get("score", 100.0)
    matra_score = results.get("matra_continuity_score", {}).get("score", 100.0)
    zone_score = results.get("zone_integrity_score", {}).get("score", 100.0)

    blur_raw = results.get("blur_score", {}).get("raw_value", 0.0)
    noise_raw = results.get("noise_score", {}).get("raw_value", 0.0)
    res_raw = results.get("resolution_score", {}).get("raw_value", 0.0)
    # Blur + Noise low
    if blur_score < 45 and noise_score < 45:
        recs.append(
            f"⚠️ **Consider rescanning/recapturing the document entirely** — Multiple fundamental quality issues: "
            f"both blur (unstable edges, Laplacian var = {blur_raw}) and background noise (σ = {noise_raw}) are at critical levels."
        )
    # Resolution low but others fine
    elif res_score < 50 and blur_score >= 60 and noise_score >= 60:
        recs.append(
            f"💡 **Crop tighter around the text area** — The resolution score is low ({res_score}/100, MP = {res_raw}), "
            f"but the image is sharp and quiet. Cropping out blank margins will maximize the pixel coverage of the characters."
        )
    
    # Hindi structure degradation
    if matra_score < 45 and zone_score < 45:
        recs.append(
            f"⚠️ **Severe Devanagari structure distortion** — Both Matra continuity ({matra_score}/100) and "
            f"zone integrity ({zone_score}/100) are low. OCR segmentations will likely break. "
            f"A higher resolution scan or preprocessing (like binarization) is strongly recommended."
        )

    # ── 2. Include every factor below Excellent (81), including Good scores ──
    factor_scores = []
    for key in RECOMMENDATIONS_CONFIG.keys():
        if key in results:
            factor_scores.append((key, results[key]["score"]))
    # Scores below 81 get a factor-specific recommendation; Excellent factors do not.
    factor_scores.sort(key=lambda item: item[1])

    # ── 3. Generate specific recommendations for factors that need work ──
    warning_recs = []
    
    # Helper to find the matched range adjective and advice
    def get_range_info(key, score):
        cfg = RECOMMENDATIONS_CONFIG[key]
        for max_val, adj, adv in cfg["advice_ranges"]:
            if score <= max_val:
                return adj, adv
        return cfg["advice_ranges"][-1][1], cfg["advice_ranges"][-1][2]

    for key, score in factor_scores:
        cfg = RECOMMENDATIONS_CONFIG[key]
        action_threshold = max(81.0, float(cfg["threshold"]))
        if score >= action_threshold:
            continue
        display = DISPLAY_NAMES.get(key, key)
        raw_val = results[key].get("raw_value", 0.0)
        adj, advice = get_range_info(key, score)
        
        warn_str = (
            f"🔧 **Your {display} score is {score} ({cfg['raw_name']} = {raw_val}{cfg['units']})** — "
            f"this is {adj}. {advice}"
        )
        warning_recs.append(warn_str)

    # Keep only actionable items; successful results use one green summary.
    recs.extend(warning_recs)
    
    if not recs:
        recs.append("✅ No recommendations needed — all quality factors are good. Your image is ready for OCR!")
        
    return recs
