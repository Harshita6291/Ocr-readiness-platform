"""Conservative image refinement for Devanagari OCR's four structural factors."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from factors import DISPLAY_NAMES, run_all_factors
import refinement_legacy as _legacy

REFINABLE_FACTORS: Tuple[str, ...] = (
    "matra_continuity_score", "zone_integrity_score",
    "connected_component_stability_score", "skew_penalty_score",
)
FACTOR_KEYS: Tuple[str, ...] = tuple(DISPLAY_NAMES.keys())
SCORING_FACTOR_KEYS: Tuple[str, ...] = FACTOR_KEYS
FACTOR_OPTIMAL_ORDER = _legacy.FACTOR_OPTIMAL_ORDER
TARGET_MIN_IMPROVEMENT = 0.1
MAX_NON_TARGET_DROP = 2.0

REFINEMENT_INFO: Dict[str, Dict[str, str]] = {
    "matra_continuity_score": {
        "method": "Local headline gap bridging",
        "details": "When continuity is below 90, bridges only short gaps inside a detected headline strip. Gap limit is 1.5× median stroke width (2–6 px); word-count loss above 3% rejects the candidate.",
    },
    "zone_integrity_score": {
        "method": "Protected isolated-speck cleanup",
        "details": "When Zone Integrity is below 90, removes isolated 1-pixel specks at least 12 px from larger ink, only within projection-valley line bands and outside protected modifier neighborhoods. At most 0.4% of image pixels are edited per pass; removed pixels are locally inpainted.",
    },
    "connected_component_stability_score": {
        "method": "Indirect structural cleanup",
        "details": "No dedicated component merging or splitting. CC Stability can improve only as a measured side effect of safe deskew, headline repair, or isolated-speck cleanup.",
    },
    "skew_penalty_score": {
        "method": "Projection-profile deskew",
        "details": "Searches signed angles from −10° to +10° in 0.1° steps on a downscaled threshold copy, cross-checks minAreaRect, skips estimates below 0.15°, and rotates on the original canvas with cubic interpolation and replicated borders.",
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

    def summary(self) -> Dict[str, Any]:
        return {"target_factor": self.target_factor, "method": self.method, "parameters": self.parameters,
                "target_improvement": self.target_improvement, "readiness_improvement": self.readiness_improvement,
                "non_target_changes": self.non_target_changes, "safe": self.safe, "safety_reason": self.safety_reason}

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
    small_ids = np.flatnonzero((area >= 3) & (area < min_text_area) & (area <= max_modifier_area))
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

def _word_count(ink: np.ndarray, lines: List[Tuple[int, int]], gap_limit: int) -> int:
    count = 0
    for y0, y1 in lines:
        cols = (ink[y0:y1] > 0).any(axis=0)
        xs = np.flatnonzero(cols)
        if not xs.size: continue
        count += 1 + int(np.sum(np.diff(xs) > max(3, gap_limit * 3)))
    return count

def _matra_shirorekha_repair(image: np.ndarray, close_width: Optional[int] = None, dilate_px: int = 0, phase: int = 0, stride: int = 4) -> np.ndarray:
    """Bridge only short, flanked gaps inside each detected headline strip."""
    del close_width, dilate_px  # compatibility with prior private callers
    src = ensure_bgr(image); ink = _binary_ink(src); h, w = ink.shape
    lines = _detect_text_lines(ink)
    if not lines: return src.copy()
    sw = _median_stroke_width(ink); limit = int(np.clip(round(1.5 * sw), 2, 6))
    added = np.zeros_like(ink, dtype=bool)
    gap_number = 0
    for y0, y1 in lines:
        bh = y1-y0
        # Headline is selected by highest row projection in upper 55% of this line.
        upto = y0 + max(1, int(bh * .55))
        row_counts = (ink[y0:upto] > 0).sum(axis=1)
        if not row_counts.size or row_counts.max() == 0: continue
        peak = y0 + int(np.argmax(row_counts))
        # Work on the strongest headline row only: no dilation or body-stroke changes.
        xs = np.flatnonzero(ink[peak] > 0)
        for left, right in zip(xs[:-1], xs[1:]):
            gap = right-left-1
            if 1 < gap <= limit:
                # Candidate phases spread edits across independent gaps. Keep one
                # center pixel open to prevent joining separate word components.
                if gap_number % max(1, stride) == phase % max(1, stride):
                    center = (left + right) // 2
                    for x in range(left + 1, right):
                        if x != center:
                            added[peak, x] = True
                gap_number += 1
    added &= ink == 0
    before_words = _word_count(ink, lines, limit)
    test_ink = ink.copy(); test_ink[added] = 255
    after_words = _word_count(test_ink, lines, limit)
    if before_words and after_words < before_words * .97: return src.copy()
    if not added.any(): return src.copy()
    return _apply_mask_edit(src, added, np.zeros_like(added))

def _zone_integrity_repair(image: np.ndarray, max_speck_area: int = 1, shiro_close: int = 1, body_close: int = 1, clean_interline: bool = True, line_band: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Remove only tiny isolated specks, preserving nearby modifiers and all stems."""
    del shiro_close, body_close, clean_interline
    src = ensure_bgr(image); gray = _gray(src); ink = _binary_ink(src); h, w = ink.shape
    n, labels, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1: return src.copy()
    protect = _identify_modifier_components(ink)
    areas = stats[1:, cv2.CC_STAT_AREA]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]; widths = stats[1:, cv2.CC_STAT_WIDTH]
    major = np.flatnonzero((areas >= 40) | ((heights >= 8) & (widths >= 6))) + 1
    tiny = np.flatnonzero((areas <= min(1, max_speck_area)) & (heights <= 1) & (widths <= 1)) + 1
    remove_ids = []
    if tiny.size:
        if major.size:
            d = np.sqrt(((centers[tiny, None, :] - centers[major][None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        else: d = np.full(tiny.size, np.inf)
        for idx, dist in zip(tiny, d):
            cy = centers[idx, 1]
            in_band = line_band is None or line_band[0] <= cy < line_band[1]
            if in_band and dist >= 12 and not np.any(protect[labels == idx]): remove_ids.append(idx)
    # Limit edits to one small group per detected line so blur and density stay stable.
    if remove_ids:
        max_pixels = max(1, int(round(h * w * 0.004)))
        remove_ids = remove_ids[:max_pixels]
    if not remove_ids: return src.copy()
    removed = np.isin(labels, remove_ids) & (ink > 0)
    out = cv2.inpaint(src, removed.astype(np.uint8)*255, 1, cv2.INPAINT_TELEA)
    return out

def _projection_skew(image: np.ndarray) -> float:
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
    pts = cv2.findNonZero(ink)
    rect_angle = 0.0
    if pts is not None:
        rect = cv2.minAreaRect(pts)
        raw = float(rect[-1]); rect_angle = raw if raw <= 45 else raw - 90
        rect_angle = float(np.clip(rect_angle, -10, 10))
    # minAreaRect's angle convention is not consistently a line slope; use it as a veto/cross-check.
    if abs(rect_angle) >= 0.15 and abs(profile_angle) >= 0.15 and np.sign(rect_angle) != np.sign(profile_angle):
        if abs(rect_angle) + 0.2 < abs(profile_angle): profile_angle = rect_angle
    return profile_angle

def _estimate_signed_skew(image: np.ndarray) -> float:
    return _projection_skew(image)

def _rotate_bound(image: np.ndarray, angle: float) -> np.ndarray:
    """Compatibility helper: rotate on the existing canvas with replicated edges."""
    src = ensure_bgr(image); h, w = src.shape[:2]
    return cv2.warpAffine(src, cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def _deskew_candidate(image: np.ndarray, estimated: float) -> np.ndarray:
    return _rotate_bound(image, estimated)

def _candidate_generators(image: np.ndarray, target: str, baseline: Dict[str, Any]) -> List[RefinementCandidate]:
    if target not in REFINABLE_FACTORS: raise ValueError(f"Unknown refinement factor: {target}")
    scores = {k: float(baseline.get(k, {}).get("score", 0)) for k in REFINABLE_FACTORS}
    candidates: List[RefinementCandidate] = []
    if target == "skew_penalty_score":
        angle = _projection_skew(image)
        if abs(angle) >= 0.15:
            candidates.append(_candidate(_deskew_candidate(image, angle), target, "Projection-profile deskew", estimated_angle=round(angle, 2), applied_angle=round(angle, 2), search_range="-10..+10 degrees / 0.1 degree", interpolation="INTER_CUBIC", border="BORDER_REPLICATE"))
    if target == "matra_continuity_score" and scores[target] < 90.0:
        angle = _projection_skew(image)
        if abs(angle) >= 0.15:
            candidates.append(_candidate(_deskew_candidate(image, angle), target, "Deskew to restore headline continuity", estimated_angle=round(angle, 2), applied_angle=round(angle, 2), interpolation="INTER_CUBIC", border="BORDER_REPLICATE"))
        for phase in range(4):
            repaired = _matra_shirorekha_repair(image, phase=phase, stride=4)
            if not np.array_equal(repaired, image):
                candidates.append(_candidate(repaired, target, "Sparse flanked headline-gap repair", stroke_width_px=round(_median_stroke_width(_binary_ink(image)), 2), max_gap_px=int(np.clip(round(1.5*_median_stroke_width(_binary_ink(image))),2,6)), phase=phase, stride=4, word_count_tolerance=0.03))
    if target in ("zone_integrity_score", "connected_component_stability_score"):
        threshold = 90.0 if target == "zone_integrity_score" else 80.0
        if scores[target] < threshold:
            lines = [band for band in _detect_text_lines(_binary_ink(image)) if band[1] - band[0] >= max(12, int(image.shape[0] * 0.08))]
            for band in lines:
                repaired = _zone_integrity_repair(image, line_band=band)
                if not np.array_equal(repaired, image):
                    candidates.append(_candidate(repaired, target, "Protected isolated-speck cleanup within detected line", max_speck_area_px=1, minimum_distance_px=12, modifier_protection=True, inpaint_radius=1, line_band=band, close_kernel="none"))
    # CC target can also be improved by the two structural repairs, without a dedicated CC operation.
    if target == "connected_component_stability_score" and scores[target] < 80:
        for source_target, gen in (("matra_continuity_score", "matra"), ("zone_integrity_score", "zone")):
            if scores[source_target] < 90:
                repairs = [_matra_shirorekha_repair(image, phase=i, stride=4) for i in range(4)] if gen == "matra" else [_zone_integrity_repair(image, line_band=b) for b in _detect_text_lines(_binary_ink(image)) if b[1]-b[0] >= max(12,int(image.shape[0]*.08))]
                for repaired in repairs:
                    if not np.array_equal(repaired, image): candidates.append(_candidate(repaired, target, "Matra repair side effect" if gen == "matra" else "Speck cleanup side effect", source_factor=source_target))
    return candidates

def generate_candidates(target_factor: str, image_bgr: np.ndarray, baseline_scores: Dict[str, Any], force: bool = False) -> List[RefinementCandidate]:
    if target_factor not in REFINABLE_FACTORS:
        return _legacy.generate_candidates(target_factor, image_bgr, baseline_scores, force)
    del force
    return _candidate_generators(ensure_bgr(image_bgr), target_factor, baseline_scores)

def _image_hash(image: np.ndarray) -> str:
    return sha1(ensure_bgr(image).tobytes()).hexdigest()

def assess_candidate(candidate: RefinementCandidate, baseline_scores: Dict[str, Any], scores: Dict[str, Any]) -> RefinementCandidate:
    if candidate.target_factor not in REFINABLE_FACTORS:
        return _legacy.assess_candidate(candidate, baseline_scores, scores)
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
    elif candidate.readiness_improvement <= 0:
        candidate.safe = False; candidate.safety_reason = "OCR Readiness must strictly increase."
    elif any(v < -MAX_NON_TARGET_DROP for v in changes.values()):
        candidate.safe = False; candidate.safety_reason = f"A non-target factor dropped by more than {MAX_NON_TARGET_DROP:.1f} points."
    elif float(scores["resolution_score"]["score"]) != float(baseline_scores["resolution_score"]["score"]):
        candidate.safe = False; candidate.safety_reason = "Resolution must not change."
    else:
        candidate.safe = True; candidate.safety_reason = "Passed target, resolution, non-target, and OCR Readiness safety checks."
    return candidate

def _downscaled(image: np.ndarray, max_side: int = 600) -> np.ndarray:
    h,w=image.shape[:2]
    if max(h,w)<=max_side: return image
    ratio=max_side/max(h,w)
    return cv2.resize(image,(max(8,int(round(w*ratio))),max(8,int(round(h*ratio)))),interpolation=cv2.INTER_AREA)

def _candidate_sort_key(c: RefinementCandidate) -> Tuple[float,float,float]:
    degradation=sum(max(0.0,-x) for x in c.non_target_changes.values())
    return (c.target_improvement, c.readiness_improvement, -degradation)

def evaluate_factor_refinement(image_bgr: np.ndarray, target_factor: str, baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors, force: bool = False) -> RefinementOutcome:
    if target_factor not in REFINABLE_FACTORS:
        return _legacy.evaluate_factor_refinement(image_bgr, target_factor, baseline_scores, scorer, force)
    image=ensure_bgr(image_bgr)
    baseline=baseline_scores or scorer(image)
    target_score=float(baseline.get(target_factor,{}).get("score",0))
    if target_factor=="skew_penalty_score": state,msg=refinement_eligibility(target_score)
    elif target_factor=="matra_continuity_score": state,msg=matra_refinement_eligibility(target_score)
    elif target_factor=="zone_integrity_score": state,msg=zone_integrity_refinement_eligibility(target_score)
    else: state,msg=cc_refinement_eligibility(target_score)
    if state!="eligible" and not force: return RefinementOutcome(target_factor,baseline,None,message=msg)
    candidates=generate_candidates(target_factor,image,baseline,force=True)
    if not candidates: return RefinementOutcome(target_factor,baseline,None,[],"No defect-triggered refinement candidate was generated.")
    # Rank every candidate cheaply on the same downscaled baseline, then verify only top two at full resolution.
    small=_downscaled(image); small_base=scorer(small); ranked=[]; summaries=[]
    for c in candidates:
        small_c=_downscaled(c.image)
        assess_candidate(c,small_base,scorer(small_c)); ranked.append(c)
    ranked.sort(key=_candidate_sort_key,reverse=True)
    for c in ranked[2:]: summaries.append(c.summary())
    verified=[]
    for c in ranked[:2]:
        assess_candidate(c,baseline,scorer(c.image)); summaries.append(c.summary())
        if c.safe: verified.append(c)
    if not verified: return RefinementOutcome(target_factor,baseline,None,summaries,"No safe refinement was found for this factor.")
    best=max(verified,key=_candidate_sort_key)
    return RefinementOutcome(target_factor,baseline,best,summaries,"A safe refinement candidate was found.")

def _global_safety(scores: Dict[str, Any], initial_scores: Dict[str, Any]) -> bool:
    try:
        if float(scores["ocr_readiness_score"]) <= float(initial_scores["ocr_readiness_score"]): return False
        if float(scores["resolution_score"]["score"]) != float(initial_scores["resolution_score"]["score"]): return False
        return all(float(scores[k]["score"]) >= float(initial_scores[k]["score"])-MAX_NON_TARGET_DROP for k in FACTOR_KEYS)
    except (KeyError,TypeError,ValueError): return False

def refine_selected_factors(image_bgr: np.ndarray, selected_factors: Iterable[str], baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors) -> RefineAllOutcome:
    image=ensure_bgr(image_bgr); initial=baseline_scores or scorer(image); steps=[]
    selected_set=set(selected_factors)
    legacy_selected=[k for k in _legacy.FACTOR_OPTIMAL_ORDER if k in selected_set and k not in REFINABLE_FACTORS]
    new_selected=[k for k in FACTOR_OPTIMAL_ORDER if k in selected_set and k in REFINABLE_FACTORS]
    if legacy_selected and not new_selected:
        return _legacy.refine_selected_factors(image, legacy_selected, initial, scorer)
    current=image; scores=initial
    for target in FACTOR_OPTIMAL_ORDER:
        if target not in selected_set:
            continue
        repeats=3 if target in REFINABLE_FACTORS else 1
        for _ in range(repeats):
            outcome=evaluate_factor_refinement(current,target,scores,scorer,force=True); c=outcome.best_candidate
            if c is None or c.scores is None:
                break
            if target in REFINABLE_FACTORS and not _global_safety(c.scores,initial):
                break
            if _image_hash(c.image) == _image_hash(current):
                break
            current=c.image; scores=c.scores; steps.append(c)
    msg=f"Found {len(steps)} sequential safe refinement step(s) across selected factors." if steps else "No safe refinement was found for the selected factors."
    return RefineAllOutcome(initial,current,scores,steps,msg)

def refine_all(image_bgr: np.ndarray, baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors) -> RefineAllOutcome:
    image=ensure_bgr(image_bgr); initial=baseline_scores or scorer(image)
    targets=[k for k in REFINABLE_FACTORS if float(initial.get(k,{}).get("score",0)) < 90.0]
    targets.extend(k for k in _legacy.FACTOR_OPTIMAL_ORDER if k not in REFINABLE_FACTORS and float(initial.get(k,{}).get("score",0)) < 80.0)
    return refine_selected_factors(image,targets,initial,scorer)
