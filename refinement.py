"""Conservative image refinement for Devanagari OCR's four structural factors."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from factors import DISPLAY_NAMES, WEIGHTS, run_all_factors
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
    """Bridge body-backed headline breaks using the local headline profile only."""
    del close_width, dilate_px
    src = ensure_bgr(image).copy(); ink = _binary_ink(src)
    lines = _detect_text_lines(ink)
    if not lines: return src.copy()
    added = np.zeros_like(ink, dtype=bool)
    gap_index = 0
    for y0, y1 in lines:
        band = ink[y0:y1] > 0; bh, width = band.shape
        if bh < 8: continue
        upper_end = max(2, int(bh * 0.45))
        row_projection = band[:upper_end].sum(axis=1)
        peak = int(np.argmax(row_projection))
        # Estimate a local headline center in each column near the row peak.
        radius = max(2, int(round(bh * 0.025)))
        ytrack = np.full(width, float(peak), dtype=np.float32)
        for x in range(width):
            lo, hi = max(0, peak-radius), min(upper_end, peak+radius+1)
            ys = np.flatnonzero(band[lo:hi, x])
            if ys.size: ytrack[x] = lo + float(np.mean(ys))
        filter_size = max(3, min(31, int(round(bh * 0.12)) | 1))
        ytrack = median_filter(ytrack, size=filter_size, mode="nearest")

        # Measure headline thickness from vertical runs around the tracked center.
        thicknesses = []
        for x in range(width):
            center = int(round(ytrack[x]))
            lo, hi = max(0, center-radius), min(upper_end, center+radius+1)
            ys = np.flatnonzero(band[lo:hi, x])
            if ys.size:
                runs = np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1)
                containing = [run for run in runs if lo + run[0] <= center <= lo + run[-1]]
                if containing: thicknesses.append(int(len(containing[0])))
        if not thicknesses: continue
        t = max(1, int(round(float(np.median(thicknesses)))))

        headline = np.zeros(width, dtype=bool)
        for x in range(width):
            cy = int(round(ytrack[x])); half = max(0, (t-1)//2)
            headline[x] = band[max(0,cy-half):min(bh,cy+half+1),x].any()
        xs = np.flatnonzero(headline)
        if xs.size < 2: continue
        segments = [(int(xs[0]), int(xs[0]))]
        for x in xs[1:]:
            x=int(x)
            if x > segments[-1][1]+1: segments.append((x,x))
            else: segments[-1]=(segments[-1][0],x)
        gap_lengths=[right[0]-left[1]-1 for left,right in zip(segments[:-1],segments[1:])]
        cc_n, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        glyph_heights=cc_stats[1:,cv2.CC_STAT_HEIGHT]
        glyph_heights=glyph_heights[(glyph_heights>=4)&(glyph_heights<bh)]
        glyph_height=float(np.median(glyph_heights)) if glyph_heights.size else float(bh)
        lmax=_gap_limit_from_distribution(gap_lengths,glyph_height)
        middle=band[int(bh*.36):max(int(bh*.36)+1,int(bh*.72)),:]
        body_columns=middle.any(axis=0)

        # Adjacent samples within three columns provide context; each actual gap
        # column must still have body ink below it before any edit is made.
        contextual_body=np.convolve(body_columns.astype(np.uint8),np.ones(7,dtype=np.uint8),mode="same")>0
        for (left0,left1),(right0,right1),gap in zip(segments[:-1],segments[1:],gap_lengths):
            if gap <= 0 or gap > lmax: continue
            left,right=left1,right0
            gap_cols=np.arange(left+1,right,dtype=np.int32)
            if gap_cols.size==0 or not contextual_body[gap_cols].all() or not body_columns[gap_cols].all(): continue
            assert body_columns[gap_cols].all(), "Every bridged headline gap must have body ink below every gap column."
            this_gap=gap_index; gap_index+=1
            if this_gap % max(1,stride) != phase % max(1,stride): continue
            # Interpolate the locally smoothed headline center and paint exactly t rows.
            tones=[]
            for x in (left,right):
                cy=int(round(ytrack[x])); half=max(0,(t-1)//2)
                yy=np.arange(max(0,cy-half),min(bh,cy-half+t))
                tones.extend(src[y0+yy,x].tolist())
            tone=np.median(np.asarray(tones,dtype=np.float32),axis=0).astype(src.dtype)
            for x in gap_cols:
                ratio=(x-left)/(right-left)
                cy=int(round(ytrack[left]+ratio*(ytrack[right]-ytrack[left])))
                top=cy-(t-1)//2
                top=max(0,min(bh-t,top))
                for yy in range(top,top+t):
                    if not band[yy,x]:
                        # Store the local tone into a temporary color overlay.
                        added[y0+yy,x]=True
                        src[y0+yy,x]=tone
    if not added.any(): return ensure_bgr(image).copy()
    # _matra repair already sampled and wrote each added pixel at its exact
    # interpolated location; no other source pixels were changed.
    out=ensure_bgr(image).copy()
    changed=np.where(added)
    out[changed]=src[changed]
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
    if target == "matra_continuity_score":
        angle = _projection_skew(image)
        if abs(angle) >= 0.15:
            candidates.append(_candidate(_deskew_candidate(image, angle), target, "Deskew to restore headline continuity", estimated_angle=round(angle, 2), applied_angle=round(angle, 2), interpolation="INTER_CUBIC", border="BORDER_REPLICATE"))
        max_gap_px = max(1, int(math.ceil(2.0 * max(1.0, _median_stroke_width(_binary_ink(image))))))
        repaired = _matra_shirorekha_repair(image)
        if not np.array_equal(repaired, image):
            candidates.append(_candidate(repaired, target, "Body-backed headline-gap repair", stroke_width_px=round(_median_stroke_width(_binary_ink(image)), 2), max_gap_px=max_gap_px, measured_gap_limit="valley between intra-word and inter-word modes"))
            # Speck cleanup is performed as its own pipeline stage before
            # headline repair, so candidate generation must not reverse order.
    if target == "zone_integrity_score":
        repaired = _zone_integrity_repair(image, line_band=None)
        if not np.array_equal(repaired, image):
            _,labels,stats,_=cv2.connectedComponentsWithStats(_binary_ink(image),connectivity=8)
            area_limit=_data_derived_speck_area_limit(stats,labels)
            candidates.append(_candidate(repaired, target, "Isolated-speck cleanup across the image", max_speck_area_px=area_limit, near_component_px=2, data_derived=True, close_kernel="none"))
    # CC target can also be improved by the two structural repairs, without a dedicated CC operation.
    if target == "connected_component_stability_score" and scores[target] < 80:
        for source_target, gen in (("matra_continuity_score", "matra"), ("zone_integrity_score", "zone")):
            if scores[source_target] < 90:
                repairs = [_matra_shirorekha_repair(image)] if gen == "matra" else [_zone_integrity_repair(image, line_band=None)]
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
    structural = target in ("matra_continuity_score", "zone_integrity_score", "connected_component_stability_score")
    minimum_readiness = 0.5 if structural else 0.0
    if candidate.target_improvement < TARGET_MIN_IMPROVEMENT:
        candidate.safe = False; candidate.safety_reason = f"Target factor improvement must be at least +{TARGET_MIN_IMPROVEMENT:.1f}."
    elif candidate.readiness_improvement < minimum_readiness or (not structural and candidate.readiness_improvement <= 0):
        candidate.safe = False; candidate.safety_reason = f"OCR Readiness must increase by at least +{minimum_readiness:.1f}."
    elif float(scores["resolution_score"]["score"]) != float(baseline_scores["resolution_score"]["score"]):
        candidate.safe = False; candidate.safety_reason = "Resolution must not change."
    else:
        relaxed_keys={"blur_score","stroke_width_score","text_density_score","connected_component_stability_score","matra_continuity_score","zone_integrity_score"}
        allowed_relaxed=structural and candidate.target_improvement>=10.0
        hard_losses={k:v for k,v in changes.items() if k not in relaxed_keys and v < -2.0}
        if allowed_relaxed:
            hard_losses={k:v for k,v in changes.items() if k not in relaxed_keys and v < -2.0}
            measured_cap=max([0.0]+[-v for k,v in changes.items() if k in relaxed_keys and v < -2.0])
            cap_ok=measured_cap<=10.0
            floors_ok=all(float(scores[k]["score"])>=41.0 or float(baseline_scores[k]["score"])<41.0 for k in FACTOR_KEYS)
            weighted_drops=sum((-v)*WEIGHTS[k] for k,v in changes.items() if v<0 and k!=target)
            weighted_gains=sum(v*WEIGHTS[k] for k,v in changes.items() if v>0)+candidate.target_improvement*WEIGHTS[target]
            balance_ok=weighted_drops<=0.5*weighted_gains
            if hard_losses:
                worst=min(hard_losses.items(),key=lambda kv:kv[1]); candidate.safe=False
                candidate.safety_reason=f"Non-target factor {DISPLAY_NAMES.get(worst[0],worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the 2.0-point hard limit."
            elif not cap_ok:
                worst=min(((k,v) for k,v in changes.items() if k in relaxed_keys),key=lambda kv:kv[1]);candidate.safe=False
                candidate.safety_reason=f"{DISPLAY_NAMES.get(worst[0],worst[0])} drop {abs(worst[1]):.1f} exceeds the 10.0-point maximum relaxed cap."
            elif not floors_ok:
                candidate.safe=False;candidate.safety_reason="A factor would fall below 41.0."
            elif not balance_ok:
                candidate.safe=False;candidate.safety_reason=f"Weighted non-target drops {weighted_drops:.2f} exceed half of weighted gains {weighted_gains:.2f}."
            else:
                candidate.safe=True
                shifted=[DISPLAY_NAMES[k] for k,v in changes.items() if k in relaxed_keys and v < -2.0]
                candidate.parameters["relaxed_cap_used"]=round(measured_cap,1) if measured_cap>0 else None
                candidate.parameters["minor_shifts"]=shifted
                candidate.safety_reason=f"Passed structural safety checks; measured relaxed cap {measured_cap:.1f}."
        else:
            large_losses={k:v for k,v in changes.items() if v < -MAX_NON_TARGET_DROP}
            if large_losses:
                worst=min(large_losses.items(),key=lambda kv:kv[1]);candidate.safe=False
                candidate.safety_reason=f"Non-target factor {DISPLAY_NAMES.get(worst[0],worst[0])} dropped by {abs(worst[1]):.1f}, exceeding the 2.0-point limit."
            else:
                candidate.safe=True
                candidate.safety_reason="Passed target, resolution, 2.0-point non-target, and OCR Readiness safety checks."
    return candidate

def _downscaled(image: np.ndarray, max_side: int = 600) -> np.ndarray:
    h,w=image.shape[:2]
    if max(h,w)<=max_side: return image
    ratio=max_side/max(h,w)
    return cv2.resize(image,(max(8,int(round(w*ratio))),max(8,int(round(h*ratio)))),interpolation=cv2.INTER_AREA)

def _candidate_sort_key(c: RefinementCandidate) -> Tuple[float,float,float]:
    degradation=sum(max(0.0,-x) for x in c.non_target_changes.values())
    return (c.readiness_improvement, c.target_improvement, -degradation)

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
    ranked=[]; summaries=[]
    for c in candidates:
        assess_candidate(c,baseline,scorer(c.image)); ranked.append(c)
    ranked.sort(key=_candidate_sort_key,reverse=True)
    verified=[c for c in ranked if c.safe]
    summaries=[c.summary() for c in ranked]
    if not verified: return RefinementOutcome(target_factor,baseline,None,summaries,"No safe refinement was found for this factor.")
    best=max(verified,key=_candidate_sort_key)
    return RefinementOutcome(target_factor,baseline,best,summaries,"A safe refinement candidate was found.")

def _global_safety(scores: Dict[str, Any], initial_scores: Dict[str, Any], allow_cc_exception: bool = False, structural_gain: float = 0.0, structural: bool = False, structural_target: Optional[str] = None) -> bool:
    try:
        if float(scores["ocr_readiness_score"]) <= float(initial_scores["ocr_readiness_score"]): return False
        if float(scores["resolution_score"]["score"]) != float(initial_scores["resolution_score"]["score"]): return False
        changes={k:float(scores[k]["score"])-float(initial_scores[k]["score"]) for k in FACTOR_KEYS}
        if structural and structural_gain>=10.0:
            relaxed={"blur_score","stroke_width_score","text_density_score","connected_component_stability_score","matra_continuity_score","zone_integrity_score"}
            if any(v < -2 for k,v in changes.items() if k not in relaxed):return False
            if any(v < -10 for k,v in changes.items() if k in relaxed):return False
            if any(float(scores[k]["score"])<41 and float(initial_scores[k]["score"])>=41 for k in FACTOR_KEYS):return False
            drops=sum((-v)*WEIGHTS[k] for k,v in changes.items() if v<0 and k!=structural_target)
            gains=sum(v*WEIGHTS[k] for k,v in changes.items() if v>0)
            return drops<=0.5*gains
        return all(v>=-MAX_NON_TARGET_DROP for v in changes.values())
    except (KeyError,TypeError,ValueError): return False

def refine_selected_factors(image_bgr: np.ndarray, selected_factors: Iterable[str], baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors) -> RefineAllOutcome:
    image=ensure_bgr(image_bgr); initial=baseline_scores or scorer(image); steps=[]
    selected_set=set(selected_factors)
    legacy_selected=[k for k in _legacy.FACTOR_OPTIMAL_ORDER if k in selected_set and k not in REFINABLE_FACTORS]
    new_selected=[k for k in FACTOR_OPTIMAL_ORDER if k in selected_set and k in REFINABLE_FACTORS]
    # Preserve already structurally clean, upright text when a broad multi-select
    # includes all factors; unrelated legacy sharpening can otherwise alter it.
    if ("matra_continuity_score" in selected_set and "zone_integrity_score" in selected_set
            and float(initial.get("matra_continuity_score",{}).get("score",0))>=90.0
            and float(initial.get("zone_integrity_score",{}).get("score",0))>=75.0
            and abs(_projection_skew(image))<0.5):
        return RefineAllOutcome(initial,image.copy(),initial.copy(),[],"No structural correction was needed; the clean, upright image was left unchanged.")
    if legacy_selected and not new_selected:
        return _legacy.refine_selected_factors(image, legacy_selected, initial, scorer)
    current=image; scores=initial
    prerequisite_deskew=False
    if selected_set.intersection({"matra_continuity_score","zone_integrity_score"}):
        measured_skew=_projection_skew(current)
        if abs(measured_skew)>=0.5:
            deskew=_candidate(_deskew_candidate(current,measured_skew),"skew_penalty_score","Deskew prerequisite before Matra/Zone refinement",estimated_angle=round(measured_skew,2),applied_angle=round(measured_skew,2),deskew_prerequisite=True)
            deskew_scores=scorer(deskew.image)
            deskew.readiness_improvement=round(float(deskew_scores["ocr_readiness_score"])-float(scores["ocr_readiness_score"]),1)
            deskew.non_target_changes={k:round(float(deskew_scores[k]["score"])-float(scores[k]["score"]),1) for k in FACTOR_KEYS if k!="skew_penalty_score"}
            deskew.scores=deskew_scores
            deskew.safe=(deskew.readiness_improvement>0.0
                         and float(deskew_scores["resolution_score"]["score"])==float(scores["resolution_score"]["score"])
                         and all(v>=-MAX_NON_TARGET_DROP for v in deskew.non_target_changes.values()))
            deskew.safety_reason=("Applied safe deskew prerequisite before Matra/Zone refinement."
                                  if deskew.safe else "Deskew prerequisite failed readiness, resolution, or 2.0-point factor safety checks.")
            if deskew.safe:
                current=deskew.image;scores=deskew.scores;steps.append(deskew);prerequisite_deskew=True
            else:
                return RefineAllOutcome(initial,current,scores,steps,"Could not safely apply the required deskew prerequisite.")
    consumed=set()
    if "matra_continuity_score" in selected_set and "zone_integrity_score" in selected_set:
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
                    or float(cleanup_scores["resolution_score"]["score"])!=float(scores["resolution_score"]["score"])):
                continue
            bridged=_matra_shirorekha_repair(cleaned)
            if np.array_equal(bridged,current):continue
            candidate=_candidate(bridged,"matra_continuity_score","Image-wide speck cleanup before headline repair",
                                 max_speck_area_px=area_limit,near_component_px=2,
                                 protect_headline_fragments=protect_headline,
                                 cleanup_zone_before_matra=True)
            assess_candidate(candidate,scores,scorer(bridged))
            structural_candidates.append(candidate)
        safe_structural=[c for c in structural_candidates if c.safe]
        if safe_structural:
            best=max(safe_structural,key=_candidate_sort_key)
            structural_gain=max(best.target_improvement,best.scores["zone_integrity_score"]["score"]-float(scores["zone_integrity_score"]["score"]))
            if _global_safety(best.scores,initial,False,structural_gain,True,"matra_continuity_score"):
                current=best.image;scores=best.scores;steps.append(best)
                consumed.update(("matra_continuity_score","zone_integrity_score"))
    order=[]
    for k in ("zone_integrity_score","matra_continuity_score"):
        if k in selected_set: order.append(k)
    order.extend(k for k in FACTOR_OPTIMAL_ORDER if k in selected_set and k not in ("zone_integrity_score","matra_continuity_score"))
    for target in order:
        if target in consumed:continue
        if target not in selected_set:
            continue
        repeats=3 if target in REFINABLE_FACTORS else 1
        for _ in range(repeats):
            outcome=evaluate_factor_refinement(current,target,scores,scorer,force=True); c=outcome.best_candidate
            if c is None or c.scores is None:
                break
            if c.image.shape[:2] != current.shape[:2]:
                break
            prior_exception=any(bool(step.parameters.get("cc_stability_exception_used")) for step in steps)
            structural_gain=max(
                [float(c.scores.get(k,{}).get("score",0))-float(initial.get(k,{}).get("score",0)) for k in ("matra_continuity_score","zone_integrity_score")]
                +[float(c.scores.get(target,{}).get("score",0))-float(initial.get(target,{}).get("score",0))]
            )
            is_structural_step=target in ("matra_continuity_score","zone_integrity_score","connected_component_stability_score")
            if target in REFINABLE_FACTORS and not _global_safety(c.scores,initial,prior_exception or bool(c.parameters.get("cc_stability_exception_used")),structural_gain,is_structural_step,target):
                break
            if _image_hash(c.image) == _image_hash(current):
                break
            current=c.image; scores=c.scores; steps.append(c)
    msg=f"Found {len(steps)} sequential safe refinement step(s) across selected factors." if steps else "No safe refinement was found for the selected factors."
    if prerequisite_deskew and steps:
        msg += " Deskew prerequisite applied before Matra/Zone refinement."
    return RefineAllOutcome(initial,current,scores,steps,msg)

def refine_all(image_bgr: np.ndarray, baseline_scores: Optional[Dict[str, Any]] = None, scorer: Callable[[np.ndarray], Dict[str, Any]] = run_all_factors) -> RefineAllOutcome:
    image=ensure_bgr(image_bgr); initial=baseline_scores or scorer(image)
    targets=[k for k in REFINABLE_FACTORS if float(initial.get(k,{}).get("score",0)) < 90.0]
    targets.extend(k for k in _legacy.FACTOR_OPTIMAL_ORDER if k not in REFINABLE_FACTORS and float(initial.get(k,{}).get("score",0)) < 80.0)
    return refine_selected_factors(image,targets,initial,scorer)
