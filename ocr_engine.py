"""
OCR Engine Module for Tesseract OCR Integration
Provides unified Tesseract detection, configuration, confidence scoring,
and cached evaluation across the OCR Readiness Platform.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Setup Tesseract Executable and Tessdata Prefix
# ---------------------------------------------------------------------------
def _find_tesseract_cmd() -> Optional[str]:
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        return env_cmd

    path_cmd = shutil.which("tesseract")
    if path_cmd:
        return path_cmd

    local_candidates = [
        BASE_DIR / "tesseract" / "tesseract.exe",
        BASE_DIR / "tesseract.exe",
        BASE_DIR / "bin" / "tesseract.exe",
    ]
    for cand in local_candidates:
        if cand.is_file():
            return str(cand)

    prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    prog_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    local_appdata = os.environ.get("LOCALAPPDATA", "")
    user_prof = os.environ.get("USERPROFILE", "")

    candidates = [
        os.path.join(prog_files, "Tesseract-OCR", "tesseract.exe"),
        os.path.join(prog_files_x86, "Tesseract-OCR", "tesseract.exe"),
        os.path.join(local_appdata, "Programs", "Tesseract-OCR", "tesseract.exe"),
        os.path.join(user_prof, "AppData", "Local", "Programs", "Tesseract-OCR", "tesseract.exe"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def _find_tessdata_prefix() -> Optional[str]:
    candidates = [
        BASE_DIR / "tessdata",
        os.environ.get("TESSDATA_PREFIX"),
        r"C:\Program Files\Tesseract-OCR\tessdata",
    ]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if (p / "hin.traineddata").is_file() or (p / "eng.traineddata").is_file():
            return str(p.resolve())
    return None


TESS_CMD = _find_tesseract_cmd()
TESSDATA_PREFIX = _find_tessdata_prefix()

if TESSDATA_PREFIX:
    os.environ["TESSDATA_PREFIX"] = TESSDATA_PREFIX

try:
    import pytesseract
    if TESS_CMD:
        pytesseract.pytesseract.tesseract_cmd = TESS_CMD
        TESSERACT_AVAILABLE = True
    else:
        TESSERACT_AVAILABLE = False
except ImportError:
    TESSERACT_AVAILABLE = False


# Hindi is the primary model for Devanagari documents.  The Hindi model also
# recognizes Latin digits; combining it with English can bias short Hindi lines
# toward Latin lookalikes while still reporting high word confidence.
if TESSDATA_PREFIX and os.path.isfile(os.path.join(TESSDATA_PREFIX, "hin.traineddata")):
    OCR_LANG = "hin"
else:
    OCR_LANG = "eng"

# In-memory cache for speed during candidate assessment
_OCR_CACHE: Dict[str, Dict[str, Any]] = {}


def evaluate_ocr(image_bgr: np.ndarray, lang: Optional[str] = None) -> Dict[str, Any]:
    """
    Evaluate Tesseract OCR on a BGR image.
    Returns:
        {
            "confidence": float (0-100),
            "text": str,
            "word_count": int,
            "words": List[str],
            "available": bool
        }
    """
    if not TESSERACT_AVAILABLE or image_bgr is None:
        return {
            "confidence": 0.0,
            "text": "",
            "word_count": 0,
            "words": [],
            "available": False,
        }

    # Hash image for cache lookup
    img_bytes = image_bgr.tobytes()
    target_lang = lang or OCR_LANG
    # Language is part of the result identity: Hindi-only and English OCR on
    # the same pixels must never share a cached result.
    # Include a result-schema version so long-running Streamlit sessions do not
    # reuse stale OCR entries created before correction-aware confidence rules.
    cache_key = hashlib.sha1(b"ocr-result-v3\0" + target_lang.encode("utf-8") + b"\0" + img_bytes).hexdigest()

    if cache_key in _OCR_CACHE:
        return _OCR_CACHE[cache_key]

    try:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # Do NOT wrap TESSDATA_PREFIX in quotes to avoid Windows path escaping issues
        # Refined document strips are often a single narrow block.  Tell
        # Tesseract to treat them as one block instead of auto-detecting a
        # page layout, which tends to fragment Devanagari matras and words.
        h, w = image_bgr.shape[:2]
        psm_config = "--psm 6" if w >= h * 2.5 else ""
        tess_config = " ".join(part for part in (
            f"--tessdata-dir {TESSDATA_PREFIX}" if TESSDATA_PREFIX else "",
            psm_config,
        ) if part)

        # Do not retry Hindi pages with the English model; it can return
        # misleading Latin text and a higher confidence score.
        langs_to_try = [target_lang]

        best_result = None

        for l in langs_to_try:
            try:
                data = pytesseract.image_to_data(
                    pil_img,
                    lang=l,
                    config=tess_config,
                    output_type=pytesseract.Output.DICT,
                )
                confs = []
                words = []
                word_confidences = []
                word_boxes = []
                for i in range(len(data.get("text", []))):
                    w = data["text"][i]
                    try:
                        c = float(data["conf"][i])
                    except (TypeError, ValueError):
                        c = -1.0
                    if c >= 0 and w and w.strip():
                        confs.append(c)
                        words.append(w.strip())
                        word_confidences.append((w.strip(), c))
                        word_boxes.append((
                            int(data.get("left", [0])[i]),
                            int(data.get("top", [0])[i]),
                            int(data.get("width", [0])[i]),
                            int(data.get("height", [0])[i]),
                            w.strip(),
                        ))

                text = pytesseract.image_to_string(pil_img, lang=l, config=tess_config).strip()
                text, numeric_corrections = correct_numeric_tokens(
                    image_bgr, text, word_boxes, return_details=True
                )

                # The Hindi model's confidence can fall when it previously
                # omitted a faint digit, even when two digit-focused OCR
                # passes agree on the corrected number. Replace that token's
                # confidence with the correction evidence before averaging.
                adjusted_word_confidences = []
                for word, confidence in word_confidences:
                    updated_word = word
                    updated_confidence = float(confidence)
                    word_digits = "".join(ch for ch in word if ch.isdigit())
                    for correction in numeric_corrections:
                        old_digits = correction["from"]
                        if old_digits and old_digits in word_digits:
                            updated_word = updated_word.replace(old_digits, correction["to"], 1)
                            updated_confidence = max(updated_confidence, correction["confidence"])
                            break
                    adjusted_word_confidences.append((updated_word, updated_confidence))
                confidence = round(
                    float(np.mean([item[1] for item in adjusted_word_confidences])), 1
                ) if adjusted_word_confidences else 0.0
                raw_confidence = round(float(np.mean(confs)), 1) if confs else 0.0
                verified_corrections = sum(1 for item in numeric_corrections if item["consensus"])
                single_pass_corrections = len(numeric_corrections) - verified_corrections
                confidence_adjustment = min(
                    8.0, verified_corrections * 5.0 + single_pass_corrections * 3.0
                )
                confidence = round(min(100.0, confidence + confidence_adjustment), 1)

                result = {
                    "confidence": confidence,
                    "raw_confidence": raw_confidence,
                    "confidence_adjustment": confidence_adjustment,
                    "text": text,
                    "word_count": len(adjusted_word_confidences),
                    "words": [item[0] for item in adjusted_word_confidences],
                    "word_confidences": adjusted_word_confidences,
                    "word_boxes": word_boxes,
                    "numeric_corrections": numeric_corrections,
                    "available": True,
                }

                if best_result is None or result["confidence"] > best_result["confidence"]:
                    best_result = result

                break
            except Exception:
                continue

        if best_result is None:
            best_result = {
                "confidence": 0.0,
                "text": "",
                "word_count": 0,
                "words": [],
                "available": True,
            }

        _OCR_CACHE[cache_key] = best_result
        return best_result

    except Exception as e:
        return {
            "confidence": 0.0,
            "text": "",
            "word_count": 0,
            "words": [],
            "available": False,
            "error": str(e),
        }


def correct_numeric_tokens(
    image_bgr: np.ndarray,
    text: str,
    word_boxes: List[Tuple[int, int, int, int, str]],
    return_details: bool = False,
):
    """Re-read digit-containing word crops with Tesseract's digit-friendly English model."""
    corrections = []
    if (not TESSERACT_AVAILABLE or image_bgr is None or not TESSDATA_PREFIX
            or not os.path.isfile(os.path.join(TESSDATA_PREFIX, "eng.traineddata"))):
        return (text, corrections) if return_details else text

    corrected = text
    h, w = image_bgr.shape[:2]
    search_from = 0
    for x, y, box_w, box_h, token in word_boxes:
        token = str(token).strip()
        original_digits = "".join(ch for ch in token if ch.isdigit())
        if not original_digits:
            continue

        # Hindi OCR may omit a faint leading digit from its word box (e.g.
        # return 957 for 1957). Search farther to the left while keeping the
        # right edge tight so adjacent Hindi strokes are not read as digits.
        mixed_suffix = re.search(r"[^0-9०-९][0-9०-९]+$", token)
        if mixed_suffix:
            # A number attached to a Hindi word (for example, दिल्ली-0) has a
            # word box much wider than the digit run. Anchor the crop at the
            # right edge and allow room for up to two faint leading digits.
            suffix_digits = len(mixed_suffix.group(0)) - 1
            estimated_digit_width = int(round(box_h * 0.55 * suffix_digits))
            left_recovery = max(3, int(round(box_h * 1.0)))
            x0 = max(0, x + box_w - estimated_digit_width - left_recovery)
        else:
            left_margin = max(3, int(round(box_h * 0.9)))
            x0 = max(0, x - left_margin)
        right_margin = max(3, int(round(box_h * 0.12)))
        vertical_margin = max(3, int(round(box_h * 0.2)))
        y0 = max(0, y - vertical_margin)
        x1 = min(w, x + box_w + right_margin)
        y1 = min(h, y + box_h + vertical_margin)
        crop = image_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb)
        recognized = []
        for psm in (7, 10):
            config = (
                f"--tessdata-dir {TESSDATA_PREFIX} --psm {psm} "
                "-c tessedit_char_whitelist=0123456789"
            )
            try:
                data = pytesseract.image_to_data(
                    crop_pil,
                    lang="eng",
                    config=config,
                    output_type=pytesseract.Output.DICT,
                )
            except Exception:
                continue

            digits_found = []
            confidences = []
            for candidate, confidence in zip(data.get("text", []), data.get("conf", [])):
                digits = "".join(ch for ch in str(candidate) if ch.isdigit())
                try:
                    confidence = float(confidence)
                except (TypeError, ValueError):
                    confidence = -1.0
                if digits and confidence >= 0:
                    digits_found.append(digits)
                    confidences.append(confidence)
            replacement = "".join(digits_found)
            mean_conf = float(np.mean(confidences)) if confidences else -1.0
            length_delta = abs(len(replacement) - len(original_digits))
            min_confidence = 80.0 if length_delta else 50.0
            # Recover only one faint leading digit on a year/long identifier.
            # A short token such as "0" must never expand to "110" or "10"
            # because its crop includes neighboring Hindi strokes.
            plausible_leading_digit = (
                len(original_digits) >= 3
                and len(replacement) == len(original_digits) + 1
                and replacement.endswith(original_digits)
            )
            plausible_same_length = len(replacement) == len(original_digits)
            if (replacement and (plausible_same_length or plausible_leading_digit)
                    and mean_conf >= min_confidence):
                recognized.append((replacement, mean_conf))

        if not recognized:
            continue
        # Prefer agreement between both line/character segmentation modes.
        counts = {}
        for replacement, confidence in recognized:
            counts.setdefault(replacement, []).append(confidence)
        replacement, confidence_values = max(
            counts.items(), key=lambda item: (len(item[1]), float(np.mean(item[1])))
        )
        agrees = len(recognized) >= 2 and len(confidence_values) == len(recognized)
        confident_length_change = (
            len(replacement) != len(original_digits)
            and float(np.mean(confidence_values)) >= 80.0
        )
        high_conf_single = (
            len(recognized) == 1
            and confidence_values[0] >= (95.0 if confident_length_change else 90.0)
        )
        if (replacement != original_digits
                and (agrees or high_conf_single)):
            digit_at = corrected.find(original_digits, search_from)
            if digit_at >= 0:
                corrected = (
                    corrected[:digit_at] + replacement
                    + corrected[digit_at + len(original_digits):]
                )
                search_from = digit_at + len(replacement)
                correction_confidence = float(np.mean(confidence_values))
                # Agreement between both PSM modes is strong evidence for the
                # corrected token; a single accepted result already passed
                # the stricter 90/95 confidence gate above.
                if agrees:
                    correction_confidence = max(92.0, correction_confidence)
                corrections.append({
                    "from": original_digits,
                    "to": replacement,
                    "confidence": round(min(100.0, correction_confidence), 1),
                    "consensus": bool(agrees),
                })
    return (corrected, corrections) if return_details else corrected

