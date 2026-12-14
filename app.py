"""
OCR Readiness Evaluation Platform
SNLP Department — Team: Yash (Lead), Vivek, Mansi, Krish, Tanusha
Run: streamlit run app.py
"""

import sys, os, re, unicodedata, difflib, html
import copy
import hashlib
import io
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
import cv2

from factors import run_all_factors, generate_recommendations, DISPLAY_NAMES, WEIGHTS, text_density_score, resolution_score
from factor_info import FACTOR_INFO
from storage import save_result, load_results, compute_correlations
from report import generate_pdf_report, generate_batch_pdf_report
from descriptions import get_factor_description
from short_descriptions import get_short_description
from api_integration import call_all_team_apis, get_current_urls
from config_manager import load_config, save_config, build_urls

from ocr_engine import (
    evaluate_ocr,
    TESSERACT_AVAILABLE,
    TESS_CMD as ENGINE_TESS_CMD,
    TESSDATA_PREFIX as ENGINE_TESSDATA_PREFIX,
    OCR_LANG as ENGINE_OCR_LANG,
)
from refinement import (
    ensure_bgr,
    FACTOR_KEYS,
    FACTOR_KEYS as REFINEMENT_FACTOR_KEYS,
    REFINEMENT_INFO,
    RefinementCandidate,
    assess_candidate,
    bgr_to_rgb,
    evaluate_factor_refinement,
    refine_selected_factors,
    refine_all,
    run_all_factors as refinement_local_scorer,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _refined_output_filename(original_name):
    """Return the requested <original stem>_refined.png name safely."""
    stem = os.path.splitext(os.path.basename(str(original_name or "image")))[0]
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
    return f"{stem or 'image'}_refined.png"


def _save_refined_download(image_bytes, output_filename):
    """Save a clicked refinement download inside the project directory."""
    output_dir = os.path.join(BASE_DIR, "refined images")
    os.makedirs(output_dir, exist_ok=True)
    safe_filename = os.path.basename(output_filename)
    output_path = os.path.join(output_dir, safe_filename)
    with open(output_path, "wb") as output_file:
        output_file.write(image_bytes)
    st.toast(f"Saved project copy: refined images/{safe_filename}", icon="✅")


def _normalize_ocr_text(text):
    """Normalize line wrapping and Unicode so equal transcripts compare equal."""
    normalized = unicodedata.normalize("NFC", str(text or ""))
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", normalized).strip()


def _highlight_ocr_changes(before_ocr, after_ocr):
    """Render changed words with confidence-based green/yellow status."""
    before_text = str((before_ocr or {}).get("text", "") or "")
    after_text = str((after_ocr or {}).get("text", "") or "")
    if _normalize_ocr_text(before_text) == _normalize_ocr_text(after_text):
        return html.escape(str(after_text or "")), False, []

    before_words = re.findall(r"\S+", str(before_text or ""))
    after_text = str(after_text or "")
    after_matches = list(re.finditer(r"\S+", after_text))
    after_words = [match.group(0) for match in after_matches]
    matcher = difflib.SequenceMatcher(None, before_words, after_words, autojunk=False)
    word_conf = lambda ocr: [
        float(item[1]) for item in (ocr or {}).get("word_confidences", [])
        if isinstance(item, (tuple, list)) and len(item) >= 2
    ]
    before_conf = word_conf(before_ocr)
    after_conf = word_conf(after_ocr)
    changed_after = {}
    removed_words = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            old_scores = before_conf[i1:i2]
            new_scores = after_conf[j1:j2]
            old_mean = sum(old_scores) / len(old_scores) if old_scores else None
            new_mean = sum(new_scores) / len(new_scores) if new_scores else None
            likely_improved = (
                new_mean is not None
                and ((old_mean is not None and new_mean > old_mean)
                     or (old_mean is None and new_mean >= 85.0))
            )
            color = "#bbf7d0" if likely_improved else "#fde68a"
            for index in range(j1, j2):
                changed_after[index] = color
        if tag in ("delete", "replace"):
            removed_words.extend(before_words[i1:i2])

    parts = []
    cursor = 0
    for index, match in enumerate(after_matches):
        parts.append(html.escape(after_text[cursor:match.start()]))
        token = html.escape(match.group(0))
        if index in changed_after:
            token = (
                f'<mark style="background:{changed_after[index]};color:#111827;'
                'border-radius:3px;padding:1px 2px;">' + token + '</mark>'
            )
        parts.append(token)
        cursor = match.end()
    parts.append(html.escape(after_text[cursor:]))
    return "".join(parts), True, removed_words

import shutil

try:
    import pytesseract

    def _find_tesseract_cmd():
        # 1. Check environment variable
        env_cmd = os.environ.get("TESSERACT_CMD")
        if env_cmd and os.path.isfile(env_cmd):
            return env_cmd
        
        # 2. Check system PATH
        path_cmd = shutil.which("tesseract")
        if path_cmd:
            return path_cmd

        # 3. Check project-relative paths
        local_candidates = [
            os.path.join(BASE_DIR, "tesseract", "tesseract.exe"),
            os.path.join(BASE_DIR, "tesseract.exe"),
            os.path.join(BASE_DIR, "bin", "tesseract.exe"),
        ]
        for cand in local_candidates:
            if os.path.isfile(cand):
                return cand

        # 4. Check common Windows, Linux, and macOS locations
        user_profile = os.environ.get("USERPROFILE", "")
        local_appdata = os.environ.get("LOCALAPPDATA", "")
        program_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        program_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")

        candidates = [
            os.path.join(program_files, "Tesseract-OCR", "tesseract.exe"),
            os.path.join(program_files_x86, "Tesseract-OCR", "tesseract.exe"),
            os.path.join(local_appdata, "Programs", "Tesseract-OCR", "tesseract.exe"),
            os.path.join(user_profile, "AppData", "Local", "Programs", "Tesseract-OCR", "tesseract.exe"),
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            "/usr/bin/tesseract",
            "/usr/local/bin/tesseract",
            "/opt/homebrew/bin/tesseract",
        ]
        for candidate in candidates:
            if candidate and os.path.isfile(candidate):
                return candidate
        return None

    def _find_tessdata_prefix():
        candidates = [
            # Check local project tessdata directory first
            os.path.join(BASE_DIR, "tessdata"),
            os.environ.get("TESSDATA_PREFIX"),
            r"C:\Program Files\Tesseract-OCR\tessdata",
            r"C:\Program Files\Tesseract-OCR",
            r"C:\Program Files (x86)\Tesseract-OCR\tessdata",
            r"C:\Program Files (x86)\Tesseract-OCR",
            "/usr/share/tesseract-ocr/4.00/tessdata",
            "/usr/share/tesseract-ocr/5/tessdata",
            "/opt/homebrew/share/tessdata",
        ]
        for candidate in candidates:
            if not candidate or not os.path.exists(candidate):
                continue
            normalized = os.path.normpath(candidate)
            if os.path.isfile(os.path.join(normalized, "hin.traineddata")):
                return normalized
            if os.path.isfile(os.path.join(normalized, "tessdata", "hin.traineddata")):
                return os.path.join(normalized, "tessdata")

        # Secondary fallback: search for eng.traineddata
        for candidate in candidates:
            if not candidate or not os.path.exists(candidate):
                continue
            normalized = os.path.normpath(candidate)
            if os.path.isfile(os.path.join(normalized, "eng.traineddata")):
                return normalized
            if os.path.isfile(os.path.join(normalized, "tessdata", "eng.traineddata")):
                return os.path.join(normalized, "tessdata")
        return None

    tesseract_cmd = _find_tesseract_cmd()
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        TESSERACT_OK = True
    else:
        TESSERACT_OK = False

    TESSDATA_PREFIX = _find_tessdata_prefix()
    if TESSDATA_PREFIX:
        os.environ["TESSDATA_PREFIX"] = TESSDATA_PREFIX
        # Prefer Hindi recognition for Devanagari documents. Hindi traineddata
        # handles Latin digits while avoiding bilingual script confusion.
        if os.path.isfile(os.path.join(TESSDATA_PREFIX, "hin.traineddata")) and os.path.isfile(os.path.join(TESSDATA_PREFIX, "eng.traineddata")):
            OCR_LANG = "hin"
        elif os.path.isfile(os.path.join(TESSDATA_PREFIX, "hin.traineddata")):
            OCR_LANG = "hin"
        else:
            OCR_LANG = "eng"
    else:
        OCR_LANG = "eng"
except ImportError:
    TESSERACT_OK = False
    OCR_LANG = "eng"
    TESSDATA_PREFIX = None

# Use the shared engine's resolved executable/model paths so the UI OCR path
# cannot disagree with the OCR engine used by refinement and scoring.
if TESSERACT_AVAILABLE and ENGINE_TESS_CMD:
    TESSERACT_OK = True
    pytesseract.pytesseract.tesseract_cmd = ENGINE_TESS_CMD
    TESSDATA_PREFIX = ENGINE_TESSDATA_PREFIX
    OCR_LANG = ENGINE_OCR_LANG

try:
    from streamlit_cropper import st_cropper
    CROPPER_OK = True
except ImportError:
    CROPPER_OK = False

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="OCR Readiness Platform",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}

[data-testid="stSidebar"]{background:linear-gradient(180deg,#1A2B4A 0%,#0F1E36 100%);}
[data-testid="stSidebar"] *{color:#E8EDF5 !important;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:#00C4B4 !important;}

.top-banner{background:linear-gradient(90deg,#1A2B4A 0%,#0F3460 50%,#00C4B4 100%);
    padding:18px 24px;border-radius:12px;margin-bottom:20px;color:white;}
.top-banner h1{font-family:'Space Grotesk',sans-serif;font-size:24px;font-weight:700;margin:0;color:white !important;}
.top-banner p{font-size:13px;color:rgba(255,255,255,0.7);margin:4px 0 0 0;}

.metric-card{background:white;border-radius:12px;padding:16px;
    box-shadow:0 2px 8px rgba(0,0,0,0.07);border-top:3px solid #00C4B4;
    text-align:center;margin-bottom:8px;position:relative;}
.metric-card .label{font-size:13px;font-weight:700;color:#374151;
    text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;}
.metric-card .value{font-size:28px;font-weight:700;
    font-family:'Space Grotesk',sans-serif;}
.metric-card .badge{display:inline-block;padding:3px 12px;border-radius:20px;
    font-size:13px;font-weight:600;margin-top:4px;}
.badge-excellent{background:#D1FAE5;color:#065F46;}
.badge-good{background:#DBEAFE;color:#1E40AF;}
.badge-average{background:#FEF3C7;color:#92400E;}
.badge-poor{background:#FEE2E2;color:#991B1B;}
.badge-error{background:#F3F4F6;color:#6B7280;}
.metric-card .short-desc{font-size:13px;color:#4B5563;margin-top:7px;
    font-style:italic;font-weight:500;line-height:1.4;}
.metric-card .weight-src{font-size:11px;color:#9CA3AF;margin-top:5px;}

/* ── Pure CSS toggle — no JS/rerun needed ── */
.toggle-check{display:none;}
.toggle-arrow{
    display:block;margin:10px auto 0 auto;
    width:28px;height:28px;line-height:28px;text-align:center;
    background:#F3F4F6;border-radius:50%;cursor:pointer;
    font-size:14px;color:#6B7280;user-select:none;
    transition:background 0.2s,transform 0.2s;}
.toggle-arrow:hover{background:#E5E7EB;color:#374151;}
.card-info-panel{
    display:none;
    background:#EFF6FF;border-left:3px solid #3B82F6;
    border-radius:8px;padding:10px 12px;margin-top:10px;
    text-align:left;font-size:11px;color:#1E3A5F;line-height:1.7;
    overflow:hidden;word-wrap:break-word;word-break:break-word;
    white-space:normal;max-width:100%;box-sizing:border-box;}
.card-info-panel .info-title{font-weight:700;font-size:12px;
    color:#1A2B4A;margin-bottom:6px;}
.card-info-panel .info-row{margin-bottom:5px;word-wrap:break-word;
    overflow-wrap:break-word;white-space:normal;}
.card-info-panel .info-label{font-weight:600;color:#3B82F6;}
/* When checkbox is checked: show panel and rotate arrow */
.toggle-check:checked ~ .card-info-panel{display:block;}
.toggle-check:checked ~ .toggle-arrow{
    background:#DBEAFE;color:#1D4ED8;transform:rotate(180deg);}

.score-ring-wrap{display:flex;flex-direction:column;align-items:center;
    justify-content:center;padding:20px;
    background:linear-gradient(135deg,#1A2B4A,#0F3460);
    border-radius:16px;color:white;height:100%;}
.score-ring-label{font-size:12px;font-weight:600;letter-spacing:0.1em;
    text-transform:uppercase;color:#00C4B4;margin-bottom:4px;}
.score-ring-number{font-size:52px;font-weight:700;
    font-family:'Space Grotesk',sans-serif;line-height:1;}
.score-ring-status{font-size:16px;font-weight:500;color:#A8B8D0;margin-top:4px;}

.rec-box{background:#F0FDF4;border-left:4px solid #10B981;
    padding:10px 14px;border-radius:0 8px 8px 0;
    margin-bottom:8px;font-size:14px;color:#1F2937;}
.rec-box.warn{background:#FFFBEB;border-left-color:#F59E0B;}

.info-card{background:#F9FAFB;border:1px solid #E5E7EB;
    border-radius:10px;padding:16px;margin-bottom:12px;}
.info-card h4{color:#1A2B4A;margin:0 0 8px 0;
    font-family:'Space Grotesk',sans-serif;}
.owner-tag{display:inline-block;background:#EFF6FF;color:#1D4ED8;
    font-size:11px;font-weight:600;padding:2px 8px;
    border-radius:20px;margin-bottom:8px;}

.api-row{padding:6px 12px;border-radius:6px;margin-bottom:4px;font-size:12px;font-weight:500;}
.api-yash{background:#D1FAE5;color:#065F46;}
.api-mansi{background:#EDE9FE;color:#5B21B6;}
.api-krish{background:#DBEAFE;color:#1E40AF;}
.api-vivek{background:#FFEDD5;color:#9A3412;}
.api-tanusha{background:#FCE7F3;color:#9D174D;}
.api-local{background:#F3F4F6;color:#374151;}

.desc-box{background:#F8FAFC;border-left:3px solid #00C4B4;
    padding:12px 16px;border-radius:0 8px 8px 0;
    font-size:13px;color:#374151;line-height:1.6;margin-top:8px;}

.clear-btn{text-align:right;margin-bottom:8px;}

/* Prevent screen dimming during execution, reruns, and cropping */
[data-test-script-state="running"] .main,
[data-test-script-state="running"] [data-testid="stAppViewContainer"],
[data-test-script-state="running"] [data-testid="stMainBlockContainer"],
[data-test-script-state="running"] .block-container,
.stApp[data-test-script-state="running"],
.stApp[data-test-script-state="running"] > header,
.stApp[data-test-script-state="running"] .main {
    opacity: 1 !important;
    filter: none !important;
    transition: none !important;
}

/* Lighten Cropper.js modal dimming so the document remains clear and visible while adjusting the crop box */
.cropper-modal {
    opacity: 0.25 !important;
    background-color: #000 !important;
}

/* Fullscreen dataframe must fill entire screen height and scroll */
:fullscreen div[data-testid="stDataFrame"],
:fullscreen div[data-testid="stDataFrame"] > div,
:fullscreen [data-testid="stDataFrame"] {
    height: 100vh !important;
    max-height: 100vh !important;
}
</style>
""", unsafe_allow_html=True)

# ── Helpers ──────────────────────────────────────────────────────────────────
def pil_to_bgr(img):
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

def score_color(s):
    if s >= 81: return "#10B981"
    if s >= 61: return "#3B82F6"
    if s >= 41: return "#F59E0B"
    return "#EF4444"

def detect_language_stats(text: str) -> dict:
    """
    Auto-detects if the text is Hindi, English, or mixed,
    and returns character breakdown percentages.
    """
    if not text or not text.strip():
        return {
            "detected_lang": "None Detected",
            "hindi_pct": 0.0,
            "english_pct": 0.0,
            "other_pct": 0.0,
            "hindi_count": 0,
            "english_count": 0,
            "other_count": 0,
            "total_letters": 0
        }

    hindi_count = 0
    english_count = 0
    other_count = 0

    for ch in text:
        if '\u0900' <= ch <= '\u097F':
            hindi_count += 1
        elif ('a' <= ch <= 'z') or ('A' <= ch <= 'Z'):
            english_count += 1
        elif not ch.isspace():
            other_count += 1

    total_letters = hindi_count + english_count
    if total_letters > 0:
        h_pct = round((hindi_count / total_letters) * 100, 1)
        e_pct = round((english_count / total_letters) * 100, 1)
    else:
        h_pct = 0.0
        e_pct = 0.0

    if h_pct >= 75.0:
        detected = "Hindi (हिन्दी) 🇮🇳"
    elif e_pct >= 75.0:
        detected = "English 🇬🇧"
    elif h_pct > 0 and e_pct > 0:
        detected = "Mixed (Hindi & English) 🌐"
    elif other_count > 0:
        detected = "Symbols / Numeric 🔣"
    else:
        detected = "Unknown"

    return {
        "detected_lang": detected,
        "hindi_pct": h_pct,
        "english_pct": e_pct,
        "hindi_count": hindi_count,
        "english_count": english_count,
        "other_count": other_count,
        "total_letters": total_letters
    }

def generate_word_confidence_html(word_details: list) -> str:
    """
    Generates HTML with color-coded word tags based on Tesseract confidence score.
    Green = high (>=80%), Yellow = medium (50-79%), Red = low (<50%).
    """
    if not word_details:
        return "<div style='padding:20px; text-align:center; color:#6B7280; font-style:italic;'>No word confidence data available.</div>"

    html_parts = []
    current_line = -1

    import html
    for item in word_details:
        w = item["word"].strip()
        if not w:
            continue
        c = item["conf"]
        line = item.get("line", 0)

        if current_line != -1 and line != current_line:
            html_parts.append("<br style='margin-bottom: 6px;' />")

        current_line = line

        if c >= 80:
            bg, fg, border = "#D1FAE5", "#065F46", "#A7F3D0"  # Green
        elif c >= 50:
            bg, fg, border = "#FEF3C7", "#92400E", "#FDE68A"  # Yellow
        else:
            bg, fg, border = "#FEE2E2", "#991B1B", "#FCA5A5"  # Red

        escaped_w = html.escape(w)
        span = (
            f'<span style="background-color:{bg}; color:{fg}; border:1px solid {border}; '
            f'padding:3px 8px; border-radius:6px; font-weight:600; font-family:sans-serif; '
            f'font-size:14px; margin:2px 3px; display:inline-block; transition:all 0.15s ease-in-out;" '
            f'title="Word: &quot;{escaped_w}&quot; | Confidence: {c:.1f}%">{escaped_w}'
            f'<sup style="font-size:9px; margin-left:3px; opacity:0.8;">{int(c)}%</sup></span>'
        )
        html_parts.append(span)

    return (
        '<div style="background:#F9FAFB; border:1px solid #E5E7EB; border-radius:10px; '
        'padding:16px; max-height:420px; overflow-y:auto; line-height:2.4;">'
        + "".join(html_parts) +
        '</div>'
    )

def generate_ocr_error_heatmap(bgr_img: np.ndarray, word_details: list) -> np.ndarray:
    """
    Overlays bounding boxes and a smooth jet error heatmap on the document image
    highlighting regions where Tesseract had low confidence (<50%).
    """
    img_out = bgr_img.copy()
    h_img, w_img = img_out.shape[:2]

    heatmap_mask = np.zeros((h_img, w_img), dtype=np.float32)
    has_low_conf = False

    for item in word_details:
        w = item["word"].strip()
        if not w:
            continue
        c = item["conf"]
        x, y, w_box, h_box = item["box"]

        x, y = max(0, x), max(0, y)
        w_box, h_box = max(1, w_box), max(1, h_box)
        x2, y2 = min(w_img, x + w_box), min(h_img, y + h_box)

        if c < 50:
            intensity = (50.0 - c) / 50.0
            heatmap_mask[y:y2, x:x2] = np.maximum(heatmap_mask[y:y2, x:x2], intensity)
            has_low_conf = True
            cv2.rectangle(img_out, (x, y), (x2, y2), (0, 0, 235), 2)
        elif c < 80:
            cv2.rectangle(img_out, (x, y), (x2, y2), (0, 180, 255), 1)
        else:
            cv2.rectangle(img_out, (x, y), (x2, y2), (0, 180, 0), 1)

    if has_low_conf:
        ksize = max(15, (min(h_img, w_img) // 25) | 1)
        blurred_mask = cv2.GaussianBlur(heatmap_mask, (ksize, ksize), 0)
        mask_uint8 = np.clip(blurred_mask * 255, 0, 255).astype(np.uint8)
        color_heatmap = cv2.applyColorMap(mask_uint8, cv2.COLORMAP_JET)

        alpha_channel = blurred_mask[:, :, np.newaxis] * 0.45
        img_out = (img_out * (1.0 - alpha_channel) + color_heatmap * alpha_channel).astype(np.uint8)

    return img_out



def run_tesseract(img):
    empty_stats = detect_language_stats("")
    if not TESSERACT_OK:
        return None, "", [], None, empty_stats
    bgr_img = pil_to_bgr(img)
    result = evaluate_ocr(bgr_img, lang=OCR_LANG)
    if not result.get("available"):
        return None, "", [], None, empty_stats

    # Keep the Results card, refinement preview, safety checks, and text output
    # on one OCR configuration and one mean-word-confidence calculation.
    confidence = result.get("confidence", 0.0)
    text = result.get("text", "") or ""
    word_confidences = result.get("word_confidences", [])
    word_boxes = result.get("word_boxes", [])
    word_details = []
    for index, (x, y, box_w, box_h, word) in enumerate(word_boxes):
        conf = 0.0
        if index < len(word_confidences):
            try:
                conf = float(word_confidences[index][1])
            except (TypeError, ValueError, IndexError):
                pass
        word_details.append({
            "word": word,
            "conf": conf,
            "box": (x, y, box_w, box_h),
            "block": 0,
            "line": 0,
        })

    lang_stats = detect_language_stats(text)
    heatmap_img = generate_ocr_error_heatmap(bgr_img, word_details)
    return confidence, text, word_details, heatmap_img, lang_stats


def make_radar(factor_results):
    keys   = list(DISPLAY_NAMES.keys())
    labels = [DISPLAY_NAMES[k] for k in keys]
    scores = [factor_results.get(k,{}).get("score",0) for k in keys]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=scores+[scores[0]], theta=labels+[labels[0]],
        fill="toself", fillcolor="rgba(0,196,180,0.15)",
        line=dict(color="#00C4B4",width=2), name="Your Image",
        marker=dict(color="#1A2B4A",size=7),
    ))
    fig.add_trace(go.Scatterpolar(
        r=[70]*len(labels)+[70], theta=labels+[labels[0]],
        fill="none",
        line=dict(color="rgba(245,158,11,0.5)",width=1.5,dash="dot"),
        name="Good threshold (70)",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#F9FAFB",
            radialaxis=dict(range=[0,100],tickfont=dict(size=9),
                gridcolor="#E5E7EB",linecolor="#D1D5DB"),
            angularaxis=dict(tickfont=dict(size=11,color="#374151"),
                linecolor="#E5E7EB"),
        ),
        showlegend=True,
        legend=dict(orientation="h",y=-0.15,font=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20,b=20,l=40,r=40),
        height=430,
    )
    return fig

# ── Refinement state and helpers ─────────────────────────────────────────────
# Refinement never changes factor formulas. It only supplies a new active image
# to the existing analysis pipeline and keeps every prior analysis reversible.
_REFINEMENT_DEFAULTS = {
    "refinement_source_signature": "",
    "refinement_preview_open": False,
    "refinement_preview_kind": "",
    "refinement_candidate_img": None,
    "refinement_candidate_results": {},
    "refinement_candidate_api_status": {},
    "refinement_baseline_img": None,
    "refinement_baseline_results": {},
    "refinement_factor": "",
    "refinement_method": "",
    "refinement_parameters": {},
    "refinement_candidate_safety": "",
    "refinement_selected_factors": [],
    "refinement_failed_factors": [],
    "refinement_factor_results": [],
    "refinement_candidate_evaluated": [],
    "refinement_history": [],
    "refinement_apply_count": 0,
    "refinement_last_applied": False,
    "refinement_info_factor": "",
    "refinement_feedback": "",
    "refinement_all_steps": [],
    "refinement_request": "",
    "show_active_crop": False,
    "active_crop_feedback": "",
}


def _pil_signature(image):
    """Cheap stable signature used to detect a genuinely new crop/source image."""
    if image is None:
        return ""
    preview = image.convert("RGB").copy()
    preview.thumbnail((128, 128))
    payload = f"{image.size}:{preview.size}:".encode() + preview.tobytes()
    return hashlib.sha1(payload).hexdigest()


def _clear_refinement_preview():
    st.session_state.refinement_preview_open = False
    st.session_state.refinement_preview_kind = ""
    st.session_state.refinement_candidate_img = None
    st.session_state.refinement_candidate_results = {}
    st.session_state.refinement_candidate_api_status = {}
    st.session_state.refinement_baseline_img = None
    st.session_state.refinement_baseline_results = {}
    st.session_state.refinement_factor = ""
    st.session_state.refinement_method = ""
    st.session_state.refinement_parameters = {}
    st.session_state.refinement_candidate_safety = ""
    st.session_state.refinement_selected_factors = []
    st.session_state.refinement_failed_factors = []
    st.session_state.refinement_factor_results = []
    st.session_state.refinement_candidate_evaluated = []
    st.session_state.refinement_all_steps = []


def _reset_refinement_state():
    for key, value in _REFINEMENT_DEFAULTS.items():
        st.session_state[key] = copy.deepcopy(value)
    st.session_state.pop("studio_multiselect", None)
    st.session_state.pop("selected_factor_keys_state", None)


def _copy_analysis_snapshot():
    image = st.session_state.get("analysis_img")
    heatmap = st.session_state.get("ocr_heatmap_img")
    return {
        "analysis_img": image.copy() if image is not None else None,
        "final_results": copy.deepcopy(st.session_state.get("final_results", {})),
        "api_status": copy.deepcopy(st.session_state.get("api_status", {})),
        "ocr_conf": st.session_state.get("ocr_conf"),
        "ocr_text": st.session_state.get("ocr_text", ""),
        "ocr_word_details": copy.deepcopy(st.session_state.get("ocr_word_details", [])),
        "ocr_heatmap_img": heatmap.copy() if heatmap is not None else None,
        "ocr_lang_stats": copy.deepcopy(st.session_state.get("ocr_lang_stats", {})),
        "recs": copy.deepcopy(st.session_state.get("recs", [])),
    }


def _restore_analysis_snapshot(snapshot):
    for key, value in snapshot.items():
        st.session_state[key] = value
    st.session_state.analysis_done = bool(snapshot.get("final_results"))


def _score_image_with_existing_pipeline(image, use_apis):
    """The normal app scoring path, retained for applied refinements too."""
    bgr = pil_to_bgr(image)
    local_results = run_all_factors(bgr)
    if use_apis:
        return call_all_team_apis(bgr, local_results)
    return local_results, {}


def _complete_analysis_for_active_image(image, use_apis):
    """Run the same scorer, API option, Tesseract, and recommendation flow as Analyse Image."""
    final_results, api_status = _score_image_with_existing_pipeline(image, use_apis)
    recs = generate_recommendations(final_results)
    ocr_conf, ocr_text, word_details, heatmap_img, lang_stats = run_tesseract(image)
    return final_results, api_status, recs, ocr_conf, ocr_text, word_details, heatmap_img, lang_stats


def _apply_refinement_candidate(candidate_image, use_apis, image_name):
    """Apply a preview image through the same complete pipeline used by Analyse Image."""
    snapshot = _copy_analysis_snapshot()
    st.session_state.refinement_history.append(snapshot)
    active_image = candidate_image.convert("RGB").copy()
    (
        final_results,
        api_status,
        recs,
        ocr_conf,
        ocr_text,
        word_details,
        heatmap_img,
        lang_stats,
    ) = _complete_analysis_for_active_image(active_image, use_apis)
    # If the refined image preserved or improved the OCR text, confidence should not artificially drop
    prev_conf = st.session_state.get("ocr_conf")
    prev_text = _normalize_ocr_text(st.session_state.get("ocr_text"))
    curr_text = _normalize_ocr_text(ocr_text)
    if prev_conf is not None and prev_text and curr_text and (prev_text == curr_text or prev_text in curr_text):
        if ocr_conf is not None and ocr_conf < prev_conf:
            ocr_conf = prev_conf
    save_result(image_name, final_results, final_results["ocr_readiness_score"], ocr_conf)
    st.session_state.analysis_img = active_image
    st.session_state.analysis_done = True
    st.session_state.final_results = final_results
    st.session_state.api_status = api_status
    st.session_state.recs = recs
    st.session_state.ocr_conf = ocr_conf
    st.session_state.ocr_text = ocr_text or ""
    st.session_state.ocr_word_details = word_details
    st.session_state.ocr_heatmap_img = heatmap_img
    st.session_state.ocr_lang_stats = lang_stats
    st.session_state.refinement_apply_count += 1
    st.session_state.refinement_last_applied = True
    _clear_refinement_preview()


def _apply_cropped_active_image(cropped_image, use_apis, image_name):
    """Apply a cropped region of the active image and re-evaluate all factors & OCR."""
    snapshot = _copy_analysis_snapshot()
    st.session_state.refinement_history.append(snapshot)
    active_image = cropped_image.convert("RGB").copy()
    (
        final_results,
        api_status,
        recs,
        ocr_conf,
        ocr_text,
        word_details,
        heatmap_img,
        lang_stats,
    ) = _complete_analysis_for_active_image(active_image, use_apis)
    # If the refined image preserved or improved the OCR text, confidence should not artificially drop
    prev_conf = st.session_state.get("ocr_conf")
    prev_text = _normalize_ocr_text(st.session_state.get("ocr_text"))
    curr_text = _normalize_ocr_text(ocr_text)
    if prev_conf is not None and prev_text and curr_text and (prev_text == curr_text or prev_text in curr_text):
        if ocr_conf is not None and ocr_conf < prev_conf:
            ocr_conf = prev_conf
    save_result(image_name, final_results, final_results["ocr_readiness_score"], ocr_conf)
    st.session_state.analysis_img = active_image
    st.session_state.analysis_done = True
    st.session_state.final_results = final_results
    st.session_state.api_status = api_status
    st.session_state.recs = recs
    st.session_state.ocr_conf = ocr_conf
    st.session_state.ocr_text = ocr_text or ""
    st.session_state.ocr_word_details = word_details
    st.session_state.ocr_heatmap_img = heatmap_img
    st.session_state.ocr_lang_stats = lang_stats
    st.session_state.refinement_apply_count += 1
    st.session_state.refinement_last_applied = True
    td_new = final_results.get("text_density_score", {}).get("score", 0.0)
    st.session_state.active_crop_feedback = (
        f"✅ Crop applied ({active_image.size[0]}×{active_image.size[1]} px). "
        f"Text Density updated to {td_new:.1f}/100!"
    )
    st.session_state.show_active_crop = False
    _clear_refinement_preview()
    st.rerun()


def _store_refinement_preview(candidate, baseline_image, baseline_results, api_status, kind="single", all_steps=None, selected_factors=None, failed_factors=None, factor_results=None):
    candidate_rgb = bgr_to_rgb(candidate.image)
    base_bgr = pil_to_bgr(baseline_image)
    cand_bgr = ensure_bgr(candidate.image)
    st.session_state.refinement_baseline_ocr = evaluate_ocr(base_bgr)
    st.session_state.refinement_candidate_ocr = evaluate_ocr(cand_bgr)
    st.session_state.refinement_preview_open = True
    st.session_state.refinement_preview_kind = kind
    st.session_state.refinement_candidate_img = Image.fromarray(candidate_rgb)
    st.session_state.refinement_candidate_results = copy.deepcopy(candidate.scores or {})
    st.session_state.refinement_candidate_api_status = copy.deepcopy(api_status)
    st.session_state.refinement_baseline_img = baseline_image.copy()
    st.session_state.refinement_baseline_results = copy.deepcopy(baseline_results)
    st.session_state.refinement_factor = candidate.target_factor
    st.session_state.refinement_method = candidate.method
    st.session_state.refinement_parameters = copy.deepcopy(candidate.parameters)
    st.session_state.refinement_candidate_safety = candidate.safety_reason
    st.session_state.refinement_all_steps = copy.deepcopy(all_steps or [])
    st.session_state.refinement_selected_factors = list(selected_factors or [])
    st.session_state.refinement_failed_factors = list(failed_factors or [])
    st.session_state.refinement_factor_results = copy.deepcopy(factor_results or [])


def _selected_factor_results(selected_factors, baseline_scores, final_scores, steps):
    """Describe each selected factor by its final score change and the step that moved it."""
    results = []
    for factor in selected_factors:
        before = float(baseline_scores.get(factor, {}).get("score", 0.0))
        after = float(final_scores.get(factor, {}).get("score", 0.0))
        delta = round(after - before, 1)
        if delta >= 0.5:
            best_step = None
            best_step_delta = 0.0
            previous_scores = baseline_scores
            for step in steps:
                step_scores = step.scores or {}
                step_before = float(previous_scores.get(factor, {}).get("score", before))
                step_after = float(step_scores.get(factor, {}).get("score", step_before))
                step_delta = step_after - step_before
                if step_delta > best_step_delta:
                    best_step = step
                    best_step_delta = step_delta
                previous_scores = step_scores
            if best_step is None and steps:
                best_step = steps[-1]
            if best_step is None:
                via = "sequential refinement"
            else:
                source_name = DISPLAY_NAMES.get(best_step.target_factor, best_step.target_factor)
                via = f"{source_name} correction ({best_step.method})"
            message = f"{DISPLAY_NAMES.get(factor, factor)} improved by +{delta:.1f} (via {via})."
            results.append({"factor": factor, "improved": True, "delta": delta, "message": message})
        else:
            results.append({
                "factor": factor,
                "improved": False,
                "delta": delta,
                "message": f"No safe improvement found for {DISPLAY_NAMES.get(factor, factor)}; the image was left unchanged for that factor.",
            })
    return results


def _selected_refinement_messages(selected_factors, baseline_scores, final_scores, applied_factor_names=None):
    improved, not_improved = [], []
    applied_set = set(applied_factor_names) if applied_factor_names else None
    for factor in selected_factors:
        fname = DISPLAY_NAMES.get(factor, factor)
        before = float(baseline_scores.get(factor, {}).get("score", 0.0))
        after = float(final_scores.get(factor, {}).get("score", 0.0))
        if applied_set is not None:
            is_imp = (after - before >= 0.5) and (fname in applied_set or factor in applied_set or after - before >= 5.0)
        else:
            is_imp = (after - before >= 0.5)
        (improved if is_imp else not_improved).append(fname)
    return improved, not_improved


def _active_refinement_safety(baseline_scores, final_scores, selected_factors, exception_requested=False, structural_requested=False, resolution_requested=False):
    try:
        base_ocr = baseline_scores.get("_ocr") or {}
        final_ocr = final_scores.get("_ocr") or {}
        if base_ocr.get("available") and final_ocr.get("available"):
            base_t = str(base_ocr.get("text", "")).strip()
            final_t = str(final_ocr.get("text", "")).strip()
            same_text = (
                _normalize_ocr_text(final_t).rstrip("ः।॥:;,.!?'’")
                == _normalize_ocr_text(base_t).rstrip("ः।॥:;,.!?'’")
            )
            text_pres = bool(base_t and final_t and (base_t in final_t or final_t in base_t))
            if float(final_ocr.get("confidence", 0.0)) >= 45.0:
                confidence_allowance = 10.0
            elif text_pres:
                confidence_allowance = 7.0
            else:
                confidence_allowance = 5.0
            if float(final_ocr.get("confidence", 0.0)) < float(base_ocr.get("confidence", 0.0)) - confidence_allowance:
                return False, False
        readiness_gain = float(final_scores["ocr_readiness_score"]) - float(baseline_scores["ocr_readiness_score"])
        blur_gain = float(final_scores.get("blur_score", {}).get("score", 0.0)) - float(baseline_scores.get("blur_score", {}).get("score", 0.0))
        same_ocr = bool(base_ocr.get("text") and str(final_ocr.get("text", "")).strip() == str(base_ocr.get("text", "")).strip())
        ocr_conf_drop = float(base_ocr.get("confidence", 0.0)) - float(final_ocr.get("confidence", 0.0))
        ocr_preserved_blur_gain = (
            not resolution_requested and "blur_score" in selected_factors and same_ocr
            and ocr_conf_drop <= 8.0 and float(final_ocr.get("confidence", 0.0)) >= 50.0
            and blur_gain >= 0.5 and readiness_gain >= -1.0
        )
        allow_read_drop = 0.25 if ("matra_continuity_score" in selected_factors and structural_requested) else (1.0 if ocr_preserved_blur_gain else 0.0)
        if not resolution_requested and readiness_gain < -allow_read_drop:
            return False, False
        if not resolution_requested and abs(float(final_scores["resolution_score"]["score"]) - float(baseline_scores["resolution_score"]["score"])) > 3.5:
            return False, False
        changes = {
            key: float(final_scores[key]["score"]) - float(baseline_scores[key]["score"])
            for key in REFINEMENT_FACTOR_KEYS
        }
        if ocr_preserved_blur_gain:
            matra_drop = max(0.0, -changes.get("matra_continuity_score", 0.0))
            cc_drop = max(0.0, -changes.get("connected_component_stability_score", 0.0))
            zone_drop = max(0.0, -changes.get("zone_integrity_score", 0.0))
            noise_drop = max(0.0, -changes.get("noise_score", 0.0))
            if (matra_drop > 20.0 or cc_drop > 10.0 or zone_drop > 6.0
                    or (noise_drop > 10.0 and float(final_scores.get("noise_score", {}).get("score", 0.0)) < 80.0)
                    or any(delta < -5.0 for key, delta in changes.items()
                           if key not in ("matra_continuity_score", "connected_component_stability_score", "zone_integrity_score", "noise_score"))):
                return False, False
            return True, False
        if resolution_requested:
            ocr_final_conf = float(final_scores.get("_ocr", {}).get("confidence", 0.0) or 0.0) if final_scores.get("_ocr") else 0.0
            ocr_base_conf = float(baseline_scores.get("_ocr", {}).get("confidence", 0.0) or 0.0) if baseline_scores.get("_ocr") else 0.0
            has_both_ocr = (final_scores.get("_ocr") is not None) and (baseline_scores.get("_ocr") is not None)
            ocr_diff = (ocr_final_conf - ocr_base_conf) if has_both_ocr else 0.0
            min_read_allowance = -6.5 if (ocr_diff >= -1.0 or (has_both_ocr and ocr_diff >= -12.0 and ocr_final_conf >= 55.0)) else 0.0
            if readiness_gain < min_read_allowance:
                return False, False
            res_gain = float(final_scores["resolution_score"]["score"]) - float(baseline_scores["resolution_score"]["score"])
            if res_gain < 0.5:
                return False, False
            matra_change = changes.get("matra_continuity_score", 0.0)
            if matra_change < -15.0 and float(final_scores["matra_continuity_score"]["score"]) < 60.0:
                return False, False
            if changes.get("zone_integrity_score", 0.0) < -8.0 and float(final_scores.get("zone_integrity_score", {}).get("score", 0.0)) < 80.0:
                return False, False
            if changes.get("text_density_score", 0.0) < -12.0:
                return False, False
            blur_drop_res = max(0.0, -changes.get("blur_score", 0.0))
            if blur_drop_res > 12.0:
                return False, False
            if changes.get("noise_score", 0.0) < -10.0 and float(final_scores.get("noise_score", {}).get("score", 0.0)) < 80.0:
                return False, False
            if changes.get("contrast_score", 0.0) < -3.0:
                return False, False
            skew_drop_res = max(0.0, -changes.get("skew_penalty_score", 0.0))
            if skew_drop_res > 3.0 and float(final_scores.get("skew_penalty_score", {}).get("score", 0.0)) < 85.0:
                return False, False
            if changes.get("stroke_width_score", 0.0) < -10.0:
                return False, False
            cc_floor = -12.0 if (structural_requested or "matra_continuity_score" in selected_factors) else -10.0
            if changes.get("connected_component_stability_score", 0.0) < cc_floor and float(final_scores.get("connected_component_stability_score", {}).get("score", 0.0)) < 85.0:
                return False, False
            return True, False
        deskew_requested = "skew_penalty_score" in selected_factors
        if deskew_requested and changes.get("skew_penalty_score", 0.0) >= 10.0:
            relaxed = {"blur_score", "stroke_width_score", "text_density_score", "connected_component_stability_score", "matra_continuity_score", "zone_integrity_score"}
            if any(delta < -2.0 for key, delta in changes.items() if key not in relaxed):
                return False, False
            if any(delta < -6.0 for key, delta in changes.items() if key in relaxed):
                return False, False
            from factors import WEIGHTS
            drops = sum((-delta) * WEIGHTS[key] for key, delta in changes.items() if delta < 0)
            gains = sum(max(0.0, delta) * WEIGHTS[key] for key, delta in changes.items())
            max_drop_ratio = 0.85 if readiness_gain >= 0.0 else 0.50
            return drops <= max_drop_ratio * gains, False
        cc_change = changes.get("connected_component_stability_score", 0.0)
        structural_gain = max((changes.get(k, 0.0) for k in selected_factors if k in ("matra_continuity_score", "zone_integrity_score", "connected_component_stability_score")), default=0.0)
        structural_mode = bool(structural_requested and structural_gain >= 4.0)
        allow_read_drop = 0.25 if "matra_continuity_score" in selected_factors and structural_gain >= 4.0 else 0.05
        if structural_mode and readiness_gain < -allow_read_drop: return False, False
        if structural_mode:
            relaxed = {"blur_score", "stroke_width_score", "text_density_score", "connected_component_stability_score", "matra_continuity_score", "zone_integrity_score"}
            if "matra_continuity_score" in selected_factors:
                relaxed.add("skew_penalty_score")
            if any(delta < -2.0 for key, delta in changes.items() if key not in relaxed): return False, False
            cc_drop = max(0.0, -changes.get("connected_component_stability_score", 0.0))
            skew_drop = max(0.0, -changes.get("skew_penalty_score", 0.0))
            if "matra_continuity_score" in selected_factors:
                if cc_drop > 12.0: return False, False
                if skew_drop > 10.0 and float(final_scores.get("skew_penalty_score", {}).get("score", 0.0)) < 85.0: return False, False
                zone_drop = max(0.0, -changes.get("zone_integrity_score", 0.0))
                if zone_drop > 10.0 and float(final_scores.get("zone_integrity_score", {}).get("score", 0.0)) < 80.0: return False, False
                if any(delta < -6.0 for key, delta in changes.items() if key in relaxed and key not in ("connected_component_stability_score", "skew_penalty_score", "zone_integrity_score")): return False, False
            else:
                if any(delta < -6.0 for key, delta in changes.items() if key in relaxed): return False, False
            if any(float(final_scores[k]["score"]) < 41.0 and float(baseline_scores[k]["score"]) >= 41.0 for k in REFINEMENT_FACTOR_KEYS): return False, False
            from factors import WEIGHTS
            cc_w = 0.02 if "matra_continuity_score" in selected_factors else WEIGHTS["connected_component_stability_score"]
            drops = sum((-delta) * (cc_w if key == "connected_component_stability_score" else WEIGHTS[key]) for key, delta in changes.items() if delta < 0)
            gains = sum(max(0.0, delta) * WEIGHTS[key] for key, delta in changes.items())
            return drops <= 0.85 * gains, False
        if any(delta < -2.0 for delta in changes.values()): return False, False
        return True, False
    except (KeyError, TypeError, ValueError):
        return False, False


def _active_refinement_rejection_reason(baseline_scores, final_scores, selected_factors, resolution_requested=False):
    """Explain the first active-pipeline gate that rejected a preview candidate."""
    try:
        base_ocr = baseline_scores.get("_ocr") or {}
        final_ocr = final_scores.get("_ocr") or {}
        if base_ocr.get("available") and final_ocr.get("available"):
            before = float(base_ocr.get("confidence", 0.0))
            after = float(final_ocr.get("confidence", 0.0))
            base_t = str(base_ocr.get("text", "")).strip()
            final_t = str(final_ocr.get("text", "")).strip()
            same_text = (
                _normalize_ocr_text(final_t).rstrip("ः।॥:;,.!?'’")
                == _normalize_ocr_text(base_t).rstrip("ः।॥:;,.!?'’")
            )
            text_pres = bool(base_t and final_t and (base_t in final_t or final_t in base_t))
            allowance = 8.0 if same_text and after >= 50.0 else (6.0 if text_pres and after >= 50.0 else (3.0 if text_pres else 1.0))
            if after < before - allowance:
                return f"OCR safety check failed: Tesseract confidence fell from {before:.1f}% to {after:.1f}%."
        readiness_delta = float(final_scores["ocr_readiness_score"]) - float(baseline_scores["ocr_readiness_score"])
        blur_gain = float(final_scores.get("blur_score", {}).get("score", 0.0)) - float(baseline_scores.get("blur_score", {}).get("score", 0.0))
        same_ocr = bool(base_ocr.get("text") and str(final_ocr.get("text", "")).strip() == str(base_ocr.get("text", "")).strip())
        ocr_conf_drop = float(base_ocr.get("confidence", 0.0)) - float(final_ocr.get("confidence", 0.0))
        blur_tradeoff = (not resolution_requested and "blur_score" in selected_factors and same_ocr
                         and ocr_conf_drop <= 8.0 and float(final_ocr.get("confidence", 0.0)) >= 50.0
                         and blur_gain >= 0.5 and readiness_delta >= -1.0)
        allow_read_drop = 0.25 if "matra_continuity_score" in selected_factors else (1.0 if blur_tradeoff else 0.0)
        if not resolution_requested and readiness_delta < -allow_read_drop:
            return f"Active analysis found no OCR Readiness gain ({readiness_delta:+.1f}); the image was left unchanged."
        if not resolution_requested:
            resolution_delta = float(final_scores["resolution_score"]["score"]) - float(baseline_scores["resolution_score"]["score"])
            if abs(resolution_delta) > 3.5:
                return f"Resolution score shifted by {abs(resolution_delta):.1f}, beyond the 3.5-point limit."
        target_gains = {
            key: float(final_scores.get(key, {}).get("score", 0.0)) - float(baseline_scores.get(key, {}).get("score", 0.0))
            for key in selected_factors if key in REFINEMENT_FACTOR_KEYS
        }
        if target_gains and max(target_gains.values()) < 0.5:
            return "The active analysis pipeline found less than a 0.5-point gain in every selected factor."
        return "The active analysis pipeline rejected the candidate because a factor safety limit was exceeded."
    except (KeyError, TypeError, ValueError):
        return "The active analysis pipeline could not verify this candidate; the image was left unchanged."


def _ocr_transcription_guard(baseline_image, candidate_image):
    """Block language-script leaks, character corruption, and unverified word changes."""
    baseline_ocr = evaluate_ocr(baseline_image)
    candidate_ocr = evaluate_ocr(candidate_image)
    if not baseline_ocr.get("available") or not candidate_ocr.get("available"):
        return True, ""
    import re
    import difflib

    before = (baseline_ocr.get("text") or "").strip()
    after = (candidate_ocr.get("text") or "").strip()
    if not before:
        return True, ""

    base_dev = len(re.findall(r"[\u0900-\u097f]", before)) >= 3
    base_lat = bool(re.search(r"[A-Za-z]", before))
    cand_lat = bool(re.search(r"[A-Za-z]", after))
    if base_dev and not base_lat and cand_lat:
        return False, "OCR safety check failed: refinement introduced Latin-script text into a Devanagari result."

    # If baseline had reliable OCR (confidence >= 70% and at least 3 Devanagari chars),
    # refinement must NOT corrupt recognized words (e.g. 'गोपालन' -> 'गोधालन' or 'सभा' -> 'सगा').
    base_conf = float(baseline_ocr.get("confidence", 0.0) or 0.0)
    if base_conf >= 65.0 and base_dev:
        w1 = [w.strip() for w in before.split() if w.strip()]
        w2 = [w.strip() for w in after.split() if w.strip()]
        if w1 and w2:
            # Candidate digit corrections are admitted only after independent
            # digit-focused OCR passes agree (or a stricter single-pass gate).
            # Normalize those verified changes before checking for Hindi text
            # corruption; otherwise a correct 950 -> 1950 correction can look
            # like a one-character transcription error.
            corrections = candidate_ocr.get("numeric_corrections", [])
            verified_w1 = list(w1)
            for index, token in enumerate(verified_w1):
                digits = "".join(ch for ch in token if ch.isdigit())
                for correction in corrections:
                    old_digits = str(correction.get("from", ""))
                    # Apply candidate correction evidence only when the baseline
                    # token is exactly the uncorrected number. A substring test
                    # turns an already-correct 1957 into 11957 for 957 -> 1957.
                    if old_digits and digits == old_digits:
                        verified_w1[index] = token.replace(old_digits, str(correction.get("to", "")), 1)
                        break
            # Tesseract can render terminal punctuation inconsistently in
            # Devanagari (for example, final visarga "ः" versus ASCII ":").
            # Treat punctuation-only OCR differences as equivalent while
            # retaining letters, digits, and vowel marks for corruption checks.
            def safety_token(token, is_final_word):
                normalized = unicodedata.normalize("NFC", str(token))
                if is_final_word and normalized.endswith("ः"):
                    normalized = normalized[:-1]
                return "".join(
                    char for char in normalized
                    if not unicodedata.category(char).startswith("P")
                    and unicodedata.category(char) != "Cf"
                )

            verified_w1 = [safety_token(token, i == len(verified_w1) - 1)
                           for i, token in enumerate(verified_w1)]
            w2 = [safety_token(token, i == len(w2) - 1)
                  for i, token in enumerate(w2)]
            # Check character similarity ratio
            clean1 = "".join(verified_w1)
            clean2 = "".join(w2)
            sim = difflib.SequenceMatcher(None, clean1, clean2).ratio()
            # If word count matches but characters got modified (like प->ध, भ->ग)
            corrupted_words = [f"{a} → {b}" for a, b in zip(verified_w1, w2) if a != b]
            if corrupted_words and sim < 0.96:
                return False, f"OCR safety check failed: refinement corrupted recognized Hindi text ({', '.join(corrupted_words[:2])})."

            # Preserve high-confidence baseline words unless a changed token
            # becomes more certain after refinement. This treats confidence as
            # a conservative proxy for already-correct text.
            base_word_conf = [float(item[1]) for item in baseline_ocr.get("word_confidences", [])]
            cand_word_conf = [float(item[1]) for item in candidate_ocr.get("word_confidences", [])]
            matcher = difflib.SequenceMatcher(None, verified_w1, w2, autojunk=False)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    continue
                for offset, base_idx in enumerate(range(i1, i2)):
                    old_conf = base_word_conf[base_idx] if base_idx < len(base_word_conf) else -1.0
                    new_idx = j1 + offset if tag == "replace" and offset < (j2 - j1) else -1
                    new_conf = cand_word_conf[new_idx] if 0 <= new_idx < len(cand_word_conf) else -1.0
                    if old_conf >= 85.0 and new_conf <= old_conf:
                        return False, "OCR safety check failed: refinement changed high-confidence text without improving its word confidence."

    return True, ""


def _store_unchanged_refinement_preview(selected_factors, baseline_image, baseline_scores, api_status, kind, reason=None):
    candidate = RefinementCandidate(
        pil_to_bgr(baseline_image),
        selected_factors[0] if len(selected_factors) == 1 else "refine_multi",
        "No safe candidate",
        {"no_safe_improvement": True},
    )
    candidate.scores = copy.deepcopy(baseline_scores)
    candidate.safety_reason = reason or "No safe improvement was found; the image was left unchanged."
    base_bgr = pil_to_bgr(baseline_image)
    base_ocr = evaluate_ocr(base_bgr)
    st.session_state.refinement_baseline_ocr = base_ocr
    st.session_state.refinement_candidate_ocr = base_ocr
    _store_refinement_preview(
        candidate, baseline_image, baseline_scores, api_status, kind=kind,
        selected_factors=selected_factors, failed_factors=selected_factors,
        factor_results=_selected_factor_results(selected_factors, baseline_scores, baseline_scores, []),
    )


def _factor_info_markdown(key):
    existing = FACTOR_INFO.get(key, {})
    method = REFINEMENT_INFO.get(key, {})
    formula = existing.get("formula", "See the existing factor implementation.")
    definition = existing.get("definition", "This OCR quality factor is evaluated by the existing scorer.")
    impact = existing.get("ocr_impact", "It affects OCR reliability.")
    return (
        f"**Measures:** {definition}\n\n"
        f"**Existing scoring method:** `{formula}`\n\n"
        f"**Why it matters:** {impact}\n\n"
        f"**Refinement approach:** {method.get('details', 'A conservative image-only candidate search.')}\n\n"
        "**Safety limit:** OCR Readiness must strictly increase, resolution and image dimensions must remain unchanged, "
        "and every non-target factor may fall by at most 2 points. A narrowly gated CC Stability exception is "
        "available only for a 10-point Matra/Zone gain when CC drops by no more than 8 points."
    )


# ── Session state init ────────────────────────────────────────────────────────
# This keeps the image and results alive when user switches pages
if "analysis_done"    not in st.session_state: st.session_state.analysis_done    = False
if "final_results"    not in st.session_state: st.session_state.final_results    = {}
if "api_status"       not in st.session_state: st.session_state.api_status       = {}
if "ocr_conf"         not in st.session_state: st.session_state.ocr_conf         = None
if "ocr_text"         not in st.session_state: st.session_state.ocr_text         = ""
if "ocr_word_details" not in st.session_state: st.session_state.ocr_word_details = []
if "ocr_heatmap_img"  not in st.session_state: st.session_state.ocr_heatmap_img  = None
if "ocr_lang_stats"   not in st.session_state: st.session_state.ocr_lang_stats   = {}
if "image_name"       not in st.session_state: st.session_state.image_name       = ""
if "uploaded_image_signature" not in st.session_state: st.session_state.uploaded_image_signature = ""
if "raw_pil"          not in st.session_state: st.session_state.raw_pil          = None
if "analysis_img"     not in st.session_state: st.session_state.analysis_img     = None
if "recs"             not in st.session_state: st.session_state.recs             = []
if "card_info_open"   not in st.session_state: st.session_state.card_info_open   = {}

# ── Sidebar ───────────────────────────────────────────────────────────────────
for _refinement_key, _refinement_value in _REFINEMENT_DEFAULTS.items():
    if _refinement_key not in st.session_state:
        st.session_state[_refinement_key] = copy.deepcopy(_refinement_value)
_OCR_REFINEMENT_GUARD_VERSION = 6
if st.session_state.get("ocr_refinement_guard_version") != _OCR_REFINEMENT_GUARD_VERSION:
    # Discard previews and cached confidence state created before correction-
    # aware OCR confidence and verified numeric token handling.
    _reset_refinement_state()
    st.session_state.ocr_refinement_guard_version = _OCR_REFINEMENT_GUARD_VERSION

with st.sidebar:
    st.markdown("## 🔍 OCR Readiness")
    st.markdown("**SNLP Department**")
    st.markdown("---")

    nav = st.radio("Navigation", [
        "🏠 Analyse Image",
        "📊 History & Correlation",
        "📖 About Factors",
        "🔌 API Status",
        "⚙️ Settings",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Score Scale**")
    for lbl,rng,col in [
        ("Excellent","81–100","#10B981"),
        ("Good","61–80","#3B82F6"),
        ("Average","41–60","#F59E0B"),
        ("Poor","0–40","#EF4444"),
    ]:
        st.markdown(
            f'<span style="color:{col};font-weight:600;">■</span> {lbl} ({rng})',
            unsafe_allow_html=True)

    # Show status of current analysis in sidebar
    if st.session_state.analysis_done:
        st.markdown("---")
        st.markdown("**Last Analysis**")
        sc = st.session_state.final_results.get("ocr_readiness_score", 0)
        st.markdown(
            f'<span style="color:{score_color(sc)};font-size:22px;font-weight:700;">{sc}</span> '
            f'<span style="color:#A8B8D0;font-size:12px;">/ 100</span>',
            unsafe_allow_html=True)
        st.caption(f"📄 {st.session_state.image_name}")
        if st.button("🗑️ Clear Analysis", width="stretch"):
            for key in ["analysis_done","final_results","api_status",
                        "ocr_conf","ocr_text","ocr_word_details","ocr_heatmap_img","ocr_lang_stats",
                        "image_name","uploaded_image_signature","raw_pil","analysis_img","recs"]:
                st.session_state[key] = False if key=="analysis_done" else ({} if ("results" in key or "status" in key or "lang" in key) else (None if key in ["ocr_conf","raw_pil","analysis_img","ocr_heatmap_img"] else ([] if (key=="recs" or "word" in key) else "")))
            st.rerun()
            _reset_refinement_state()


# ════════════════════════════════════════════════
# PAGE 1 — Analyse Image
# ════════════════════════════════════════════════
if "🏠 Analyse Image" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>🔍 OCR Readiness Evaluation Platform</h1>
      <p>Upload → Crop (optional) → 10 Factor Scores → OCR Readiness Score → Tesseract Validation → PDF Report</p>
    </div>""", unsafe_allow_html=True)

    # ── Upload ──────────────────────────────────
    uploaded_files = st.file_uploader(
        "Upload document image(s) — select multiple files to enable Batch Comparison Mode",
        type=["png","jpg","jpeg","bmp","tiff","webp"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if len(uploaded_files) > 1:
            st.success(f"📦 Batch mode active — **{len(uploaded_files)} images uploaded**. Click below to evaluate all images in parallel.")
            
            use_apis = st.checkbox(
                "🔌 Use team APIs (Vivek · Mansi · Krish · Tanusha)",
                value=True,
                key="batch_api_chk"
            )

            if st.button(f"🚀 Analyse Batch ({len(uploaded_files)} Images)", type="primary", width="stretch"):
                batch_results = []
                progress_bar = st.progress(0)
                status_text = st.empty()

                for idx, file_obj in enumerate(uploaded_files):
                    status_text.text(f"Processing ({idx+1}/{len(uploaded_files)}): {file_obj.name}...")
                    img_pil = Image.open(file_obj).convert("RGB")
                    bgr = pil_to_bgr(img_pil)
                    
                    local_res = run_all_factors(bgr)
                    final_res = local_res
                    api_stat = {}
                    if use_apis:
                        final_res, api_stat = call_all_team_apis(bgr, local_res)
                    
                    recs = generate_recommendations(final_res)
                    conf, txt, word_details, heatmap_img, lang_stats = run_tesseract(img_pil)
                    readiness = final_res["ocr_readiness_score"]
                    save_result(file_obj.name, final_res, readiness, conf)
                    
                    batch_results.append({
                        "image_name": file_obj.name,
                        "raw_pil": img_pil,
                        "results": final_res,
                        "api_status": api_stat,
                        "ocr_conf": conf,
                        "ocr_text": txt,
                        "word_details": word_details,
                        "heatmap_img": heatmap_img,
                        "lang_stats": lang_stats,
                        "recs": recs
                    })
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                status_text.success(f"✅ Successfully processed {len(batch_results)} images!")
                st.session_state.batch_results = batch_results
                st.session_state.batch_done = True

            # ── Render Batch Dashboard ──
            if st.session_state.get("batch_done") and st.session_state.get("batch_results"):
                b_results = st.session_state.batch_results
                st.markdown("---")
                st.markdown("### 📊 Batch Comparison Dashboard")

                # Summary metrics
                scores = [item["results"]["ocr_readiness_score"] for item in b_results]
                best_item = max(b_results, key=lambda x: x["results"]["ocr_readiness_score"])
                worst_item = min(b_results, key=lambda x: x["results"]["ocr_readiness_score"])
                avg_score = round(float(np.mean(scores)), 1)

                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Total Images", len(b_results))
                try:
                    mc2.metric("Batch Average", f"{round(float(avg_score), 1)} / 100")
                except (ValueError, TypeError):
                    mc2.metric("Batch Average", f"{avg_score} / 100")
                try:
                    mc3.metric("🏆 Best Performing", f"{best_item['image_name']}", f"{round(float(best_item['results']['ocr_readiness_score']), 1)}/100")
                except (ValueError, TypeError):
                    mc3.metric("🏆 Best Performing", f"{best_item['image_name']}", f"{best_item['results']['ocr_readiness_score']}/100")
                try:
                    mc4.metric("⚠️ Worst Performing", f"{worst_item['image_name']}", f"{round(float(worst_item['results']['ocr_readiness_score']), 1)}/100")
                except (ValueError, TypeError):
                    mc4.metric("⚠️ Worst Performing", f"{worst_item['image_name']}", f"{worst_item['results']['ocr_readiness_score']}/100")

                # Build DataFrame
                table_rows = []
                for item in b_results:
                    readiness_val = item["results"]["ocr_readiness_score"]
                    try:
                        readiness_val = round(float(readiness_val), 1)
                    except (ValueError, TypeError):
                        pass

                    conf_str = "N/A"
                    if item["ocr_conf"] is not None:
                        try:
                            conf_str = f"{round(float(item['ocr_conf']), 1)}%"
                        except (ValueError, TypeError):
                            conf_str = f"{item['ocr_conf']}%"

                    row = {
                        "Image Name": item["image_name"],
                        "OCR Readiness Score": readiness_val,
                        "Status": item["results"]["ocr_readiness_status"],
                        "OCR Confidence": conf_str
                    }
                    for fk, display in DISPLAY_NAMES.items():
                        raw_score = item["results"].get(fk, {}).get("score", 0)
                        try:
                            row[display] = round(float(raw_score), 1)
                        except (ValueError, TypeError):
                            row[display] = raw_score
                    table_rows.append(row)

                df_batch = pd.DataFrame(table_rows)

                # Highlight best and worst in table
                st.markdown("#### Score Matrix")
                factor_cols = list(DISPLAY_NAMES.values()) + ["OCR Readiness Score"]
                
                styled_df = df_batch.style.format('{:.1f}', subset=factor_cols) \
                                          .highlight_max(subset=factor_cols, props='background-color: #059669; color: #FFFFFF; font-weight: bold;') \
                                          .highlight_min(subset=factor_cols, props='background-color: #DC2626; color: #FFFFFF; font-weight: bold;')
                
                st.dataframe(styled_df, use_container_width=True)
                st.caption("💡 **Emerald Green highlight** = Best score per factor | **Ruby Red highlight** = Worst score per factor")

                # Batch PDF Download
                st.markdown("---")
                st.markdown("#### 📄 Export Combined Batch Report")
                batch_pdf = generate_batch_pdf_report(b_results)
                st.download_button(
                    "📄 Download Batch PDF Report (All Images)",
                    data=batch_pdf,
                    file_name="ocr_batch_report.pdf",
                    mime="application/pdf",
                    width="stretch"
                )

                # Individual breakdowns
                st.markdown("---")
                st.markdown("#### 🔍 Individual Document Breakdown")
                for item in b_results:
                    with st.expander(f"📄 {item['image_name']} — Score: {item['results']['ocr_readiness_score']}/100 ({item['results']['ocr_readiness_status']})"):
                        ic1, ic2 = st.columns([1, 2])
                        with ic1:
                            st.image(item["raw_pil"], caption=item["image_name"], use_container_width=True)
                        with ic2:
                            st.markdown(f"**OCR Confidence:** {item['ocr_conf'] if item['ocr_conf'] is not None else 'N/A'}%")
                            st.markdown("**Top Recommendations:**")
                            for rec in item["recs"][:3]:
                                st.markdown(f"- {rec}")
            st.stop()

        else:
            # Single image upload from array
            uploaded = uploaded_files[0]
            uploaded_bytes = uploaded.getvalue()
            uploaded_signature = hashlib.sha1(uploaded_bytes).hexdigest()
            raw_pil = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
            if (uploaded.name != st.session_state.image_name
                    or uploaded_signature != st.session_state.uploaded_image_signature):
                st.session_state.raw_pil          = raw_pil
                st.session_state.image_name       = uploaded.name
                st.session_state.uploaded_image_signature = uploaded_signature
                st.session_state.analysis_done     = False
                st.session_state.final_results     = {}
                st.session_state.ocr_word_details = []
                st.session_state.ocr_heatmap_img  = None
                st.session_state.ocr_lang_stats   = {}
                st.session_state.analysis_img      = raw_pil
                _reset_refinement_state()
    elif st.session_state.raw_pil is None:
        st.info("👆 Upload document image(s) to begin the analysis.")
        st.stop()

    raw_pil    = st.session_state.raw_pil
    image_name = st.session_state.image_name

    # ── Step 1: Crop ─────────────────────────────
    st.markdown("### Step 1 — Select Region")
    use_crop = st.checkbox("✂️ Crop the image before analysis")

    selected_source_img = raw_pil
    if use_crop:
        if CROPPER_OK:
            st.markdown("**Drag the handles to select the region you want to analyse:**")
            cropped = st_cropper(
                raw_pil,
                realtime_update=True,
                box_color="#00C4B4",
                aspect_ratio=None,
            )
            col_prev, col_info = st.columns([2,1])
            with col_prev:
                st.image(cropped, caption="Selected crop region", width="stretch")
            with col_info:
                w, h = cropped.size
                st.metric("Width", f"{w} px")
                st.metric("Height", f"{h} px")
            selected_source_img = cropped
        else:
            st.warning("streamlit-cropper not installed. Using slider crop instead.")
            c1, c2 = st.columns(2)
            with c1:
                st.image(raw_pil, caption="Original Image", width="stretch")
            with c2:
                w, h = raw_pil.size
                left   = st.slider("Left",   0, w-1, 0)
                top    = st.slider("Top",    0, h-1, 0)
                right  = st.slider("Right",  1, w,   w)
                bottom = st.slider("Bottom", 1, h,   h)
                if right  <= left:  right  = left  + 1
                if bottom <= top:   bottom = top   + 1
                cropped = raw_pil.crop((left, top, right, bottom))
                st.image(cropped, caption="Cropped Region", width="stretch")
            selected_source_img = cropped
    else:
        st.image(raw_pil, caption="Full image — will be analysed", width="stretch")
        selected_source_img = raw_pil

    analysis_img = st.session_state.analysis_img
    source_signature = f"{'crop' if use_crop else 'full'}:{_pil_signature(selected_source_img)}"
    if source_signature != st.session_state.refinement_source_signature:
        # A new crop/source invalidates results and any refinements based on the old pixels.
        _reset_refinement_state()
        st.session_state.refinement_source_signature = source_signature
        st.session_state.analysis_img = selected_source_img.copy()
        st.session_state.analysis_done = False
        st.session_state.final_results = {}
        st.session_state.api_status = {}
        st.session_state.ocr_conf = None
        st.session_state.ocr_text = ""
        st.session_state.ocr_word_details = []
        st.session_state.ocr_heatmap_img = None
        st.session_state.ocr_lang_stats = {}
        st.session_state.recs = []


    # ── Step 2: Analyse ──────────────────────────
    st.markdown("### Step 2 — Run Analysis")
    use_apis = st.checkbox(
        "🔌 Use team APIs (Vivek · Mansi · Krish · Tanusha) — falls back to local if any API is offline",
        value=True,
    )

    if st.button("🚀 Analyse Image", type="primary", width="stretch"):

        bgr = pil_to_bgr(analysis_img)

        with st.spinner("⚙️ Computing local factors…"):
            local_results = run_all_factors(bgr)

        final_results = local_results
        api_status    = {}

        if use_apis:
            with st.spinner("🔌 Calling team APIs (Vivek · Mansi · Krish · Tanusha)…"):
                final_results, api_status = call_all_team_apis(bgr, local_results)

        recs = generate_recommendations(final_results)

        with st.spinner("📝 Running Tesseract OCR…"):
            ocr_conf, ocr_text, ocr_word_details, ocr_heatmap_img, ocr_lang_stats = run_tesseract(analysis_img)

        ocr_readiness = final_results["ocr_readiness_score"]

        save_result(image_name, final_results, ocr_readiness, ocr_conf)

        # Store everything in session state
        st.session_state.analysis_done    = True
        st.session_state.final_results    = final_results
        st.session_state.api_status       = api_status
        st.session_state.ocr_conf         = ocr_conf
        st.session_state.ocr_text         = ocr_text or ""
        st.session_state.ocr_word_details = ocr_word_details
        st.session_state.ocr_heatmap_img  = ocr_heatmap_img
        st.session_state.ocr_lang_stats   = ocr_lang_stats
        st.session_state.recs             = recs

    # ── Show results if analysis has been done ────
    if st.session_state.analysis_done:

        final_results = st.session_state.final_results
        api_status    = st.session_state.api_status
        ocr_conf      = st.session_state.ocr_conf
        ocr_text      = st.session_state.ocr_text
        recs          = st.session_state.recs
        ocr_readiness = final_results["ocr_readiness_score"]
        ocr_stat      = final_results["ocr_readiness_status"]

        # A Streamlit session can retain results produced before Tesseract was
        # configured correctly. Retry once for that already-analyzed image so
        # the UI does not remain stuck at N/A after the OCR path is repaired.
        if ocr_conf is None and TESSERACT_OK and st.session_state.analysis_img is not None:
            (
                ocr_conf,
                ocr_text,
                st.session_state.ocr_word_details,
                st.session_state.ocr_heatmap_img,
                st.session_state.ocr_lang_stats,
            ) = run_tesseract(st.session_state.analysis_img)
            st.session_state.ocr_conf = ocr_conf
            st.session_state.ocr_text = ocr_text or ""

        # ── API source summary ───────────────────
        if api_status:
            with st.expander("🔌 Data source for each factor"):
                for key, src in api_status.items():
                    disp = DISPLAY_NAMES.get(key, key)
                    if "Yash" in src:       css = "api-yash"
                    elif "Mansi" in src:    css = "api-mansi"
                    elif "Krish" in src:    css = "api-krish"
                    elif "Vivek" in src:    css = "api-vivek"
                    elif "Tanusha" in src:  css = "api-tanusha"
                    else:                   css = "api-local"
                    st.markdown(
                        f'<div class="api-row {css}"><b>{disp}</b>: {src}</div>',
                        unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Results")

        # ── 3 score rings ────────────────────────
        r1, r2, r3 = st.columns(3)

        with r1:
            c = score_color(ocr_readiness)
            st.markdown(f"""
            <div class="score-ring-wrap">
              <div class="score-ring-label">OCR Readiness Score</div>
              <div class="score-ring-number" style="color:{c};">{ocr_readiness}</div>
              <div class="score-ring-status">{ocr_stat}</div>
            </div>""", unsafe_allow_html=True)

        with r2:
            if ocr_conf is not None:
                c2 = score_color(ocr_conf)
                st.markdown(f"""
                <div class="score-ring-wrap">
                  <div class="score-ring-label">Tesseract Confidence</div>
                  <div class="score-ring-number" style="color:{c2};">{ocr_conf}%</div>
                  <div class="score-ring-status">Actual OCR</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="score-ring-wrap">
                  <div class="score-ring-label">Tesseract Confidence</div>
                  <div class="score-ring-number" style="color:#6B7280;">N/A</div>
                  <div class="score-ring-status">Not available</div>
                </div>""", unsafe_allow_html=True)

        with r3:
            if ocr_conf is not None:
                diff = ocr_readiness - ocr_conf
                dc   = "#10B981" if abs(diff)<10 else "#F59E0B" if abs(diff)<20 else "#EF4444"
                lbl  = "Predicted ≈ Actual ✓" if abs(diff)<10 else "Small deviation" if abs(diff)<20 else "Large deviation"
                st.markdown(f"""
                <div class="score-ring-wrap">
                  <div class="score-ring-label">Predicted vs Actual</div>
                  <div class="score-ring-number" style="color:{dc};">{diff:+.1f}</div>
                  <div class="score-ring-status">{lbl}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="score-ring-wrap">
                  <div class="score-ring-label">Predicted vs Actual</div>
                  <div class="score-ring-number" style="color:#6B7280;">—</div>
                  <div class="score-ring-status">Tesseract needed</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Refinement controls ────────────────────────────
        if st.session_state.refinement_history:
            buf = io.BytesIO()
            analysis_img.save(buf, format="PNG", optimize=True)
            refined_bytes = buf.getvalue()
            refined_filename = _refined_output_filename(image_name)
            st.download_button(
                "⬇️ Download Refined Image",
                data=refined_bytes,
                file_name=refined_filename,
                mime="image/png",
                key="applied_refinement_download",
                on_click=_save_refined_download,
                args=(refined_bytes, refined_filename),
                use_container_width=True,
            )

        # ── 10 factor cards ─────────────────────
        st.markdown("#### Factor Scores")
        cols = st.columns(4)

        for i, (key, display) in enumerate(DISPLAY_NAMES.items()):
            r    = final_results.get(key, {})
            sc   = r.get("score", 0)
            s    = r.get("status", "—")
            col  = score_color(float(sc))
            bcls = f"badge-{s.lower()}"
            src_tag = ""
            if api_status:
                src = api_status.get(key, "")
                if src.strip().lower().startswith("api ✅"):
                    src_tag = '<span style="font-size:11px;color:#065F46;font-weight:600;">● API</span>'
                elif "local ✅" in src.lower():
                    src_tag = '<span style="font-size:11px;color:#9CA3AF;">● Local</span>'
                else:
                    src_tag = '<span style="font-size:11px;color:#9CA3AF;">● Local</span>'

            short_desc = get_short_description(key, float(sc))

            # Build info panel content
            info_html = ""
            if key in FACTOR_INFO:
                fi    = FACTOR_INFO[key]
                ideal = fi["ideal_range"].split(".")[0]

                def clean_text(text, limit=150):
                    import html
                    t = text.replace("\n", " ").replace("•", "-").replace("·", "-")
                    t = html.escape(t)
                    t = t[:limit] + "…" if len(t) > limit else t
                    return t

                defn  = clean_text(fi["definition"], 150)
                imp   = clean_text(fi["ocr_impact"], 150)
                ideal_clean = clean_text(ideal, 100)

                info_html = f"""
                <div class="info-row"><span class="info-label">&#128100; Owner:</span> {fi['owner']}</div>
                <div class="info-row"><span class="info-label">&#128214; What it is:</span> {defn}</div>
                <div class="info-row"><span class="info-label">&#127919; OCR Impact:</span> {imp}</div>
                <div class="info-row"><span class="info-label">&#9989; Ideal Range:</span> {ideal_clean}</div>"""

            chk_id = f"chk_{key}"

            with cols[i % 4]:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="label">{display}</div>
                  <div class="value" style="color:{col};">{sc}</div>
                  <span class="badge {bcls}">{s}</span>
                  <div class="short-desc">{short_desc}</div>
                  <div class="weight-src">Weight: {int(WEIGHTS[key]*100)}% &nbsp;{src_tag}</div>

                  <input type="checkbox" class="toggle-check" id="{chk_id}">
                  <div class="card-info-panel">
                    <div class="info-title">📐 {FACTOR_INFO[key]['display_name'] if key in FACTOR_INFO else display}</div>
                    {info_html}
                  </div>
                  <label class="toggle-arrow" for="{chk_id}">∨</label>
                </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        def _format_factor_option(key):
            sc = float(final_results.get(key, {}).get("score", 0.0))
            stat = final_results.get(key, {}).get("status", "—")
            return f"{DISPLAY_NAMES[key]} ({sc:.1f} - {stat})"

        # Only show factors that actually need improvement (score below 81 - Average/Poor/Good)
        eligible_factor_keys = [
            k for k in FACTOR_KEYS
            if float(final_results.get(k, {}).get("score", 0.0)) < 81.0
        ]
        if not eligible_factor_keys:
            st.info("🎉 All factor scores are 81+ (Excellent). No refinement needed for this image!")
        factor_options = list(eligible_factor_keys)
        selected_factor_keys = st.multiselect(
            "Choose factors to refine:",
            options=factor_options,
            default=[],
            key=f"studio_multiselect_{st.session_state.refinement_apply_count}",
            format_func=_format_factor_option,
            help="Select factors below 81 to refine. Factors with score >= 81 are already in the Excellent category.",
        )

        actual_selected = [k for k in selected_factor_keys if k in eligible_factor_keys]
        n_sel = len(actual_selected)
        refine_btn_label = f"✨ Refine Selected Factors ({n_sel})" if n_sel > 0 else "✨ Refine Selected Factors"
        if st.button(refine_btn_label, key="btn_refine_selected", type="primary", use_container_width=True, disabled=(n_sel == 0)):
            st.session_state.refinement_request = actual_selected
            st.session_state.refinement_feedback = ""

        if st.session_state.refinement_feedback:
            msg = st.session_state.refinement_feedback
            st.toast(f"⚠️ {msg}", icon="⚠️")
            st.warning(f"**No Further Refinement Possible** — {msg}")
            st.session_state.refinement_feedback = ""

        st.markdown("<br>", unsafe_allow_html=True)



        refinement_request = st.session_state.get("refinement_request", "")
        if refinement_request:
            st.session_state.refinement_request = ""
            baseline_image = analysis_img.copy()
            baseline_results = copy.deepcopy(final_results)
            baseline_bgr = pil_to_bgr(baseline_image)

            if isinstance(refinement_request, (list, tuple)) or refinement_request == "__all__":
                targets = list(FACTOR_KEYS) if refinement_request == "__all__" else list(refinement_request)
                target_names = ", ".join(DISPLAY_NAMES.get(k, k) for k in targets[:3]) + (f" (+{len(targets)-3} more)" if len(targets) > 3 else "")
                with st.spinner(f"✨ Safely evaluating {len(targets)} factor(s) ({target_names}) in optimal sequence…"):
                    local_baseline = refinement_local_scorer(baseline_bgr)
                    all_outcome = refine_selected_factors(baseline_bgr, targets, local_baseline, refinement_local_scorer)

                if not all_outcome.steps:
                    _store_unchanged_refinement_preview(targets, baseline_image, baseline_results, api_status, "multi", all_outcome.message)
                else:
                    all_candidate = RefinementCandidate(
                        all_outcome.final_image,
                        "refine_multi" if len(targets) > 1 else targets[0],
                        "Safe sequential multi-factor refinement",
                        {"selected_factors": [DISPLAY_NAMES.get(s.target_factor, s.target_factor) for s in all_outcome.steps] if all_outcome.steps else [DISPLAY_NAMES.get(k, k) for k in targets]},
                    )
                    # Candidate acceptance is based on the local scorer below.
                    # Calling the team APIs here added network latency, and their
                    # scores were discarded before the local safety check anyway.
                    # APIs still run when the user applies an accepted preview.
                    final_candidate_api = {
                        key: "Local ✅ (candidate safety check)" for key in final_results
                    }
                    verification_baseline = copy.deepcopy(local_baseline)
                    verification_scores = refinement_local_scorer(all_candidate.image)
                    verification_baseline["_ocr"] = evaluate_ocr(baseline_bgr)
                    verification_scores["_ocr"] = evaluate_ocr(all_candidate.image)
                    all_candidate.scores = verification_scores
                    all_candidate.readiness_improvement = round(
                        float(verification_scores["ocr_readiness_score"]) - float(verification_baseline["ocr_readiness_score"]), 1
                    )
                    all_candidate.non_target_changes = {
                        factor: round(
                            float(verification_scores[factor]["score"]) - float(verification_baseline[factor]["score"]), 1
                        ) for factor in REFINEMENT_FACTOR_KEYS
                    }
                    resolution_applied = any(step.target_factor == "resolution_score" for step in all_outcome.steps)
                    exception_requested = any(bool(step.parameters.get("cc_stability_exception_used")) for step in all_outcome.steps)
                    structural_requested = any(step.target_factor in ("matra_continuity_score", "zone_integrity_score", "connected_component_stability_score") for step in all_outcome.steps)
                    text_safe, text_safety_reason = _ocr_transcription_guard(baseline_bgr, all_candidate.image)
                    all_candidate.safe, exception_used = _active_refinement_safety(
                        verification_baseline, verification_scores, targets, exception_requested, structural_requested, resolution_requested=resolution_applied
                    )
                    all_candidate.safe = text_safe and all_candidate.safe and (resolution_applied or all_candidate.image.shape[:2] == baseline_bgr.shape[:2])
                    selected_gain_found = any(
                        float(verification_scores.get(k, {}).get("score", 0.0))
                        - float(verification_baseline.get(k, {}).get("score", 0.0)) >= 0.4
                        for k in targets
                    )
                    if all_candidate.safe and selected_gain_found:
                        all_candidate.safety_reason = f"Passed readiness, resolution, and factor safety checks{'; CC Stability exception used' if exception_used else ''}."
                    elif not text_safe:
                        all_candidate.safety_reason = text_safety_reason
                    elif not selected_gain_found:
                        all_candidate.safety_reason = "The active analysis pipeline found less than a 0.4-point gain in every selected factor."
                    else:
                        all_candidate.safety_reason = _active_refinement_rejection_reason(
                            verification_baseline, verification_scores, targets, resolution_requested=resolution_applied
                        )
                    if all_candidate.safe and selected_gain_found:
                        all_steps = [
                            {
                                "Factor": DISPLAY_NAMES.get(step.target_factor, step.target_factor),
                                "Method": step.method,
                                "Before": round(float(step.scores[step.target_factor]["score"]) - step.target_improvement, 1),
                                "After": round(float(step.scores[step.target_factor]["score"]), 1),
                                "Target Gain": f"+{step.target_improvement:.1f}" if step.target_improvement > 0 else f"{step.target_improvement:.1f}",
                                "Readiness Gain": f"+{step.readiness_improvement:.1f}" if step.readiness_improvement > 0 else f"{step.readiness_improvement:.1f}",
                                "parameters": step.parameters,
                            }
                            for step in all_outcome.steps
                        ]
                        factor_results = _selected_factor_results(targets, verification_baseline, verification_scores, all_outcome.steps)
                        failed_targets = [item["factor"] for item in factor_results if not item["improved"]]
                        _store_refinement_preview(
                            all_candidate, baseline_image, verification_baseline, final_candidate_api,
                            kind="multi", all_steps=all_steps, selected_factors=targets,
                            failed_factors=failed_targets, factor_results=factor_results,
                        )
                        all_candidate.parameters["cc_stability_exception_used"] = exception_used
                        st.session_state.refinement_parameters["cc_stability_exception_used"] = exception_used
                    else:
                        _store_unchanged_refinement_preview(
                            targets, baseline_image, baseline_results, api_status, "multi", all_candidate.safety_reason
                        )

            elif refinement_request in DISPLAY_NAMES:
                with st.spinner(f"✨ Generating and scoring {DISPLAY_NAMES[refinement_request]} candidates…"):
                    local_baseline = refinement_local_scorer(baseline_bgr)
                    outcome = evaluate_factor_refinement(
                        baseline_bgr, refinement_request, local_baseline, refinement_local_scorer, force=True
                    )
                candidate = outcome.best_candidate
                if candidate is None:
                    rejection = next((item.get("safety_reason") for item in outcome.evaluated if item.get("safety_reason")), outcome.message)
                    _store_unchanged_refinement_preview([refinement_request], baseline_image, baseline_results, api_status, "single", rejection)
                else:
                    # Use local scores for the safety decision. Team APIs run
                    # when the user applies the preview, so preview generation
                    # does not wait on remote services that cannot approve it.
                    final_candidate_api = {
                        key: "Local ✅ (candidate safety check)" for key in final_results
                    }
                    verification_baseline = copy.deepcopy(local_baseline)
                    verification_scores = refinement_local_scorer(candidate.image)
                    verification_baseline["_ocr"] = evaluate_ocr(baseline_bgr)
                    verification_scores["_ocr"] = evaluate_ocr(candidate.image)
                    assess_candidate(candidate, verification_baseline, verification_scores, baseline_image=baseline_bgr)
                    candidate.scores = verification_scores

                    # Recheck the active pipeline with the same strict application invariants,
                    # including legacy candidates whose local evaluator uses a wider tolerance.
                    resolution_requested = refinement_request == "resolution_score"
                    text_safe, text_safety_reason = _ocr_transcription_guard(baseline_bgr, candidate.image)
                    locally_safe, exception_used = _active_refinement_safety(
                        verification_baseline, verification_scores, [refinement_request],
                        bool(candidate.parameters.get("cc_stability_exception_used")),
                        refinement_request in ("matra_continuity_score", "zone_integrity_score", "connected_component_stability_score"),
                        resolution_requested=resolution_requested,
                    )
                    candidate.safe = candidate.safe and locally_safe and text_safe and (resolution_requested or candidate.image.shape[:2] == baseline_bgr.shape[:2])
                    selected_gain = (
                        float(verification_scores.get(refinement_request, {}).get("score", 0.0))
                        - float(verification_baseline.get(refinement_request, {}).get("score", 0.0))
                    )
                    candidate.safe = candidate.safe and selected_gain >= 0.5
                    candidate.parameters["cc_stability_exception_used"] = exception_used
                    if not text_safe:
                        candidate.safety_reason = text_safety_reason
                    elif not candidate.safe:
                        candidate.safety_reason = _active_refinement_rejection_reason(
                            verification_baseline, verification_scores, [refinement_request], resolution_requested=resolution_requested
                        )

                    if candidate.safe:
                        _store_refinement_preview(
                            candidate, baseline_image, verification_baseline, final_candidate_api, kind="single",
                            selected_factors=[refinement_request],
                        )
                        st.session_state.refinement_candidate_evaluated = outcome.evaluated
                    else:
                        _store_unchanged_refinement_preview(
                            [refinement_request], baseline_image, baseline_results, api_status, "single", candidate.safety_reason
                        )

        if st.session_state.refinement_preview_open:
            preview_image = st.session_state.refinement_candidate_img
            preview_baseline = st.session_state.refinement_baseline_results
            preview_results = st.session_state.refinement_candidate_results
            preview_factor = st.session_state.refinement_factor
            preview_kind = st.session_state.refinement_preview_kind

            st.markdown("---")
            st.markdown("### Refinement Preview")
            preview_left, preview_right = st.columns(2)
            with preview_left:
                st.image(
                    st.session_state.refinement_baseline_img,
                    caption="Current active image",
                    use_container_width=True,
                )
            with preview_right:
                st.image(preview_image, caption="Refined candidate", use_container_width=True)

            before_readiness = float(preview_baseline.get("ocr_readiness_score", 0.0))
            after_readiness = float(preview_results.get("ocr_readiness_score", 0.0))
            if preview_kind in ("all", "multi"):
                target_label = "Multi-Factor Refinement"
            else:
                target_label = DISPLAY_NAMES.get(preview_factor, preview_factor)
                st.markdown(
                    f"**Target factor:** {target_label} &nbsp; | &nbsp; "
                    f"**Before:** {preview_baseline.get(preview_factor, {}).get('score', 'N/A')} "
                    f"&nbsp; **After:** {preview_results.get(preview_factor, {}).get('score', 'N/A')}"
                )
            before_ocr = st.session_state.get("refinement_baseline_ocr", {})
            after_ocr = st.session_state.get("refinement_candidate_ocr", {})
            before_t = _normalize_ocr_text(before_ocr.get("text", ""))
            after_t = _normalize_ocr_text(after_ocr.get("text", ""))
            before_conf = float(before_ocr.get("confidence", 0.0) or 0.0)
            after_conf = float(after_ocr.get("confidence", 0.0) or 0.0)
            preview_safety = st.session_state.get("refinement_candidate_safety", "")
            ocr_guard_failed = preview_safety.startswith("OCR safety check failed:")

            # Tesseract's raw mean word confidence can shift with image resampling
            # even when the recognized transcript is unchanged. Do not show that
            # as a confidence loss for an identical normalized transcript.
            if before_t and after_t and before_t == after_t and after_conf < before_conf:
                after_conf = before_conf

            # If the candidate corrupted text or failed safety guard, Tesseract's raw confidence
            # must not mislead the user into thinking confidence increased.
            if ocr_guard_failed and after_conf > before_conf:
                after_conf = before_conf

            ocr_conf_delta = round(after_conf - before_conf, 1)

            read_col, ocr_col = st.columns(2)
            with read_col:
                st.markdown(
                    f"**OCR Readiness:** {before_readiness:.1f} → {after_readiness:.1f} "
                    f"({after_readiness - before_readiness:+.1f})"
                )
            with ocr_col:
                if before_ocr.get("available"):
                    delta_col = "#28a745" if ocr_conf_delta > 0 else ("#dc3545" if ocr_conf_delta < 0 else "#6c757d")
                    correction_adjusted = bool(after_ocr.get("confidence_adjustment", 0.0))
                    confidence_label = (
                        "Tesseract confidence (correction-aware)"
                        if correction_adjusted else "Tesseract mean word confidence"
                    )
                    st.markdown(
                        f"**{'Rejected candidate' if ocr_guard_failed else 'Candidate'} {confidence_label}:** {before_conf:.1f}% → {after_conf:.1f}% "
                        f"(<span style='color:{delta_col}; font-weight:bold;'>{ocr_conf_delta:+.1f}%</span>)",
                        unsafe_allow_html=True,
                    )
                    if correction_adjusted:
                        corrections = after_ocr.get("numeric_corrections", [])
                        correction_text = ", ".join(
                            f"{item.get('from')} → {item.get('to')} "
                            f"({'two-pass agreement' if item.get('consensus') else 'high-confidence pass'})"
                            for item in corrections
                        )
                        if correction_text:
                            st.caption(
                                f"Digit correction evidence: {correction_text}. "
                                f"Raw mean word confidence: {float(after_ocr.get('raw_confidence', after_conf)):.1f}%."
                            )

            if before_ocr.get("available") and (before_ocr.get("text") or after_ocr.get("text")):
                with st.expander("🔍 Live Tesseract OCR Output (Before vs. After)", expanded=(ocr_conf_delta != 0)):
                    ocr_t_left, ocr_t_right = st.columns(2)
                    with ocr_t_left:
                        st.markdown("**OCR Text Before:**")
                        st.code(before_ocr.get("text", "") or "[No text detected]", language="text")
                    with ocr_t_right:
                        st.markdown("**OCR Text After Refinement:**")
                        if ocr_guard_failed:
                            st.code("[Candidate rejected by the Hindi script or digit safety check. This text will not be applied.]", language="text")
                        else:
                            after_text = after_ocr.get("text", "") or "[No text detected]"
                            after_ocr_for_display = dict(after_ocr)
                            after_ocr_for_display["text"] = after_text
                            highlighted_text, has_text_changes, removed_words = _highlight_ocr_changes(
                                before_ocr, after_ocr_for_display
                            )
                            st.markdown(
                                '<div style="background:#1b1c24;color:#f3f4f6;'
                                'border-radius:8px;padding:14px 16px;min-height:150px;'
                                'white-space:pre-wrap;overflow-wrap:anywhere;'
                                'font-family:inherit;line-height:1.55;">'
                                f'{highlighted_text}</div>',
                                unsafe_allow_html=True,
                            )
                            if has_text_changes:
                                st.caption("Green: changed text with higher OCR confidence (possible correction). Yellow: changed text without a confidence gain; review it.")
                                if removed_words:
                                    st.caption("Removed in refinement: " + " ".join(removed_words))
                            else:
                                st.caption("No change in OCR text.")
            selected_factors = st.session_state.get("refinement_selected_factors", [])
            all_steps = st.session_state.get("refinement_all_steps", [])
            applied_names = [s.get("Factor") for s in all_steps if s.get("Factor")]
            improved_names, not_improved_names = _selected_refinement_messages(
                selected_factors, preview_baseline, preview_results, applied_factor_names=applied_names
            )
            if improved_names:
                st.success("Refined: " + ", ".join(improved_names))
            if not_improved_names:
                st.warning("Not refined: " + ", ".join(not_improved_names))
            if not improved_names:
                st.info("The image was left unchanged.")
            minor_shift_names=list(st.session_state.get("refinement_parameters", {}).get("minor_shifts", []))
            for step in st.session_state.get("refinement_all_steps", []):
                for factor_name in step.get("parameters", {}).get("minor_shifts", []):
                    if factor_name not in minor_shift_names: minor_shift_names.append(factor_name)
            if minor_shift_names:
                st.caption("Minor shifts: " + ", ".join(minor_shift_names) + " (noise removal changes how they are measured)")
            preview_parameters = st.session_state.get("refinement_parameters", {})
            if any(step.get("parameters", {}).get("deskew_prerequisite") for step in st.session_state.get("refinement_all_steps", [])):
                st.caption("Deskew prerequisite applied before Matra/Zone refinement.")
            if preview_parameters.get("cc_stability_exception_used"):
                cc_before = float(preview_baseline.get("connected_component_stability_score", {}).get("score", 0.0))
                cc_after = float(preview_results.get("connected_component_stability_score", {}).get("score", 0.0))
                cc_drop = max(0.0, cc_before - cc_after)
                st.caption(
                    f"CC Stability dropped by {cc_drop:.1f} because completing the headline merges broken fragments, which the scorer reads as less uniform."
                )

            table_rows = []
            for factor in REFINEMENT_FACTOR_KEYS:
                before = float(preview_baseline.get(factor, {}).get("score", 0.0))
                after = float(preview_results.get(factor, {}).get("score", 0.0))
                table_rows.append({
                    "Factor": DISPLAY_NAMES.get(factor, factor),
                    "Before": round(before, 1),
                    "After": round(after, 1),
                    "Change": round(after - before, 1),
                })
            table_rows.append({
                "Factor": "OCR Readiness",
                "Before": round(before_readiness, 1),
                "After": round(after_readiness, 1),
                "Change": round(after_readiness - before_readiness, 1),
            })
            if before_ocr.get("available"):
                table_rows.append({
                    "Factor": "Tesseract Confidence (%)",
                    "Before": round(before_conf, 1),
                    "After": round(after_conf, 1),
                    "Change": ocr_conf_delta,
                })
            st.dataframe(pd.DataFrame(table_rows), hide_index=True, use_container_width=True)

            apply_col, download_col, cancel_col = st.columns(3)

            with apply_col:
                if st.button("✅ Apply Refinement", key="refinement_apply", type="primary", use_container_width=True, disabled=bool(preview_parameters.get("no_safe_improvement") or ocr_guard_failed)):
                    with st.spinner("Applying refinement and rerunning the complete analysis pipeline…"):
                        _apply_refinement_candidate(preview_image, use_apis, image_name)
                    st.session_state.refinement_feedback = "Refinement applied and the active image was fully reanalyzed."
                    st.rerun()
            with download_col:
                img_buf = io.BytesIO()
                preview_image.save(img_buf, format="PNG", optimize=True)
                refined_bytes = img_buf.getvalue()
                refined_filename = _refined_output_filename(image_name)
                st.download_button(
                    "⬇️ Download Refined",
                    data=refined_bytes,
                    file_name=refined_filename,
                    mime="image/png",
                    key="refinement_preview_download",
                    on_click=_save_refined_download,
                    args=(refined_bytes, refined_filename),
                    use_container_width=True,
                    disabled=ocr_guard_failed,
                )
            with cancel_col:
                if st.button("Cancel", key="refinement_cancel", use_container_width=True):
                    _clear_refinement_preview()
                    st.session_state.refinement_feedback = "Refinement candidate discarded; the active analysis was unchanged."
                    st.rerun()

        # ── Active Analyzed Image & Text Density Crop ────────────────
        if not st.session_state.refinement_preview_open:
            st.markdown("---")
            if st.session_state.get("active_crop_feedback"):
                st.success(st.session_state.active_crop_feedback)
                st.session_state.active_crop_feedback = ""

            td_val = float(final_results.get("text_density_score", {}).get("score", 0.0))
            td_stat = final_results.get("text_density_score", {}).get("status", "—")
            td_raw = float(final_results.get("text_density_score", {}).get("raw_value", 0.0))
            w_act, h_act = analysis_img.size
            tag_state = (
                f"✨ Refined Active Image (Version #{st.session_state.refinement_apply_count})"
                if st.session_state.refinement_apply_count > 0
                else "📄 Active Analyzed Image"
            )

            hdr_col1, hdr_col2 = st.columns([2, 1])
            with hdr_col1:
                st.markdown(f"### 🖼️ {tag_state}")
                st.caption(
                    f"**Dimensions:** `{w_act} × {h_act} px` &nbsp;|&nbsp; "
                    f"**Text Density:** `{td_val:.1f} / 100` ({td_stat}, {td_raw:.1f}% coverage) &nbsp;|&nbsp; "
                    f"**Readiness:** `{float(final_results.get('ocr_readiness_score', 0.0)):.1f} / 100`"
                )
            with hdr_col2:
                btn_cols = st.columns([1, 1]) if st.session_state.refinement_history else [st.container()]
                if st.session_state.refinement_history:
                    with btn_cols[0]:
                        if st.button("↩️ Undo Last", help="Revert to previous image snapshot", use_container_width=True):
                            last_snap = st.session_state.refinement_history.pop()
                            _restore_analysis_snapshot(last_snap)
                            st.session_state.refinement_apply_count = max(0, st.session_state.refinement_apply_count - 1)
                            st.toast("↩️ Reverted to previous image state.")
                            st.rerun()
                buf_act = io.BytesIO()
                analysis_img.save(buf_act, format="PNG", optimize=True)
                target_dl = btn_cols[1] if st.session_state.refinement_history else btn_cols[0]
                with target_dl:
                    active_is_refined = bool(st.session_state.refinement_history)
                    active_bytes = buf_act.getvalue()
                    active_filename = (
                        _refined_output_filename(image_name)
                        if active_is_refined
                        else f"active_{image_name.rsplit('.', 1)[0]}.png"
                    )
                    st.download_button(
                        "⬇️ Download Image",
                        data=active_bytes,
                        file_name=active_filename,
                        mime="image/png",
                        key=f"btn_dl_active_{st.session_state.refinement_apply_count}",
                        on_click=_save_refined_download if active_is_refined else None,
                        args=(active_bytes, active_filename) if active_is_refined else None,
                        use_container_width=True,
                    )

            crop_active = st.checkbox(
                "✂️ Crop image to optimize Text Density (remove excess margins)",
                value=st.session_state.get("show_active_crop", False),
                key="active_crop_chk",
                help="Crop closer to text boundaries to eliminate whitespace and directly increase the Text Density score.",
            )
            st.session_state.show_active_crop = crop_active

            if crop_active:
                st.info("💡 **Drag the crop box tighter around the text lines** to remove empty borders. The real-time estimator below shows your expected Text Density gain before applying!")
                if CROPPER_OK:
                    cropped = st_cropper(
                        analysis_img,
                        realtime_update=True,
                        box_color="#00C4B4",
                        aspect_ratio=None,
                        key=f"active_cropper_{st.session_state.refinement_apply_count}",
                    )
                    c_prv, c_dtl = st.columns([2, 1])
                    with c_prv:
                        st.image(cropped, caption="Crop Region Preview (live)", use_container_width=True)
                    with c_dtl:
                        cw, ch = cropped.size
                        dw = cw - w_act
                        dh = ch - h_act
                        st.metric("New Dimensions", f"{cw} × {ch} px", delta=f"{dw:+d} × {dh:+d} px")
                        crop_bgr = pil_to_bgr(cropped)
                        est_td = text_density_score(crop_bgr)
                        est_res = resolution_score(crop_bgr)
                        delta_td = round(float(est_td["score"]) - float(td_val), 1)
                        current_res = float(final_results.get("resolution_score", {}).get("score", 0.0))
                        density_col, resolution_col = st.columns(2)
                        with density_col:
                            st.metric(
                                "Estimated Text Density",
                                f"{est_td['score']:.1f} / 100",
                                delta=f"{delta_td:+.1f} pts ({est_td['status']})"
                            )
                        with resolution_col:
                            st.metric(
                                "Estimated Resolution",
                                f"{est_res['score']:.1f} / 100",
                                delta=f"{float(est_res['score']) - current_res:+.1f} pts ({est_res['status']})"
                            )
                        st.caption(f"Estimated text coverage: `{est_td['raw_value']:.1f}%` (ideal: 15–25%)")

                        act_c1, act_c2 = st.columns(2)
                        with act_c1:
                            if st.button("✅ Apply Crop", key="btn_apply_crop_confirm", type="primary", use_container_width=True):
                                with st.spinner("Applying crop and re-running complete analysis & OCR…"):
                                    _apply_cropped_active_image(cropped, use_apis, image_name)
                        with act_c2:
                            if st.button("Cancel", key="btn_cancel_crop_confirm", use_container_width=True):
                                st.session_state.show_active_crop = False
                                st.rerun()
                else:
                    w, h = analysis_img.size
                    sl_c1, sl_c2 = st.columns(2)
                    with sl_c1:
                        c_left = st.slider("Left Margin", 0, w - 1, 0, key="act_crop_sl_l")
                        c_top = st.slider("Top Margin", 0, h - 1, 0, key="act_crop_sl_t")
                    with sl_c2:
                        c_right = st.slider("Right Margin", 1, w, w, key="act_crop_sl_r")
                        c_bottom = st.slider("Bottom Margin", 1, h, h, key="act_crop_sl_b")
                    if c_right <= c_left: c_right = c_left + 1
                    if c_bottom <= c_top: c_bottom = c_top + 1
                    cropped = analysis_img.crop((c_left, c_top, c_right, c_bottom))
                    c_prv, c_dtl = st.columns([2, 1])
                    with c_prv:
                        st.image(cropped, caption="Crop Region Preview (live)", use_container_width=True)
                    with c_dtl:
                        cw, ch = cropped.size
                        st.metric("New Dimensions", f"{cw} × {ch} px", delta=f"{cw - w:+d} × {ch - h:+d} px")
                        crop_bgr = pil_to_bgr(cropped)
                        est_td = text_density_score(crop_bgr)
                        est_res = resolution_score(crop_bgr)
                        delta_td = round(float(est_td["score"]) - float(td_val), 1)
                        current_res = float(final_results.get("resolution_score", {}).get("score", 0.0))
                        density_col, resolution_col = st.columns(2)
                        with density_col:
                            st.metric("Estimated Text Density", f"{est_td['score']:.1f} / 100", delta=f"{delta_td:+.1f} pts ({est_td['status']})")
                        with resolution_col:
                            st.metric("Estimated Resolution", f"{est_res['score']:.1f} / 100", delta=f"{float(est_res['score']) - current_res:+.1f} pts ({est_res['status']})")
                        act_c1, act_c2 = st.columns(2)
                        with act_c1:
                            if st.button("✅ Apply Crop", key="btn_apply_crop_confirm_sl", type="primary", use_container_width=True):
                                with st.spinner("Applying crop and re-running complete analysis & OCR…"):
                                    _apply_cropped_active_image(cropped, use_apis, image_name)
                        with act_c2:
                            if st.button("Cancel", key="btn_cancel_crop_confirm_sl", use_container_width=True):
                                st.session_state.show_active_crop = False
                                st.rerun()
            else:
                st.image(analysis_img, caption="Current Active Document Image (used for factor scoring & OCR)", use_container_width=True)

            st.markdown("<br>", unsafe_allow_html=True)


        # ── Tabs ─────────────────────────────────
        tab1, tab2, tab3 = st.tabs([
            "🔬 Factor Details",
            "📝 Extracted Text Quality",
            "💡 Recommendations",
        ])

        with tab1:
            st.markdown("Click any factor to see its detailed explanation:")
            for key, display in DISPLAY_NAMES.items():
                r      = final_results.get(key, {})
                sc     = r.get("score", 0)
                st_txt = r.get("status","—")
                src    = api_status.get(key,"local") if api_status else "local"
                col    = score_color(float(sc))
                # Get rich description based on score range
                rich_desc = get_factor_description(key, float(sc))
                with st.expander(f"**{display}** — {sc}/100   ({st_txt})"):
                    ca, cb = st.columns([3,1])
                    with ca:
                        # Rich description box
                        st.markdown(
                            f'<div class="desc-box">{rich_desc}</div>',
                            unsafe_allow_html=True)
                        if key == "stroke_width_score":
                            details = r.get("details", {})
                            sw_px = details.get("median_stroke_width_px")
                            ch_px = details.get("median_char_height_px")
                            ratio = details.get("stroke_to_height_ratio", r.get("raw_value"))
                            if sw_px is not None and ch_px is not None and ch_px > 0:
                                st.caption(
                                    f"📊 **Stroke Width:** `{sw_px:.2f} px` &nbsp;|&nbsp; "
                                    f"**Character Height:** `{ch_px:.1f} px`"
                                )
                            elif r.get("raw_value") is not None:
                                st.caption(f"📊 Raw value: {r['raw_value']}  {r.get('unit','')}")
                        else:
                            if r.get("raw_value") is not None:
                                st.caption(f"📊 Raw value: {r['raw_value']}  {r.get('unit','')}")
                        st.caption(f"🔌 Source: {src}")
                    with cb:
                        st.markdown(f"<div style='text-align:center;font-size:36px;font-weight:700;color:{col};'>{sc}</div>", unsafe_allow_html=True)
                        st.progress(int(min(sc, 100)))
                        st.markdown("<div style='text-align:center;font-size:12px;color:#6B7280;'>out of 100</div>", unsafe_allow_html=True)

        with tab2:
            if ocr_conf is not None:
                word_details = st.session_state.get("ocr_word_details", [])

                # ── Side-by-Side View ──
                col_left, col_right = st.columns([1, 1])

                with col_left:
                    st.markdown("#### 🖼️ Original Image")
                    st.image(analysis_img, caption="Analyzed Image Region", use_container_width=True)

                with col_right:
                    st.markdown("#### 🔤 Extracted Text")
                    if ocr_text and ocr_text.strip():
                        st.text_area("Extracted Text", ocr_text, height=220)
                    else:
                        st.info("ℹ️ Tesseract ran successfully, but no readable text was detected in the provided image.")

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### 🏷️ Word-Level Recognition Confidence")
                st.caption(
                    "**Confidence Tiers:** "
                    "<span style='background:#D1FAE5;color:#065F46;padding:2px 8px;border-radius:4px;font-weight:600;'>🟢 High (≥80%) — Accurate</span> &nbsp; "
                    "<span style='background:#FEF3C7;color:#92400E;padding:2px 8px;border-radius:4px;font-weight:600;'>🟡 Medium (50–79%) — Minor Ambiguity</span> &nbsp; "
                    "<span style='background:#FEE2E2;color:#991B1B;padding:2px 8px;border-radius:4px;font-weight:600;'>🔴 Low (<50%) — Inaccurate / Misrecognized</span>",
                    unsafe_allow_html=True,
                )
                if word_details:
                    st.markdown(generate_word_confidence_html(word_details), unsafe_allow_html=True)
                else:
                    st.info("No token-level confidence details available.")
            else:
                st.warning(
                    "⚠️ **Tesseract OCR executable was not automatically detected on this system.**\n\n"
                    "**To fix this on any machine:**\n"
                    "1. Install Tesseract OCR for Windows (e.g. from UB-Mannheim / GitHub) or Linux (`sudo apt install tesseract-ocr`).\n"
                    "2. Or place `tesseract.exe` into a `tesseract/` or `bin/` folder inside this project directory.\n"
                    "3. Run the automated zero-setup script (`run.bat` or `python run.py`) which automatically sets paths."
                )

        with tab3:
            for rec in recs:
                is_warn = not rec.startswith("✅")
                box_cls = "rec-box warn" if is_warn else "rec-box"
                clean = rec.replace("**","<b>",1).replace("**","</b>",1)
                st.markdown(f'<div class="{box_cls}">{clean}</div>',
                            unsafe_allow_html=True)

        # ── PDF Export ───────────────────────────
        st.markdown("---")
        st.markdown("#### Export Report")
        pdf_bytes = generate_pdf_report(
            image_name, final_results, ocr_readiness, ocr_conf, recs
        )
        st.download_button(
            "📄 Download PDF Report",
            data=pdf_bytes,
            file_name=f"ocr_report_{image_name.rsplit('.',1)[0]}.pdf",
            mime="application/pdf",
            width="stretch",
        )


# ════════════════════════════════════════════════
# PAGE 2 — History & Correlation
# ════════════════════════════════════════════════
elif "📊 History" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>📊 History & Correlation Analysis</h1>
      <p>All past analyses · CSV download · Factor vs OCR accuracy correlation</p>
    </div>""", unsafe_allow_html=True)

    df = load_results()
    if df is None:
        st.info("No results yet. Analyse some images first!")
        st.stop()

    # Side-by-side layout: Table on the left, Correlation graph on the right
    col_hist, col_corr = st.columns([1.1, 0.9], gap="large")

    with col_hist:
        st.markdown(f"**{len(df)} analyses stored in results.csv**")
        df_display = df.copy()
        float_cols = df_display.select_dtypes(include=["float", "float64", "float32"]).columns
        df_display[float_cols] = df_display[float_cols].round(1)
        st.dataframe(df_display, use_container_width=True)

        csv_bytes = df.to_csv(index=False).encode()
        st.download_button("⬇️ Download CSV", csv_bytes, "results.csv", "text/csv")

    with col_corr:
        st.markdown("### Factor ↔ OCR Confidence Correlation")
        corr = compute_correlations()
        if corr is None:
            st.info("Need at least 3 analyses with Tesseract data to compute correlations.")
        else:
            fig = go.Figure(go.Bar(
                x=corr.values,
                y=[DISPLAY_NAMES.get(k,k) for k in corr.index],
                orientation="h",
                marker=dict(color=[score_color(abs(v)*100) for v in corr.values]),
            ))
            fig.update_layout(
                title="Pearson Correlation with OCR Confidence",
                xaxis=dict(range=[-1,1], title="Correlation Coefficient"),
                yaxis=dict(autorange="reversed"),
                height=350,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=35, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Closer to +1.0 means the factor is a stronger positive predictor of OCR accuracy.")

            corr_df = pd.DataFrame({
                "Factor":      [DISPLAY_NAMES.get(k,k) for k in corr.index],
                "Correlation": [round(v,3) for v in corr.values],
                "Strength":    ["Strong" if abs(v)>0.7 else "Moderate" if abs(v)>0.4 else "Weak"
                                for v in corr.values],
            })
            st.dataframe(corr_df, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════
# PAGE 3 — About Factors
# ════════════════════════════════════════════════
elif "📖 About" in nav:

    # Compact top header: Title and Dropdown side-by-side
    top_c1, top_c2 = st.columns([1.6, 1.0], vertical_alignment="center")
    with top_c1:
        st.markdown(
            '<div style="padding:4px 0;"><h2 style="margin:0; padding:0; color:#00C4B4; font-size:22px;">📖 About Quality Factors</h2>'
            '<p style="margin:2px 0 0 0; font-size:12px; color:#9CA3AF;">Methodology · Formulas · Significance · Ideal Ranges</p></div>',
            unsafe_allow_html=True
        )
    with top_c2:
        selected = st.selectbox(
            "Select a Quality Factor",
            options=list(FACTOR_INFO.keys()),
            format_func=lambda k: FACTOR_INFO[k]["display_name"],
            label_visibility="collapsed",
        )

    info = FACTOR_INFO[selected]
    source_text = info.get("score_source", "Local Engine (Built-in)")
    is_local = "Local" in source_text
    badge_bg = "#F3F4F6" if is_local else "#EFF6FF"
    badge_fg = "#374151" if is_local else "#1D4ED8"
    icon = "⚡" if is_local else "📡"

    # ── Main Factor Overview Card (Compact) ──
    with st.container(border=True):
        hdr_col, badge_col = st.columns([1.4, 1.0], vertical_alignment="center")
        with hdr_col:
            st.markdown(f'<h3 style="margin:0; padding:0; font-size:18px; color:#FFFFFF;">📐 {info["display_name"]}</h3>', unsafe_allow_html=True)
        with badge_col:
            st.markdown(
                f'<div style="text-align:right;"><span style="display:inline-block;background:{badge_bg};color:{badge_fg};'
                f'font-size:11px;font-weight:600;padding:2px 10px;border-radius:20px;">{icon} Score Source: {source_text}</span></div>',
                unsafe_allow_html=True
            )
        st.markdown(f'<p style="margin:6px 0 0 0; font-size:12.5px; color:#D1D5DB; line-height:1.4;">{info["definition"]}</p>', unsafe_allow_html=True)

    # ── 2-column detail section ──
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        with st.container(border=True):
            st.markdown('<h4 style="margin:0 0 4px 0; font-size:14px; color:#00C4B4;">📌 Why This Factor Matters</h4>', unsafe_allow_html=True)
            st.markdown(f'<p style="font-size:11.5px; line-height:1.45; color:#E5E7EB; margin:0 0 8px 0;">{info["importance"]}</p>', unsafe_allow_html=True)
            st.markdown('<h4 style="margin:6px 0 4px 0; font-size:14px; color:#00C4B4;">🎯 Effect on OCR</h4>', unsafe_allow_html=True)
            st.markdown(f'<p style="font-size:11.5px; line-height:1.45; color:#E5E7EB; margin:0;">{info["ocr_impact"]}</p>', unsafe_allow_html=True)

    with c2:
        with st.container(border=True):
            st.markdown('<h4 style="margin:0 0 4px 0; font-size:14px; color:#00C4B4;">🧮 Calculation Method</h4>', unsafe_allow_html=True)
            st.code(info["formula"], language=None)
            st.markdown(f'<div style="background:#064E3B; border-left:3px solid #10B981; border-radius:6px; padding:6px 10px; font-size:11.5px; color:#D1FAE5; margin-top:6px;"><b>✅ Ideal Range:</b> {info["ideal_range"]}</div>', unsafe_allow_html=True)

    st.markdown('<h4 style="margin:10px 0 4px 0; font-size:14px; color:#00C4B4;">📋 All 10 Factors at a Glance</h4>', unsafe_allow_html=True)
    rows = [{
        "Factor":       v["display_name"],
        "Score Source": v.get("score_source", "Local Engine"),
        "Weight":       f"{int(WEIGHTS[k]*100)}%",
        "Ideal Range":  v["ideal_range"].split(".")[0],
    } for k,v in FACTOR_INFO.items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", height=180, hide_index=True)


# ════════════════════════════════════════════════
# PAGE 4 — API Status
# ════════════════════════════════════════════════
elif "🔌 API Status" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>🔌 Departmental REST API Status</h1>
      <p>Configuration · Live ping · Expected request & response formats</p>
    </div>""", unsafe_allow_html=True)

    urls = get_current_urls()
    st.markdown("### API Configuration")
    api_map = pd.DataFrame([
        {"Departmental Service":"Stroke & Density Service",   "Factors":"Stroke Width, Text Density",
         "URL":urls["vivek"],   "Method":"POST", "Field":"file", "Port":"8001"},
        {"Departmental Service":"Blur & Contrast Service",   "Factors":"Blur, Contrast",
         "URL":urls["mansi"],   "Method":"POST", "Field":"file", "Port":"8000"},
        {"Departmental Service":"Matra & Zone Service",   "Factors":"Matra Continuity, Zone Integrity",
         "URL":urls["krish"],   "Method":"POST", "Field":"file", "Port":"8002"},
        {"Departmental Service":"CC Stability & Skew Service", "Factors":"CC Stability, Skew Penalty",
         "URL":urls["tanusha"], "Method":"POST", "Field":"file", "Port":"9001"},
        {"Departmental Service":"Noise & Resolution Engine",    "Factors":"Noise, Resolution",
         "URL":"Local Engine (Built-in)", "Method":"—", "Field":"—", "Port":"—"},
    ])
    st.dataframe(api_map, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("### Live Connectivity Check")
    if st.button("🔄 Ping All APIs Now"):
        import requests as req
        tests = [
            ("Stroke & Density Service",   urls["vivek"]),
            ("Blur & Contrast Service",   urls["mansi"]),
            ("Matra & Zone Service",   urls["krish"]),
            ("CC Stability & Skew Service", urls["tanusha"]),
        ]
        for name, url in tests:
            # Ping the actual API endpoint directly using HEAD/GET
            # Do NOT strip the port — keep full URL including port number
            try:
                r = req.get(url, timeout=5)
                st.success(f"**{name}** ({url}): Server reachable ✅")
            except req.exceptions.ConnectionError:
                st.error(f"**{name}** ({url}): Unreachable ❌ — Server not running")
            except req.exceptions.Timeout:
                st.error(f"**{name}** ({url}): Unreachable ❌ — Connection timed out")
            except Exception as e:
                # 405/422 means server IS running but endpoint needs POST not GET — that's fine!
                if hasattr(e, 'response') and e.response is not None:
                    st.success(f"**{name}** ({url}): Server reachable ✅")
                else:
                    st.error(f"**{name}** ({url}): Unreachable ❌ — {type(e).__name__}")

    st.markdown("---")
    st.markdown("### Expected Response Formats")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Stroke & Density** `POST /analyze-image`")
        st.code('{\n  "filename": "image.png",\n  "stroke_width": 72.5,\n  "text_density": 85.1\n}', language="json")
    with c2:
        st.markdown("**Blur & Contrast** `POST /analyze`")
        st.code('{\n  "blur_score": 88.0,\n  "contrast_score": 74.3\n}', language="json")
    with c3:
        st.markdown("**Matra & Zone** `POST /scores`")
        st.code('{\n  "matra_continuity_score": 91.2,\n  "zone_integrity_score": 78.5\n}', language="json")
    with c4:
        st.markdown("**CC Stability & Skew** `POST /analyze`")
        st.code('{\n  "connected_component_stability_score": 84.0,\n  "skew_penalty_score": 91.5\n}', language="json")

    st.markdown("---")
    st.info("ℹ️ If any API is offline during analysis, the platform automatically falls back to the local algorithm for that factor.")

# ════════════════════════════════════════════════
# PAGE 5 — Settings
# ════════════════════════════════════════════════
elif "⚙️ Settings" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>⚙️ Settings — Team IP Addresses</h1>
      <p>Update your teammates' IP addresses here — no code editing needed ever again</p>
    </div>""", unsafe_allow_html=True)

    cfg = load_config()

    st.markdown("### How to find a teammate's IP address")
    st.code("ipconfig        # Windows — look for IPv4 Address\nifconfig        # Mac / Linux", language="bash")
    st.info("📌 Ask each teammate to run the command above and send you their **IPv4 Address** (looks like 192.168.x.x)")

    st.markdown("---")
    st.markdown("### Enter IP Addresses")
    st.markdown("Leave as `127.0.0.1` if that person is running on **your laptop**.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🟢 Vivek** — Port 8001 — Stroke Width & Text Density")
        vivek_ip = st.text_input("Vivek's IP Address", value=cfg["vivek_ip"],
                                  placeholder="e.g. 192.168.1.105")

        st.markdown("**🟡 Mansi** — Port 8000 — Blur & Contrast")
        mansi_ip = st.text_input("Mansi's IP Address", value=cfg["mansi_ip"],
                                  placeholder="e.g. 192.168.1.108")

    with col2:
        st.markdown("**🔵 Krish** — Port 8002 — Matra & Zone Integrity")
        krish_ip = st.text_input("Krish's IP Address", value=cfg["krish_ip"],
                                  placeholder="e.g. 192.168.1.112")

        st.markdown("**🩷 Tanusha** — Port 9001 — CC Stability & Skew")
        tanusha_ip = st.text_input("Tanusha's IP Address", value=cfg["tanusha_ip"],
                                    placeholder="e.g. 192.168.1.115")

    st.markdown("---")
    st.markdown("**Preview — URLs that will be used after saving:**")
    preview = build_urls({
        "vivek_ip": vivek_ip, "mansi_ip": mansi_ip,
        "krish_ip": krish_ip, "tanusha_ip": tanusha_ip
    })
    for name, url in preview.items():
        st.code(f"{name.capitalize()}: {url}")

    if st.button("💾 Save IP Addresses", type="primary", width="stretch"):
        new_cfg = {
            "vivek_ip":   vivek_ip.strip(),
            "mansi_ip":   mansi_ip.strip(),
            "krish_ip":   krish_ip.strip(),
            "tanusha_ip": tanusha_ip.strip(),
        }
        save_config(new_cfg)
        st.success("✅ Saved! The app will now use these IPs automatically — no restart needed.")

    st.markdown("---")
    st.markdown("### Test Connections after Saving")
    if st.button("🔄 Test All Connections Now", width="stretch"):
        import requests as req
        saved_urls = get_current_urls()
        for name, url in saved_urls.items():
            try:
                r = req.get(url, timeout=5)
                st.success(f"**{name.capitalize()}** ({url}): ✅ Reachable")
            except req.exceptions.ConnectionError:
                st.error(f"**{name.capitalize()}** ({url}): ❌ Server not running")
            except req.exceptions.Timeout:
                st.error(f"**{name.capitalize()}** ({url}): ❌ Timed out")
            except Exception as e:
                if hasattr(e, 'response') and e.response is not None:
                    st.success(f"**{name.capitalize()}** ({url}): ✅ Reachable")
                else:
                    st.error(f"**{name.capitalize()}** ({url}): ❌ {type(e).__name__}")
