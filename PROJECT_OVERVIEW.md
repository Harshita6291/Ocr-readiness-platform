# Technical Documentation: OCR Image Quality Assessment and Refinement Platform

> **Source-Verified Reference Document**
> Every module, function name, mathematical formula, weight, safety rule, UI control, and file path documented below is derived directly from inspecting the source code in `d:\ocr-readiness-platform`. Where internal documentation (`README.md`, `factor_info.py`) or the existing report (`Internship report_Harshita.docx`) diverges from the live implementation, the discrepancy is explicitly noted in **Section 21**.

---

## 1. Project Overview, Objectives, and Problem Statement

### 1.1 Project Overview
The **OCR Image Quality Assessment and Refinement Platform** is an interactive, Python-based preflight diagnostic and image restoration web application built with **Streamlit**, **OpenCV**, **NumPy/SciPy**, and **Tesseract OCR**. Designed primarily for printed and scanned **Hindi (Devanagari)** and **English** document workflows in the SNLP Department (C-DAC Noida), the platform evaluates a document image across **10 deterministic computer-vision quality factors**, aggregates them into a **0–100 OCR Readiness Score**, pairs those diagnostics with live **Tesseract OCR** confidence/transcript inspection, and offers a **closed-loop, safety-gated refinement pipeline** with human-in-the-loop preview before mutating the active image.

### 1.2 Problem Statement
Optical Character Recognition (OCR) engines operate solely on raster pixel matrices and suffer sharp accuracy degradation when inputs exhibit optical blur, sensor or impulse noise, low character sampling resolution, uneven illumination or faded contrast, eroded/over-inked strokes, sparse/cluttered framing, or rotational skew. In **Devanagari (Hindi)** documents, these defects cause script-specific structural failures:
- **Shirorekha fragmentation:** Breaks in the upper horizontal headline (`शिरोरेखा`) cause Tesseract's Devanagari LSTM model to split single words into fragmented character clusters.
- **Modifier (Matra) loss:** Narrow upper vowel marks/diacritics (`े`, `ै`, `ो`, `ौ`, `ं`, `ँ`) and lower modifiers (`ु`, `ू`, `ृ`, `्`, `़`) are easily eroded or swallowed by aggressive noise filters or tight cropping.
- **Coupled enhancement side effects:** Blindly applying preprocessing (e.g., unsharp masking, denoising, or morphology) can raise noise, merge character components, or distort glyphs into Latin lookalikes—reducing OCR readability while appearing visually sharper.

### 1.3 Core Objectives (Code-Implemented)
1. **Ten-Factor Explainable Quality Engine (`factors.py`):** Quantify 6 general document-quality factors and 4 Devanagari/layout-oriented structural factors on a normalized `0–100` scale.
2. **Calibrated OCR Readiness Score (`factors.py`, `api_integration.py`):** Combine all 10 factors via empirically tuned weights summing to `1.00` into a unified `0–100` index with four tiers (`Excellent`, `Good`, `Average`, `Poor`).
3. **Actionable Diagnostics & Recommendations (`factors.py`, `descriptions.py`, `short_descriptions.py`):** Map score bands and cross-factor conditions into prioritized remediation advice.
4. **Integrated Tesseract OCR Inspection (`ocr_engine.py`, `app.py`):** Extract live transcripts, bounding boxes, token-level confidences, language composition, and digit-reread corrections.
5. **Closed-Loop Safe Image Refinement (`refinement.py`, `app.py`):** Generate targeted restoration candidates for user-selected factors (`< 81`), pre-screen them, re-score all 10 factors, verify OCR transcript/confidence safety, and show side-by-side comparisons before user approval.
6. **Hybrid Distributed Microservice Adapter (`api_integration.py`, `config_manager.py`, `mock_team_apis.py`):** Query 4 team REST endpoints for 8 factors while retaining local fallback in `factors.py` whenever any endpoint is offline or malformed.
7. **Batch Evaluation, History Logging & PDF Export (`app.py`, `storage.py`, `report.py`):** Support multi-image comparison dashboards, persistent CSV logging (`results.csv`), Pearson correlation analysis against OCR confidence, and single/batch PDF diagnostic reports.

---

## 2. Complete Project Directory Structure

The live workspace at `d:\ocr-readiness-platform\` contains the following files and folders (excluding Python bytecode cache `__pycache__/` and `.git/` internals):

```text
d:\ocr-readiness-platform\
├── app.py                        # Main Streamlit 5-page web application (2,646 lines)
├── factors.py                    # 10 local quality factor scorers, WEIGHTS, recommendation engine (1,594 lines)
├── ocr_engine.py                 # Unified Tesseract discovery, caching, OCR & numeric reread correction (393 lines)
├── refinement.py                 # Active closed-loop refinement candidates, safety gates, multi-factor sequence (1,647 lines)
├── refinement_legacy.py          # Legacy refinement utilities, image helpers, fallback candidate policy (1,230 lines)
├── api_integration.py            # HTTP client & per-member JSON adapters for 4 REST APIs + local fallback (235 lines)
├── config_manager.py             # Reads/writes teammate IPs in config.json and builds URLs (68 lines)
├── config.json                   # Runtime IP configuration (vivek_ip, mansi_ip, krish_ip, tanusha_ip)
├── mock_team_apis.py             # Localhost multi-threaded HTTP server simulating all 4 team APIs (205 lines)
├── storage.py                    # CSV persistence (results.csv) and Pearson correlation calculator (111 lines)
├── report.py                     # ReportLab single-image and batch PDF report generator (371 lines)
├── factor_info.py                # Educational documentation dictionary for About Factors page & card drawers (305 lines)
├── descriptions.py               # Score-tier detailed human-readable descriptions (304 lines)
├── short_descriptions.py         # One-line score-tier descriptions shown on factor cards (74 lines)
├── sr_upscaler.py                # Standalone Real-ESRGAN / Lanczos super-resolution wrapper (186 lines; NOT imported by app)
├── overlay.py                    # Standalone visual overlay generators (198 lines; NOT imported by app)
├── debug_factors.py              # CLI visual debugging utility for 4 structural/skew factors (918 lines)
├── run.py                        # Cross-platform Python bootstrapper (creates .venv, installs deps, starts mock APIs + app)
├── run.bat                       # Windows batch setup & launcher
├── run.sh                        # Linux/macOS bash setup & launcher
├── streamlit.bat                 # Windows helper forwarding CLI args to .venv Streamlit
├── requirements.txt              # Core pip dependency list (12 packages)
├── README.md                     # Repository documentation (partially outdated; see Section 21)
├── results.csv                   # Persistent analysis history log (~203 KB, 2,013 valid rows)
├── RealESRGAN_x4plus.pth         # Pretrained RRDBNet x4 super-resolution model weights (~67 MB; used only by sr_upscaler.py)
├── test_noise_refinement.py      # Standalone synthetic noise-refinement verification script (346 lines)
├── run_test_defects_eval.py      # Controlled defect evaluation runner (broken: missing images/test_defects/)
├── run_refinement_eval.py        # Multi-image refinement assertion runner (broken: missing baseline_scores.json & test_defects/)
├── Format of Final Project Report 2026-2027.doc   # Banasthali Vidyapith report format guidelines (legacy .doc)
├── Internship report_Harshita.docx                # Existing C-DAC internship report (480 paragraphs, 18 tables)
├── .gitignore                    # Ignores __pycache__/, *.pyc, *.pyo, .venv/, venv/, results.csv
├── .venv\                        # Pre-configured Python virtual environment (includes torch, basicsr, realesrgan)
├── tessdata\                     # Bundled Tesseract language models
│   ├── eng.traineddata           # English model (~4.1 MB)
│   ├── hin.traineddata           # Hindi / Devanagari model (~1.1 MB)
│   └── osd.traineddata           # Orientation & Script Detection model (~10.6 MB)
├── tesseract\                    # Portable Windows Tesseract OCR 5 binary, DLLs, training tools & docs
└── images\                       # 16 sample PNG test images (1.png, 2.png, 3.png, 5.png, 7.png–9.png, 11.png–16.png, test_1.png–test_3.png)
```

---

## 3. Technologies, Libraries, and Frameworks Used

### 3.1 Declared Dependencies (`requirements.txt`)
| Package | Role in Codebase |
| :--- | :--- |
| `streamlit` | Web UI framework, multipage navigation, session state, file uploaders, download buttons, tabs, progress bars. |
| `opencv-python` (`cv2`) | Core computer vision: grayscale conversion, Otsu/adaptive thresholding, Canny, Laplacian, bilateral/Gaussian/median/NLM filters, distance transforms, morphology, connected components, `warpAffine`, `inpaint`, `CLAHE`. |
| `pillow` (`PIL`) | Image decoding (`Image.open`), RGB conversions, thumbnails, cropping, PNG byte serialization. |
| `numpy` | Matrix/array math, percentiles, median/MAD statistics, vector masking, projection profiles. |
| `pandas` | CSV history parsing (`storage.py`), batch comparison matrices (`DataFrame.style`), correlation tables. |
| `plotly` | Horizontal bar chart for Pearson factor-to-OCR confidence correlations (`app.py`); unused `make_radar()` polar chart. |
| `reportlab` | Programmatic A4 PDF generation (`SimpleDocTemplate`, `Table`, `Paragraph`, `HRFlowable`) in `report.py`. |
| `requests` | HTTP `POST` image uploads (`API_TIMEOUT = 10` s) and `GET` health pings in `api_integration.py` and `app.py`. |
| `scikit-image` | Listed in `requirements.txt`; not directly imported in active Python modules. |
| `pytesseract` | Python bindings invoking local `tesseract.exe` (`image_to_data`, `image_to_string`). |
| `streamlit-cropper` | Interactive drag-box ROI cropping before initial analysis and during post-analysis Text Density optimization (`app.py`). |
| `scipy` | `gaussian_filter1d` and `find_peaks` used in `factors.py` imports and `refinement.py` (`_detect_text_lines`, `_gap_limit_from_distribution`, `_projection_skew`). |

### 3.2 Python Standard Library & Bundled Runtimes
- **Standard Library:** `http.server` (`ThreadingHTTPServer`, `BaseHTTPRequestHandler`), `threading`, `json`, `csv`, `hashlib` (`sha1`), `difflib` (`SequenceMatcher`), `unicodedata`, `re`, `dataclasses`, `io`, `os`, `sys`, `shutil`, `pathlib`, `copy`, `datetime`, `math`, `argparse`, `html`.
- **OCR Runtime:** Bundled Windows Tesseract 5 executable (`tesseract/tesseract.exe`, `libtesseract-5.dll`) and `tessdata/` models (`hin`, `eng`, `osd`).

### 3.3 Optional / Unwired Dependencies (`.venv` only)
- **`torch`, `basicsr`, `realesrgan`:** Installed inside `.venv` (verified working) and imported lazily inside `sr_upscaler.get_upscaler()` to run `RRDBNet` with `RealESRGAN_x4plus.pth` on CPU. **They are NOT listed in `requirements.txt`**, and **`sr_upscaler.py` is never imported or invoked anywhere in `app.py` or `refinement.py`**.

---

## 4. System Architecture and Application Workflow

### 4.1 High-Level Architecture
The platform follows a 5-layer modular architecture centered around `app.py`:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     PRESENTATION LAYER (app.py)                         │
│  5 Views: Analyse Image | History & Correlation | About | API Status |  │
│           Settings  + Session State Snapshots & Undo Stack              │
└───────────┬──────────────────────────┬─────────────────────┬────────────┘
            │                          │                     │
            ▼                          ▼                     ▼
┌───────────────────────┐  ┌───────────────────────┐  ┌───────────────────┐
│  SCORING & ADAPTER    │  │  CLOSED-LOOP REFINER  │  │  OCR ENGINE       │
│  - factors.py (10)    │  │  - refinement.py      │  │  - ocr_engine.py  │
│  - api_integration.py │◄─┤  - refinement_legacy  │◄─┤  - Tesseract 5    │
│  - config_manager.py  │  │  - Dual safety gates  │  │  - Digit rereads  │
└───────────┬───────────┘  └───────────────────────┘  └─────────┬─────────┘
            │                                                   │
            └──────────────────────────┬────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   PERSISTENCE & REPORTING LAYER                         │
│   storage.py (results.csv + Pearson corr)  |  report.py (ReportLab PDF) │
└─────────────────────────────────────────────────────────────────────────┘
```

### 4.2 End-to-End Execution Workflow
1. **Launch (`run.py` / `run.bat`):** Sets up/activates `.venv`, checks `requirements.txt`, configures `TESSERACT_CMD` and `TESSDATA_PREFIX`, optionally starts `mock_team_apis.py` (in `run.py` only, if port `8000` is closed), and launches `streamlit run app.py`.
2. **Upload & Optional Pre-Crop:**
   - **Single file:** Decoded via Pillow (`RGB`), hashed with SHA-1; optional `st_cropper` (or slider fallback if `streamlit-cropper` unavailable).
   - **Multiple files (`len > 1`):** Automatically switches into **Batch Comparison Mode**.
3. **Factor Scoring (`_score_image_with_existing_pipeline`):**
   - Converts PIL RGB image to OpenCV BGR (`pil_to_bgr`).
   - Always computes all 10 local baseline scores via `factors.run_all_factors(bgr)`.
   - If `"Use team APIs"` is checked, invokes `api_integration.call_all_team_apis(bgr, local_results)` to query Mansi (`8000`), Krish (`8002`), Vivek (`8001`), and Tanusha (`9001`), replacing valid scores and falling back per-factor to local scores if any service is offline or returns unexpected JSON.
4. **OCR Extraction (`run_tesseract` → `ocr_engine.evaluate_ocr`):** Runs Tesseract (`hin` preferred), applies `correct_numeric_tokens()`, computes word confidence HTML and a low-confidence JET error heatmap (`generate_ocr_error_heatmap`), and detects Hindi/English character percentages (`detect_language_stats`).
5. **Recommendations & Persistence:** Calls `generate_recommendations(final_results)` and appends a row to `results.csv` via `storage.save_result()`.
6. **Closed-Loop Refinement (Optional, Weak Factors `< 81`):**
   - User selects 1 or more eligible factors (`< 81`) and clicks **Refine Selected Factors**.
   - `refinement.py` evaluates single or sequential multi-factor candidates strictly using the **local scorer** (`refinement_local_scorer` = `factors.run_all_factors`) to avoid network latency inside candidate loops.
   - Candidates pass Stage 1 safety (`assess_candidate` / `_global_safety`) and Stage 2 UI verification (`_ocr_transcription_guard` + `_active_refinement_safety`).
   - User views side-by-side images, factor deltas, OCR Readiness delta, Tesseract confidence delta, and diff-highlighted OCR text, then explicitly clicks **Apply Refinement** (which runs the full analysis pipeline *including* enabled team APIs, pushes an undo snapshot onto `refinement_history`, and logs to `results.csv`), **Download Refined** (saves a copy into `refined images/`), or **Cancel**.

---

## 5. Every Major Module and Its Responsibilities

| Module | Lines | Core Responsibility |
| :--- | :---: | :--- |
| **`app.py`** | 2,646 | Streamlit UI across 5 sidebar pages, CSS styling, session state & undo stack, single/batch upload & crop flows, OCR HTML confidence badges & heatmaps, Stage-2 UI safety checks, preview comparison, PDF/CSV triggers. |
| **`factors.py`** | 1,594 | Authoritative implementation of all 10 local quality factor scorers, `WEIGHTS`, `DISPLAY_NAMES`, `_classify`, `run_all_factors`, `RECOMMENDATIONS_CONFIG`, and `generate_recommendations`. |
| **`ocr_engine.py`** | 393 | Cross-platform Tesseract executable and `tessdata` resolution, SHA-1 result caching (`_OCR_CACHE`), `evaluate_ocr` (word boxes, confidences, `--psm 6` aspect-ratio rule), and `correct_numeric_tokens` (`eng` digit whitelist passes). |
| **`refinement.py`** | 1,647 | Active closed-loop restoration engine: `REFINABLE_FACTORS` (all 10 factors), `RefinementCandidate`/`RefinementOutcome`/`RefineAllOutcome` dataclasses, candidate generators, `_quick_score_target`, `assess_candidate`, `evaluate_factor_refinement`, `_global_safety`, `refine_selected_factors`, `refine_all`. |
| **`refinement_legacy.py`** | 1,230 | Retains `FACTOR_OPTIMAL_ORDER`, `MAX_SOURCE_PIXELS`, `refinement_eligibility`, shared helpers (`_clahe_luminance`, `_contrast_adjust`, `_gamma_adjust`, `_safe_text_crop`, `_background_normalize`), and legacy candidate/safety paths (rarely invoked now since all 10 factors are in `refinement.REFINABLE_FACTORS`). |
| **`api_integration.py`** | 235 | Loads URLs from `config_manager.get_urls()`, sends PNG multipart `POST`s with 10s timeout, parses heterogeneous JSON payloads (`_parse_mansi`, `_parse_vivek`, `_parse_krish`, `_parse_tanusha`), handles local fallback, recomputes `ocr_readiness_score`. |
| **`config_manager.py`** | 68 | Manages `config.json` (`load_config`, `save_config`, `build_urls`, `get_urls`) storing ports (`8001`, `8000`, `8002`, `9001`) and paths. |
| **`mock_team_apis.py`** | 205 | Multi-threaded `ThreadingHTTPServer` spinning up 4 local servers (`8000`, `8001`, `8002`, `9001`) backed directly by `factors.py` algorithms (`GET` health check + `POST` scoring). |
| **`storage.py`** | 111 | Appends rows to `results.csv` (`save_result`), sanitizes malformed lines/git conflict markers (`load_results`), and computes Pearson correlation with `ocr_confidence` (`compute_correlations`). |
| **`report.py`** | 371 | Uses ReportLab (`A4`) to generate single-image diagnostic PDFs (`generate_pdf_report`) and multi-page batch comparison PDFs (`generate_batch_pdf_report`). |
| **`factor_info.py`** | 305 | Dictionary (`FACTOR_INFO`) of definitions, importance, formulas, OCR impacts, and ideal ranges for the About page and factor card info drawers *(contains outdated formulas vs `factors.py`; see Section 21)*. |
| **`descriptions.py`** | 304 | Detailed multi-sentence tier descriptions (`get_factor_description`) rendered inside Tab 1 (*Factor Details*) expanders. |
| **`short_descriptions.py`** | 74 | Concise one-line tier summaries (`get_short_description`) shown directly on each factor metric card. |
| **`sr_upscaler.py`** | 186 | Standalone Real-ESRGAN CPU singleton (`RRDBNet`, `RealESRGAN_x4plus.pth`) and Lanczos-4/Bicubic ink-boundary edge compensation (`fast_ocr_upscale`). **Currently unused by `app.py` and `refinement.py`.** |
| **`overlay.py`** | 198 | Standalone OpenCV diagnostic visualizer (`get_blur_overlay`, `get_noise_overlay`, `get_skew_overlay`, `get_text_density_overlay`, `get_stroke_width_overlay`, `get_connected_components_overlay`). **Currently unused by `app.py`.** |
| **`debug_factors.py`** | 918 | CLI visualizer generating annotated PNG canvases (`debug_matra_continuity`, `debug_zone_integrity`, `debug_cc_stability`, `debug_skew_penalty`, `compare_images`). Uses older snapshots of factor logic. |
| **`run.py` / `run.bat` / `run.sh`** | — | Environment setup & application launchers (`run.py` also auto-spawns `mock_team_apis.py` if port `8000` is closed). |

---

## 6. Detailed Explanation of All Ten OCR Quality Assessment Factors

All 10 algorithms are implemented in `factors.py`. Every scorer takes a NumPy BGR image (`img_bgr`) and returns a standardized dictionary containing `factor_name`, `score` (float rounded to 1 decimal place), `status`, `description`, `raw_value`, `unit`, and optional diagnostic fields.

### Summary Table (Code-Verified `factors.py`)

| # | Factor Key (`DISPLAY_NAMES`) | Weight | Default Source (`api_integration.py`) | Clamp Bounds | Fallback Score (Empty / Unmeasurable) |
| :-: | :--- | :---: | :--- | :---: | :---: |
| 1 | `blur_score` (*Blur*) | **15%** (`0.15`) | Mansi REST API (`8000`) / Local | `[14.0, 95.5]` | `0` (empty input) |
| 2 | `noise_score` (*Noise*) | **12%** (`0.12`) | Local only (*Yash*) | `[2.0, 98.0]` | `0` (empty input) |
| 3 | `resolution_score` (*Resolution*) | **12%** (`0.12`) | Local only (*Yash*) | `[16.0, 96.5]` | `0` (empty input); `mp_score` if no glyphs |
| 4 | `contrast_score` (*Contrast*) | **12%** (`0.12`) | Mansi REST API (`8000`) / Local | `[15.0, 96.0]` | `0` (empty input) |
| 5 | `connected_component_stability_score` (*CC Stability*) | **10%** (`0.10`) | Tanusha REST API (`9001`) / Local | `[0.0, 100.0]` | `50.0` (`<1` CC); `95.0` (`1` CC) |
| 6 | `skew_penalty_score` (*Skew Penalty*) | **10%** (`0.10`) | Tanusha REST API (`9001`) / Local | `[0.0, 100.0]` | `50.0` (empty input); `0.0°` if `<15px` |
| 7 | `stroke_width_score` (*Stroke Width*) | **8%** (`0.08`) | Vivek REST API (`8001`) / Local | `[20.0, 95.5]` | `50.0` (no radii/heights); `45.0` (`ratio<=0`) |
| 8 | `text_density_score` (*Text Density*) | **8%** (`0.08`) | Vivek REST API (`8001`) / Local | `[22.0, 95.0]` | — |
| 9 | `matra_continuity_score` (*Matra Continuity*) | **8%** (`0.08`) | Krish REST API (`8002`) / **Local override*** | `[0.0, 100.0]` | `50.0` (no bands or no valid words) |
| 10 | `zone_integrity_score` (*Zone Integrity*) | **5%** (`0.05`) | Krish REST API (`8002`) / Local | `[0.0, 100.0]` | `50.0` (empty/no ink/no bands) |

> *Note: In `api_integration.py` (lines 159–171), `matra_continuity_score` intentionally overrides Krish's API response with the local scale-normalized score whenever `local_results` has a valid score, keeping before/after refinement comparisons scale-consistent.*

---

### 6.1 Blur (`blur_score`) — Weight: `0.15`
- **Function:** `factors.blur_score(img_bgr)` (lines 313–379)
- **Preprocessing & Measurement:**
  1. Converts to grayscale.
  2. **Scale normalization:** Resizes so $\max(h, w) = 1200$ px (`INTER_AREA` when downscaling, `INTER_CUBIC` when upscaling) so resolution upscaling does not falsely lower Laplacian variance.
  3. Applies $3 \times 3$ `GaussianBlur` to suppress isolated single-pixel noise spikes.
  4. Computes raw Laplacian variance:
     $$v = \operatorname{Var}\!\left(\nabla^2 I_{\text{smooth}}\right), \quad \text{via } \texttt{cv2.Laplacian(..., CV\_64F).var()}$$
- **Mathematical Scoring Formula:**
  $$\text{log\_v} = \ln(1 + \max(0, v))$$
  $$S_{\text{blur}} = \operatorname{clamp}\!\left(15.0 + \frac{81.0}{1 + \exp\!\left(-\frac{\text{log\_v} - 4.1}{0.85}\right)},\; 14.0,\; 95.5\right)$$

### 6.2 Noise (`noise_score`) — Weight: `0.12`
- **Function:** `factors.noise_score(img_bgr)`, `_noise_text_background_mask()`, `_noise_robust_sigma()` (lines 46–174)
- **Preprocessing & Measurement:**
  1. Isolates flat paper background pixels via `_noise_text_background_mask`: smooths `gray_u8` with $3 \times 3$ median blur (only for locating ink), runs Otsu inverse thresholding, computes adaptive elliptical kernel $k = \max(3, \operatorname{round}(\text{diag} \cdot 0.006) \mid 1)$, runs morphological `CLOSE` then `DILATE`, and defines background `flat = (ink_dilated == 0)`. If background fraction $< 5\%$ or $> 98\%$ or $|\mu_{\text{bg}} - \mu_{\text{ink}}| \le 15$, falls back to brightest $40\%$ of pixels ($\ge \text{60th percentile}$).
  2. **Impulse (salt-and-pepper) noise:** Computes $d = |I - \operatorname{median}_{3\times 3}(I)|$ on background pixels. Using robust MAD scale $\hat{\sigma}_{\text{MAD}}(x) = 1.4826 \cdot \operatorname{median}(|x - \operatorname{median}(x)|)$, sets threshold $T_{\text{imp}} = \max(20.0,\; 6.0 \cdot \max(\hat{\sigma}_{\text{MAD}}(d_{\text{bg}}), 10^{-3}))$. Computes impulse fraction:
     $$p_{\text{imp}} = \operatorname{mean}(d_{\text{bg}} > T_{\text{imp}})$$
  3. **Continuous (Gaussian/JPEG) grain:** Computes $r = I - G_{5\times 5}(I)$ on non-impulse background pixels (`diff_bg <= T_imp`), then $\sigma_g = \hat{\sigma}_{\text{MAD}}(r_{\text{clean\_bg}})$.
  4. **Composite Noise Index:**
     $$\sigma_{\text{noise}} = \sigma_g + 140.0 \cdot p_{\text{imp}}$$
- **Mathematical Scoring Formula:**
  $$S_{\text{noise}} = \operatorname{clamp}\!\left(100.0 \cdot \exp\!\left(-\left(\frac{\sigma_{\text{noise}}}{22.0}\right)^{1.05}\right),\; 2.0,\; 98.0\right)$$

### 6.3 Resolution (`resolution_score`) — Weight: `0.12`
- **Function:** `factors.resolution_score(img_bgr)` (lines 181–307)
- **Measurement:** Combines page-level megapixels ($MP = \frac{H \times W}{10^6}$) with typographic glyph height ($H_{\text{glyph}}$) from Otsu-inverted 8-connected components (filtering out whole-page borders $\ge 98\%$, specks $h<3$ or $w<2$ or $\text{area}<6$, and extreme aspect ratios $>25$ or $<0.04$).
- **Mathematical Scoring Formulas:**
  1. **Megapixel Curve:**
     $$S_{\text{MP}} = \operatorname{clamp}\!\left(18.0 + 78.0 \cdot \frac{\max(0.001, MP)^{0.8}}{\max(0.001, MP)^{0.8} + 0.55^{0.8}},\; 16.0,\; 96.5\right)$$
  2. **Glyph Typographic Curve:** Let $h_{\text{norm}} = \max(1.0, H_{\text{med}}) / 22.0$:
     $$S_{\text{glyph}} = \operatorname{clip}\!\left(25.0 + 71.0 \cdot \frac{h_{\text{norm}}^{1.6}}{h_{\text{norm}}^{1.6} + 1.0},\; 20.0,\; 96.0\right)$$
     Adjusts $S_{\text{glyph}}$ using Euclidean distance-transform skeleton stroke width $W_{\text{med}} = 2 \cdot \operatorname{median}(r_{\text{skel}})$: adds $+2.0$ (capped at $96.0$) if $W_{\text{med}} \ge 2.5$ px, or subtracts $-5.0$ (floored at $20.0$) if $W_{\text{med}} < 1.2$ px.
  3. **Blending Rule:**
     - If $MP < 0.25$ (text crops/snippets): $S_{\text{res}} = S_{\text{glyph}}$
     - If $MP \ge 0.25$ (full pages): $w_{\text{MP}} = \min\!\left(0.4,\; \frac{MP - 0.25}{1.0}\right)$ and
       $$S_{\text{res}} = \operatorname{clamp}\!\left((1 - w_{\text{MP}}) S_{\text{glyph}} + w_{\text{MP}} S_{\text{MP}},\; 16.0,\; 96.5\right)$$
     - If no valid glyph components exist, $S_{\text{res}} = S_{\text{MP}}$.

### 6.4 Contrast (`contrast_score`) — Weight: `0.12`
- **Function:** `factors.contrast_score(img_bgr)` (lines 401–453)
- **Measurement:** Applies Otsu thresholding (`THRESH_BINARY + THRESH_OTSU`) on grayscale to split foreground ink ($F$) and background paper ($B$):
  $$C = \begin{cases} \mu(I_B) - \mu(I_F), & |F| > 0 \text{ and } |B| > 0 \\ 0.0, & \text{otherwise} \end{cases}$$
- **Mathematical Scoring Formula:**
  $$S_{\text{contrast}} = \operatorname{clamp}\!\left(16.0 + \frac{80.0}{1 + \exp\!\left(-\frac{C - 95.0}{28.0}\right)},\; 15.0,\; 96.0\right)$$

### 6.5 Stroke Width (`stroke_width_score`) — Weight: `0.08`
- **Function:** `factors.stroke_width_score(img_bgr)` (lines 459–570)
- **Measurement:**
  1. Otsu inverse binarization + 8-connected components filtered for valid glyphs ($h \ge 4$, $w \ge 3$, $\text{area} \ge 8$, aspect $[0.04, 25]$, not $\ge 98\%$ page border) yields median character height $H_{\text{char}}$.
  2. Euclidean distance transform (`cv2.DIST_L2`, $3\times 3$) masked at local ridge maxima ($D = \operatorname{dilate}_{3\times 3}(D)$) yields median stroke width $W_{\text{stroke}} = 2 \cdot \operatorname{median}(r_{\text{ridge}})$.
  3. Relative stroke ratio: $r = \frac{W_{\text{stroke}}}{\max(H_{\text{char}}, 1.0)}$.
- **Mathematical Scoring Formula:**
  $$S_{\text{stroke}} = \operatorname{clamp}\!\left(\begin{cases}
  45.0, & r \le 0 \\
  88.0 + 7.5 \cdot \left(1.0 - \frac{|r - 0.115|}{0.035}\right), & 0.08 \le r \le 0.15 \\
  22.0 + 66.0 \cdot \left(\frac{\max(0.001, r)}{0.08}\right)^{1.3}, & 0 < r < 0.08 \\
  22.0 + 66.0 \cdot \exp\!\left(-0.5 \left(\frac{r - 0.15}{0.11}\right)^{1.6}\right), & r > 0.15
  \end{cases},\; 20.0,\; 95.5\right)$$

### 6.6 Text Density (`text_density_score`) — Weight: `0.08`
- **Function:** `factors.text_density_score(img_bgr)` (lines 576–602)
- **Measurement:** Computes foreground percentage $D = 100.0 \times \frac{\sum(\text{Otsu\_inv} > 0)}{\text{total\_pixels}}$.
- **Mathematical Scoring Formula (Gaussian centered at 20%):**
  $$S_{\text{density}} = \operatorname{clamp}\!\left(22.0 + 73.0 \cdot \exp\!\left(-0.5 \left(\frac{D - 20.0}{14.0}\right)^2\right),\; 22.0,\; 95.0\right)$$

### 6.7 Matra Continuity (`matra_continuity_score`) — Weight: `0.08`
- **Function:** `factors.matra_continuity_score(img_bgr)` (lines 609–919)
- **Preprocessing & Word-Aware Measurement:**
  1. **Scale normalization:** Resizes image proportionally so height $h = 350$ px (`INTER_AREA` or `INTER_CUBIC`).
  2. **Numeric exclusion via OCR:** If `TESSERACT_AVAILABLE`, runs `evaluate_ocr(img_bgr)` on the resized image and collects word boxes; tokens containing digits are flagged as `numeric_boxes` so numerals (which lack a Shirorekha) are excluded.
  3. **Line band detection:** Otsu inverse binary $\rightarrow$ row ink sums $> 0.05 \cdot \max(\text{row\_sums})$ $\rightarrow$ merges gaps $\le \max(8, \lfloor 0.3 \cdot \text{median\_band\_h} \rfloor)$ $\rightarrow$ keeps bands with height $\ge 12$ px.
  4. **Shirorekha row localization:** Searches $[0.15 \cdot bh,\; 0.45 \cdot bh]$ using horizontal `MORPH_OPEN` with kernel $(1, \max(3, \operatorname{round}(0.025 \cdot bh)))$ to prevent vertical stems from dominating projection peak `peak_y`. Extracts strip `shiro_zone` of radius $\max(3, \lfloor 0.08 \cdot bh \rfloor)$ around `peak_y`, cleaned via horizontal `MORPH_OPEN` with kernel $(1, \max(3, \operatorname{round}(0.02 \cdot bh)))$.
  5. **Word-span segmentation:** Uses OCR non-numeric word boxes (trimming quote padding) when available, else dilates middle-zone body projection (`0.45*bh` to `0.70*bh`) horizontally by $k_{\text{word}} = \max(3, \lfloor 0.18 \cdot bh \rfloor)$.
- **Mathematical Scoring Formula:**
  For each word span trimmed to actual body columns $[x_L, x_R]$:
  - Headline coverage: $C_w = \operatorname{mean}(\text{shiro\_strip}[x_L:x_R]) \times 100.0$
  - Sustained intra-word gaps of length $g \ge \max(3, \operatorname{round}(0.03 \cdot bh))$ incur penalty:
    $$P_{\text{gap}} = \min\!\left(20.0,\; \sum_{g \ge g_{\min}} \left(5.0 + \min(10.0,\; 0.4 \cdot g)\right)\right)$$
  - Word score: $\text{SCS}_w = \operatorname{clip}(C_w - P_{\text{gap}},\; 0,\; 100)$
  - Band score: `line_mcs = scs` (mean of $\text{SCS}_w$ across valid words; note `mvs_upper`, `mvs_lower`, `rlr`, `bs` are still computed in lines 835–891 but explicitly excluded from `line_mcs` at line 898).
  - Document score: $S_{\text{matra}} = \operatorname{clip}(\operatorname{mean}(\text{band\_scores}),\; 0,\; 100)$. Returns `50.0` if no bands or words exist.

### 6.8 Zone Integrity (`zone_integrity_score`) — Weight: `0.05`
- **Function:** `factors.zone_integrity_score(img_bgr)` (lines 926–1062)
- **Measurement:** Detects line bands identically to Matra Continuity (5% threshold, dynamic merge gap $\max(8, \lfloor 0.3 \cdot \text{median\_bh} \rfloor)$, min height $12$). Partitions each line band of height $bh$ into 4 vertical tiers:
  - **Upper Zone ($Z_{\text{up}}$):** $0\%$ – $22\%$ of $bh$ (`is_modifier=True`)
  - **Shirorekha Zone ($Z_{\text{sh}}$):** $22\%$ – $36\%$ of $bh$ (`is_modifier=False`)
  - **Middle Zone ($Z_{\text{mid}}$):** $36\%$ – $72\%$ of $bh$ (`is_modifier=False`)
  - **Lower Zone ($Z_{\text{low}}$):** $72\%$ – $100\%$ of $bh$ (`is_modifier=True`)
- **Per-Zone Score (`score_zone`):**
  If a zone patch is empty: returns `80.0` if `is_modifier` else `40.0`. Otherwise finds 8-connected components:
  - $\text{clean\_ratio} = \frac{\#(\text{area} \ge 8)}{\text{total CCs}}$
  - $\text{noise\_ratio} = \frac{\#(\text{area} < 6 \text{ not touching top/bottom edge})}{\text{total CCs}}$ (stem connectivity guard preserves severed vertical stems)
  - $\text{cov} = \frac{\sigma(D_{>0})}{\mu(D_{>0})}$ from `cv2.distanceTransform` (defaults to `0.4` if $<5$ pixels)
  $$Z_i = \operatorname{clip}\!\left(100.0 \cdot \text{clean\_ratio} - 20.0 \cdot \text{noise\_ratio} - \max(0.0,\; (\text{cov} - 0.4) \cdot 50.0),\; 10.0,\; 100.0\right)$$
- **Line & Document Formula:**
  $$S_{\text{line}} = 0.25 Z_{\text{up}} + 0.30 Z_{\text{sh}} + 0.30 Z_{\text{mid}} + 0.15 Z_{\text{low}}$$
  $$S_{\text{zone}} = \operatorname{clamp}(\operatorname{mean}(S_{\text{line}}),\; 0,\; 100)$$

### 6.9 Connected Component Stability (`connected_component_stability_score`) — Weight: `0.10`
- **Function:** `factors.connected_component_stability_score(img_bgr)` (lines 1069–1163)
- **Measurement:**
  1. Otsu inverse binarization + 8-connected components, keeping components where $(\text{area} \ge 8) \lor (h \ge 3 \land w \ge 3 \land \text{area} \ge 4)$ and excluding page borders ($\ge 95\%$ width and height).
  2. Edge cases: returns `50.0` if `<1` valid component, `95.0` if exactly `1` component (single unified word under intact headline).
  3. **Devanagari body vs. modifier split:** Separates components using $T_{\text{body}} = \max(4.0,\; 0.40 \cdot \operatorname{median}(H_{\text{valid}}))$ into `body_areas` ($h \ge T_{\text{body}}$) and `modifier_areas` ($h < T_{\text{body}}$). Falls back to all valid areas if $<2$ body components.
  4. Coefficient of variation on body areas: $CV = \frac{\sigma(\text{body\_areas})}{\mu(\text{body\_areas})}$.
- **Mathematical Scoring Formula:**
  $$S_{\text{base}} = 100.0 - \max(0.0,\; CV - 0.35) \times 45.0$$
  Fragmentation penalty if $\text{mod\_ratio} = \frac{|\text{modifier}|}{|\text{body}|} > 3.0$:
  $$P_{\text{frag}} = \min\!\left(15.0,\; (\text{mod\_ratio} - 3.0) \times 3.0\right)$$
  $$S_{\text{CC}} = \operatorname{clamp}(S_{\text{base}} - P_{\text{frag}},\; 0.0,\; 100.0)$$

### 6.10 Skew Penalty (`skew_penalty_score`) — Weight: `0.10`
- **Functions:** `factors._detect_skew_angle(img_bgr, search_range=20.0)` and `factors.skew_penalty_score(img_bgr)` (lines 1171–1310)
- **Angle Detection (`_detect_skew_angle`):**
  1. Trims outer 3% margins (`pad = clamp(0.03 * dim, 4, 25)` px) to remove scanner borders.
  2. Rescales so $\max(ch, cw) \le 600$ px (`INTER_AREA`).
  3. Applies Otsu inverse thresholding; if foreground ratio $\notin [0.02, 0.45]$, falls back to `cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_GAUSSIAN_C, blockSize=31, C=10)`.
  4. Removes specks with $\text{area} < 4$ px, then applies horizontal dilation kernel $(\max(9, \lfloor 0.03 \cdot pw \rfloor), 2)$ to unite words and Shirorekha lines.
  5. Evaluates horizontal projection difference energy at rotation angle $\theta$:
     $$E(\theta) = \sum_i \left(P_{i+1}(\theta) - P_i(\theta)\right)^2$$
     in two grid passes across `[-20.0°, +20.0°]`: **coarse** at `0.5°` steps, then **fine** at `0.1°` steps across `[best_coarse - 0.6°, best_coarse + 0.6°]`. Snaps angles $|\theta| \le 0.2^\circ$ to `0.0°` if $E(0.0)/E_{\max} \ge 0.98$.
- **Mathematical Scoring Formula:**
  Fold $\theta_{\text{deg}} = |\theta_{\text{signed}}|$ (if $>45^\circ$, use $90 - \theta_{\text{deg}}$):
  $$S_{\text{skew}} = \operatorname{clamp}(100.0 - 6.0 \cdot \theta_{\text{deg}},\; 0.0,\; 100.0)$$

---

## 7. OCR Readiness Score Calculation

Implemented identically in `factors.run_all_factors()` (lines 1357–1379) and recomputed after API overrides in `api_integration.call_all_team_apis()` (lines 225–228):

1. **Weight Distribution (`factors.WEIGHTS`):**
   - `blur_score`: `0.15`
   - `noise_score`: `0.12`
   - `resolution_score`: `0.12`
   - `contrast_score`: `0.12`
   - `connected_component_stability_score`: `0.10`
   - `skew_penalty_score`: `0.10`
   - `stroke_width_score`: `0.08`
   - `text_density_score`: `0.08`
   - `matra_continuity_score`: `0.08`
   - `zone_integrity_score`: `0.05`
   - **Total Sum:** $0.15 + 3(0.12) + 2(0.10) + 3(0.08) + 0.05 = \mathbf{1.00}$.

2. **Exception Fallback in Runner:** If any individual factor raises an unhandled exception inside `run_all_factors`, it is caught and substituted with `score = 50.0`, `status = "Error"`, `description = "Computation error: {e}"`.
3. **Composite Formula:**
   $$R = \operatorname{round}\!\left(\operatorname{clamp}\!\left(\sum_{k \in \text{WEIGHTS}} w_k \cdot S_k,\; 0.0,\; 100.0\right),\; 1\right)$$
4. **Tier Assignment:** `_classify(R)` assigns the status badge (`Excellent`, `Good`, `Average`, `Poor`).

---

## 8. Classification and Recommendation Mechanism

### 8.1 Score Tier Classification (`_classify`)
Implemented consistently in `factors.py`, `api_integration.py`, `report.py`, `descriptions.py`, `short_descriptions.py`, and `app.py`:
- **81.0 – 100.0:** `Excellent` (Emerald Green `#10B981`)
- **61.0 – 80.9:** `Good` (Blue `#3B82F6`)
- **41.0 – 60.9:** `Average` (Amber `#F59E0B`)
- **0.0 – 40.9:** `Poor` (Red `#EF4444`)

### 8.2 Rule-Based Recommendation Engine (`factors.generate_recommendations`)
1. **Cross-Factor Diagnostic Rules** (lines 1534–1552):
   - **Critical Blur + Noise:** If `blur_score < 45` AND `noise_score < 45` $\rightarrow$ advises rescanning/recapturing the document entirely.
   - **Low Resolution with Clean Sharpness:** Else if `resolution_score < 50` AND `blur_score >= 60` AND `noise_score >= 60` $\rightarrow$ advises cropping tighter around the text area.
   - **Devanagari Structural Distortion:** If `matra_continuity_score < 45` AND `zone_integrity_score < 45` $\rightarrow$ warns of severe Devanagari distortion and recommends higher-DPI scanning or binarization preprocessing.
2. **Factor-Specific Remediation Advice** (lines 1554–1590):
   - Sorts all 10 factors by score ascending (weakest first).
   - Evaluates `action_threshold = max(81.0, cfg["threshold"])` — effectively flagging **every factor scoring `< 81.0`** (`Poor`, `Average`, and `Good`), while skipping `Excellent` (`>= 81.0`) factors.
   - Matches the score against 5 sub-ranges `(20.0, 40.0, 60.0, 80.0, 100.0)` in `RECOMMENDATIONS_CONFIG` to emit a formatted warning containing raw metric values (`raw_name = raw_value + units`) and corrective steps.
3. **All-Clear Fallback:** If `recs` is empty, outputs `"✅ No recommendations needed — all quality factors are good. Your image is ready for OCR!"`.
4. **Descriptive Text Modules:**
   - `short_descriptions.get_short_description(key, score)` renders the 1-line summary on each metric card.
   - `descriptions.get_factor_description(key, score)` renders detailed tier explanations inside Tab 1 (*Factor Details*) expanders.

---

## 9. Tesseract OCR Integration

### 9.1 Executable & `tessdata` Discovery (`ocr_engine.py`, duplicated in `app.py`)
- **`_find_tesseract_cmd()`:** Checks in order: (1) `TESSERACT_CMD` env var, (2) `shutil.which("tesseract")`, (3) local project candidates (`./tesseract/tesseract.exe`, `./tesseract.exe`, `./bin/tesseract.exe`), (4) standard Windows install directories (`Program Files`, `LocalAppData`, `UserProfile`). Note: `app.py` lines 170–172 also check `/usr/bin/tesseract`, `/usr/local/bin/tesseract`, `/opt/homebrew/bin/tesseract`.
- **`_find_tessdata_prefix()`:** Checks `./tessdata` first, then `TESSDATA_PREFIX` env var, then system install paths, verifying presence of `hin.traineddata` or `eng.traineddata`.
- **`app.py` synchronization (lines 239–243):** Overrides `app.py`'s local discovery with `ocr_engine.py`'s `ENGINE_TESS_CMD`, `ENGINE_TESSDATA_PREFIX`, and `ENGINE_OCR_LANG` so UI and refinement share one runtime.
- **Primary Language Selection:** Sets `OCR_LANG = "hin"` if `hin.traineddata` exists, else `"eng"`. Comments explicitly note that retrying Hindi pages with `eng` is disabled (`langs_to_try = [target_lang]`) to prevent bilingual script bias.

### 9.2 `evaluate_ocr(image_bgr, lang=None)` (`ocr_engine.py:104–260`)
1. **In-Memory Caching (`_OCR_CACHE`):** Keys by `sha1(b"ocr-result-v3\0" + target_lang + b"\0" + image_bgr.tobytes())`.
2. **PSM Auto-Rule:** Applies `--psm 6` (single uniform block) when image width `w >= h * 2.5` (narrow strips) to prevent layout segmentation from fragmenting Devanagari matras; otherwise uses default PSM with `--tessdata-dir <TESSDATA_PREFIX>`.
3. **Token Extraction & Numeric Reread (`correct_numeric_tokens`):**
   - Calls `pytesseract.image_to_data(..., output_type=Output.DICT)`, retaining tokens where `float(conf) >= 0` and non-empty text, storing `(word, conf)` and `(x, y, w, h, word)` bounding boxes.
   - Calls `pytesseract.image_to_string()` for full text, then passes `text` and `word_boxes` into `correct_numeric_tokens()`.
   - **Numeric Recovery Pass:** For tokens containing ASCII digits (e.g., missed leading digit like `957` $\rightarrow$ `1957`), crops an expanded left margin (`0.9 * box_h` or anchored right for mixed Hindi-digit suffixes like `दिल्ली-0`) and runs `lang="eng"` with `-c tessedit_char_whitelist=0123456789` under both **`--psm 7`** and **`--psm 10`**. Accepts replacement only on two-mode consensus or single high-confidence pass ($\ge 90\%$ same length / $\ge 95\%$ leading-digit recovery).
   - **Correction-Aware Confidence Adjustment:** Updates corrected word confidence (`max(old, corr_conf)`) and adds bounded bonus `min(8.0, verified_corrections * 5.0 + single_pass_corrections * 3.0)` capped at `100.0`, while also returning `raw_confidence`.

### 9.3 UI OCR Visualizations (`app.py`)
- `detect_language_stats(text)`: Classifies Unicode Devanagari (`\u0900–\u097F`) vs Latin (`A-Z/a-z`) percentages (`Hindi`, `English`, `Mixed`, `Symbols / Numeric`).
- `generate_word_confidence_html(word_details)`: Renders inline color-coded token pills: Green ($\ge 80\%$), Yellow ($50\text{–}79\%$), Red ($< 50\%$).
- `generate_ocr_error_heatmap(bgr_img, word_details)`: Draws word bounding boxes (red $<50\%$, orange $<80\%$, green $\ge 80\%$) and Gaussian-smoothed `COLORMAP_JET` overlay on low-confidence regions *(computed in `run_tesseract` and stored in session state, though not currently rendered in Tab 2)*.

---

## 10. Image Refinement Algorithms and Candidate Selection

Active refinement lives in **`refinement.py`** (lines 1–1647), with shared contrast/gamma/crop helpers imported from `refinement_legacy.py`. All 10 factors belong to `REFINABLE_FACTORS`.

### 10.1 Eligibility Thresholds (`refinement.py:121–138`)
- `blur_score`, `resolution_score`: Eligible when `< 85.0`.
- `matra_continuity_score`, `zone_integrity_score`, `connected_component_stability_score`: Eligible when `< 80.0`.
- Other factors via `_legacy.refinement_eligibility`: Eligible when `< 80.0`.
- *(Note: The UI in `app.py` lines 1721–1724 lists any factor with `score < 81.0` in the multi-select dropdown and calls `evaluate_factor_refinement(..., force=True)` and `refine_selected_factors(...)`, bypassing eligibility rejection.)*

### 10.2 Target-Specific Candidate Generators (`_candidate_generators`, lines 860–953)

| Target Factor | Generated Candidate Transformations |
| :--- | :--- |
| **`blur_score`** (`_blur_sharpen_candidates`) | 4 tight-radius unsharp mask tiers `((0.6, 0.7), (0.7, 1.0), (0.8, 1.4), (1.5, 3.0))`; for tiny crops ($\max(h,w) \le 256$), NLM denoise `(3,3,7,21)` + unsharp `(1.5, 3.0)`; plus $3\times 3$ cross Laplacian filter `[0,-0.4,0; -0.4,2.6,-0.4; 0,-0.4,0]`. |
| **`resolution_score`** (`_resolution_candidates`) | Aborts if source $> 16$ MP. For small crops ($h < 160$ or $w < 320$): CLAHE `1.5` + unsharp `(0.7, 0.9)`, and fine cubic scales `(1.10x, 1.15x, 1.35x)`. For all images: `2x` and `3x` `_clean_scanned_upscale` (morphological dilate background division + 2–98% stretch + Lanczos-4 + sharpen + `_matra_shirorekha_repair`) and `2x`/`3x` Lanczos-4 + 2-pass unsharp (`sigma=1.2*scale, boost=2.0`), capped at $\le 12$ MP and max side $\le 4500$ px. |
| **`skew_penalty_score`** | Estimates signed angle via `_projection_skew`; if $|\theta| \ge 0.15^\circ$, rotates on original canvas via `_rotate_bound` (`INTER_LANCZOS4`, median-corner border fill). |
| **`matra_continuity_score`** | If $|\theta| \ge 0.15^\circ$, generates deskew candidate; also runs `_matra_shirorekha_repair` (2-pass headline tracking with median-filtered `ytrack`, stroke-thickness `t` estimation, body-ink verification, danda punctuation guard, OCR numeric-box & quote-edge exclusion, nearest-20th-percentile ink tone fill, plus post-validation OCR confidence check). |
| **`zone_integrity_score`** | Runs `_zone_integrity_repair`: removes isolated specks up to data-derived `_data_derived_speck_area_limit`, strictly skipping components within `2 px` of major glyphs (`>=40px` or `>=8x6px`), modifier components (`_identify_modifier_components`), optional headline fragments, or vertically overlapping components; fills removed specks with local $4\text{-px}$-padded ring background median tone. |
| **`connected_component_stability_score`** | Only if baseline `< 85`: tests `_matra_shirorekha_repair` (if `matra < 90`) and `_zone_integrity_repair` (if `zone < 90`) as side-effect cleanups (`REFINEMENT_INFO` notes no dedicated component merging/splitting exists). |
| **`noise_score`** | Compensated bilateral (`d=9, sc=65, boost=0.45`), gentle bilateral (`d=5, sc=40, boost=0.30`), ink-protected median (`3x3` median applied only where Otsu ink mask is `0`), and luminance CLAHE (`clip_limit=1.20`). |
| **`contrast_score`** | Conservative contrast scale ($\alpha=1.10$), moderate scale ($\alpha=1.20$), mean-adaptive gamma ($0.85$ if dark else $1.15$), luminance CLAHE (`clip_limit=1.35`), and morphological dilated flat-field background division. |
| **`stroke_width_score`** | `_safe_stroke_morph` (ink-only morphological ellipse `2x2`, plus `3x3` if $r < 0.045$ or $r > 0.22$): expands if $r < 0.065$, contracts otherwise, filling added/removed edge mask pixels with median ink or background tone. |
| **`text_density_score`** | Uses `_legacy._safe_text_crop` (retaining `max(4, min(h,w)//80)` px padding if crop $< 96\%$ of area) to produce both resized-back `"Margin-trimmed text expansion"` (`INTER_LANCZOS4`) and raw `"Margin-trimmed text crop"`, plus `_legacy._background_normalize`. |

### 10.3 Screening, Ranking & Multi-Factor Sequencing
1. **Fast Pre-screen (`_quick_score_target`):** Before running all 10 factors or OCR, runs only `FACTOR_FUNCTIONS[target_factor]` and immediately rejects candidates gaining $< +0.1$ points (`TARGET_MIN_IMPROVEMENT`).
2. **Candidate Ranking (`_candidate_sort_key`, lines 1351–1363):**
   - Ranks primarily by `ocr_tier` (`1` if `ocr_confidence_gain > 0.5`, `0` if `>= -1.0`, `-1` otherwise), then `clean_tier` (`1` if contrast gain $\ge 10.0$ and noise drop $\le 3.0$).
   - For `resolution_score`: sorts by `(ocr_tier, clean_tier, ocr_gain, target_improvement, readiness_improvement)`.
   - For all other factors: sorts by `(ocr_tier, clean_tier, readiness_improvement, target_improvement, -non_target_degradation)`.
3. **Sequential Multi-Factor Pipeline (`refine_selected_factors`, lines 1512–1641):**
   - **Clean shortcut:** If only `matra` and/or `zone` (and possibly `cc`/`skew`) are selected on an image already having `matra >= 90`, `zone >= 75`, and `|skew| < 0.5°`, returns unchanged.
   - **Deskew prerequisite:** If `matra` or `zone` is selected and $|\theta| \ge 0.5^\circ$, evaluates deskew first (requires readiness $> 0$, resolution shift $\le 3.0$, hard losses $\ge -2.0$, relaxed losses $\ge -5.0$, and OCR drop within `8.0%` if text preserved else `2.0%`).
   - **Joint Zone + Matra pass:** If both `matra` and `zone` are selected (and not a short-crop resolution case), tests two variants of `_zone_integrity_repair` (with/without `protect_headline_fragments`) followed by `_matra_shirorekha_repair` before running remaining factors in priority order (`short_crop_resolution` puts `resolution` & `blur` first; otherwise `zone -> matra -> blur -> resolution -> FACTOR_OPTIMAL_ORDER`).

---

## 11. Safety Verification Mechanisms

The platform enforces a **multi-layered safety architecture** across `refinement.py` and `app.py`:

### 11.1 Stage 1: Module-Level Candidate & Sequence Guards (`refinement.py`)
1. **Minimum Target Gain:** `target_improvement >= +0.1` (`TARGET_MIN_IMPROVEMENT`).
2. **Dimension Lock:** Non-resolution refinements must preserve `(height, width)` identically and `resolution_score` within `±3.5` points (non-structural).
3. **Factor-Specific Non-Target Loss Tolerances (`assess_candidate`, lines 1053–1299):**
   - **Default non-target limit:** `MAX_NON_TARGET_DROP = 2.0` points.
   - **Blur:** Allows larger shifts only under `strong_ocr_safe` (`same_ocr` AND `ocr_confidence_gain >= 0` AND `target_improvement >= 2.5`): up to `20.0` matra, `10.0` CC, `6.0` zone, `5.0` stroke/density, and `-1.0` readiness.
   - **Resolution:** Requires `target_improvement >= 1.0`; permits readiness drop to `-6.5` when OCR preserved, plus bounded shifts (matra `≤15`, zone `≤12`, density `≤12`, blur `≤12`, noise `≤10`, contrast `≤3`, skew `≤3`, stroke `≤12`, CC `≤10`).
   - **Skew:** Up to `6.0` pt drop on relaxed structural/blur/stroke/density factors when `target_improvement >= 10.0`, subject to weighted drops $\le 0.5 \times$ weighted gains.
   - **Noise:** When `ocr_confidence_gain >= -1.0`, relaxes blur drop to `15.0` and contrast drop to `10.0`; rejects if OCR confidence drops $> 2.0\%$.
   - **Stroke / Contrast:** Relaxed caps (`6.0` for stroke if OCR preserved; `20.0` skew tolerance for contrast) and `ocr_confidence_gain >= -2.0`.
   - **Structural (`matra` / `zone` / `cc`):** When gain $\ge 4.0$, ensures no factor crosses below `41.0` (`Poor`) from $\ge 41.0$, caps CC drop at `12.0` (matra) / `6.0`, and bounds weighted drops $\le 0.85 \times$ weighted gains.
4. **OCR Confidence & Universal Script Gate (`assess_candidate`, lines 1028–1051 & 1303–1341):**
   - When baseline OCR confidence $\ge 40\%$, enforces strict confidence drop limits (`-10.0%` blur/structural, `-15.0%` resolution, `-8.0%` / `-5.0%` text preserved, `-7.0%` general).
   - **Latin Leakage Block:** Rejects candidates introducing ASCII `[A-Za-z]` letters into Devanagari-only ($\ge 3$ `\u0900-\u097F` chars) baselines.
   - **Hindi Word Corruption Guard:** For baseline confidence $\ge 65\%$, checks `difflib.SequenceMatcher` character similarity; rejects if words change and similarity `< 0.96`.
5. **Global Multi-Step Guard (`_global_safety`, lines 1397–1510):** Verifies cumulative step changes against the *original* untouched baseline before accepting any step into `RefineAllOutcome.steps`.

### 11.2 Stage 2: UI Active-Pipeline Verification (`app.py`)
Before opening the Refinement Preview (`app.py:1784–1904`), `app.py` runs an independent local verification pass:
- **`_ocr_transcription_guard(baseline_image, candidate_image)` (lines 1051–1139):** Re-checks Latin script leakage, adjusts baseline words for verified `numeric_corrections` so legitimate digit fixes (e.g., `950 -> 1950`) are not flagged as corruption, strips punctuation/terminal visarga `ः`, enforces `SequenceMatcher` similarity $\ge 0.96$ (`base_conf >= 65%`), and **blocks any modification of words whose baseline confidence was $\ge 85.0\%$ unless the candidate achieves strictly higher word confidence**.
- **`_active_refinement_safety(...)` (lines 881–1005):** Enforces a minimum selected-factor gain of `>= +0.4` (multi) or `>= +0.5` (single), along with OCR confidence and factor-specific delta limits.
- **Human-in-the-Loop Controls:** Preview never mutates `analysis_img` automatically; user must click **✅ Apply Refinement** (and can revert via **↩️ Undo Last** using `refinement_history` snapshots).

---

## 12. API Integration and Fallback Mechanisms

### 12.1 Microservice Topology (`config_manager.py`, `api_integration.py`, `config.json`)
8 of the 10 factors map to 4 distributed REST endpoints whose IPs are persisted in `config.json` and editable live on the Settings page; the remaining 2 (`noise_score`, `resolution_score`) always execute locally.

| Service / Member | Config Key & Default | Endpoint URL | Assigned Factors | Expected JSON Keys |
| :--- | :--- | :--- | :--- | :--- |
| **Mansi** | `mansi_ip`: `127.0.0.1` | `POST http://<ip>:8000/analyze` | `blur_score`, `contrast_score` | `blur_score`, `contrast_score` |
| **Vivek** | `vivek_ip`: `127.0.0.1` | `POST http://<ip>:8001/analyze-image` | `stroke_width_score`, `text_density_score` | `stroke_width`, `text_density` (+ optional `*_raw_value`, `*_unit`, `*_details`) |
| **Krish** | `krish_ip`: `127.0.0.1` | `POST http://<ip>:8002/scores` | `matra_continuity_score`, `zone_integrity_score` | `matra_continuity_score`, `zone_integrity_score` |
| **Tanusha** | `tanusha_ip`: `127.0.0.1` | `POST http://<ip>:9001/analyze` | `connected_component_stability_score`, `skew_penalty_score` | `connected_component_stability_score`, `skew_penalty_score` |
| **Yash** | *(Built-in Local)* | N/A | `noise_score`, `resolution_score` | Computed locally in `factors.py` |

### 12.2 Request Handling, Normalization & Fallbacks (`api_integration.py`)
- **Transport:** `_post_image()` encodes the BGR NumPy array as PNG bytes and posts multipart form-data with field name `"file"` and **`API_TIMEOUT = 10`** seconds.
- **Per-Member Parsers:** `_parse_mansi`, `_parse_krish`, `_parse_vivek`, `_parse_tanusha` clamp parsed numeric values to `[0.0, 100.0]`, round to 1 decimal, classify into status tiers, and fill missing `stroke_details`/`density_details`/`raw_value` from `local_results` when Vivek's API omits them.
- **Automatic Local Fallback:** `call_all_team_apis()` initializes `merged = dict(local_results)`. If `_post_image()` returns `None` (connection error, timeout, HTTP error) or a parser returns `None` (unexpected JSON format), that factor silently keeps its local `factors.py` score and records `"local ⚡ (... API offline / unexpected format)"` in `status`.
- **Matra Scale-Normalization Override:** Lines 159–171 intentionally retain `local_results["matra_continuity_score"]` whenever `local_score is not None` even if Krish API responds, tagging status `"local ✅ scale-normalized"` (or noting the difference if `> 12.0`).
- **Local Mock Server (`mock_team_apis.py`):** Provides a multi-threaded localhost test server running all 4 endpoints simultaneously on ports `8000, 8001, 8002, 9001`, extracting PNG/JPEG bytes from multipart bodies and delegating directly to `factors.py`. Automatically launched by `run.py` if port `8000` is closed.

---

## 13. Database / Storage Design and Data Flow

**There is no relational (SQL) or NoSQL database** in the project. Persistence relies on a flat CSV file plus volatile Streamlit session state:

### 13.1 Persistent CSV Store (`storage.py` → `results.csv`)
- **Schema (`storage.COLUMNS`, 14 columns):**
  `timestamp`, `image_name`, `noise_score`, `resolution_score`, `blur_score`, `contrast_score`, `stroke_width_score`, `text_density_score`, `matra_continuity_score`, `zone_integrity_score`, `connected_component_stability_score`, `skew_penalty_score`, `ocr_readiness_score`, `ocr_confidence`.
- **Write Path (`save_result`):** Appends one UTF-8 row per single-image analysis, batch item, applied refinement, or applied active crop (`results.csv` currently holds **2,013 valid rows**, **1,958** with non-null OCR confidence, **231** unique image names spanning `2026-06-23` to `2026-11-28`).
- **Read & Sanitization Path (`load_results`):** Filters out blank lines, git merge conflict markers (`<<<`, `===`, `>>>`), and duplicate headers, then parses via `pd.read_csv(..., engine="python", on_bad_lines="skip")`.
- **Correlation Engine (`compute_correlations`):** Drops rows missing `ocr_confidence`; if at least **3** valid rows remain, coerces numeric columns and returns sorted **Pearson correlation coefficients** (`numeric.corr()["ocr_confidence"]`) across all 10 factors.

### 13.2 Volatile Session & Cache State
- **`st.session_state` (`app.py`):** Stores `analysis_img` (PIL RGB), `raw_pil`, `final_results` dict, `api_status`, `ocr_conf`, `ocr_text`, `ocr_word_details`, `ocr_heatmap_img`, `ocr_lang_stats`, `recs`, `batch_results`, refinement preview state, and `refinement_history` (list of deep-copied snapshots enabling multi-step **Undo Last**). Note `ocr_refinement_guard_version = 6` auto-resets stale preview state on version bump.
- **`ocr_engine._OCR_CACHE`:** Module-level in-memory dictionary caching OCR outputs by image byte hash + language + `"ocr-result-v3"`.

---

## 14. Batch Processing Functionality

Implemented in `app.py` (lines 1269–1413) whenever `len(uploaded_files) > 1`:
1. **Execution Mode:** Although the UI banner states *"Click below to evaluate all images in parallel"*, the implementation processes uploaded files **sequentially** inside a `for` loop with a live progress bar (`st.progress`). Each image undergoes `run_all_factors`, optional `call_all_team_apis`, `generate_recommendations`, `run_tesseract`, and `save_result` to `results.csv`.
2. **KPI Summary Row:** Displays `Total Images`, `Batch Average`, `🏆 Best Performing`, and `⚠️ Worst Performing`.
3. **Interactive Score Matrix:** Renders a `pandas.DataFrame` styled with emerald green (`#059669`) highlights for the maximum score per factor column and ruby red (`#DC2626`) for the minimum score.
4. **Per-Image Breakdowns:** Expandable cards displaying thumbnail preview, OCR confidence, and top 3 recommendations.
5. **Batch PDF Export:** Generates and downloads `ocr_batch_report.pdf`.

---

## 15. PDF and CSV Report Generation

### 15.1 Single-Image PDF (`report.generate_pdf_report`, lines 42–238)
- **Format:** ReportLab A4 document with `2 cm` margins, Navy (`#1A2B4A`) and Teal (`#00C4B4`) branding.
- **Sections:**
  1. Title header (`"OCR Readiness Evaluation Report"`), image filename, timestamp, `"SNLP Department"`.
  2. Highlighted **OCR Readiness Score** box (`score / 100` + color-coded status) and **Tesseract OCR Confidence (%)** if available.
  3. **Factor Scores Table** (`Factor`, `Score`, `Status`, `Weight`, `Description` with team member names anonymized via `.replace("Mansi API", "REST API")` etc.).
  4. **Recommendations** list (markdown stripped, emoji replaced with `▸` / `✓`).
  5. Footer: `"OCR Readiness Evaluation Platform · SNLP Department"`.

### 15.2 Batch PDF (`report.generate_batch_pdf_report`, lines 241–371)
- **Format:** A4 with `1.5 cm` margins.
- **Sections:** Header with total image count, **Batch Comparison Matrix** table (`Image Name` truncated to 16 chars, `Overall Score`, `Status`, `Tesseract Conf`, and all 10 factor scores), and **Detailed Per-Image Results** listing score/status and top 2 recommendations per image.

### 15.3 CSV Export (`app.py:2394–2395`)
- On **History & Correlation**, `df.to_csv(index=False)` is downloadable as `results.csv`.

---

## 16. User Interface Pages and Their Functionalities

`app.py` defines **5 navigation views** in the dark-navy sidebar (`st.radio`, lines 1211–1217), plus a Score Scale legend and a **Last Analysis** widget with a **🗑️ Clear Analysis** button:

1. **🏠 Analyse Image (`app.py:1253–2366`):**
   - Multi/single uploader (`png`, `jpg`, `jpeg`, `bmp`, `tiff`, `webp`).
   - **Step 1 — Select Region:** Optional `streamlit-cropper` ROI selector (slider fallback if missing) with pixel dimensions.
   - **Step 2 — Run Analysis:** API toggle checkbox + `🚀 Analyse Image` button.
   - **Results Dashboard:** Expandable API source badges, 3 summary rings (**OCR Readiness Score**, **Tesseract Confidence**, **Predicted vs Actual** delta), 4-column grid of **10 Factor Cards** with pure-CSS expandable `∨` info drawers (Owner, Definition, OCR Impact, Ideal Range), plus `⬇️ Download Refined Image` button when history exists.
   - **Refinement Controls:** Multiselect listing factors `< 81`, `✨ Refine Selected Factors` button, side-by-side **Refinement Preview** showing Readiness & OCR confidence deltas, confidence-colored word diff (`_highlight_ocr_changes`: green for higher-confidence change, yellow otherwise), factor delta table, **✅ Apply Refinement**, **⬇️ Download Refined**, and **Cancel**.
   - **Active Image & Post-Analysis Cropper:** Displays current image, **↩️ Undo Last** button, download button, and an interactive **Text Density Crop** tool showing live estimated Text Density and Resolution deltas before applying.
   - **3 Diagnostic Tabs:**
     - *Tab 1 (`🔬 Factor Details`):* Score-tier explanations (`descriptions.py`), raw values/units, stroke px/height details, progress bars.
     - *Tab 2 (`📝 Extracted Text Quality`):* Side-by-side image and extracted text area, plus color-coded word-confidence pill tags (`>=80%`, `50–79%`, `<50%`).
     - *Tab 3 (`💡 Recommendations`):* Styled warning/success boxes + `📄 Download PDF Report`.
2. **📊 History & Correlation (`app.py:2371–2427`):** Displays rounded `results.csv` dataframe, CSV download button, interactive Plotly horizontal bar chart of Pearson correlations with OCR confidence, and a correlation strength table (`Strong >0.7`, `Moderate >0.4`, `Weak`).
3. **📖 About Factors (`app.py:2432–2494`):** Dropdown selector displaying `FACTOR_INFO` (definition, source badge, importance, OCR impact, calculation formula, ideal range) and a summary table of all 10 factors.
4. **🔌 API Status (`app.py:2499–2567`):** Displays configured URL/method/port table, `🔄 Ping All APIs Now` button (`requests.get` with `timeout=5`, treating HTTP `405`/`422` errors as reachable), and expected JSON response cards.
5. **⚙️ Settings (`app.py:2572–2646`):** Guides users on `ipconfig`/`ifconfig`, provides 4 IP input fields (Vivek, Mansi, Krish, Tanusha), live URL preview, `💾 Save IP Addresses` (writes `config.json` without restart), and `🔄 Test All Connections Now`.

*(Note: `make_radar()` is defined at lines 581–612 of `app.py` to plot a 10-axis Plotly radar chart with a 70-point threshold ring, but it is never called in any page.)*

---

## 17. Testing Scripts, Test Cases, and Actual Test Results

### 17.1 Inventory & Current Runnability of Scripts in Repository
| Script | Purpose | Current Status in Workspace |
| :--- | :--- | :--- |
| **`test_noise_refinement.py`** | End-to-end synthetic noise test: generates a `1200×800` English document, adds Gaussian ($\sigma=25$) + 3% salt-and-pepper noise, runs `run_all_factors`, `evaluate_factor_refinement(..., "noise_score")`, and `pytesseract` OCR. | Code complete; writes output to `noise_refinement_test/` if executed (not executed to avoid mutating workspace). |
| **`run_test_defects_eval.py`** | Evaluates 7 controlled defect images (`01_clean_base.png` to `07_rot_5deg.png`) and generates `debug_factors` PNGs. | **Blocked:** Depends on `images/test_defects/` which was removed from the workspace. |
| **`run_refinement_eval.py`** | Verifies deskew direction ($\pm 3^\circ$) and asserts safety/non-regression invariants across `images/1.png` + `images/test_defects/*.png` against `baseline_scores.json`. | **Blocked:** Depends on `baseline_scores.json` and `images/test_defects/`, both absent from the workspace. |
| **`debug_factors.py`** | CLI visual debugger rendering diagnostic overlays for Matra, Zone, CC Stability, and Skew. | Present; uses slightly older snapshots of `factors.py` formulas (e.g., fixed 15 px band merge, `mean_run` SCS). |
| **`mock_team_apis.py`** | Runs 4 local HTTP endpoints using `factors.py` so `api_integration.py` can be tested end-to-end offline. | Present and operational. |

### 17.2 Observed Read-Only Execution Results (Verified Directly on Current Workspace)
Executed in-memory using `.venv\Scripts\python.exe` (with bundled `tesseract/tesseract.exe` and `tessdata/hin.traineddata`):

1. **Tesseract Discovery (`ocr_engine`):**
   - `TESSERACT_AVAILABLE = True`
   - `TESS_CMD = D:\ocr-readiness-platform\tesseract\tesseract.exe`
   - `TESSDATA_PREFIX = D:\ocr-readiness-platform\tessdata`
   - `OCR_LANG = hin`
2. **Sample Image Assessments (`factors.run_all_factors` + `ocr_engine.evaluate_ocr`):**
   - **`images/1.png`:** `OCR Readiness = 73.1 (Good)`, `Tesseract Confidence = 93.0%` (`2` words). Breakdown: Noise `98.0`, Resolution `63.8`, Blur `16.5`, Contrast `75.2`, Stroke Width `65.2`, Text Density `79.7`, Matra Continuity `85.9`, Zone Integrity `98.1`, CC Stability `92.7`, Skew Penalty `95.8`.
   - **`images/test_1.png`:** `OCR Readiness = 78.3 (Good)`, `Tesseract Confidence = 93.2%` (`17` words). Breakdown: Noise `97.9`, Resolution `78.7`, Blur `32.7`, Contrast `58.6`, Stroke Width `90.3`, Text Density `86.8`, Matra Continuity `87.9`, Zone Integrity `90.7`, CC Stability `95.9`, Skew Penalty `98.8`.
3. **Observed `results.csv` Longitudinal Correlations (`storage.compute_correlations` across 1,958 OCR-enabled rows out of 2,013 total rows, 231 unique image names):**
   - Highest positive Pearson correlations with `ocr_confidence`: `resolution_score` (`+0.313`), `skew_penalty_score` (`+0.298`), `matra_continuity_score` (`+0.250`), `connected_component_stability_score` (`+0.220`), `stroke_width_score` (`+0.218`), `noise_score` (`+0.175`), `zone_integrity_score` (`+0.096`), `contrast_score` (`+0.051`), `text_density_score` (`-0.033`), `blur_score` (`-0.068`).

---

## 18. Hardware and Software Requirements

### 18.1 Software Requirements
- **Operating System:** Windows (primary; includes portable `tesseract/tesseract.exe` and `run.bat`), Linux (`run.sh`), or macOS (`run.sh`).
- **Python Runtime:** Python 3.9+ (`run.bat` prompt notes 3.9+; `.venv` and system environment run Python 3.12/3.14).
- **Python Dependencies:** 12 core libraries in `requirements.txt`. Optional `torch`, `basicsr`, `realesrgan` are needed only if invoking the standalone `sr_upscaler.py` script.
- **OCR Runtime:** Tesseract 5 binary + `hin.traineddata` / `eng.traineddata` / `osd.traineddata` (bundled in repo for Windows; must be installed via package manager on Linux/macOS).
- **Network (Optional):** Local LAN/localhost HTTP connectivity on TCP ports `8000`, `8001`, `8002`, `9001` when using external team APIs (`api_integration.py`).

### 18.2 Hardware Requirements
- **Processor:** Standard multi-core x86_64 CPU. All 10 scoring factors, OpenCV/SciPy refinements, and Tesseract OCR execute purely on CPU.
- **Memory & Storage:** Sufficient RAM for up to `12–16 MP` RGB matrices during `2x`/`3x` upscaling (`MAX_SOURCE_PIXELS = 16,000,000` in `refinement_legacy.py`; `12,000,000` pixel output cap in `refinement._resolution_candidates`); ~150+ MB disk space for bundled Tesseract, `tessdata`, `.venv`, and optional `RealESRGAN_x4plus.pth` (`67 MB`). No GPU is required or configured (even `sr_upscaler.py` hardcodes `device=torch.device("cpu")`).

---

## 19. Known Limitations and Future Improvements

### 19.1 Code-Verified Limitations
1. **Devanagari & Printed-Text Calibration Bias:** Thresholds in `matra_continuity_score`, `zone_integrity_score` (`22%/36%/72%` splits), and `connected_component_stability_score` (`0.40 * median_h`) assume printed horizontal Devanagari text. Skewed cursive handwriting, multi-column newspapers, or non-Devanagari Indian scripts may receive conservative or fallback (`50.0`) scores.
2. **Sequential Batch Execution:** Despite the UI message claiming parallel processing (`app.py:1270`), batches run sequentially in a single thread, making large multi-page jobs slow when OCR and API HTTP calls execute per image.
3. **Unused / Disconnected Modules:** `sr_upscaler.py` (`RealESRGAN_x4plus.pth`), `overlay.py`, and `app.make_radar()` are implemented in the repository but not wired into the active UI or refinement pipeline.
4. **Heuristic Scoring vs. Learned CER Models:** Quality scores rely on handcrafted mathematical curves rather than models trained directly on Character/Word Error Rate (CER/WER).
5. **Tesseract Runtime Dependency:** Both `ocr_engine.evaluate_ocr` (and therefore `matra_continuity_score` digit-box exclusion and all OCR safety gates) degrade gracefully or omit safety text checks if Tesseract is unavailable, and numeric rereads depend on `eng.traineddata`.
6. **CSV Flat-File Concurrency & Schema Drift:** `results.csv` lacks transactional locking and previously suffered git merge conflicts (`storage.py` explicitly skips `<<<`/`===`/`>>>` markers, and at least one historical row shows shifted columns).
7. **Dead/Broken Evaluation Scripts:** `run_test_defects_eval.py` and `run_refinement_eval.py` fail unless `images/test_defects/` and `baseline_scores.json` are restored.

### 19.2 Practical Future Improvements
- **Wire `overlay.py` & `make_radar()` into `app.py`:** Expose blur/noise/skew/stroke heatmaps and the radar chart directly in the UI.
- **Unify/Update `factor_info.py` & `README.md`:** Synchronize all displayed formulas and weights with `factors.py` so the *About Factors* page matches live code.
- **Optional Neural SR Toggle:** Connect `sr_upscaler.upscale_image()` (and add `torch`/`basicsr`/`realesrgan` to optional requirements) behind a user toggle for extreme low-DPI crops.
- **Parallel Batch Execution & SQLite Storage:** Replace sequential batch loops with `concurrent.futures` and migrate `results.csv` to SQLite for atomic writes and faster filtering.
- **Multi-Script & Multi-Engine Support:** Extend zone/headline scoring to Bengali/Gurmukhi or Dravidian scripts and optionally cross-validate with PaddleOCR/EasyOCR.

---

## 20. Important Source Files and Their Dependencies

```text
app.py
 ├── factors.py (run_all_factors, generate_recommendations, DISPLAY_NAMES, WEIGHTS, text_density_score, resolution_score)
 │    └── ocr_engine.py (evaluate_ocr, TESSERACT_AVAILABLE)
 ├── api_integration.py (call_all_team_apis, get_current_urls)
 │    ├── config_manager.py (get_urls) ──► config.json
 │    └── factors.py (WEIGHTS, _clamp)
 ├── refinement.py (refine_selected_factors, refine_all, evaluate_factor_refinement, assess_candidate, ...)
 │    ├── factors.py (DISPLAY_NAMES, WEIGHTS, run_all_factors)
 │    ├── refinement_legacy.py (_clahe_luminance, _contrast_adjust, _gamma_adjust, _safe_text_crop, _background_normalize, ...)
 │    │    └── factors.py (DISPLAY_NAMES, run_all_factors)
 │    └── ocr_engine.py (evaluate_ocr, TESSERACT_AVAILABLE)
 ├── ocr_engine.py (evaluate_ocr, TESSERACT_AVAILABLE, TESS_CMD, TESSDATA_PREFIX, OCR_LANG)
 ├── storage.py (save_result, load_results, compute_correlations) ──► results.csv
 ├── report.py (generate_pdf_report, generate_batch_pdf_report)
 │    └── factors.py (DISPLAY_NAMES, WEIGHTS)
 ├── factor_info.py (FACTOR_INFO)
 ├── descriptions.py (get_factor_description)
 ├── short_descriptions.py (get_short_description)
 └── config_manager.py (load_config, save_config, build_urls)

Standalone / Utility Entry Points:
 ├── run.py ──► mock_team_apis.py (uses factors.py) + launches app.py
 ├── mock_team_apis.py ──► factors.py
 ├── debug_factors.py ──► factors.py
 ├── test_noise_refinement.py ──► factors.py, refinement.py, pytesseract
 ├── sr_upscaler.py (standalone; uses RealESRGAN_x4plus.pth, torch, basicsr, realesrgan)
 └── overlay.py (standalone; uses cv2, numpy, PIL)
```

---

## 21. Inconsistencies Identified Between Implementation, Docs, and Existing Report

A cross-check between the live source code (`factors.py`, `refinement.py`, `api_integration.py`, `app.py`, `sr_upscaler.py`), repository docs (`README.md`, `factor_info.py`), and `Internship report_Harshita.docx` identified the following factual mismatches that **must be corrected when preparing the new university project report**:

### 21.1 Code vs. Existing Project Report (`Internship report_Harshita.docx`)
1. **Deleted Scripts & Missing Test Suite Listed as Active (`Table 3.3` & `Table 3.9`):**
   - The report cites `test_safety_debug.py`, `test_sr_refinement.py`, `generate_test_defects.py`, `eval_all_refinements.py`, and `images\test_defects`. **None of these exist in the current repository** (all were deleted except `run_test_defects_eval.py` and `run_refinement_eval.py`, both of which fail without `images/test_defects/` and `baseline_scores.json`).
2. **Real-ESRGAN Integration Claim (`Section 3.8`, `Table 3.1`, `Table 3.3`, `Table 3.9`):**
   - The report presents `sr_upscaler.py` / Real-ESRGAN as an integrated resolution upscaling mechanism in the platform. In reality, **`sr_upscaler.py` is completely disconnected**: neither `app.py` nor `refinement.py` imports or calls it. Actual resolution refinement in `refinement._resolution_candidates()` uses OpenCV Cubic / Lanczos-4 interpolation, 2-pass unsharp masking, and `_clean_scanned_upscale`.
3. **Skew Search Range (`Section 3.4` vs `factors.py`):**
   - Report Section 3.4 states the Skew scorer evaluates angles from `−10° to +10°` in `0.1°` increments. In `factors._detect_skew_angle()` (line 1171, 1237), the scorer actually searches **`−20° to +20°`** (`0.5°` coarse steps followed by `0.1°` fine steps). (`−10° to +10°` only exists in `refinement.REFINEMENT_INFO` text and the unreached fallback in `refinement._projection_skew`).
4. **Blur Clamp Lower Bound (`Table 3.4`):**
   - Report Table 3.4 lists `clamp 15-95.5`, whereas `factors.blur_score()` line 361 clamps to **`14.0–95.5`** (`15.0` is the logistic baseline before clamping).
5. **Unverified Abstract Gain Metric (`Abstract`, P21):**
   - The report Abstract states the platform *"improves overall OCR Readiness by up to +7 to +13 points"* across historical scans and synthetic degradation suites. No benchmark output or script in the current workspace reproduces or verifies this fixed `+7 to +13` range.
6. **Zone Integrity Refinement Description (`Section 3.8`):**
   - Section 3.8 describes "horizontal closing along shirorekha headlines for Matra Continuity" as a single mechanism; in `refinement.py`, `_matra_shirorekha_repair` uses custom 2-pass projection tracking, OCR numeric/quote/danda exclusions, and distance-transform ink sampling (never simple global closing), while `_zone_integrity_repair` performs only isolated speck cleanup with local median background fill (`close_kernel="none"`).

### 21.2 Internal Code & Repository Documentation Inconsistencies
7. **`factor_info.py` ("About Factors" UI Page) vs. `factors.py`:**
   - Despite `factor_info.py`'s docstring claiming *"Updated to 100% match the algorithmic implementation in factors.py"*, **8 of 10 formulas displayed in the UI are obsolete**:
     - *Noise:* UI shows Canny edge mask + plain `std` + linear `100 - σ/0.30`; actual code uses Otsu + morphology mask + impulse fraction + MAD sigma + exponential curve.
     - *Resolution:* UI shows piecewise MP linear formula (`>=2.0 MP -> 100`); actual code blends typographic glyph height curve with rational MP curve clamped to `[16.0, 96.5]`.
     - *Blur:* UI shows linear log-ratio; actual code uses longest-side `1200` resize + logistic sigmoid clamped `[14.0, 95.5]`.
     - *Contrast:* UI shows linear `(contrast-20)/160`; actual code uses logistic sigmoid clamped `[15.0, 96.0]`.
     - *Stroke Width & Text Density:* UI formula constants (`90 + 10*...`, `σ=15`) differ from `factors.py` (`88 + 7.5*...`, `22 + 73*exp(...)` with `σ=14`).
     - *Matra Continuity:* UI shows `0.65*SCS + 0.15*MVS_upper + 0.10*MVS_lower + 0.05*BS + 0.05*RLR`; actual code sets `line_mcs = scs` only and computes `MVS`/`BS`/`RLR` as unused dead variables.
     - *Zone Integrity:* UI states fixed `15px` band merge and `40 * noise_ratio`; actual code uses dynamic `0.3 * median_bh` merge and `20 * noise_ratio` with stem connectivity protection.
     - *Skew Penalty:* UI states **Probabilistic Hough Line Transform (`cv2.HoughLinesP`)**; actual code uses **Horizontal Projection Profile Variance**.
8. **`README.md` Outdated Weights & Module Counts:**
   - `README.md` still states `app.py` has **4 pages** (actually **5**), `factors.py` has **8 factor algorithms** (actually **10**), and lists weights (`15, 11, 11, 11, 9, 9, 7, 7, 7, 3`) that sum to **`90%`** instead of `factors.py`'s actual **`100%`** (`15, 12, 12, 12, 10, 10, 8, 8, 8, 5`).
9. **Batch Processing UI Label vs. Loop (`app.py:1270` vs `1283`):**
   - The UI banner states images will be evaluated *"in parallel"*, whereas the code executes a sequential `for` loop.
10. **Krish API Override in `api_integration.py` (lines 166–171):**
    - Even when Krish's `POST /scores` endpoint is online and returns `matra_continuity_score`, `call_all_team_apis` retains the local `factors.py` score to enforce scale-normalization consistency, only accepting Krish's API value for `zone_integrity_score`.
11. **Unreachable Call & Dead Code in `app.py` and `factors.py`:**
    - `app.py` line 1247 calls `_reset_refinement_state()` *after* `st.rerun()` (never executes).
    - `app.py` defines `make_radar()` (lines 581–612) without calling it anywhere.
    - `factors.py` re-imports `cv2`/`numpy` and redefines `_classify` redundantly at lines 385–399.
    - `results.csv` contains at least one historical row with column misalignment (a hash in the `timestamp` column) and required git conflict marker stripping in `storage.load_results()`.
