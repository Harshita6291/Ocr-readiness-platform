"""
End-to-end noise refinement test.

Generates a noisy document image, scores it, refines the noise factor,
re-scores, and runs OCR on both versions.
"""

import os
import sys
import io
import time
import numpy as np
import cv2

# ── Fix Windows console encoding for Unicode (σ etc.) ────────────────────────
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Ensure project root is importable ────────────────────────────────────────
PROJECT_ROOT = r"d:\ocr-readiness-platform"
sys.path.insert(0, PROJECT_ROOT)

from factors import run_all_factors, noise_score
from refinement import (
    evaluate_factor_refinement,
    generate_candidates,
    assess_candidate,
    ensure_bgr,
    bgr_to_rgb,
    REFINEMENT_INFO,
)

# Tesseract setup
TESSERACT_CMD = os.path.join(PROJECT_ROOT, "tesseract", "tesseract.exe")
os.environ["TESSDATA_PREFIX"] = os.path.join(PROJECT_ROOT, "tessdata")

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

# ── Output directory ─────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "noise_refinement_test")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Generate a synthetic document with text
# ══════════════════════════════════════════════════════════════════════════════

def create_clean_document(width=1200, height=800):
    """Create a clean document image with English text."""
    # White background
    img = np.ones((height, width, 3), dtype=np.uint8) * 245

    # Slight off-white paper texture
    noise_texture = np.random.normal(0, 2, (height, width)).astype(np.float32)
    for c in range(3):
        img[:, :, c] = np.clip(img[:, :, c].astype(np.float32) + noise_texture, 0, 255).astype(np.uint8)

    # Title
    cv2.putText(img, "OCR Readiness Test Document", (80, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (10, 10, 10), 3, cv2.LINE_AA)

    # Horizontal rule
    cv2.line(img, (80, 110), (width - 80, 110), (60, 60, 60), 2)

    # English paragraph lines
    english_lines = [
        "The quick brown fox jumps over the lazy dog.",
        "Document scanning requires high-quality images.",
        "OCR accuracy depends on noise, contrast and resolution.",
        "This paragraph tests character recognition fidelity.",
        "Proper preprocessing can significantly improve results.",
        "Image quality factors include blur, skew and density.",
    ]
    y = 160
    for line in english_lines:
        cv2.putText(img, line, (80, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2, cv2.LINE_AA)
        y += 45

    # Section header
    y += 20
    cv2.putText(img, "Section 2: Numeric and Mixed Content", (80, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2, cv2.LINE_AA)
    y += 50

    # Mixed content
    mixed_lines = [
        "Invoice #2024-0871  |  Date: 15/03/2024  |  Total: Rs. 4,572.50",
        "Account: HDFC-XXXX-3892  |  IFSC: HDFC0001234",
        "PAN: ABCDE1234F  |  GST: 27ABCDE1234F1Z5",
        "Contact: +91-98765-43210  |  Email: test@example.com",
    ]
    for line in mixed_lines:
        cv2.putText(img, line, (80, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
        y += 40

    # Table-like structure
    y += 30
    cv2.putText(img, "Item Description            Qty    Rate     Amount", (80, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2, cv2.LINE_AA)
    y += 10
    cv2.line(img, (80, y), (width - 80, y), (100, 100, 100), 1)
    y += 30
    table_rows = [
        "Printing Paper A4           500    5.50     2,750.00",
        "Ink Cartridge Black           2  450.00       900.00",
        "Binding Spiral               10   25.00       250.00",
        "Lamination Sheets            20   33.50       670.00",
    ]
    for row in table_rows:
        cv2.putText(img, row, (80, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
        y += 35

    return img


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Add controlled noise
# ══════════════════════════════════════════════════════════════════════════════

def add_noise(image, gaussian_sigma=25, salt_pepper_ratio=0.03):
    """Add Gaussian noise + salt-and-pepper noise to simulate a degraded scan."""
    noisy = image.copy().astype(np.float32)

    # Gaussian noise
    gaussian = np.random.normal(0, gaussian_sigma, noisy.shape).astype(np.float32)
    noisy += gaussian

    noisy = np.clip(noisy, 0, 255).astype(np.uint8)

    # Salt-and-pepper noise
    h, w, c = noisy.shape
    num_salt = int(h * w * salt_pepper_ratio / 2)
    num_pepper = int(h * w * salt_pepper_ratio / 2)

    # Salt (white pixels)
    ys = np.random.randint(0, h, num_salt)
    xs = np.random.randint(0, w, num_salt)
    noisy[ys, xs] = 255

    # Pepper (black pixels)
    yp = np.random.randint(0, h, num_pepper)
    xp = np.random.randint(0, w, num_pepper)
    noisy[yp, xp] = 0

    return noisy


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 & 4 & 5: Score, Refine, Re-score, OCR
# ══════════════════════════════════════════════════════════════════════════════

def run_ocr(image_bgr, label="image"):
    """Run Tesseract OCR and return extracted text."""
    if not HAS_TESSERACT:
        return "[pytesseract not installed]"
    try:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil_img = Image.fromarray(rgb)
        text = pytesseract.image_to_string(pil_img, lang="eng", config="--psm 6")
        return text.strip()
    except Exception as e:
        return f"[OCR error: {e}]"


def print_scores(results, label=""):
    """Pretty-print all factor scores."""
    print(f"\n{'=' * 70}")
    print(f"  {label}")
    print(f"{'=' * 70}")
    factor_keys = [
        "noise_score", "resolution_score", "blur_score", "contrast_score",
        "stroke_width_score", "text_density_score", "matra_continuity_score",
        "zone_integrity_score", "connected_component_stability_score", "skew_penalty_score",
    ]
    for key in factor_keys:
        if key in results:
            score = results[key].get("score", "N/A")
            status = results[key].get("status", "N/A")
            marker = " <<< TARGET" if key == "noise_score" else ""
            print(f"  {key:<45s}  {score:>6}  [{status}]{marker}")
    print(f"  {'-' * 66}")
    print(f"  {'OCR Readiness Score':<45s}  {results.get('ocr_readiness_score', 'N/A'):>6}  [{results.get('ocr_readiness_status', '')}]")
    print(f"{'=' * 70}")


def print_noise_detail(results):
    """Print noise-specific diagnostic detail."""
    ns = results.get("noise_score", {})
    print(f"\n  Noise Diagnostics:")
    print(f"    Composite noise index (raw_value): {ns.get('raw_value', 'N/A')}")
    print(f"    Gaussian sigma:                    {ns.get('gaussian_sigma', 'N/A')}")
    print(f"    Impulse fraction:                  {ns.get('impulse_frac', 'N/A')}")
    print(f"    Description: {ns.get('description', 'N/A')}")


def main():
    np.random.seed(42)

    # ── Step 1: Create clean document ────────────────────────────────────────
    print("\n" + "#" * 70)
    print("  STEP 1: Creating clean document image")
    print("#" * 70)
    clean_img = create_clean_document()
    clean_path = os.path.join(OUTPUT_DIR, "01_clean_document.png")
    cv2.imwrite(clean_path, clean_img)
    print(f"  Saved: {clean_path}")
    print(f"  Dimensions: {clean_img.shape[1]}x{clean_img.shape[0]} ({clean_img.shape[1]*clean_img.shape[0]:,} pixels)")

    # ── Step 2: Add noise ────────────────────────────────────────────────────
    print("\n" + "#" * 70)
    print("  STEP 2: Adding Gaussian (sigma=25) + Salt-and-Pepper (3%) noise")
    print("#" * 70)
    noisy_img = add_noise(clean_img, gaussian_sigma=25, salt_pepper_ratio=0.03)
    noisy_path = os.path.join(OUTPUT_DIR, "02_noisy_document.png")
    cv2.imwrite(noisy_path, noisy_img)
    print(f"  Saved: {noisy_path}")

    # ── Step 3: Baseline scoring ─────────────────────────────────────────────
    print("\n" + "#" * 70)
    print("  STEP 3: Running baseline factor scoring on NOISY image")
    print("#" * 70)
    t0 = time.time()
    baseline_scores = run_all_factors(noisy_img)
    t_baseline = time.time() - t0
    print_scores(baseline_scores, "BASELINE SCORES (Noisy Image)")
    print_noise_detail(baseline_scores)
    print(f"\n  Scoring time: {t_baseline:.2f}s")

    # ── Step 4: Run noise refinement ─────────────────────────────────────────
    print("\n" + "#" * 70)
    print("  STEP 4: Running noise_score refinement")
    print("#" * 70)
    info = REFINEMENT_INFO.get("noise_score", {})
    print(f"  Refinement method:  {info.get('method', 'N/A')}")
    print(f"  Details:            {info.get('details', 'N/A')}")

    t0 = time.time()
    outcome = evaluate_factor_refinement(
        noisy_img,
        "noise_score",
        baseline_scores=baseline_scores,
        scorer=run_all_factors,
        force=True,
    )
    t_refine = time.time() - t0

    print(f"\n  Refinement completed in {t_refine:.2f}s")
    print(f"  Candidates evaluated: {len(outcome.evaluated)}")
    safe_count = sum(1 for e in outcome.evaluated if e.get("safe", False))
    print(f"  Safe candidates:      {safe_count}")
    print(f"  Message:              {outcome.message}")

    if outcome.best_candidate is None:
        print("\n  WARNING: No safe refinement candidate found. Exiting.")
        return

    best = outcome.best_candidate
    print(f"\n  -- Best Candidate --")
    print(f"  Method:                {best.method}")
    print(f"  Parameters:            {best.parameters}")
    print(f"  Target improvement:    {best.target_improvement:+.1f} pts")
    print(f"  Readiness improvement: {best.readiness_improvement:+.1f} pts")
    print(f"  Safety:                {'SAFE' if best.safe else 'UNSAFE'}")
    print(f"  Safety reason:         {best.safety_reason}")
    if best.non_target_changes:
        print(f"  Non-target changes:")
        for k, v in best.non_target_changes.items():
            arrow = "UP" if v > 0 else "DOWN" if v < 0 else "--"
            print(f"    {k:<45s} {v:+.1f} {arrow}")

    # Save refined image
    refined_img = best.image
    refined_path = os.path.join(OUTPUT_DIR, "03_refined_document.png")
    cv2.imwrite(refined_path, refined_img)
    print(f"\n  Saved refined image: {refined_path}")

    # ── Step 5: Post-refinement scoring ──────────────────────────────────────
    print("\n" + "#" * 70)
    print("  STEP 5: Running factor scoring on REFINED image")
    print("#" * 70)
    refined_scores = best.scores
    print_scores(refined_scores, "REFINED SCORES (After Noise Refinement)")
    print_noise_detail(refined_scores)

    # ── Step 6: OCR comparison ───────────────────────────────────────────────
    print("\n" + "#" * 70)
    print("  STEP 6: Running OCR (Tesseract) on both images")
    print("#" * 70)

    print("\n  -- OCR on NOISY image --")
    ocr_noisy = run_ocr(noisy_img, "noisy")
    print(f"  Text ({len(ocr_noisy)} chars):")
    for line in ocr_noisy.split("\n")[:15]:
        if line.strip():
            print(f"    {line}")

    print("\n  -- OCR on REFINED image --")
    ocr_refined = run_ocr(refined_img, "refined")
    print(f"  Text ({len(ocr_refined)} chars):")
    for line in ocr_refined.split("\n")[:15]:
        if line.strip():
            print(f"    {line}")

    # ── Step 7: Summary comparison ───────────────────────────────────────────
    print("\n" + "#" * 70)
    print("  SUMMARY: Before vs After Noise Refinement")
    print("#" * 70)
    factor_keys = [
        "noise_score", "resolution_score", "blur_score", "contrast_score",
        "stroke_width_score", "text_density_score", "matra_continuity_score",
        "zone_integrity_score", "connected_component_stability_score", "skew_penalty_score",
    ]
    print(f"\n  {'Factor':<45s}  {'Before':>7}  {'After':>7}  {'Delta':>7}")
    print(f"  {'-' * 72}")
    for key in factor_keys:
        before = baseline_scores.get(key, {}).get("score", 0)
        after = refined_scores.get(key, {}).get("score", 0)
        delta = after - before
        marker = " <--" if key == "noise_score" else ""
        arrow = "UP" if delta > 0 else "DOWN" if delta < 0 else "--"
        print(f"  {key:<45s}  {before:>7.1f}  {after:>7.1f}  {delta:>+6.1f} {arrow}{marker}")
    print(f"  {'-' * 72}")
    before_r = baseline_scores.get("ocr_readiness_score", 0)
    after_r = refined_scores.get("ocr_readiness_score", 0)
    delta_r = after_r - before_r
    arrow_r = "UP" if delta_r > 0 else "DOWN" if delta_r < 0 else "--"
    print(f"  {'OCR Readiness':<45s}  {before_r:>7.1f}  {after_r:>7.1f}  {delta_r:>+6.1f} {arrow_r}")

    print(f"\n  Output files saved to: {OUTPUT_DIR}")
    print(f"    01_clean_document.png   - Original clean document")
    print(f"    02_noisy_document.png   - With Gaussian + S&P noise applied")
    print(f"    03_refined_document.png - After noise refinement")
    print("\n  Done!\n")


if __name__ == "__main__":
    main()
