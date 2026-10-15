"""
Generate a controlled test set from a clean Devanagari image with specific defects:
  1. Base clean image
  2. Broken headline (erase small gaps in the matra/shirorekha)
  3. Eroded upper/lower marks (erode matras, bindus, nuktas)
  4. Random speckle noise + merged characters
  5. Rotations: 1°, 3°, 5°
"""

import os
import cv2
import numpy as np

def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        img, matrix, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

def main():
    out_dir = os.path.join("images", "test_defects")
    os.makedirs(out_dir, exist_ok=True)

    # Use test_matra_intact.png as the clean base
    base_path = os.path.join("images", "test_matra_intact.png")
    clean = cv2.imread(base_path)
    if clean is None:
        raise FileNotFoundError(f"Base clean image not found at: {base_path}")

    # 1. Base clean image
    p_clean = os.path.join(out_dir, "01_clean_base.png")
    cv2.imwrite(p_clean, clean)
    print(f"Saved: {p_clean}")

    h, w = clean.shape[:2]
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Detect lines to target shirorekha precisely
    row_sums = np.sum(binary > 0, axis=1)
    thresh = row_sums.max() * 0.05
    bands = []
    start = None
    for i, val in enumerate(row_sums > thresh):
        if val and start is None:
            start = i
        elif not val and start is not None:
            bands.append((start, i))
            start = None
    if start is not None:
        bands.append((start, h))

    # 2. Defect: Broken headline (matra gaps)
    broken_matra = clean.copy()
    for (r0, r1) in bands:
        bh = r1 - r0
        band_patch = binary[r0:r1, :]
        search_top = int(bh * 0.15)
        search_bot = max(search_top + 1, int(bh * 0.45))
        row_proj = np.sum(band_patch[search_top:search_bot, :] > 0, axis=1)
        if len(row_proj) > 0:
            peak_y = r0 + search_top + int(np.argmax(row_proj))
            # Cut 3px gaps every 18px along the shirorekha
            for x in range(30, w - 30, 18):
                broken_matra[peak_y - 2 : peak_y + 3, x : x + 3] = (255, 255, 255)

    p_broken = os.path.join(out_dir, "02_broken_matra.png")
    cv2.imwrite(p_broken, broken_matra)
    print(f"Saved: {p_broken}")

    # 3. Defect: Eroded upper/lower modifier marks
    eroded_marks = clean.copy()
    for (r0, r1) in bands:
        bh = r1 - r0
        y_up_end = r0 + max(2, int(bh * 0.22))
        y_low_start = r0 + int(bh * 0.72)

        if y_up_end > r0:
            up_patch = eroded_marks[r0:y_up_end, :]
            if up_patch.size > 0 and up_patch.shape[0] > 0:
                k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                eroded_marks[r0:y_up_end, :] = cv2.dilate(up_patch, k, iterations=1)

        if r1 > y_low_start:
            low_patch = eroded_marks[y_low_start:r1, :]
            if low_patch.size > 0 and low_patch.shape[0] > 0:
                k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                eroded_marks[y_low_start:r1, :] = cv2.dilate(low_patch, k, iterations=1)

    p_eroded = os.path.join(out_dir, "03_eroded_marks.png")
    cv2.imwrite(p_eroded, eroded_marks)
    print(f"Saved: {p_eroded}")

    # 4. Defect: Random speckle + merged characters
    speckle_merged = clean.copy()
    # Horizontal dilation to merge characters
    k_merge = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 1))
    merged_gray = cv2.erode(cv2.cvtColor(speckle_merged, cv2.COLOR_BGR2GRAY), k_merge, iterations=1)
    speckle_merged = cv2.cvtColor(merged_gray, cv2.COLOR_GRAY2BGR)

    # Add random speckle noise
    np.random.seed(42)
    noise_mask = np.random.rand(h, w) < 0.015
    speckle_merged[noise_mask] = (np.random.randint(0, 50), np.random.randint(0, 50), np.random.randint(0, 50))

    p_speckle = os.path.join(out_dir, "04_speckle_and_merged.png")
    cv2.imwrite(p_speckle, speckle_merged)
    print(f"Saved: {p_speckle}")

    # 5. Defect: Rotated 1 deg
    rot1 = rotate_image(clean, 1.0)
    p_rot1 = os.path.join(out_dir, "05_rot_1deg.png")
    cv2.imwrite(p_rot1, rot1)
    print(f"Saved: {p_rot1}")

    # 6. Defect: Rotated 3 deg
    rot3 = rotate_image(clean, 3.0)
    p_rot3 = os.path.join(out_dir, "06_rot_3deg.png")
    cv2.imwrite(p_rot3, rot3)
    print(f"Saved: {p_rot3}")

    # 7. Defect: Rotated 5 deg
    rot5 = rotate_image(clean, 5.0)
    p_rot5 = os.path.join(out_dir, "07_rot_5deg.png")
    cv2.imwrite(p_rot5, rot5)
    print(f"Saved: {p_rot5}")

    print("\nAll controlled defect test images generated successfully in:", out_dir)

if __name__ == "__main__":
    main()
