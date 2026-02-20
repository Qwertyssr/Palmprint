"""
Palm ROI (Region of Interest) Extractor
Extracts the central palm region from a full hand photograph.
"""

import cv2
import numpy as np


def extract_palm_roi(image, target_size=(128, 128)):
    """
    Extract the Region of Interest (ROI) from a palm image.
    
    Steps:
    1. Convert to YCrCb color space for skin detection
    2. Apply skin color thresholding
    3. Find the largest contour (the palm)
    4. Compute convex hull and find finger valleys
    5. Use valleys to define and extract the square ROI
    
    If advanced detection fails, falls back to center-crop.
    
    Args:
        image: BGR image (numpy array)
        target_size: output size tuple (width, height)
    
    Returns:
        roi: cropped and resized ROI image (grayscale)
        roi_color: cropped and resized ROI image (color, for display)
        annotated: original image with ROI rectangle drawn
    """
    original = image.copy()
    h, w = image.shape[:2]

    # --- Skin segmentation ---
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Gaussian blur to smooth edges
    skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)
    _, skin_mask = cv2.threshold(skin_mask, 127, 255, cv2.THRESH_BINARY)

    # --- Find largest contour ---
    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Fallback: center crop
        return _center_crop(image, target_size)

    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)

    # If contour is too small, it's probably noise
    if area < (h * w * 0.05):
        return _center_crop(image, target_size)

    # --- Try to find palm center using convexity defects ---
    try:
        roi_rect = _find_palm_roi_from_defects(largest_contour, h, w)
    except Exception:
        roi_rect = None

    if roi_rect is None:
        # Fallback: use bounding box center of the contour
        roi_rect = _get_contour_center_roi(largest_contour, h, w)

    x, y, size = roi_rect
    # Clamp to image bounds
    x = max(0, min(x, w - size))
    y = max(0, min(y, h - size))
    size = min(size, w - x, h - y)

    if size < 20:
        return _center_crop(image, target_size)

    # Extract ROI
    roi_color = image[y:y + size, x:x + size]
    roi_gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)

    # Resize
    roi_gray = cv2.resize(roi_gray, target_size, interpolation=cv2.INTER_AREA)
    roi_color = cv2.resize(roi_color, target_size, interpolation=cv2.INTER_AREA)

    # Annotate original
    annotated = original.copy()
    cv2.rectangle(annotated, (x, y), (x + size, y + size), (0, 255, 0), 3)

    return roi_gray, roi_color, annotated


def _find_palm_roi_from_defects(contour, img_h, img_w):
    """
    Use convexity defects to locate the palm center.
    The defect points (valleys between fingers) help define the ROI.
    """
    hull = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, hull)

    if defects is None or len(defects) < 2:
        return None

    # Filter significant defects (deep valleys = between fingers)
    far_points = []
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        if d > 5000:  # depth threshold
            far_point = tuple(contour[f][0])
            far_points.append(far_point)

    if len(far_points) < 2:
        return None

    # Palm center is approximately the centroid of the valley points
    far_points = np.array(far_points)
    cx = int(np.mean(far_points[:, 0]))
    cy = int(np.mean(far_points[:, 1]))

    # Estimate palm size from the spread of valley points
    spread_x = np.max(far_points[:, 0]) - np.min(far_points[:, 0])
    spread_y = np.max(far_points[:, 1]) - np.min(far_points[:, 1])
    palm_size = int(max(spread_x, spread_y) * 0.9)
    palm_size = max(palm_size, 80)  # minimum size

    # Center the ROI
    x = cx - palm_size // 2
    y = cy - palm_size // 2

    return (x, y, palm_size)


def _get_contour_center_roi(contour, img_h, img_w):
    """
    Fallback: extract ROI from the center of the bounding box.
    """
    bx, by, bw, bh = cv2.boundingRect(contour)

    # Use 60% of the bounding box as ROI (center of palm, avoiding fingers)
    size = int(min(bw, bh) * 0.6)
    size = max(size, 80)

    cx = bx + bw // 2
    cy = by + bh // 2 + int(bh * 0.1)  # shift down slightly to avoid fingers

    x = cx - size // 2
    y = cy - size // 2

    return (x, y, size)


def _center_crop(image, target_size):
    """
    Simple center crop fallback.
    """
    h, w = image.shape[:2]
    size = min(h, w)
    x = (w - size) // 2
    y = (h - size) // 2

    roi_color = image[y:y + size, x:x + size]
    roi_gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)

    roi_gray = cv2.resize(roi_gray, target_size, interpolation=cv2.INTER_AREA)
    roi_color = cv2.resize(roi_color, target_size, interpolation=cv2.INTER_AREA)

    annotated = image.copy()
    cv2.rectangle(annotated, (x, y), (x + size, y + size), (0, 255, 0), 3)

    return roi_gray, roi_color, annotated


def preprocess_for_matching(gray_img):
    """
    Preprocess a grayscale ROI image for SIFT matching.
    Applies histogram equalization to improve feature detection.
    """
    equalized = cv2.equalizeHist(gray_img)
    return equalized
