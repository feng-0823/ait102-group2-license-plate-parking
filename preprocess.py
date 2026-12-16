import cv2
import numpy as np


def segment_characters(image):
    """Segment characters from a cropped, single-line license plate.

    Input: Non-empty BGR NumPy array with dtype uint8 (H, W, 3).
    Output: List of 32 x 32 uint8 grayscale character images,
            ordered from left to right, with black backgrounds.
    Return [] for invalid input or if no characters are found.
    """

    # 1. Input validation
    if image is None:
        return []

    if not isinstance(image, np.ndarray):
        return []

    if image.size == 0:
        return []

    if image.ndim != 3 or image.shape[2] != 3:
        return []

    if image.dtype != np.uint8:
        return []

    # 2. Grayscale conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. Gaussian blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. Otsu thresholding
    _, binary = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 5. Automatic color inversion
    white_ratio = cv2.countNonZero(binary) / binary.size

    if white_ratio > 0.5:
        binary = cv2.bitwise_not(binary)

    # 6. Contour detection
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    plate_h = binary.shape[0]

    # 7. Stage 1: Initial filtering
    candidates = []
    heights = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if 0.1 * plate_h < h < 0.95 * plate_h:
            candidates.append((x, y, w, h))
            heights.append(h)

    # 8. Stage 2: Height and aspect ratio filtering
    if len(heights) == 0:
        return []

    reference_h = np.median(heights)
    min_h = 0.8 * reference_h
    max_h = 1.2 * reference_h

    boxes = []

    for x, y, w, h in candidates:
        aspect_ratio = w / h

        if (min_h < h < max_h
                and 0.1 < aspect_ratio < 1.0):
            boxes.append((x, y, w, h))

    # 9. Stage 3: Position filtering
    centers = []

    for x, y, w, h in boxes:
        center_y = y + h / 2
        centers.append(center_y)

    if len(centers) == 0:
        return []

    reference_y = np.median(centers)
    tolerance = 0.2 * reference_h

    aligned_boxes = []

    for x, y, w, h in boxes:
        center_y = y + h / 2

        if abs(center_y - reference_y) <= tolerance:
            aligned_boxes.append((x, y, w, h))

    boxes = aligned_boxes

    # 10. Remove nested bounding boxes
    filtered_boxes = []

    for x, y, w, h in boxes:
        is_nested = False

        for X, Y, W, H in boxes:
            if (x >= X
                    and y >= Y
                    and x + w <= X + W
                    and y + h <= Y + H
                    and w * h < W * H):
                is_nested = True
                break

        if not is_nested:
            filtered_boxes.append((x, y, w, h))

    boxes = filtered_boxes

    # 11. Sort characters from left to right
    boxes.sort(key=lambda box: box[0])

    # 12. Character cropping and resizing
    characters = []

    for x, y, w, h in boxes:
        character = binary[y:y+h, x:x+w]

        scale = 28 / max(w, h)

        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        resized = cv2.resize(character, (new_w, new_h))

        # 13. Padding to 32 x 32
        left = (32 - new_w) // 2
        right = 32 - new_w - left

        top = (32 - new_h) // 2
        bottom = 32 - new_h - top

        padded = cv2.copyMakeBorder(
            resized,
            top, bottom, left, right,
            cv2.BORDER_CONSTANT,
            value=0
        )

        characters.append(padded)

    # 14. Return character images
    return characters