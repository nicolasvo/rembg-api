import cv2
import numpy as np
from rembg import remove


def rescale_image(image, px=512, padding=0):
    height, width, _ = image.shape
    if [height, width].index(max([height, width])) == 0:
        factor = px / height
        height = px
        width = int(width * factor)
    else:
        factor = px / width
        width = px
        height = int(height * factor)

    image_resized = cv2.resize(
        image, dsize=(width, height), interpolation=cv2.INTER_LINEAR
    )

    padded_height = height + 2 * padding
    padded_width = width + 2 * padding
    padded_image = np.zeros(
        (padded_height, padded_width, image.shape[2]), dtype=np.uint8
    )

    x_offset = (padded_width - width) // 2
    y_offset = (padded_height - height) // 2

    padded_image[
        y_offset : y_offset + height, x_offset : x_offset + width
    ] = image_resized

    return padded_image


def add_outline(image, stroke_size, outline_color):
    if image.shape[-1] != 4:
        raise ValueError("Input image must have an alpha channel (4 channels).")

    outlined_image = image.copy().astype(np.float32)
    binary = (image[:, :, 3] > 0).astype(np.uint8)

    # round off staircase aliasing in the silhouette before deriving the outline
    smoothed = cv2.GaussianBlur(binary * 255, (9, 9), 0)
    smoothed = (smoothed > 127).astype(np.uint8)

    kernel_size = max(int(stroke_size * 0.2) * 2 + 1, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    outline_hard = smoothed - cv2.erode(smoothed, kernel)

    # soft alpha for the outline so color transitions are anti-aliased
    outline = cv2.GaussianBlur(outline_hard.astype(np.float32), (5, 5), 0)
    outline = np.clip(outline, 0.0, 1.0)[:, :, np.newaxis]

    color = np.array(outline_color, dtype=np.float32)
    outlined_image = outlined_image * (1.0 - outline) + color * outline
    return np.clip(outlined_image, 0, 255).astype(np.uint8)


def extract_bounding_box(image, bbox):
    if bbox:
        min_x, min_y, max_x, max_y = bbox
        return image[min_y : max_y + 1, min_x : max_x + 1]
    return None


def get_bbox_from_mask(mask):
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    x1, y1, w, h = cv2.boundingRect(contours[0])
    x2, y2 = x1 + w, y1 + h
    if len(contours) > 1:
        for b in contours:
            x_t, y_t, w_t, h_t = cv2.boundingRect(b)
            x1 = min(x1, x_t)
            y1 = min(y1, y_t)
            x2 = max(x2, x_t + w_t)
            y2 = max(y2, y_t + h_t)
    return [x1, y1, x2, y2]


def segment(input_path, output_path, session):
    with open(input_path, "rb") as i:
        input_bytes = i.read()
    output = remove(input_bytes, session=session)
    image_array = np.frombuffer(output, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_UNCHANGED)

    alpha = image[:, :, 3]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
    image[:, :, 3] = alpha

    mask = image[:, :, 3] != 0
    bbox = get_bbox_from_mask(mask)
    image = extract_bounding_box(image, bbox)
    image = rescale_image(image, padding=13)
    image = add_outline(image, 40, (255, 255, 255, 255))
    image = rescale_image(image, padding=0)
    cv2.imwrite(output_path, image)
