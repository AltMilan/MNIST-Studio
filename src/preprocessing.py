"""Production-grade image preprocessing and multi-digit segmentation for MNIST."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage


def image_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image as a base64 data URL."""
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Open raw image bytes safely and honor EXIF orientation."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return img


def _flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite RGBA/LA images onto an appropriate solid background."""
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        arr = np.array(rgba)
        alpha = arr[:, :, 3]
        opaque_mask = alpha > 24
        if np.any(opaque_mask):
            rgb = arr[:, :, :3].astype(np.float32)
            luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            mean_luma = float(np.mean(luma[opaque_mask]))
            bg_color = (0, 0, 0, 255) if mean_luma >= 128 else (255, 255, 255, 255)
        else:
            bg_color = (0, 0, 0, 255)
        bg = Image.new("RGBA", rgba.size, bg_color)
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return image.convert("RGB")


def _border_mean(gray: np.ndarray) -> float:
    """Estimate background intensity from a thin border frame (more robust than 4 corners)."""
    h, w = gray.shape
    pad = max(1, min(6, min(h, w) // 16))
    top = gray[:pad, :].ravel()
    bottom = gray[-pad:, :].ravel()
    left = gray[:, :pad].ravel()
    right = gray[:, -pad:].ravel()
    border = np.concatenate([top, bottom, left, right])
    return float(np.median(border))


def _otsu_threshold(arr: np.ndarray) -> int:
    """Compute Otsu's threshold for a uint8 grayscale array."""
    hist, _ = np.histogram(arr.ravel(), bins=256, range=(0, 256))
    total = arr.size
    if total == 0:
        return 127

    current_max = -1.0
    threshold = 127
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    weight_b = 0.0

    for t in range(256):
        weight_b += hist[t]
        if weight_b == 0:
            continue
        weight_f = total - weight_b
        if weight_f == 0:
            break
        sum_b += t * hist[t]
        mean_b = sum_b / weight_b
        mean_f = (sum_total - sum_b) / weight_f
        between_var = weight_b * weight_f * (mean_b - mean_f) ** 2
        if between_var > current_max:
            current_max = between_var
            threshold = t

    return int(threshold)


def normalize_polarity_and_clean(
    image: Image.Image,
    max_dim: int = 800,
    enhance_photo: bool = True,
) -> tuple[Image.Image, np.ndarray, np.ndarray, bool]:
    """
    Convert an image to MNIST polarity (white digit on black background) and clean noise.

    Returns:
        (working_gray_pil, cleaned_uint8, binary_mask_bool, was_inverted)
    """
    rgb = _flatten_alpha(image)
    gray_img = rgb.convert("L")
    gray_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    gray = np.array(gray_img, dtype=np.uint8)

    was_inverted = False
    if _border_mean(gray) > 127.0:
        gray = 255 - gray
        was_inverted = True

    if enhance_photo:
        # Suppress uneven low-frequency background lighting for camera/scanned images
        bg_estimate = ndimage.gaussian_filter(gray.astype(np.float32), sigma=max(12.0, min(gray.shape) / 14.0))
        border_std = float(np.std(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
        # Only apply high-pass subtraction when the background actually shows variance (photos/scans)
        if border_std > 12.0 or float(np.percentile(gray, 50)) > 28.0:
            subtracted = np.clip(gray.astype(np.float32) - bg_estimate * 0.85, 0, 255)
            hi = float(np.percentile(subtracted, 99.7))
            if hi > 20.0:
                cleaned = np.clip(subtracted * (255.0 / hi), 0, 255).astype(np.uint8)
            else:
                cleaned = subtracted.astype(np.uint8)
        else:
            cleaned = gray.copy()
    else:
        cleaned = gray.copy()

    # Noise floor removal
    noise_floor = max(18.0, float(np.percentile(cleaned, 15)) + 12.0)
    otsu = float(_otsu_threshold(cleaned))
    if float(np.max(cleaned)) < 25:
        mask = np.zeros_like(cleaned, dtype=bool)
        return gray_img, cleaned, mask, was_inverted

    # Blend noise floor and Otsu threshold for crisp foreground detection
    thresh = min(max(noise_floor, otsu * 0.55), 180.0)
    # Soft stretch below/above noise floor to mimic anti-aliased MNIST strokes
    soft = np.clip((cleaned.astype(np.float32) - (thresh * 0.35)) / max(1.0, (255.0 - thresh * 0.35)), 0.0, 1.0)
    hi = float(np.percentile(soft[soft > 0.05], 98)) if np.any(soft > 0.05) else 1.0
    if hi > 0.15:
        soft = np.clip(soft / hi, 0.0, 1.0)
    cleaned_uint8 = (soft * 255.0).astype(np.uint8)

    mask = cleaned_uint8 > max(32, int(otsu * 0.45))
    if not np.any(mask):
        mask = cleaned_uint8 > 24

    return gray_img, cleaned_uint8, mask, was_inverted


def _fit_and_center_com(crop_arr: np.ndarray, target_size: int = 28, inner_size: int = 20) -> np.ndarray:
    """
    Resize digit crop preserving aspect ratio into inner_size x inner_size,
    place on a target_size x target_size black canvas, and align Center of Mass
    (exact technique used in the original MNIST dataset creation).
    """
    if crop_arr.size == 0 or np.max(crop_arr) == 0:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    crop_img = Image.fromarray(crop_arr.astype(np.uint8), mode="L")
    w, h = crop_img.size

    # Mild dilation for super-thin high-resolution strokes before downsampling
    scale = inner_size / float(max(w, h))
    if max(w, h) > 120:
        # Thicken very thin lines relative to large images so strokes stay crisp at 28x28
        fill_ratio = float(np.mean(crop_arr > 40))
        if fill_ratio < 0.08:
            crop_img = crop_img.filter(ImageFilter.MaxFilter(size=5))
        elif fill_ratio < 0.14:
            crop_img = crop_img.filter(ImageFilter.MaxFilter(size=3))

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = crop_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    x_off = (target_size - new_w) // 2
    y_off = (target_size - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = np.array(resized, dtype=np.float32)

    # Center of mass shift (target center is 13.5, 13.5)
    total_mass = float(np.sum(canvas))
    if total_mass > 0:
        cy, cx = ndimage.center_of_mass(canvas)
        target_c = (target_size - 1) / 2.0
        shift_y = float(np.clip(target_c - cy, -5.0, 5.0))
        shift_x = float(np.clip(target_c - cx, -5.0, 5.0))
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    max_val = float(np.max(canvas))
    if max_val > 0:
        canvas = np.clip(canvas * (255.0 / max_val), 0, 255)

    return canvas.astype(np.uint8)


@dataclass
class ProcessedDigit:
    """Single preprocessed digit ready for Keras inference plus visual diagnostics."""

    tensor: np.ndarray  # shape (1, 28, 28, 1), float32 in [0, 1]
    canvas_28: np.ndarray  # shape (28, 28), uint8
    bbox: tuple[int, int, int, int]  # (left, top, right, bottom)
    image_size: tuple[int, int]  # (width, height)
    was_inverted: bool
    stages: dict[str, str]
    grid_28: list[list[float]]


def preprocess_single_digit(
    image: Image.Image,
    enhance_photo: bool = True,
    include_stages: bool = True,
) -> ProcessedDigit | None:
    """Preprocess an image assuming it contains a single handwritten digit."""
    gray_img, cleaned, mask, was_inverted = normalize_polarity_and_clean(
        image, max_dim=800, enhance_photo=enhance_photo
    )

    if not np.any(mask):
        return None

    rows, cols = np.where(mask)
    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(cols.min()), int(cols.max()) + 1

    # Add a small contextual padding around the detected crop
    pad = max(2, int(round(max(bottom - top, right - left) * 0.04)))
    h, w = cleaned.shape
    ptop = max(0, top - pad)
    pbottom = min(h, bottom + pad)
    pleft = max(0, left - pad)
    pright = min(w, right + pad)

    crop = cleaned[ptop:pbottom, pleft:pright]
    canvas_28 = _fit_and_center_com(crop, target_size=28, inner_size=20)

    tensor = canvas_28.astype("float32") / 255.0
    tensor = np.expand_dims(tensor, axis=(0, -1))

    stages: dict[str, str] = {}
    if include_stages:
        preview_28 = Image.fromarray(canvas_28, mode="L").resize((196, 196), Image.Resampling.NEAREST)
        crop_preview = Image.fromarray(crop, mode="L")
        crop_preview.thumbnail((220, 220), Image.Resampling.LANCZOS)
        cleaned_preview = Image.fromarray(cleaned, mode="L")
        cleaned_preview.thumbnail((260, 260), Image.Resampling.LANCZOS)
        gray_preview = gray_img.copy()
        gray_preview.thumbnail((260, 260), Image.Resampling.LANCZOS)
        stages = {
            "grayscale": image_to_data_url(gray_preview),
            "cleaned": image_to_data_url(cleaned_preview),
            "cropped": image_to_data_url(crop_preview),
            "final_28": image_to_data_url(preview_28),
        }

    grid_28 = np.round(canvas_28.astype(np.float32) / 255.0, 2).tolist()

    return ProcessedDigit(
        tensor=tensor,
        canvas_28=canvas_28,
        bbox=(left, top, right, bottom),
        image_size=(w, h),
        was_inverted=was_inverted,
        stages=stages,
        grid_28=grid_28,
    )


def _merge_broken_boxes(
    boxes: list[tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
) -> list[tuple[int, int, int, int]]:
    """
    Merge bounding boxes that likely belong to the same broken digit
    (e.g., detached top bar of '5' or '7', or slightly broken loops).
    """
    if len(boxes) <= 1:
        return boxes

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        result: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)

        for i in range(len(merged)):
            if used[i]:
                continue
            l1, t1, r1, b1 = merged[i]
            w1, h1 = r1 - l1, b1 - t1
            used[i] = True

            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                l2, t2, r2, b2 = merged[j]
                w2, h2 = r2 - l2, b2 - t2

                # Check horizontal overlap relative to narrower box
                x_overlap = max(0, min(r1, r2) - max(l1, l2))
                min_w = max(1, min(w1, w2))
                horiz_ratio = x_overlap / min_w

                # Check vertical gap relative to image height / combined box height
                y_gap = max(0, max(t1, t2) - min(b1, b2))
                max_h = max(h1, h2)

                # One box is completely inside or strongly vertically stacked with overlap
                should_merge = False
                if horiz_ratio >= 0.45 and y_gap <= max(14, max_h * 0.45):
                    should_merge = True
                # Tiny fragment right next to a larger digit stroke
                elif (w2 * h2 < w1 * h1 * 0.12 or w1 * h1 < w2 * h2 * 0.12):
                    x_gap = max(0, max(l1, l2) - min(r1, r2))
                    if x_gap <= max(6, int(img_w * 0.015)) and y_gap <= max(8, int(img_h * 0.03)):
                        should_merge = True

                if should_merge:
                    l1, t1 = min(l1, l2), min(t1, t2)
                    r1, b1 = max(r1, r2), max(b1, b2)
                    w1, h1 = r1 - l1, b1 - t1
                    used[j] = True
                    changed = True

            result.append((l1, t1, r1, b1))

        merged = result

    return merged


def _sort_boxes_reading_order(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Sort boxes left-to-right, grouping into lines if vertically separated."""
    if len(boxes) <= 1:
        return boxes

    heights = [b - t for _, t, _, b in boxes]
    median_h = float(np.median(heights))
    row_tol = max(16.0, median_h * 0.6)

    # Sort roughly by vertical center first, cluster into rows, then sort by x
    by_y = sorted(boxes, key=lambda bx: (bx[1] + bx[3]) / 2.0)
    rows: list[list[tuple[int, int, int, int]]] = []
    for bx in by_y:
        cy = (bx[1] + bx[3]) / 2.0
        placed = False
        for row in rows:
            row_cy = float(np.mean([(item[1] + item[3]) / 2.0 for item in row]))
            if abs(cy - row_cy) <= row_tol:
                row.append(bx)
                placed = True
                break
        if not placed:
            rows.append([bx])

    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda bx: bx[0]))
    return ordered


def segment_digits(
    image: Image.Image,
    enhance_photo: bool = True,
    max_digits: int = 20,
) -> dict[str, Any] | None:
    """
    Detect and segment one or more handwritten digits in an image.

    Returns a dictionary containing the working image dimensions, cleaned preview,
    whether polarity was inverted, and a list of ProcessedDigit objects in reading order.
    """
    gray_img, cleaned, mask, was_inverted = normalize_polarity_and_clean(
        image, max_dim=1000, enhance_photo=enhance_photo
    )

    if not np.any(mask):
        return None

    h, w = cleaned.shape
    total_fg = int(np.sum(mask))

    # Mild closing connects hairline gaps within a single digit without fusing neighbors
    struct = np.ones((3, 3), dtype=bool)
    connected = ndimage.binary_closing(mask, structure=struct, iterations=1)
    labeled, num_features = ndimage.label(connected)

    min_area = max(16, int(total_fg * 0.008))
    min_dim = max(6, int(min(h, w) * 0.025))

    raw_boxes: list[tuple[int, int, int, int]] = []
    slices = ndimage.find_objects(labeled)
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        top, bottom = int(ys.start), int(ys.stop)
        left, right = int(xs.start), int(xs.stop)
        bh, bw = bottom - top, right - left
        if bh < min_dim and bw < min_dim:
            continue
        area = int(np.sum(mask[ys, xs] & (labeled[ys, xs] == idx)))
        if area < min_area:
            continue
        raw_boxes.append((left, top, right, bottom))

    if not raw_boxes:
        # Fall back to global bounding box
        single = preprocess_single_digit(image, enhance_photo=enhance_photo, include_stages=True)
        if single is None:
            return None
        return {
            "image_size": single.image_size,
            "was_inverted": single.was_inverted,
            "cleaned_preview": single.stages.get("cleaned", ""),
            "grayscale_preview": single.stages.get("grayscale", ""),
            "digits": [single],
        }

    merged = _merge_broken_boxes(raw_boxes, w, h)
    # Re-filter tiny speckles if any remained
    if len(merged) > 1:
        areas = [(r - l) * (b - t) for l, t, r, b in merged]
        max_area = max(areas)
        merged = [
            bx for bx, area in zip(merged, areas)
            if area >= max(24, max_area * 0.06)
        ]

    ordered = _sort_boxes_reading_order(merged)[:max_digits]

    digits: list[ProcessedDigit] = []
    for (left, top, right, bottom) in ordered:
        pad = max(2, int(round(max(bottom - top, right - left) * 0.05)))
        ptop = max(0, top - pad)
        pbottom = min(h, bottom + pad)
        pleft = max(0, left - pad)
        pright = min(w, right + pad)

        crop = cleaned[ptop:pbottom, pleft:pright]
        canvas_28 = _fit_and_center_com(crop, target_size=28, inner_size=20)
        tensor = canvas_28.astype("float32") / 255.0
        tensor = np.expand_dims(tensor, axis=(0, -1))

        preview_28 = Image.fromarray(canvas_28, mode="L").resize((140, 140), Image.Resampling.NEAREST)
        crop_preview = Image.fromarray(crop, mode="L")
        crop_preview.thumbnail((160, 160), Image.Resampling.LANCZOS)

        digits.append(
            ProcessedDigit(
                tensor=tensor,
                canvas_28=canvas_28,
                bbox=(left, top, right, bottom),
                image_size=(w, h),
                was_inverted=was_inverted,
                stages={
                    "cropped": image_to_data_url(crop_preview),
                    "final_28": image_to_data_url(preview_28),
                },
                grid_28=np.round(canvas_28.astype(np.float32) / 255.0, 2).tolist(),
            )
        )

    cleaned_preview = Image.fromarray(cleaned, mode="L")
    cleaned_preview.thumbnail((520, 520), Image.Resampling.LANCZOS)
    gray_preview = gray_img.copy()
    gray_preview.thumbnail((520, 520), Image.Resampling.LANCZOS)

    return {
        "image_size": (w, h),
        "was_inverted": was_inverted,
        "cleaned_preview": image_to_data_url(cleaned_preview),
        "grayscale_preview": image_to_data_url(gray_preview),
        "digits": digits,
    }
