"""Pixel-change overlays for composed retrieval. Inputs are RGB pixel arrays only."""
from math import sqrt

import numpy as np
from PIL import Image, ImageChops, ImageFilter


OVERLAY_SPEC = {
    "version": "rgb-difference-v1",
    "work_pixel_limit": 200704,
    "work_resample": "PIL BOX on downsample; BILINEAR otherwise",
    "coordinates": "reference resized directly to candidate working width and height",
    "difference": "mean absolute RGB channel difference, original 0..255 scale",
    "smoothing": "GaussianBlur radius 1.5 working pixels on rounded difference",
    "noise_floor_rgb": 8,
    "saturation_rgb": 88,
    "max_alpha_uint8": 96,
    "color_rgb": [255, 103, 32],
    "mask_upsampling": "BILINEAR to original candidate dimensions",
    "shifted": "roll the full-resolution alpha mask by floor(width/2) and floor(height/2)",
}


def _work_image(image, size):
    if image.mode != "RGB":
        raise ValueError("Pass RGB images decoded exactly as in the original reranker")
    if image.size == size:
        return image
    method = Image.Resampling.BOX if min(image.width / size[0], image.height / size[1]) >= 1 else Image.Resampling.BILINEAR
    return image.resize(size, method)


def prepare_overlay(reference, candidate):
    """Return a low-resolution L alpha map and label-free diagnostics."""
    w, h = candidate.size
    scale = min(1.0, sqrt(OVERLAY_SPEC["work_pixel_limit"] / (w * h)))
    size = max(1, int(w * scale)), max(1, int(h * scale))
    ref = _work_image(reference, size)
    cand = _work_image(candidate, size)
    diff = ImageChops.difference(ref, cand)
    rgb_difference = np.asarray(diff, dtype=np.float32).mean(axis=2)
    smooth = Image.fromarray(np.rint(rgb_difference).astype("uint8")).filter(ImageFilter.GaussianBlur(1.5))
    low = OVERLAY_SPEC["noise_floor_rgb"]
    high = OVERLAY_SPEC["saturation_rgb"]
    max_alpha = OVERLAY_SPEC["max_alpha_uint8"]
    alpha = np.rint(max_alpha * np.clip((np.asarray(smooth, dtype=np.float32) - low) / (high - low), 0, 1)).astype("uint8")
    shifted = np.roll(alpha, (size[1] // 2, size[0] // 2), axis=(0, 1))
    diagnostics = {
        "mask_work_wh": list(size),
        "mask_nonzero_fraction_work": float((alpha > 0).mean()),
        "mask_half_max_fraction_work": float((alpha >= max_alpha / 2).mean()),
        "mean_opacity_work": float(alpha.mean() / 255.0),
        "mean_abs_displacement_opacity_work": float(np.abs(alpha.astype(np.int16) - shifted).mean() / 255.0),
        "max_alpha_work": int(alpha.max()),
    }
    return Image.fromarray(alpha), diagnostics


def render_overlay(candidate, mask, mode):
    """Overlay a solid color on a copy of the original RGB image."""
    if mode not in ("aligned", "shifted"):
        raise ValueError(f"Unsupported overlay mode: {mode}")
    if mask.size != candidate.size:
        mask = mask.resize(candidate.size, Image.Resampling.BILINEAR)
    if mode == "shifted":
        mask = ImageChops.offset(mask, candidate.width // 2, candidate.height // 2)
    image = candidate.copy()
    image.paste(tuple(OVERLAY_SPEC["color_rgb"]), (0, 0, *candidate.size), mask)
    return image


def apply_overlay(reference, candidate, mode):
    mask, diagnostics = prepare_overlay(reference, candidate)
    return render_overlay(candidate, mask, mode), diagnostics
