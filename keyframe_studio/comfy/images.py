from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageChops, ImageFilter

def _decode_base64_image(data_url: str) -> tuple[bytes, str]:
    if "," in data_url:
        header, encoded = data_url.split(",", 1)
        ext = ".png"
        if "image/jpeg" in header:
            ext = ".jpg"
        elif "image/webp" in header:
            ext = ".webp"
    else:
        encoded = data_url
        ext = ".png"
    return base64.b64decode(encoded), ext


def _encode_image_data_url(image: Image.Image, *, ext: str = ".png") -> str:
    normalized_ext = ext.lower()
    format_name = "PNG"
    mime = "image/png"
    if normalized_ext in {".jpg", ".jpeg"}:
        format_name = "JPEG"
        mime = "image/jpeg"
    elif normalized_ext == ".webp":
        format_name = "WEBP"
        mime = "image/webp"
    buffer = io.BytesIO()
    image.save(buffer, format=format_name)
    return f"data:{mime};base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"


def _open_data_url_image(data_url: str, *, mode: str | None = None) -> Image.Image:
    image_bytes, _ = _decode_base64_image(data_url)
    image = Image.open(io.BytesIO(image_bytes))
    if mode:
        image = image.convert(mode)
    return image


def _fill_mask_rows(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    filled = image_rgb.copy()
    height, width, _ = filled.shape
    for y in range(height):
        row_mask = mask[y]
        if not np.any(row_mask):
            continue
        row = filled[y]
        unmasked = np.where(~row_mask)[0]
        if unmasked.size == 0:
            continue
        x = 0
        while x < width:
            if not row_mask[x]:
                x += 1
                continue
            start = x
            while x < width and row_mask[x]:
                x += 1
            end = x - 1
            left_candidates = unmasked[unmasked < start]
            right_candidates = unmasked[unmasked > end]
            left_idx = int(left_candidates[-1]) if left_candidates.size else None
            right_idx = int(right_candidates[0]) if right_candidates.size else None
            if left_idx is None and right_idx is None:
                continue
            if left_idx is None:
                row[start : end + 1] = row[right_idx]
                continue
            if right_idx is None:
                row[start : end + 1] = row[left_idx]
                continue
            left_color = row[left_idx].astype(np.float32)
            right_color = row[right_idx].astype(np.float32)
            span = max(right_idx - left_idx, 1)
            for xi in range(start, end + 1):
                t = (xi - left_idx) / span
                row[xi] = np.round(left_color * (1.0 - t) + right_color * t).astype(np.uint8)
    return filled


def _fill_mask_columns(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    filled = image_rgb.copy()
    height, width, _ = filled.shape
    for x in range(width):
        col_mask = mask[:, x]
        if not np.any(col_mask):
            continue
        col = filled[:, x]
        unmasked = np.where(~col_mask)[0]
        if unmasked.size == 0:
            continue
        y = 0
        while y < height:
            if not col_mask[y]:
                y += 1
                continue
            start = y
            while y < height and col_mask[y]:
                y += 1
            end = y - 1
            top_candidates = unmasked[unmasked < start]
            bottom_candidates = unmasked[unmasked > end]
            top_idx = int(top_candidates[-1]) if top_candidates.size else None
            bottom_idx = int(bottom_candidates[0]) if bottom_candidates.size else None
            if top_idx is None and bottom_idx is None:
                continue
            if top_idx is None:
                col[start : end + 1] = col[bottom_idx]
                continue
            if bottom_idx is None:
                col[start : end + 1] = col[top_idx]
                continue
            top_color = col[top_idx].astype(np.float32)
            bottom_color = col[bottom_idx].astype(np.float32)
            span = max(bottom_idx - top_idx, 1)
            for yi in range(start, end + 1):
                t = (yi - top_idx) / span
                col[yi] = np.round(top_color * (1.0 - t) + bottom_color * t).astype(np.uint8)
    return filled


def _fill_mask_rows_with_source(image_rgb: np.ndarray, fill_mask: np.ndarray, source_mask: np.ndarray) -> np.ndarray:
    filled = image_rgb.copy()
    height, width, _ = filled.shape
    for y in range(height):
        row_fill = fill_mask[y]
        if not np.any(row_fill):
            continue
        row_source = source_mask[y] & ~row_fill
        source_indices = np.where(row_source)[0]
        if source_indices.size == 0:
            continue
        row = filled[y]
        x = 0
        while x < width:
            if not row_fill[x]:
                x += 1
                continue
            start = x
            while x < width and row_fill[x]:
                x += 1
            end = x - 1
            left_candidates = source_indices[source_indices < start]
            right_candidates = source_indices[source_indices > end]
            left_idx = int(left_candidates[-1]) if left_candidates.size else None
            right_idx = int(right_candidates[0]) if right_candidates.size else None
            if left_idx is None and right_idx is None:
                continue
            if left_idx is None:
                row[start : end + 1] = row[right_idx]
                continue
            if right_idx is None:
                row[start : end + 1] = row[left_idx]
                continue
            left_color = row[left_idx].astype(np.float32)
            right_color = row[right_idx].astype(np.float32)
            span = max(right_idx - left_idx, 1)
            for xi in range(start, end + 1):
                t = (xi - left_idx) / span
                row[xi] = np.round(left_color * (1.0 - t) + right_color * t).astype(np.uint8)
    return filled


def _fill_mask_columns_with_source(image_rgb: np.ndarray, fill_mask: np.ndarray, source_mask: np.ndarray) -> np.ndarray:
    filled = image_rgb.copy()
    height, width, _ = filled.shape
    for x in range(width):
        col_fill = fill_mask[:, x]
        if not np.any(col_fill):
            continue
        col_source = source_mask[:, x] & ~col_fill
        source_indices = np.where(col_source)[0]
        if source_indices.size == 0:
            continue
        col = filled[:, x]
        y = 0
        while y < height:
            if not col_fill[y]:
                y += 1
                continue
            start = y
            while y < height and col_fill[y]:
                y += 1
            end = y - 1
            top_candidates = source_indices[source_indices < start]
            bottom_candidates = source_indices[source_indices > end]
            top_idx = int(top_candidates[-1]) if top_candidates.size else None
            bottom_idx = int(bottom_candidates[0]) if bottom_candidates.size else None
            if top_idx is None and bottom_idx is None:
                continue
            if top_idx is None:
                col[start : end + 1] = col[bottom_idx]
                continue
            if bottom_idx is None:
                col[start : end + 1] = col[top_idx]
                continue
            top_color = col[top_idx].astype(np.float32)
            bottom_color = col[bottom_idx].astype(np.float32)
            span = max(bottom_idx - top_idx, 1)
            for yi in range(start, end + 1):
                t = (yi - top_idx) / span
                col[yi] = np.round(top_color * (1.0 - t) + bottom_color * t).astype(np.uint8)
    return filled


def _resolve_local_row_fill_colors(
    image_rgb: np.ndarray,
    fill_mask: np.ndarray,
    source_mask: np.ndarray,
    *,
    horizontal_band: int = 96,
) -> list[np.ndarray | None]:
    height, width, _ = image_rgb.shape
    row_colors: list[np.ndarray | None] = [None] * height

    fill_rows = np.where(np.any(fill_mask, axis=1))[0]
    for y in fill_rows:
        fill_indices = np.where(fill_mask[y])[0]
        if fill_indices.size == 0:
            continue
        row_source = source_mask[y] & ~fill_mask[y]
        if not np.any(row_source):
            continue
        left = max(0, int(fill_indices[0]) - horizontal_band)
        right = min(width, int(fill_indices[-1]) + horizontal_band + 1)
        local_source = row_source.copy()
        local_source[:left] = False
        local_source[right:] = False
        source_indices = np.where(local_source if np.any(local_source) else row_source)[0]
        row_colors[y] = np.round(np.mean(image_rgb[y, source_indices], axis=0)).astype(np.uint8)

    previous_colors: list[np.ndarray | None] = [None] * height
    next_colors: list[np.ndarray | None] = [None] * height
    previous_distance = np.full(height, np.iinfo(np.int32).max, dtype=np.int32)
    next_distance = np.full(height, np.iinfo(np.int32).max, dtype=np.int32)

    previous_color: np.ndarray | None = None
    previous_y = -1
    for y in range(height):
        if row_colors[y] is not None:
            previous_color = row_colors[y]
            previous_y = y
        if previous_color is not None:
            previous_colors[y] = previous_color
            previous_distance[y] = y - previous_y

    next_color: np.ndarray | None = None
    next_y = -1
    for y in range(height - 1, -1, -1):
        if row_colors[y] is not None:
            next_color = row_colors[y]
            next_y = y
        if next_color is not None:
            next_colors[y] = next_color
            next_distance[y] = next_y - y

    resolved_colors: list[np.ndarray | None] = [None] * height
    for y in fill_rows:
        if row_colors[y] is not None:
            resolved_colors[y] = row_colors[y]
            continue
        previous_color = previous_colors[y]
        next_color = next_colors[y]
        if previous_color is None and next_color is None:
            continue
        if previous_color is None:
            resolved_colors[y] = next_color
            continue
        if next_color is None:
            resolved_colors[y] = previous_color
            continue
        resolved_colors[y] = previous_color if previous_distance[y] <= next_distance[y] else next_color

    return resolved_colors


def _fill_mask_with_local_row_means(
    image_rgb: np.ndarray,
    fill_mask: np.ndarray,
    source_mask: np.ndarray,
    *,
    horizontal_band: int = 96,
) -> np.ndarray:
    if not np.any(fill_mask):
        return image_rgb.copy()
    filled = image_rgb.copy()
    row_colors = _resolve_local_row_fill_colors(
        image_rgb,
        fill_mask,
        source_mask,
        horizontal_band=horizontal_band,
    )
    for y in np.where(np.any(fill_mask, axis=1))[0]:
        color = row_colors[y]
        if color is None:
            continue
        filled[y, fill_mask[y]] = color
    return filled


def _fill_mask_with_source(image_rgb: np.ndarray, fill_mask: np.ndarray, source_mask: np.ndarray) -> np.ndarray:
    if not np.any(fill_mask):
        return image_rgb.copy()
    filled = _fill_mask_rows_with_source(image_rgb, fill_mask, source_mask)
    remaining = fill_mask & np.all(filled == image_rgb, axis=2)
    if np.any(remaining):
        filled = _fill_mask_columns_with_source(filled, remaining, source_mask)
    remaining = fill_mask & np.all(filled == image_rgb, axis=2)
    if np.any(remaining):
        fallback_source = source_mask & ~fill_mask
        if np.any(fallback_source):
            fallback_color = np.mean(filled[fallback_source], axis=0).astype(np.uint8)
        else:
            fallback_color = np.array([127, 127, 127], dtype=np.uint8)
        filled[remaining] = fallback_color
    return filled


def _split_actor_fill_regions(actor_mask: np.ndarray, ground_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = actor_mask.shape
    horizon_by_column = np.full(width, height, dtype=np.int32)
    for x in range(width):
        ground_rows = np.where(ground_mask[:, x])[0]
        if ground_rows.size:
            horizon_by_column[x] = int(ground_rows[0])
    ys, xs = np.indices(actor_mask.shape)
    ground_fill = actor_mask & (ys >= horizon_by_column[xs])
    background_fill = actor_mask & ~ground_fill
    return ground_fill, background_fill


def _dilate_mask_image(mask: Image.Image, dilation: int) -> Image.Image:
    kernel_size = dilation if dilation % 2 == 1 else dilation + 1
    return mask.filter(ImageFilter.MaxFilter(size=max(3, kernel_size)))


def _build_actor_free_init_image(
    image_data_url: str,
    actor_mask_data_url: str,
    *,
    ground_mask_data_url: str | None = None,
    dilation: int = 21,
) -> str:
    image = _open_data_url_image(image_data_url, mode="RGBA")
    mask = _open_data_url_image(actor_mask_data_url, mode="L")
    if mask.size != image.size:
        mask = mask.resize(image.size, resample=Image.Resampling.NEAREST)
    fill_mask = _dilate_mask_image(mask, dilation)
    sample_exclusion_mask = _dilate_mask_image(mask, max(dilation + 12, 33))
    fill_mask_array = np.asarray(fill_mask, dtype=np.uint8) > 0
    sample_exclusion_array = np.asarray(sample_exclusion_mask, dtype=np.uint8) > 0
    if not np.any(fill_mask_array):
        return image_data_url

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    filled = rgb.copy()

    if ground_mask_data_url is not None:
        ground_mask = _open_data_url_image(ground_mask_data_url, mode="L")
        if ground_mask.size != image.size:
            ground_mask = ground_mask.resize(image.size, resample=Image.Resampling.NEAREST)
        ground_mask_array = np.asarray(ground_mask, dtype=np.uint8) > 0
        ground_fill_mask, background_fill_mask = _split_actor_fill_regions(fill_mask_array, ground_mask_array)
        if np.any(background_fill_mask):
            background_source = ~ground_mask_array & ~sample_exclusion_array
            filled = _fill_mask_with_local_row_means(filled, background_fill_mask, background_source)
            background_remaining = background_fill_mask & np.all(filled == rgb, axis=2)
            if np.any(background_remaining):
                filled = _fill_mask_with_source(filled, background_remaining, background_source)
        if np.any(ground_fill_mask):
            ground_source = ground_mask_array & ~sample_exclusion_array
            filled = _fill_mask_with_local_row_means(filled, ground_fill_mask, ground_source)
            ground_remaining = ground_fill_mask & np.all(filled == rgb, axis=2)
            if np.any(ground_remaining):
                filled = _fill_mask_with_source(filled, ground_remaining, ground_source)

    remaining = fill_mask_array & np.all(filled == rgb, axis=2)
    if np.any(remaining):
        filled = _fill_mask_rows(filled, remaining)
    remaining = fill_mask_array & np.all(filled == rgb, axis=2)
    if np.any(remaining):
        filled = _fill_mask_columns(filled, remaining)
    remaining = fill_mask_array & np.all(filled == rgb, axis=2)
    if np.any(remaining):
        fallback_color = (
            np.mean(filled[~sample_exclusion_array], axis=0).astype(np.uint8)
            if np.any(~sample_exclusion_array)
            else np.array([127, 127, 127], dtype=np.uint8)
        )
        filled[remaining] = fallback_color

    filled_image = Image.fromarray(filled, mode="RGB")
    blur_radius = 4 if ground_mask_data_url is not None else 8
    blurred_image = filled_image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    blend_mask = sample_exclusion_mask if ground_mask_data_url is not None else fill_mask
    composed = Image.composite(blurred_image, filled_image, blend_mask)
    rgba = Image.merge("RGBA", (*composed.split(), image.getchannel("A")))
    return _encode_image_data_url(rgba, ext=".png")


def _subtract_mask_data_url(mask_data_url: str, subtract_data_url: str) -> str:
    mask = _open_data_url_image(mask_data_url, mode="L")
    subtract_mask = _open_data_url_image(subtract_data_url, mode="L")
    if subtract_mask.size != mask.size:
        subtract_mask = subtract_mask.resize(mask.size, resample=Image.Resampling.NEAREST)
    refined_mask = ImageChops.subtract(mask, subtract_mask)
    return _encode_image_data_url(refined_mask.convert("RGB"), ext=".png")


@dataclass(slots=True)
class ActorCropRegion:
    left: int
    top: int
    right: int
    bottom: int
    resized_width: int
    resized_height: int
    full_mask_ratio: float
    crop_mask_ratio: float

    @property
    def size(self) -> tuple[int, int]:
        return (self.right - self.left, self.bottom - self.top)

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)


def _round_up_to_multiple(value: float, *, multiple: int = 8, minimum: int = 64) -> int:
    rounded = int(np.ceil(max(value, minimum) / multiple) * multiple)
    return max(minimum, rounded)


def _plan_actor_crop(
    actor_mask_data_url: str,
    *,
    padding_scale: float = 0.5,
    minimum_padding: int = 48,
    target_long_side: int = 768,
    max_long_side: int = 1024,
) -> ActorCropRegion | None:
    mask = _open_data_url_image(actor_mask_data_url, mode="L")
    mask_array = np.asarray(mask, dtype=np.uint8) > 0
    if not np.any(mask_array):
        return None

    ys, xs = np.where(mask_array)
    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1
    width = right - left
    height = bottom - top

    pad_x = max(int(round(width * padding_scale)), minimum_padding)
    pad_y = max(int(round(height * padding_scale)), minimum_padding)
    crop_left = max(0, left - pad_x)
    crop_top = max(0, top - pad_y)
    crop_right = min(mask.width, right + pad_x)
    crop_bottom = min(mask.height, bottom + pad_y)
    crop_width = crop_right - crop_left
    crop_height = crop_bottom - crop_top
    crop_array = mask_array[crop_top:crop_bottom, crop_left:crop_right]

    long_side = max(crop_width, crop_height)
    if long_side < target_long_side:
        scale = target_long_side / long_side
    elif long_side > max_long_side:
        scale = max_long_side / long_side
    else:
        scale = 1.0

    return ActorCropRegion(
        left=crop_left,
        top=crop_top,
        right=crop_right,
        bottom=crop_bottom,
        resized_width=_round_up_to_multiple(crop_width * scale),
        resized_height=_round_up_to_multiple(crop_height * scale),
        full_mask_ratio=float(mask_array.sum() / mask_array.size),
        crop_mask_ratio=float(crop_array.sum() / crop_array.size),
    )


def _crop_and_resize_image(
    image: Image.Image,
    crop_region: ActorCropRegion,
    *,
    is_mask: bool = False,
) -> Image.Image:
    cropped = image.crop(crop_region.box)
    target_size = (crop_region.resized_width, crop_region.resized_height)
    if cropped.size == target_size:
        return cropped
    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
    return cropped.resize(target_size, resample=resample)


def _crop_image_data_url(
    image_data_url: str,
    crop_region: ActorCropRegion,
    *,
    mode: str,
    is_mask: bool = False,
) -> str:
    image = _open_data_url_image(image_data_url, mode=mode)
    cropped = _crop_and_resize_image(image, crop_region, is_mask=is_mask)
    return _encode_image_data_url(cropped, ext=".png")


def _encode_png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _resolve_environment_denoise(base_denoise: float, actor_mask_ratio: float) -> float:
    # Caps revised for proxy-to-anime style transfer.
    # The 3-D proxy background is flat grey geometry with zero style information.
    # High denoise is required to fully restyle the background from proxy to anime.
    if actor_mask_ratio <= 0.0:
        return min(base_denoise, 0.85)
    if actor_mask_ratio < 0.03:
        return min(base_denoise, 0.82)
    if actor_mask_ratio < 0.08:
        return min(base_denoise, 0.78)
    return min(base_denoise, 0.72)


def _resolve_ground_denoise(base_denoise: float, background_denoise: float) -> float:
    return min(base_denoise, background_denoise + 0.12)


def _build_actor_composite_mask(
    actor_init_crop: Image.Image,
    rendered_crop: Image.Image,
    actor_mask_crop: Image.Image,
    *,
    change_threshold: int = 14,
) -> Image.Image:
    init_rgb = np.asarray(actor_init_crop.convert("RGB"), dtype=np.int16)
    rendered_rgb = np.asarray(rendered_crop.convert("RGB"), dtype=np.int16)
    if init_rgb.shape != rendered_rgb.shape:
        raise ValueError("Actor init crop and rendered crop must have the same size.")

    base_mask = actor_mask_crop.convert("L").filter(ImageFilter.MaxFilter(size=9))
    base_mask_array = np.asarray(base_mask, dtype=np.uint8) > 0
    if not np.any(base_mask_array):
        return base_mask

    diff = np.max(np.abs(rendered_rgb - init_rgb), axis=2)
    changed_array = (diff >= change_threshold) & base_mask_array
    if not np.any(changed_array):
        return base_mask

    changed_mask = Image.fromarray((changed_array.astype(np.uint8) * 255), mode="L")
    refined_mask = changed_mask.filter(ImageFilter.MaxFilter(size=11))
    refined_array = np.asarray(refined_mask, dtype=np.uint8) > 0
    minimum_pixels = max(64, int(base_mask_array.sum() * 0.15))
    if int(refined_array.sum()) < minimum_pixels:
        return base_mask

    final_array = refined_array & base_mask_array
    final_mask = Image.fromarray((final_array.astype(np.uint8) * 255), mode="L")
    return final_mask.filter(ImageFilter.GaussianBlur(radius=1.5))


def _composite_actor_crop(
    base_image: Image.Image,
    actor_init_crop: Image.Image,
    rendered_crop: Image.Image,
    actor_mask: Image.Image,
    crop_region: ActorCropRegion,
) -> Image.Image:
    base_rgba = base_image.convert("RGBA")
    base_crop = base_rgba.crop(crop_region.box)
    init_crop = actor_init_crop.convert("RGBA").resize(base_crop.size, resample=Image.Resampling.LANCZOS)
    rendered_original = rendered_crop.convert("RGBA").resize(base_crop.size, resample=Image.Resampling.LANCZOS)
    mask_crop = actor_mask.convert("L").crop(crop_region.box)
    composite_mask = _build_actor_composite_mask(init_crop, rendered_original, mask_crop)
    composed_crop = Image.composite(rendered_original, base_crop, composite_mask)
    composed = base_rgba.copy()
    composed.paste(composed_crop, (crop_region.left, crop_region.top))
    return composed

