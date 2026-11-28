"""Image preparation shared by feature extraction, training and inference.

- ``opaque_rgb_on_white`` is the exact compositing function of the Galaxus labeling app (Kaggle data page).
- ``resize_native_aspect`` scales to about ``target_size**2`` pixels, keeps the aspect ratio and rounds both sides to
  multiples of the Emu3.5 patch size (16), so every 16x16 patch becomes exactly one discrete vision token.

CLI: ``python -m src.image_prep --scan`` audits every train and dev image (corrupt, tiny, thin, unusual modes).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PATCH_SIZE = 16
MAX_SIDE_FACTOR = 8
RESAMPLE = Image.Resampling.BICUBIC  # the resampling of the Apertus 1.5 image processor


def opaque_rgb_on_white(image: Image.Image) -> Image.Image:
    """RGB, with any transparency composited onto white (verbatim from the Kaggle data page)."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB")


def has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info


def native_aspect_size(
    width: int, height: int, target_size: int, patch_size: int = PATCH_SIZE, max_side_factor: int = MAX_SIDE_FACTOR
) -> tuple[int, int]:
    """Output (width, height): area about target_size**2, aspect kept, sides multiples of patch_size.

    Degenerate inputs are safe: a 1x1 image becomes one target-sized square, a thin strip keeps at least one patch
    on its short side and at most ``max_side_factor * target_size`` pixels on its long side.
    """
    width, height = max(1, int(width)), max(1, int(height))
    scale = target_size / (width * height) ** 0.5
    scale *= min(1.0, max_side_factor * target_size / (max(width, height) * scale))
    new_width = max(patch_size, round(width * scale / patch_size) * patch_size)
    new_height = max(patch_size, round(height * scale / patch_size) * patch_size)
    return new_width, new_height


def resize_native_aspect(
    image: Image.Image,
    target_size: int,
    patch_size: int = PATCH_SIZE,
    max_side_factor: int = MAX_SIDE_FACTOR,
    resample: Image.Resampling = RESAMPLE,
) -> Image.Image:
    size = native_aspect_size(image.width, image.height, target_size, patch_size, max_side_factor)
    if size == image.size:
        return image
    return image.resize(size, resample)


def open_image(path: str | Path, draft_side: int | None = None) -> Image.Image:
    """Open an image fully loaded. ``draft_side`` lets JPEG decoding skip DCT detail beyond about that side."""
    image = Image.open(path)
    if draft_side and image.format == "JPEG" and image.mode in ("RGB", "L"):
        image.draft(image.mode, (draft_side, draft_side))
    image.load()
    return image


def load_rgb(path: str | Path, draft_side: int | None = None) -> tuple[Image.Image, dict]:
    """The white-composited RGB image and facts about the original file (size, alpha).

    Note: ``draft_side`` is *not* forwarded to ``open_image``, so every caller gets the full-resolution decode. The
    cached features (``features_*.parquet``), code and aux caches were all built this way, and ``predict.py``
    relies on it to serve features, pixels and aux images from one decode. Forwarding it would change cached
    features of large JPEGs; the single-decode parity test catches that.
    """
    with open_image(path) as raw:
        info = {
            "orig_w": raw.size[0],
            "orig_h": raw.size[1],
            "mode": raw.mode,
            "format": raw.format,
            "had_alpha": has_alpha(raw),
        }
        if draft_side and raw.format == "JPEG":
            # draft() changed the decoded size; the original size comes from the header before decoding
            with Image.open(path) as header:
                info["orig_w"], info["orig_h"] = header.size
        alpha_transparent_frac = 0.0
        if info["had_alpha"]:
            alpha = raw.convert("RGBA").getchannel("A")
            histogram = alpha.histogram()
            alpha_transparent_frac = sum(histogram[:128]) / max(1, alpha.width * alpha.height)
        info["alpha_transparent_frac"] = alpha_transparent_frac
        rgb = opaque_rgb_on_white(raw)
    return rgb, info


def prepare_rgb(rgb: Image.Image, target_size: int, mirrored: bool = False) -> Image.Image:
    """``prepare_image`` for an already decoded, white-composited RGB image (no file access)."""
    if mirrored:
        rgb = ImageOps.mirror(rgb)
    return resize_native_aspect(rgb, target_size)


def prepare_image(
    path: str | Path, target_size: int, mirrored: bool = False, fast_decode: bool = True
) -> Image.Image:
    """The image exactly as the vision tokenizer sees it: white composited, mirrored if asked, resized."""
    draft_side = 2 * target_size if fast_decode else None
    rgb, _ = load_rgb(path, draft_side=draft_side)
    return prepare_rgb(rgb, target_size, mirrored)


def letterbox_geometry(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    """(content width, content height, left, top) of an image letterboxed into a ``size`` square."""
    scale = size / max(width, height)
    content_w, content_h = max(1, round(width * scale)), max(1, round(height * scale))
    return content_w, content_h, (size - content_w) // 2, (size - content_h) // 2


def letterbox_square(rgb: Image.Image, size: int, fill=(255, 255, 255)) -> Image.Image:
    """The whole image scaled to fit a ``size`` x ``size`` white square, centred (no crop: edges stay visible)."""
    width, height, left, top = letterbox_geometry(rgb.width, rgb.height, size)
    resized = rgb.resize((width, height), RESAMPLE) if (width, height) != rgb.size else rgb
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, (left, top))
    return canvas


def aux_rgb_from_pil(rgb: Image.Image, size: int = 224, mirrored: bool = False) -> Image.Image:
    """``aux_image`` for an already decoded, white-composited RGB image (no file access)."""
    if mirrored:
        rgb = ImageOps.mirror(rgb)
    return letterbox_square(rgb, size)


def aux_image(path: str | Path, size: int = 224, mirrored: bool = False) -> Image.Image:
    """The image exactly as the auxiliary encoder (DINOv2) sees it, in training caches and at inference alike."""
    rgb, _ = load_rgb(path, draft_side=2 * size)
    return aux_rgb_from_pil(rgb, size, mirrored)


def letterbox_odd_padding(width: int, height: int, size: int) -> bool:
    """True when the horizontal padding of the letterbox is odd (the left margin is one pixel narrower)."""
    content_w, _, _, _ = letterbox_geometry(width, height, size)
    return (size - content_w) % 2 == 1


def mirror_letterboxed(array, odd_padding: bool):
    """``aux_rgb_from_pil(rgb, mirrored=True)`` from the unmirrored letterbox (H, W, 3), without the source image.

    Resizing commutes with mirroring (bit-exact, tested), but centring does not when the horizontal padding is odd:
    the flipped content then sits one pixel too far right, so it is shifted back and the freed column is white.
    Works on numpy arrays and torch tensors.
    """
    flipped = array[:, ::-1] if isinstance(array, np.ndarray) else array.flip(1)
    if not odd_padding:
        return flipped.copy() if isinstance(flipped, np.ndarray) else flipped
    shifted = np.full_like(flipped, 255) if isinstance(flipped, np.ndarray) else flipped.new_full(flipped.shape, 255)
    shifted[:, :-1] = flipped[:, 1:]
    return shifted


# --------------------------------------------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------------------------------------------


def _audit_one(path: str) -> dict:
    record = {"path": path}
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            record.update(
                format=image.format,
                mode=image.mode,
                width=image.width,
                height=image.height,
                transparency_info="transparency" in image.info,
            )
            image.load()
            opaque_rgb_on_white(image)
        record["error"] = ""
    except Exception as error:  # noqa: BLE001 - the audit reports every failure
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def audit_images(paths: list[str], workers: int = 8) -> list[dict]:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_audit_one, paths, chunksize=64))


def summarize_audit(records: list[dict]) -> dict:
    ok = [record for record in records if not record["error"]]
    tiny = [record for record in ok if min(record["width"], record["height"]) < 32]
    thin = [record for record in ok if max(record["width"], record["height"]) / max(1, min(record["width"], record["height"])) > 8]
    usual_modes = {"RGB", "RGBA", "L", "P", "LA", "PA"}
    return {
        "images": len(records),
        "errors": [record for record in records if record["error"]],
        "formats": dict(Counter(record.get("format") for record in ok)),
        "modes": dict(Counter(record.get("mode") for record in ok)),
        "unusual_modes": [record for record in ok if record["mode"] not in usual_modes],
        "with_transparency": sum(record["mode"] in ("RGBA", "LA", "PA") or record["transparency_info"] for record in ok),
        "tiny_lt32": sorted((record["width"], record["height"], Path(record["path"]).name) for record in tiny),
        "thin_aspect_gt8": sorted(
            (record["width"], record["height"], Path(record["path"]).name) for record in thin
        ),
        "max_side": max((max(record["width"], record["height"]) for record in ok), default=0),
    }


def main() -> None:
    from .paths import read_part, work_dir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", action="store_true", help="audit all train and dev images")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not args.scan:
        parser.print_help()
        return
    summary = {}
    for part in ("train", "dev"):
        rows = read_part(part)
        records = audit_images(rows["image_file"].tolist(), args.workers)
        summary[part] = summarize_audit(records)
        part_summary = summary[part]
        print(
            f"{part}: {part_summary['images']} images, {len(part_summary['errors'])} unreadable, "
            f"formats {part_summary['formats']}, modes {part_summary['modes']}, "
            f"{part_summary['with_transparency']} with transparency, max side {part_summary['max_side']}"
        )
        print(f"  tiny (<32 px): {len(part_summary['tiny_lt32'])} {part_summary['tiny_lt32'][:12]}")
        print(f"  thin (aspect > 8): {len(part_summary['thin_aspect_gt8'])} {part_summary['thin_aspect_gt8'][:12]}")
        for error in part_summary["errors"][:10]:
            print("  ERROR", error)
    output = work_dir() / "image_audit.json"
    output.write_text(json.dumps(summary, indent=1, default=str))
    print(f"audit written to {output}")


if __name__ == "__main__":
    main()
