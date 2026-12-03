"""Image validation, quality assessment, perceptual hashing, field augmentations, and TTA views."""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ALLOWED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "BMP"}


class InvalidImageError(ValueError):
    """Raised when an uploaded or dataset image cannot be safely decoded or fails checks."""


@dataclass(frozen=True)
class ImageQualityReport:
    width: int
    height: int
    laplacian_variance: float
    mean_brightness: float
    std_brightness: float
    plant_pixel_ratio: float
    is_acceptable: bool
    rejection_reason: str | None = None


class FieldDomainSimulate:
    """Custom PIL transform simulating outdoor farm glare/shadow, blur, sensor noise, and JPEG artifacts."""

    def __init__(self, p: float = 0.65) -> None:
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape

        # 1. Directional sun glare / canopy shadow gradient
        if random.random() < 0.6:
            axis = random.choice([0, 1])
            grad_1d = np.linspace(
                random.uniform(0.65, 1.0), random.uniform(0.9, 1.35), h if axis == 0 else w
            )
            if axis == 0:
                grad = grad_1d[:, None, None]
            else:
                grad = grad_1d[None, :, None]
            arr = np.clip(arr * grad, 0, 255)

        # 2. Mild motion or focus blur
        if random.random() < 0.35:
            k = random.choice([3, 5])
            arr = np.asarray(
                cv2.GaussianBlur(arr, (k, k), sigmaX=random.uniform(0.4, 1.1)),
                dtype=np.float32,
            )

        # 3. Sensor shot/read noise
        if random.random() < 0.4:
            sigma = random.uniform(2.0, 8.0)
            noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0, 255)

        out = Image.fromarray(arr.astype(np.uint8))

        # 4. Realistic mobile JPEG compression degradation
        if random.random() < 0.45:
            buf = io.BytesIO()
            out.save(buf, format="JPEG", quality=random.randint(50, 88))
            buf.seek(0)
            out = Image.open(buf).convert("RGB")

        return out


def validate_and_load_image(
    source: str | Path | bytes,
    min_width: int = 64,
    min_height: int = 64,
    max_width: int = 8192,
    max_height: int = 8192,
) -> Image.Image:
    """Validate format, integrity, and dimensions, then return an EXIF-oriented RGB PIL Image."""
    try:
        if isinstance(source, (str, Path)):
            with Image.open(source) as img:
                img.verify()
            with Image.open(source) as img:
                fmt = (img.format or "").upper()
                if fmt and fmt not in ALLOWED_FORMATS:
                    raise InvalidImageError(f"Unsupported image format: {fmt}")
                loaded = ImageOps.exif_transpose(img).convert("RGB")
        elif isinstance(source, (bytes, bytearray)):
            bio = io.BytesIO(source)
            with Image.open(bio) as img:
                img.verify()
            bio.seek(0)
            with Image.open(bio) as img:
                fmt = (img.format or "").upper()
                if fmt and fmt not in ALLOWED_FORMATS:
                    raise InvalidImageError(f"Unsupported image format: {fmt}")
                loaded = ImageOps.exif_transpose(img).convert("RGB")
        else:
            raise InvalidImageError("Unsupported image source type.")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(f"Corrupted or invalid image file: {exc}") from exc

    w, h = loaded.size
    if w < min_width or h < min_height:
        raise InvalidImageError(
            f"Image dimensions ({w}x{h}) are too small; minimum is {min_width}x{min_height}px."
        )
    if w > max_width or h > max_height:
        raise InvalidImageError(
            f"Image dimensions ({w}x{h}) exceed maximum allowed ({max_width}x{max_height}px)."
        )
    return loaded


def assess_visual_quality(
    image: Image.Image,
    min_laplacian_var: float = 18.0,
    min_brightness: float = 18.0,
    max_brightness: float = 245.0,
    min_std_brightness: float = 8.0,
) -> ImageQualityReport:
    """Assess image sharpness, exposure, contrast, and organic foliage color coverage."""
    rgb = np.array(image.resize((224, 224), Image.Resampling.BILINEAR))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_b = float(gray.mean())
    std_b = float(gray.std())

    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    plant_mask = (sat >= 22) & (val >= 22) & (val <= 245) & ((hue >= 10) & (hue <= 95))
    plant_ratio = float(np.mean(plant_mask))

    reason = None
    if std_b < min_std_brightness:
        reason = "Image lacks visual detail or contrast (nearly uniform/blank frame)."
    elif mean_b < min_brightness:
        reason = "Image is too dark for reliable leaf inspection."
    elif mean_b > max_brightness:
        reason = "Image is severely overexposed or washed out."
    elif lap_var < min_laplacian_var:
        reason = "Image is too blurry for reliable disease detection."

    return ImageQualityReport(
        width=image.width,
        height=image.height,
        laplacian_variance=round(lap_var, 2),
        mean_brightness=round(mean_b, 2),
        std_brightness=round(std_b, 2),
        plant_pixel_ratio=round(plant_ratio, 4),
        is_acceptable=(reason is None),
        rejection_reason=reason,
    )


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate image detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def get_train_transforms(image_size: int = 224, field_domain: bool = True) -> transforms.Compose:
    """Training augmentation pipeline with optional outdoor field lighting/noise simulation."""
    ops: list = [
        transforms.RandomResizedCrop(image_size, scale=(0.68, 1.0), ratio=(0.82, 1.18)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.RandomPerspective(distortion_scale=0.18, p=0.25),
        transforms.ColorJitter(brightness=0.30, contrast=0.28, saturation=0.25, hue=0.05),
    ]
    if field_domain:
        ops.append(FieldDomainSimulate(p=0.6))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
        ]
    )
    return transforms.Compose(ops)


def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Deterministic validation/test/inference preprocessing pipeline."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def format_manifest_path(path: Path, root: Path) -> str:
    """Return a POSIX path relative to root when possible, else resolved absolute POSIX path."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(resolved).replace("\\", "/")


def get_tta_views(image: Image.Image, image_size: int = 224) -> list:
    """Generate 4 deterministic Test-Time Augmentation tensor views for robust inference."""
    eval_tf = get_eval_transforms(image_size)
    w, h = image.size
    crop_box = (int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92))
    views = [
        image,
        ImageOps.mirror(image),
        image.crop(crop_box) if min(w, h) >= 80 else image,
        ImageEnhance.Brightness(image).enhance(1.08),
    ]
    return [eval_tf(v) for v in views]
