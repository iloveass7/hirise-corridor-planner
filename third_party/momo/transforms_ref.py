"""Reference MOMO segmentation preprocessing, kept only as the test reference.

Source (kerner-lab/MOMO, see UPSTREAM.md):
  - datasets_finetune/segmentation.py, CustomDataset.__getitem__: per-image min-max to 0-255,
    uint8, then PIL .convert("RGB") (3 identical channels when the input is single-channel).
  - utils/transforms.py, create_transforms(..., is_training=False) with a non-scratch
    fine-tuning mode: albumentations A.Normalize(ImageNet mean/std) + ToTensorV2.

Upstream uses albumentations (not installed here, not added as a dependency), so the
Normalize step is re-expressed in numpy: (x / 255 - mean) / std, which is albumentations'
default "standard" normalisation with max_pixel_value=255. This file is NOT used by the
pipeline; the pipeline's own preprocessing lives elsewhere and is checked against this.
"""
import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def minmax_uint8_rgb(arr):
    """Upstream CustomDataset.__getitem__ lines, verbatim logic.

    arr: 2-D (H, W) or 3-D array. Returns (H, W, 3) uint8.
    Note (upstream behaviour, kept): a constant image gives max == min -> 0/0 -> NaN -> undefined uint8.
    """
    arr = np.array(arr).astype(np.float32)
    arr_normalized = 255 * (arr - arr.min()) / (arr.max() - arr.min())
    return np.array(Image.fromarray(arr_normalized.astype(np.uint8)).convert("RGB"))


def normalize_imagenet(image_u8):
    """albumentations Normalize(mean, std) + ToTensorV2 for an (H, W, 3) uint8 image -> (3, H, W) float32."""
    x = image_u8.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess_reference(arr):
    """Full upstream eval-time input path for one image: (H, W) or (H, W, C) array -> (3, H, W) float32."""
    return normalize_imagenet(minmax_uint8_rgb(arr))
