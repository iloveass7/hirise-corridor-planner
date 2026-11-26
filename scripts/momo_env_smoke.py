"""Compatibility smoke for the `momo` env (timm 0.6.12 + einops on torch 2.5.1 / numpy 2).

Imports timm and einops, builds a randomly initialised ViT-B/16 at 512 px
(no pretrained weights, nothing downloaded) and runs one CPU forward pass.
Expected output shape: (1, 1000).

Run:  conda run -n momo python scripts/momo_env_smoke.py
"""
import sys

import numpy
import torch


def main() -> int:
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  numpy {numpy.__version__}")
    import einops
    import timm
    from timm.models.vision_transformer import VisionTransformer

    print(f"timm {timm.__version__}  einops {einops.__version__}")
    model = VisionTransformer(img_size=512, patch_size=16, embed_dim=768, depth=12, num_heads=12)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 512, 512))
    print("output shape:", tuple(out.shape))
    if tuple(out.shape) != (1, 1000):
        print("FAIL: unexpected output shape")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
