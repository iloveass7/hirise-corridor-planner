# Vendored MOMO code

- Upstream repo: https://github.com/kerner-lab/MOMO (linked from the HF model card https://huggingface.co/Mirali33/MOMO)
- Pinned commit: `f7502572f2b9b671d358502d990846cdc4e73953` (committed 2026-06-28T07:26:35Z, default branch `main`)
- Code licence: MIT (GitHub licence metadata `mit`; `LICENSE` here is the upstream file, "Copyright (c) 2025 kerner-lab"). `models_vit.py` and `pos_embed.py` also keep Meta Platforms' copyright header (derived from facebookresearch MAE/DeiT code), which says "licensed under the license found in the LICENSE file in the root directory of this source tree" (here: the upstream MIT LICENSE). The original facebookresearch/mae repository is, to my recollection, under a different (non-commercial) licence; not verified here. Check before any redistribution outside this thesis repo.
- Weights licence (separate from the code): HF model card says `cc-by-4.0` for `Mirali33/MOMO`. Cite MOMO (CVPR 2026) when the weights are used.
- Downloaded 2026-11-01 into `external/downloads/momo_src/` (untrusted download area, not imported by anything).

| Local file | Upstream path | Upstream sha256 | Local change |
|---|---|---|---|
| `models_vit.py` | `models/models_vit.py` | see full hash below | none (byte-identical) |
| `pos_embed.py` | `utils/pos_embed.py` | `1670a700318bbece960a37a50d50f6dc01ae47cd5919f11319bfdde4c8f87ab7` | none (byte-identical) |
| `unetformer.py` | `models/unetformer.py` | `1b2138cbe7e1e62cb2a44b492abf25f634ebf12a57bfe621eb9d9b5aacf26da4` | imports only, see patches |
| `transforms_ref.py` | `datasets_finetune/segmentation.py` (`CustomDataset.__getitem__`) + `utils/transforms.py` (`create_transforms`, eval branch) | see full hashes below | re-expressed in numpy/PIL, test reference only |
| `LICENSE` | `LICENSE` | - | none |

Full sha256 of `models/models_vit.py`: `22b5f42c3bb0390d7bb91d88c01bea305c5b4a207572445ec8a4caf2ae0fdc3b`;
`datasets_finetune/segmentation.py`: `06cffac672a31a7886700ccd88e6b542c581ca988deb1a10f4372da96832d53b`;
`utils/transforms.py`: `17ff2e2e98020dc728ff5d699af12d591207d54ad12025894448904ac05bad1b`.

## Local patches (all of them)

1. `unetformer.py`: `from timm.models.layers import DropPath` -> `from timm.layers import DropPath`, and the same for `trunc_normal_`. Reason: timm 0.9.16 API (`timm.models.layers` is a deprecated alias). Parameter names and module structure unchanged.
2. `unetformer.py`: removed the unused imports `numpy`, `random`, `os`, `from models_pretrain import *`, `from models.models_vit import vit_customized`, `from utils.pos_embed import interpolate_pos_embed` (none is referenced by `Segmentation_ViT_UNetFormer` or its helpers; `models_pretrain` is not vendored). Added a one-line provenance comment at the top.
3. `transforms_ref.py` is new code, not a copy: the upstream eval path is `min-max -> uint8 -> PIL .convert("RGB")` (segmentation.py) then albumentations `Normalize(ImageNet mean/std)` + `ToTensorV2` (transforms.py). albumentations is not installed and not added as a dependency, so Normalize is written as `(x/255 - mean)/std` (albumentations' default `standard` mode, max_pixel_value=255). Not used by the pipeline.

No change was needed for timm 0.9.16 in `models_vit.py`: `VisionTransformer.__init__(global_pool=False, **kwargs)` does not forward `global_pool` to the parent, so the parent keeps `global_pool='token'` and then the subclass overwrites the attribute with the bool, as upstream (timm 0.6.12) did. Encoder state-dict keys map 1:1 (checked by `tests/test_momo_seg.py`).

## Behaviour notes (upstream, kept as is)

- Constant image: min-max divides 0/0 (NaN) in `minmax_uint8_rgb`.
- `torch.meshgrid` in `GlobalLocalAttention` is called without `indexing=` (UserWarning on torch 2.5.1; default is `ij`, same as upstream).
- `VisionTransformer.__init__` prints its kwargs and `vit_customized` prints the parameter count on every build.
- The checkpoint stores the pre-training positional grid 14x14 (224 px); `interpolate_pos_embed` resizes it to the target image size. The file also contains the MAE decoder tensors (`mask_token`, `decoder_*`), which the segmenter ignores via `strict=False`.
- Upstream pins `timm==0.6.12`, which cannot be imported on python >= 3.11; this repo uses timm 0.9.16 (owner decision D045, controller ruling 2026-11-01).
