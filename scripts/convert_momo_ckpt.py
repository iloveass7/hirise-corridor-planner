"""Convert the upstream MOMO checkpoint into a tensors-only file that loads with weights_only=True.

The upstream file (HF Mirali33/MOMO, vit-b-16/momo.pth) is a pickle. This is the ONLY place in
the repo that may open a pickle with weights_only=False, and only after the sha256 matches.

  python -I scripts/convert_momo_ckpt.py --src external/downloads/momo_weights/momo.pth \
      --sha256 <expected> --out checkpoints/external/momo_vitb16_tensors.pt

Order: verify sha256 -> try torch.load(weights_only=True) -> only if that raises, load once with
weights_only=False -> keep checkpoint["model"] tensors only -> write atomically. Refuses to overwrite.
"""
import argparse
import hashlib
import os
import sys

import torch

SOURCE_NAME = "Mirali33/MOMO vit-b-16/momo.pth"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def extract_tensors(checkpoint):
    """Return {name: Tensor} from checkpoint["model"]; raise if anything else is in there."""
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("checkpoint has no 'model' entry")
    out = {}
    for k, v in checkpoint["model"].items():
        if not isinstance(v, torch.Tensor):
            raise ValueError(f"non-tensor value in checkpoint['model'] for key {k!r}: {type(v)}")
        out[str(k)] = v.detach().cpu().contiguous()
    return out


def load_checkpoint(path):
    """Return (checkpoint, mode). Tries weights_only=True first; falls back to False once."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True), "weights_only=True"
    except Exception as e:  # noqa: BLE001 - any unpickling refusal triggers the single fallback
        print(f"weights_only=True failed ({type(e).__name__}: {str(e)[:200]}); "
              "falling back to weights_only=False (sha256 already verified)")
        return torch.load(path, map_location="cpu", weights_only=False), "weights_only=False"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--sha256", required=True, help="expected sha256 of --src")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if os.path.exists(args.out):
        print(f"REFUSING to overwrite existing file: {args.out}")
        return 2
    expected = args.sha256.strip().lower()
    actual = sha256_file(args.src)
    print(f"sha256 expected {expected}\nsha256 actual   {actual}")
    if actual != expected:
        print("sha256 MISMATCH - stopping before any unpickling")
        return 3

    checkpoint, mode = load_checkpoint(args.src)
    print(f"loaded with {mode}; top-level keys: {list(checkpoint.keys()) if isinstance(checkpoint, dict) else type(checkpoint)}")
    tensors = extract_tensors(checkpoint)
    payload = {"model": tensors, "source_sha256": actual, "source": SOURCE_NAME}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    torch.save(payload, tmp)
    os.replace(tmp, args.out)
    n_params = sum(t.numel() for t in tensors.values())
    print(f"wrote {args.out}: {len(tensors)} tensors, {n_params / 1e6:.2f}M elements")
    return 0


if __name__ == "__main__":
    sys.exit(main())
