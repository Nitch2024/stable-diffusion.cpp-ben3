#!/usr/bin/env python3
"""Download background-removal weights for stable-diffusion.cpp (sd-cli -M remove_bg).

Models:
  ben3                 PramaLLC/BEN3                    ben3.pth (+ ben3.safetensors)   1024
  birefnet             ZhengPeng7/BiRefNet              BiRefNet.safetensors            1024
  birefnet-lite        ZhengPeng7/BiRefNet_lite         BiRefNet_lite.safetensors       1024
  birefnet-matting     ZhengPeng7/BiRefNet-matting      BiRefNet-matting.safetensors    1024
  birefnet-dynamic     ZhengPeng7/BiRefNet_dynamic      BiRefNet_dynamic.safetensors    any (multiple of 32)
  birefnet-hr          ZhengPeng7/BiRefNet_HR           BiRefNet_HR.safetensors         2048
  birefnet-hr-matting  ZhengPeng7/BiRefNet_HR-matting   BiRefNet_HR-matting.safetensors 2048
  birefnet-lite-2k     ZhengPeng7/BiRefNet_lite-2K      BiRefNet_lite-2K.safetensors    2560x1440

  vitmatte-small-composition-1k   hustvl/vitmatte-small-composition-1k   ViTMatte-small-composition-1k.safetensors
  vitmatte-small-distinctions-646  hustvl/vitmatte-small-distinctions-646  ViTMatte-small-distinctions-646.safetensors
  vitmatte-base-composition-1k    hustvl/vitmatte-base-composition-1k    ViTMatte-base-composition-1k.bin
  vitmatte-base-distinctions-646   hustvl/vitmatte-base-distinctions-646   ViTMatte-base-distinctions-646.safetensors

ViTMatte requires --trimap and uses the image dimensions within the inference bounds.
For BEN3 and BiRefNet, the last column lists each model's inference resolution; pass it to sd-cli with
--matting-size (and --matting-height for 2560x1440).

Files go to --dir (default: ./models/matting). Uses huggingface_hub when it is
installed and falls back to the Python standard library otherwise.

For BEN3, --safetensors (default when torch and safetensors are importable) also
converts ben3.pth to ben3.safetensors. sd-cli can read either file.

    python GetModelWeight.py                       # BEN3
    python GetModelWeight.py --model birefnet
    python GetModelWeight.py --model all
    python GetModelWeight.py --dir models/matting --no-safetensors
"""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

# name: (repo id, file in repo, local file name, expected size in bytes)
MODELS = {
    "ben3": ("PramaLLC/BEN3", "ben3.pth", "ben3.pth", 464534494),
    "birefnet": ("ZhengPeng7/BiRefNet", "model.safetensors", "BiRefNet.safetensors", 444473596),
    "birefnet-lite": ("ZhengPeng7/BiRefNet_lite", "model.safetensors", "BiRefNet_lite.safetensors", 177634392),
    "birefnet-matting": ("ZhengPeng7/BiRefNet-matting", "model.safetensors", "BiRefNet-matting.safetensors", 884878856),
    "birefnet-dynamic": ("ZhengPeng7/BiRefNet_dynamic", "model.safetensors", "BiRefNet_dynamic.safetensors", 444473596),
    "birefnet-hr": ("ZhengPeng7/BiRefNet_HR", "model.safetensors", "BiRefNet_HR.safetensors", 444473596),
    "birefnet-hr-matting": ("ZhengPeng7/BiRefNet_HR-matting", "model.safetensors", "BiRefNet_HR-matting.safetensors", 444473596),
    "birefnet-lite-2k": ("ZhengPeng7/BiRefNet_lite-2K", "model.safetensors", "BiRefNet_lite-2K.safetensors", 177634392),
    "vitmatte-small-composition-1k": ("hustvl/vitmatte-small-composition-1k", "model.safetensors", "ViTMatte-small-composition-1k.safetensors", 103294572),
    "vitmatte-small-distinctions-646": ("hustvl/vitmatte-small-distinctions-646", "model.safetensors", "ViTMatte-small-distinctions-646.safetensors", 103294572),
    "vitmatte-base-composition-1k": ("hustvl/vitmatte-base-composition-1k", "pytorch_model.bin", "ViTMatte-base-composition-1k.bin", 386836309),
    "vitmatte-base-distinctions-646": ("hustvl/vitmatte-base-distinctions-646", "model.safetensors", "ViTMatte-base-distinctions-646.safetensors", 386782180),
}


def download_with_hub(repo_id: str, filename: str, target: Path) -> bool:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    print(f"Downloading {repo_id}/{filename} with huggingface_hub ...")
    path = hf_hub_download(repo_id=repo_id, filename=filename)
    shutil.copyfile(path, target)
    return True


def download_with_urllib(repo_id: str, filename: str, target: Path) -> None:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    print(f"Downloading {url} ...")
    partial = target.with_suffix(target.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "GetModelWeight/1.1"})
    if start:
        request.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        if start and response.status != 206:
            start = 0
        total = int(response.headers.get("Content-Length", 0)) + start
        done = start
        with open(partial, "ab" if start else "wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 2**20:7.1f} / {total / 2**20:.1f} MiB", end="", flush=True)
    print()
    os.replace(partial, target)


def convert_ben3_to_safetensors(source: Path, target: Path) -> None:
    import torch
    from safetensors.torch import save_file

    state = torch.load(source, map_location="cpu", weights_only=True)
    tensors = {
        name: tensor.contiguous()
        for name, tensor in state.items()
        if not name.endswith("num_batches_tracked")
    }
    save_file(tensors, str(target), metadata={"format": "pt", "source": "PramaLLC/BEN3/ben3.pth"})
    print(f"Wrote {target} ({target.stat().st_size / 2**20:.1f} MiB, {len(tensors)} tensors)")


def fetch(name: str, out_dir: Path) -> Path:
    repo_id, filename, local, expected = MODELS[name]
    target = out_dir / local
    if target.exists() and target.stat().st_size == expected:
        print(f"{target} already present")
    else:
        if not download_with_hub(repo_id, filename, target):
            download_with_urllib(repo_id, filename, target)
        if target.stat().st_size != expected:
            print(f"warning: {target} is {target.stat().st_size} bytes, expected {expected}", file=sys.stderr)
    sha = hashlib.sha256()
    with open(target, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            sha.update(chunk)
    print(f"{target}: sha256 {sha.hexdigest()}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ben3", choices=sorted(MODELS) + ["all"],
                        help="which weights to download (default: ben3)")
    parser.add_argument("--dir", default="models/matting", help="output directory (default: models/matting)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--safetensors", dest="safetensors", action="store_true", default=None,
                       help="BEN3 only: also write ben3.safetensors (needs torch and safetensors)")
    group.add_argument("--no-safetensors", dest="safetensors", action="store_false")
    args = parser.parse_args()

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(MODELS) if args.model == "all" else [args.model]
    for name in names:
        path = fetch(name, out_dir)
        if name != "ben3":
            continue
        want = args.safetensors
        if want is None:
            try:
                import safetensors  # noqa: F401
                import torch  # noqa: F401
                want = True
            except ImportError:
                want = False
                print("torch/safetensors not installed; skipping conversion (sd-cli also reads ben3.pth)")
        if want:
            convert_ben3_to_safetensors(path, out_dir / "ben3.safetensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
