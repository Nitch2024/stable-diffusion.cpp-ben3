#!/usr/bin/env python3
"""Download the BEN3 background-removal weights for stable-diffusion.cpp.

Fetches ben3.pth from https://huggingface.co/PramaLLC/BEN3 (MIT license) into
--dir (default: ./models/matting). Uses huggingface_hub when it is installed and falls
back to the Python standard library otherwise.

With --safetensors (default when torch and safetensors are importable) the
checkpoint is also converted to ben3.safetensors. sd-cli can read either file.

    python GetModelWeight.py
    python GetModelWeight.py --dir models/matting --no-safetensors
"""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

REPO_ID = "PramaLLC/BEN3"
FILENAME = "ben3.pth"
URL = f"https://huggingface.co/{REPO_ID}/resolve/main/{FILENAME}"
EXPECTED_SIZE = 464534494


def download_with_hub(target: Path) -> bool:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    print(f"Downloading {REPO_ID}/{FILENAME} with huggingface_hub ...")
    path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, local_dir=str(target.parent))
    if Path(path).resolve() != target.resolve():
        shutil.copyfile(path, target)
    return True


def download_with_urllib(target: Path) -> None:
    print(f"Downloading {URL} ...")
    partial = target.with_suffix(target.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(URL, headers={"User-Agent": "GetModelWeight/1.0"})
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


def convert_to_safetensors(source: Path, target: Path) -> None:
    import torch
    from safetensors.torch import save_file

    state = torch.load(source, map_location="cpu", weights_only=True)
    tensors = {
        name: tensor.contiguous()
        for name, tensor in state.items()
        if not name.endswith("num_batches_tracked")
    }
    save_file(tensors, str(target), metadata={"format": "pt", "source": f"{REPO_ID}/{FILENAME}"})
    print(f"Wrote {target} ({target.stat().st_size / 2**20:.1f} MiB, {len(tensors)} tensors)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="models/matting", help="output directory (default: models/matting)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--safetensors", dest="safetensors", action="store_true", default=None,
                       help="also write ben3.safetensors (needs torch and safetensors)")
    group.add_argument("--no-safetensors", dest="safetensors", action="store_false")
    args = parser.parse_args()

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pth = out_dir / FILENAME
    if pth.exists() and pth.stat().st_size == EXPECTED_SIZE:
        print(f"{pth} already present")
    else:
        if not download_with_hub(pth):
            download_with_urllib(pth)
        if pth.stat().st_size != EXPECTED_SIZE:
            print(f"warning: {pth} is {pth.stat().st_size} bytes, expected {EXPECTED_SIZE}", file=sys.stderr)
    sha = hashlib.sha256()
    with open(pth, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            sha.update(chunk)
    print(f"{pth}: sha256 {sha.hexdigest()}")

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
        convert_to_safetensors(pth, out_dir / "ben3.safetensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
