# BEN3

BEN3 (Background Erase Network) removes image backgrounds. It predicts a
foreground alpha mask with a DINOv3 ViT-B/16 encoder and a DPT decoder that
proposes three candidate masks and keeps the one its score head ranks highest.
The output is the input image with the mask as its alpha channel, plus the mask
itself when requested. This is the openly released BEN3 generator; the
commercial fusion network is not included.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| BEN3 | [ben3.pth](https://huggingface.co/PramaLLC/BEN3/resolve/main/ben3.pth) (MIT) | `-m` / `--model` (`-M remove_bg`) / `load_matting` (DGL) | Required |

Download it with the repository's `GetModelWeight.py`. Run it from the
repository root to write `models/matting/ben3.pth`, plus `ben3.safetensors` when
torch and safetensors are installed. It uses `huggingface_hub` when available
and the Python standard library otherwise:

```sh
python GetModelWeight.py --model ben3 --dir models/matting
```

The same script downloads [BiRefNet](birefnet.md) weights, which use the same
`remove_bg` mode.

The checkpoint loads directly as `.pth`. To store it as Safetensors, drop the
BatchNorm `num_batches_tracked` counters and save the remaining tensors
unchanged, or convert it to GGUF with `-M convert`:

```python
import torch
from safetensors.torch import save_file

state = torch.load("ben3.pth", map_location="cpu", weights_only=True)
save_file({k: v.contiguous() for k, v in state.items() if not k.endswith("num_batches_tracked")},
          "ben3.safetensors")
```

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Remove an image background](../dgl/ben3/remove-background.dgl) | Write an RGBA cut-out and its alpha mask. |

#### Run a script

Edit paths and settings in the script's `var` block, then run from the build
directory. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M dgl --script ..\docs\dgl\ben3\remove-background.dgl
```

**Linux/macOS**

```sh
./bin/sd-cli -M dgl --script ../docs/dgl/ben3/remove-background.dgl
```

Add `--check` to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

`matting::predict(model, image, size=1024)` returns a one-channel U8 mask at
the input image size. Combine it with the RGB image through
`tensor::concat([image, mask], axis=0)` to build an RGBA cut-out, or use it as a
mask for other DGL operations.

### Legacy CLI

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M remove_bg `
    -m ..\models\matting\ben3.safetensors `
    -i input.png `
    -o cutout.png `
    --mask-output mask.png
```

**Linux/macOS**

```sh
./bin/sd-cli -M remove_bg \
    -m ../models/matting/ben3.safetensors \
    -i input.png \
    -o cutout.png \
    --mask-output mask.png
```

Write the cut-out as PNG or WebP to keep its alpha channel.

## Options

| Option | DGL argument | Default | Meaning |
| --- | --- | --- | --- |
| `--matting-size` | `size` | `1024` | Square resolution the image is resized to for inference; rounded down to a multiple of 16. The model was trained at 1024. |
| `--mask-output` | — | none | Also save the alpha mask as a grayscale image. |

Place the model on a specific device with `--backend`, for example
`--backend cpu` or `--backend matting=vulkan1`. Without it the best available
GPU is chosen. See the [backend guide](../guides/backend.md).

## Notes and limitations

- Inputs are resized to a square of `size` pixels without preserving the aspect
  ratio, as in the reference implementation; the mask is resized back to the
  original image size.
- At the default size BEN3 needs about 1.3 GB of device memory (355 MB of
  weights and a 0.9 GB compute buffer). Memory and time grow with the square
  of `size`; `--matting-size 512` needs roughly a quarter.
- Alpha in the input image is ignored. EXIF orientation is not applied, so
  rotate camera images before processing if their orientation is stored only in
  metadata.
