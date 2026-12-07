# BiRefNet

BiRefNet (Bilateral Reference Network) segments the foreground of an image and
returns an alpha mask. It runs a Swin Transformer backbone on the image at full
and half resolution, fuses the features, and refines them in a decoder that
uses deformable ASPP attention and image patches at every scale. The output is
the input image with the mask as its alpha channel, plus the mask itself when
requested.

It uses the same `remove_bg` mode and DGL operations as [BEN3](ben3.md):
`load_matting` picks the architecture from the weights.

## Model files

All variants share the architecture and differ in backbone size, training data
and resolution. Use the resolution each one was trained for.

| Variant | Weights (MIT) | Backbone | Resolution | Use |
| --- | --- | --- | --- | --- |
| BiRefNet | [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | Swin-L | 1024 | General background removal |
| BiRefNet_lite | [ZhengPeng7/BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite) | Swin-T | 1024 | Faster, smaller |
| BiRefNet-matting | [ZhengPeng7/BiRefNet-matting](https://huggingface.co/ZhengPeng7/BiRefNet-matting) | Swin-L | 1024 | Soft alpha (hair, fur, glass) |
| BiRefNet_dynamic | [ZhengPeng7/BiRefNet_dynamic](https://huggingface.co/ZhengPeng7/BiRefNet_dynamic) | Swin-L | 256–2304 | Trained at varying resolutions |
| BiRefNet_HR | [ZhengPeng7/BiRefNet_HR](https://huggingface.co/ZhengPeng7/BiRefNet_HR) | Swin-L | 2048 | High-resolution general |
| BiRefNet_HR-matting | [ZhengPeng7/BiRefNet_HR-matting](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting) | Swin-L | 2048 | High-resolution matting |
| BiRefNet_lite-2K | [ZhengPeng7/BiRefNet_lite-2K](https://huggingface.co/ZhengPeng7/BiRefNet_lite-2K) | Swin-T | 2560x1440 | Landscape 2K images |

Each repository holds a `model.safetensors` that sd-cli reads directly. The
repository's `GetModelWeight.py` downloads them under readable names into
`models/matting` (run it from the repository root). It uses `huggingface_hub`
when available and the Python standard library otherwise:

```sh
python GetModelWeight.py --model birefnet          # models/matting/BiRefNet.safetensors
python GetModelWeight.py --model birefnet-lite
python GetModelWeight.py --model all               # all supported matting checkpoints
```

Other names: `birefnet-matting`, `birefnet-dynamic`, `birefnet-hr`,
`birefnet-hr-matting`, `birefnet-lite-2k`.

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Remove an image background](../dgl/birefnet/remove-background.dgl) | Write an RGBA cut-out and its alpha mask. |

#### Run a script

Edit paths and settings in the script's `var` block, then run from the build
directory. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M dgl --script ..\docs\dgl\birefnet\remove-background.dgl
```

**Linux/macOS**

```sh
./bin/sd-cli -M dgl --script ../docs/dgl/birefnet/remove-background.dgl
```

`matting::predict(model, image, size=1024, height=0)` returns a one-channel U8
mask at the input image size. `height = 0` uses `size` for both sides.

### Legacy CLI

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M remove_bg `
    -m ..\models\matting\BiRefNet.safetensors `
    -i input.png `
    -o cutout.png `
    --mask-output mask.png
```

**Linux/macOS**

```sh
./bin/sd-cli -M remove_bg \
    -m ../models/matting/BiRefNet.safetensors \
    -i input.png \
    -o cutout.png \
    --mask-output mask.png
```

High-resolution variants:

```sh
./bin/sd-cli -M remove_bg -m ../models/matting/BiRefNet_HR.safetensors --matting-size 2048 -i input.png -o cutout.png
./bin/sd-cli -M remove_bg -m ../models/matting/BiRefNet_lite-2K.safetensors --matting-size 2560 --matting-height 1440 -i input.png -o cutout.png
```

Write the cut-out as PNG or WebP to keep its alpha channel.

## Options

| Option | DGL argument | Default | Meaning |
| --- | --- | --- | --- |
| `--matting-size` | `size` | `1024` | Inference width (and height unless set separately); rounded down to a multiple of 32. |
| `--matting-height` | `height` | `0` | Inference height; `0` uses `--matting-size`. |
| `--mask-output` | — | none | Also save the alpha mask as a grayscale image. |

Place the model on a specific device with `--backend`, for example
`--backend cpu` or `--backend matting=vulkan1`. Without it the best available
GPU is chosen. See the [backend guide](../guides/backend.md).

## Device memory

Weights plus compute buffer on Vulkan, at each variant's native resolution:

| Variant | Resolution | Weights | Compute buffer | Total |
| --- | --- | --- | --- | --- |
| BiRefNet, _dynamic | 1024 | 431 MB | 878 MB | ~1.3 GB |
| BiRefNet_lite | 1024 | 147 MB | 878 MB | ~1.0 GB |
| BiRefNet-matting | 1024 | 802 MB (stored as fp32) | 878 MB | ~1.7 GB |
| BiRefNet_HR, _HR-matting | 2048 | 431 MB | 3.2 GB | ~3.6 GB |
| BiRefNet_lite-2K | 2560x1440 | 147 MB | 2.9 GB | ~3.0 GB |

Memory grows with the number of input pixels.

## Speed

Per image on an RTX 5070 Ti Laptop GPU (Vulkan), model already loaded:

| Variant | Resolution | Time |
| --- | --- | --- |
| BiRefNet_lite | 1024 | 0.25 s |
| BiRefNet, -matting, _dynamic | 1024 | 0.54-0.57 s |
| BiRefNet_lite-2K | 2560x1440 | 0.9 s |
| BiRefNet_HR, _HR-matting | 2048 | 2.2 s |

A single `sd-cli -M remove_bg` run also loads the weights and compiles GPU
shaders on first use, which adds several seconds (about 5 s in total for
BiRefNet at 1024). Process many images in one DGL script to pay that once.

## Notes and limitations

- Inputs are resized to the inference size without preserving the aspect ratio,
  with the same bilinear filter as the reference (PIL); the mask is resized back
  to the original image size.
- Width and height must be multiples of 32; other values are rounded down.
- The deformable convolutions in the decoder use a custom operator with CPU and
  Vulkan kernels only. CUDA and Metal builds have no kernel for it yet and are
  untested; use a Vulkan build or `--backend cpu`.
- Alpha in the input image is ignored, and EXIF orientation is not applied.
