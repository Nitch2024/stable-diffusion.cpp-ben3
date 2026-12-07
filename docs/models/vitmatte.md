# ViTMatte

[ViTMatte](https://github.com/hustvl/ViTMatte) refines an image trimap into a soft alpha matte. The trimap is a grayscale image at the same dimensions as the RGB input. Use black (0) for known background, white (255) for known foreground, and gray (128) for areas where ViTMatte should estimate alpha.

## Model files

| Component | Weights | CLI option | Requirement |
| --- | --- | --- | --- |
| ViTMatte-S | [Composition-1K](https://huggingface.co/hustvl/vitmatte-small-composition-1k), [Distinctions-646](https://huggingface.co/hustvl/vitmatte-small-distinctions-646) | `-m` | One checkpoint |
| ViTMatte-B | [Composition-1K](https://huggingface.co/hustvl/vitmatte-base-composition-1k), [Distinctions-646](https://huggingface.co/hustvl/vitmatte-base-distinctions-646) | `-m` | One checkpoint |
| Trimap | A grayscale PNG matching the input image | `--trimap` | Required |

Use the Transformers checkpoints from hustvl. The base Composition-1K checkpoint is a PyTorch ZIP file and the other checkpoints use SafeTensors. From the repository root, run `python GetModelWeight.py --model vitmatte-small-composition-1k` to put the weights in `models/matting`. The other download names are `vitmatte-small-distinctions-646`, `vitmatte-base-composition-1k`, and `vitmatte-base-distinctions-646`.

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Refine a trimap](../dgl/vitmatte/refine-trimap.dgl) | Write an RGBA cutout and a grayscale alpha mask. |

Set the paths in the script's `var` block and run from the build directory.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M dgl --script ..\docs\dgl\vitmatte\refine-trimap.dgl
```

**Linux/macOS**

```sh
./bin/sd-cli -M dgl --script ../docs/dgl/vitmatte/refine-trimap.dgl
```

`load_matting` selects ViTMatte from the checkpoint. Pass the grayscale image as `trimap` to `matting::predict`. The result is a one-channel U8 mask at the input image size.

### Legacy CLI

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M remove_bg -m ..\models\matting\ViTMatte-small-composition-1k.safetensors -i input.png --trimap trimap.png -o cutout.png --mask-output mask.png
```

**Linux/macOS**

```sh
./bin/sd-cli -M remove_bg -m ../models/matting/ViTMatte-small-composition-1k.safetensors -i input.png --trimap trimap.png -o cutout.png --mask-output mask.png
```

#### Automatically refine a BEN3 or BiRefNet mask

Pass the coarse model with `-m` and the ViTMatte checkpoint with `--matting-refiner`. The executable runs both models on the original image, builds the trimap in memory, and writes the refined alpha to `--mask-output` when supplied.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M remove_bg -m ..\models\matting\ben3.safetensors -i input.png --matting-refiner ..\models\matting\ViTMatte-small-composition-1k.safetensors --trimap-radius 8 -o cutout.png --mask-output mask.png
```

**Linux/macOS**

```sh
./bin/sd-cli -M remove_bg -m ../models/matting/ben3.safetensors -i input.png --matting-refiner ../models/matting/ViTMatte-small-composition-1k.safetensors --trimap-radius 8 -o cutout.png --mask-output mask.png
```

For DGL, load both models with `load_matting` and call `matting::predict(coarse, image, refiner = vitmatte, trimap_radius = 8)`.

## Options

`--trimap-radius` sets how far the automatic trimap's unknown band extends into the coarse foreground and background, in original image pixels. It accepts 0–256 and defaults to 8. Increase it to give ViTMatte more room around fine details. The coarse pass uses `--matting-size` and `--matting-height`. The refinement pass fits the image within 1024×1024.


`--matting-size` and `--matting-height` set the maximum inference width and height. Both default to 1024. ViTMatte preserves aspect ratio, downsizes only when needed, and pads to a multiple of 32 for inference. The output keeps the original resolution and the trimap's known foreground and background pixels.

## Notes and limitations

ViTMatte supports up to 1,048,576 pixels after padding. Reduce the inference dimensions if the image exceeds this limit or inference runs out of memory.
