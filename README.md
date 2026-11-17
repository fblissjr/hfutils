Last updated: 2026-11-17

# hfutils

Local model file toolkit for safetensors and GGUF files, with CivitAI downloads, ComfyUI layout conversion, and LoRA key-scheme conversion.


## Install

```
uv add hfutils          # default: no torch dependency
uv add 'hfutils[ml]'    # add torch for tensor-level Python usage
```

## Commands

```
hfutils --version
hfutils inspect <path>                   # file, component dir, or diffusers pipeline
hfutils inspect <path> --recursive       # walk a directory tree for model dirs
hfutils inspect <path> --detail          # include full tensor list

hfutils comfy <src> [parts...]           # convert into ComfyUI folders
hfutils single <src> [parts...] -o <out> # merge into single .safetensors file(s)
hfutils config set comfyui_root <dir>    # remember your ComfyUI models folder

hfutils lora convert <lora.safetensors>  # rename LoRA keys for a target loader
hfutils lora fuse <lora> <base> -o <out> # bake a LoRA into a base checkpoint
hfutils lora schemes                     # list known LoRA conversion schemes

hfutils civitai search|info|dl           # CivitAI sub-app (unchanged)
```

### CivitAI

`civitai info` and `civitai dl` take a model ID, a civitai.com/.red URL, or an
[AIR](https://developer.civitai.com/site/guide/air)
(`urn:air:<eco>:<type>:civitai:<model>[@<version>][+<fileId>]`; `+<fileId>`
pins one file of the version instead of its primary file).

The API key comes only from the `CIVITAI_API_KEY` environment variable and is
sent as `Authorization: Bearer`, only over https to the CivitAI host itself
(never to a redirect target or another host a download URL names). Without it,
public models still download; models whose creator requires login fail with an
error naming the variable.

`civitai dl` safety checks:

- Refuses a file CivitAI's malware or pickle scan marked `Danger`. A scan that is
  pending, errored, or missing, or a pickle-format file (`.ckpt`, `.pt`, ...),
  prints a warning and the confirm prompt defaults to No.
- Verifies every download (including an already-complete file) against the
  SHA256 CivitAI publishes. On a mismatch the file is renamed to
  `<name>.sha256-mismatch` so ComfyUI won't load it, and the command fails.
- Uses only the last path component of the uploader-supplied file name, so a
  download can't land outside `--output`.
- Refuses an HTML response (a login page) and an https-to-http redirect.

## `lora convert` examples

Some trainers emit LoRA keys in a naming scheme the target loader silently
rejects (every key logs "lora key not loaded" and the LoRA does nothing). The
fix is a pure key rename -- tensor data is copied verbatim.

```
# fal.ai Krea-2 LoRA -> ComfyUI default loader (auto-detected scheme)
hfutils lora convert <lora.safetensors>
# -> <lora>_comfy.safetensors next to the input

# Pick the output path and re-read it to confirm the rename
hfutils lora convert <lora.safetensors> -o <out.safetensors> --verify

# Force a named scheme on a file that doesn't auto-detect
hfutils lora convert <lora.safetensors> --scheme krea2 --force

# Preview the plan, write nothing
hfutils lora convert <lora.safetensors> --dry-run
```

Output matches the diffusers-style naming the official Krea-2 LoRAs ship with,
so ComfyUI loads it through its dedicated Krea-2 remap with zero unmatched keys.

## `lora fuse` examples

Bake a LoRA into the full-precision base so you can quantize the result and run
with zero LoRA runtime cost (no per-inference patch). Requires the `[ml]` extra
(torch). Fuse into the **bf16** base, then quantize the output.

```
# Bake at full strength
hfutils lora fuse <lora.safetensors> <base_bf16.safetensors> -o <fused.safetensors>

# Partial strength (LoRAs trained hot often look best fused at 0.6-0.8)
hfutils lora fuse <lora> <base_bf16> -o <fused> --strength 0.7
```

Accepts the LoRA in either source or converted naming. Streams the base
tensor-by-tensor, so a 26 GB checkpoint fuses in seconds with a few MB of RAM.

## `comfy` / `single` examples

Set your ComfyUI models folder once (or pass `--root`, or export `COMFYUI_MODELS`):

```
hfutils config set comfyui_root <comfyui_models>
```

```
# Everything: transformer + vae + text encoder(s)
hfutils comfy <pipeline_dir>

# Just some parts (aliases: dit/unet=transformer, te=text_encoder, te2, te3)
hfutils comfy <pipeline_dir> dit vae
hfutils comfy <pipeline_dir> --skip te

# Single file or component dir (type guessed from the name, or give --type)
hfutils comfy <model.safetensors> --type diffusion_model --name <name>

# Preview / verify / force
hfutils comfy <pipeline_dir> --dry-run
hfutils comfy <pipeline_dir> --verify
hfutils comfy <pipeline_dir> --force

# One merged file or a directory of merged files, no ComfyUI folders
hfutils single <sharded_dir> -o <output.safetensors>
hfutils single <pipeline_dir> dit -o <output.safetensors>
hfutils single <pipeline_dir> -o <output_dir>
```

`hfutils convert <src> --to comfyui|single ...` still works but is deprecated.

## Source shapes

`hfutils` auto-detects the source layout:

- **Diffusers pipeline** (`PipelineSource`) — directory with `model_index.json`. Components (`transformer`, `vae`, `text_encoder[_N]`) are discovered from the subfolders.
- **Component directory** (`ComponentSource`) — sharded (`*.safetensors.index.json`) or single-file. With `comfy`, the destination type is guessed from the name or set with `--type <target>`.
- **Single `.safetensors` file** (`SafetensorsFileSource`) — e.g. fused quantized checkpoints.
- **GGUF file** (`GgufFileSource`) — recognized for inspection; shows rope parameters, token ids, and chat template.
- **Pytorch directory** (`PytorchDirSource`) — legacy `.bin` / `.pt` / `.pth`. Recognized and reported; not convertible today.

## Incomplete or missing sources

`comfy`/`single` refuse to write a component that's missing shards, corrupt, or absent
entirely (e.g. an interrupted download) -- writing anyway would silently produce
a truncated or partial output with no error. `--dry-run` surfaces these problems
without writing anything; pass `--force` to write regardless (still prints a
warning per broken/missing component). `--verify` re-reads whatever was written
and confirms it matches the plan tensor-for-tensor, but note that only tells you
the output matches what was actually written -- it can't tell you the source was
complete, so a `--verify` pass after `--force` still carries a caveat about the
source problem it was forced past.

## Memory

`single` (and merging inside `comfy`) stream tensor bytes straight from each shard into the output. Peak Python allocation is under 10 MiB regardless of model size; a 23 GB sharded transformer merges with ~40 MB RSS at ~4 GB/s.

## Library usage

```python
from pathlib import Path

from hfutils import (
    ComponentSource, PipelineSource,
    DetectLevel, detect_source,
    NullObserver, PlanRunner, RichObserver,
    plan_comfyui, plan_single,
    stream_merge, verify_output,
)

# Classify + dispatch
src = detect_source(Path("/path/to/pipeline"))
match src:
    case PipelineSource(components=c):
        ...
    case ComponentSource(shards=s):
        ...

# Plan and run with the CLI's progress rendering
plan = plan_comfyui(src, Path("/comfy/models"), name="MyModel")
PlanRunner(RichObserver()).run(plan)

# Or run silently with a custom Observer
class MyObserver:
    def on_plan_start(self, plan): ...
    def on_op_start(self, op, total): ...
    # ...etc, see hfutils.Observer

PlanRunner(MyObserver()).run(plan)
```

All error types inherit from `hfutils.HfutilsError`, so library consumers can `except HfutilsError` broadly or pick a specific subtype.
