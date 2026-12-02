# Configuration

Every experiment is one self-contained YAML file in `config/`, read with
[OmegaConf](https://omegaconf.readthedocs.io). There is no config inheritance and no
registry of sub-configs: what a file says is what runs.

```bash
python train.py    config/<train config>.yaml name=<run> [key=value ...]
python evaluate.py config/<eval config>.yaml  load=<model dir or run> [key=value ...]
```

## Sections

```yaml
# config/train_tokenizer_scannet_2view.yaml (shortened)
name: null           # run options (table below)
seed: 0
gpus: -1
...
trainer:             # arguments of lightning.pytorch.Trainer
  max_epochs: 200
  precision: bf16-mixed
data:                # instok3d.data.unified.UnifiedSceneDataModule
  batch_size: 16
  data_sources: [...]
  benchmark: {...}
backbone:            # instok3d.backbones.vggt_intr.VGGTIntrBackbone
  finetuned_weights_path: pretrained/backbones/vggt_intr_scannet_2view.safetensors
model:               # name: tokenizer | pixel_aligned | feature_lifting
  name: tokenizer
  use_instance_queries: true
solver:              # name: recon | semantic
  name: recon
  lr: 0.0001
```

The keys of a section are the constructor arguments of its class, which is named in the
comment above the section; where a section can build several classes, `name` selects one
(`instok3d/build.py`). An unknown key is an error.

| Section | Class |
|---|---|
| `data` | `UnifiedSceneDataModule`: `data_sources` (training / validation scenes) and / or `benchmark` (test set: `scannet_test`, `mipnerf360`) |
| `backbone` | `VGGTIntrBackbone` |
| `model` | `tokenizer`: `AnchorReconstructionModel`, `pixel_aligned`: `PixelAlignedReconstructionModel` (backbone fine-tuning), `feature_lifting`: `FeatureLiftingModel` |
| `solver` | `recon`: `ReconSolver` (Stage 1 and Stage 2), `semantic`: `SemanticSolver` (feature lifting) |
| `teacher` | `LSegTeacher` (feature lifting only) |
| `eval` | `unified_vis`, `benchmark_recon`, `semantic`, `export_gaussians` (evaluation configs only) |

`ReconSolver` follows the model: with `model.use_instance_queries: false` it trains the
anchor tokens with the rendering loss only (Stage 1); with `true` it adds the Hungarian
grouping loss weighted by `solver.seg_loss_weight` and reports mask AP during validation
(Stage 2).

## Command-line overrides

Any value can be overridden as `key=value` with a dotted key; list entries are addressed
by index.

```bash
python train.py config/train_recon_scannet_2view.yaml name=my_run \
    gpus=2 data.batch_size=4 solver.lr=1e-4 trainer.max_epochs=20 \
    data.data_sources.0.dataset_root=/data/scannetv2
```

Values are parsed as YAML (`true`, `null`, `1e-4`, `[256,256]`). The first component of a
key must be a section or option of the file; below it, new keys can be added, e.g.
`trainer.max_time=00:12:00:00` or `backbone.cache_dir=<dir>`.

## Training options

| Option | Effect |
|---|---|
| `name=<run>` | Run name; outputs go to `logs/<run>/` (`config.yaml` with the overrides applied, `checkpoints/`, logs). |
| `gpus=N` | Number of GPUs (a count; `-1` = all visible). Select devices with `CUDA_VISIBLE_DEVICES`. Several GPUs use DDP. |
| `debug=true` | Quick check: one training and one validation batch, no logging, no checkpoints. |
| `resume=true\|last\|best\|<path>\|false` | Resume the run `name` (default `true`: from `last.ckpt` if it exists; `init_from` is then ignored). |
| `init_from=<run dir \| model dir \| .ckpt \| .safetensors>` | Initialise the model weights. Group-head weights may be missing (Stage 1 -> Stage 2); anything else must match. |
| `logger=csv\|wandb` | `csv` writes `logs/<run>/csv_logs/`; `wandb` logs to Weights & Biases (`wandb.project`, `wandb.entity`; authenticate with `wandb login` or `WANDB_API_KEY`). |

Checkpoints are written to `logs/<run>/checkpoints/` as `last.ckpt` and
`best-epoch=<E>-score=<S>.ckpt`; the score is the `track_metric` of the solver.

Weights of frozen modules (the VGGT backbone, the LSeg teacher, the frozen tokenizer
inside the feature-lifting model) are not stored in checkpoints. They are re-loaded from
the paths in the config: `backbone.finetuned_weights_path`, `teacher.pretrained_path`,
`model.recon_model_path`.

## Evaluation options

An evaluation config holds the `data` and `eval` sections only. The `backbone`, `model`,
`solver` and `teacher` sections are read from `<load>/config.yaml`, so a model is always
evaluated with the architecture it was trained with; overrides apply to both.

```bash
python evaluate.py config/eval_scannet_2view.yaml load=pretrained/instok3d_scannet_2view
```

| Option | Effect |
|---|---|
| `load=<dir>` | Model directory (`config.yaml` + `model.safetensors`) or training run (`logs/<run>`). |
| `is_best=false` | For a training run: use `last.ckpt` instead of the best-score checkpoint. |
| `data_indices=0,8,16` / `0-39` / `null` | Evaluate a subset / all samples. |
| `eval.pose_align_steps=0` | Disable the test-time pose alignment of the target cameras. |
| `eval.save_images=false` | Metrics only. |
| `data.benchmark.crop_mode=dust3r` | Pre-processing of the ScanNet test frames (see docs/DATA.md). |
| `device=cuda:1` | Evaluation device. |
