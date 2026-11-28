# Decoder Attention, MaxProb Assembly, and Agreement-Gated TTA for Interactive 3D Biomedical Segmentation

**CVPR 2026 Workshop on Foundation Models for Medical Vision — Interactive Track**

Team: sjtu426439

Paper: [OpenReview](https://openreview.net/forum?id=jQfiR5mGHE)

## Method Overview

Our approach builds on [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) with three lightweight extensions:

### 1. Decoder Attention with LoRA
A lightweight decoder-side adapter for click-only (no bounding box) localization, inserted at the first decoder stage (24³ resolution). For each target, it converts the current target's clicks and the other targets' clicks into sparse tokens that interact with decoder features. Controlled ablations in the paper show that removing the other-target tokens preserves nearly all of the gain, so the improvement mainly comes from the current target's own click tokens.

- The pretrained nnInteractive backbone stays frozen; only the adapter and rank-4 LoRA on decoder stages 2–3 are trained (~2.7M parameters)
- Trained on 1,065 multi-object files from 29 datasets (`data/splits/v9_train.json`)
- Bypassed for bounding-box cases to avoid distribution shift
- ~32MB checkpoint, negligible inference overhead

### 2. MaxProb Assembly with Safety Net
Multi-object overlap conflicts are resolved by comparing per-object foreground probabilities (raw maxprob) rather than sequential overwriting (last-wins). A safety net guarantees every prompted object retains at least 5 voxels, preventing empty predictions.

### 3. Round-Aware Test-Time Augmentation
Flip-based TTA (axis 2) is applied **only at the final interaction round (R5)** to improve boundary precision without cascading errors to subsequent clicks. A Dice agreement threshold (>0.90) between original and augmented predictions gates whether TTA is actually used per-object.

## Results

All numbers below are from the paper.

### 176-case broad validation set
| Variant | DSC AUC | NSD AUC | Final DSC | vs baseline |
|---------|---------|---------|-----------|-------------|
| Baseline (last-wins) | 3.110 | 3.247 | 0.806 | — |
| + MaxProb | 3.151 | 3.279 | 0.814 | +0.041 |
| + Attention | 3.147 | 3.276 | 0.813 | +0.037 |
| **+ TTA (deployed)** | **3.147** | **3.276** | **0.814** | **+0.037** |

Decoder attention is bypassed for the 144 bounding-box cases in this set; its click-only effect is measured on the no-box set below.

### 90-case no-box set (click-only evaluation)
| Variant | DSC AUC | NSD AUC |
|---------|---------|---------|
| MaxProb | 2.640 | 3.165 |
| **+ Decoder attention** | **2.691** | **3.227** |

### Final leaderboard (organizer-provided)
| Method | DSC AUC | NSD AUC | Final DSC | Final NSD |
|--------|---------|---------|-----------|-----------|
| nnInteractive baseline | 3.296 | 3.449 | 0.854 | 0.902 |
| **Ours (sjtu426439)** | **3.300** | **3.454** | **0.856** | **0.904** |

## Repository Structure

```
.
├── docker/                  # Docker submission files
│   ├── predict.py           # Main inference script (maxprob + v9 + TTA)
│   ├── predict.sh           # Docker entrypoint
│   ├── attention_inference.py  # Decoder attention integration
│   ├── Dockerfile           # Docker build file
│   ├── build_docker.sh      # Build script
│   └── prepare_jit_model.py # JIT model tracing for faster loading
├── training/                # Training code
│   ├── trainer.py           # Main training loop
│   ├── bottleneck_attention.py  # Attention primitives + early 6³ variant
│   ├── decoder_attention.py     # V9 decoder-stage-1 (24³) attention (deployed)
│   ├── dataset.py           # Data loading and interaction simulation
│   ├── lora.py              # LoRA bypass utilities
│   └── ...
├── scripts/                 # Evaluation scripts
│   ├── eval_comprehensive.py    # Full 6-round evaluation with DSC + NSD
│   ├── eval_bottleneck_attn.py  # Attention module evaluation
│   └── build_v9_train_split.py  # Training data split generation
├── evaluation/              # Official evaluation code
│   ├── CVPR25_iter_eval.py  # Official iterative evaluation script
│   └── SurfaceDice.py       # Surface Dice computation
└── data/splits/             # Data split definitions
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.6
- [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) v1.1.x
- nnU-Net v2 (2.6.x)
- connected-components-3d
- scipy, pandas, scikit-image

## Docker Submission

**Prebuilt image (with trained weights):** [Hugging Face](https://huggingface.co/vv-lv/cvpr2026-fmv-interactive-sjtu426439) (mirror: [Google Drive](https://drive.google.com/drive/folders/1TEcBE359PwrWiwHO-Pfth4GLrlcoaDwl?usp=drive_link)) — load it with `docker load` to reproduce the official results directly, without building or retraining.

Build and export:
```bash
cd docker
bash build_docker.sh
docker save sjtu439426:latest | gzip > sjtu439426.tar.gz
```

Run (matches official evaluation command):
```bash
docker container run --gpus "device=0" -m 32G --name sjtu439426 --rm \
  -v $PWD/inputs/:/workspace/inputs/ \
  -v $PWD/outputs/:/workspace/outputs/ \
  sjtu439426:latest /bin/bash -c "sh predict.sh"
```

## Training

### Decoder Attention (v9)
The training split is provided in `data/splits/v9_train.json` (built by `scripts/build_v9_train_split.py`).

```bash
# Settings of the submitted checkpoint: 3 epochs (~29 h on one RTX 3090),
# constant LR 3e-4 for attention and 3e-5 for LoRA (lora_lr_scale 0.1)
python -m training.run_decoder_attn \
  --data_root /path/to/3D_train_npz_all \
  --train_json data/splits/v9_train.json \
  --epochs 3 --lr 3e-4 \
  --lora_rank 4 --num_layers 2 --use_voxel_gate \
  --assembly maxprob --gpu 0
```

### Evaluation
```bash
# Full 6-round evaluation with DSC + NSD
python scripts/eval_comprehensive.py \
  --gpu 0 \
  --val_json data/splits/expanded_eval_nolowlimb.json \
  --variants v9_tta_r5_ag90 \
  --compute_nsd
```

## Hardware

| Environment | GPU | torch | CUDA |
|-------------|-----|-------|------|
| Training | 2x RTX 3090 (24GB) | 2.6.0 | 11.8 |
| Docker | any GPU >= 16GB | 2.7.0 | 12.6 |
| Eval server | QUADRO RTX5000 (16GB) | — | 12.1 |

## Acknowledgments

- [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) by MIC-DKFZ (Apache-2.0 code, CC BY-NC-SA 4.0 weights)
- [CVPR 2026 FMV Workshop](https://www.codabench.org/competitions/5263/)

## License

Code: Apache-2.0
