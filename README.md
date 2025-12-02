# LLM LoRA Fine-Tuning

## Overview
This repository provides a reproducible pipeline for fine tuning a causal language model (EleutherAI/gpt-neo-125M) across multiple heterogeneous datasets using LoRA parameter efficient adaptation.

## Folder Structure
- src/config: YAML configuration for datasets and training
- src/llm_finetune: Core library modules
- src/scripts: Executable entry points
- checkpoints: Saved model checkpoints
- artifacts: Optional experiment outputs
- data: Optional local data storage

## Quick Start (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How To Run
- Setup environment variables (optional):
	- `WANDB_API_KEY` enables Weights & Biases logging
	- `HF_TOKEN` if accessing private Hugging Face models

```powershell
$env:WANDB_API_KEY = "<your_wandb_api_key>"
$env:HF_TOKEN = "<your_hf_token>"
```

- Train (uses YAML in `src/config/`):
```powershell
python .\src\scripts\train.py
```

- Inference (explicit path and prompt):
```powershell
python .\src\scripts\inference.py .\checkpoints\final "Once upon a time"
```

- Inference (no args: uses `output_dir/final` and first sample prompt from YAML):
```powershell
python .\src\scripts\inference.py
```

- Evaluate (file with one sample per line):
```powershell
python .\src\scripts\evaluate.py .\checkpoints\final .\samples.txt
```

- Tips:
	- CPU-only: set `precision: float32` in `src/config/training.yaml`
	- OOM: reduce `batch_size` and/or `max_seq_length`; lower `max_samples_per_dataset`
	- Switch model quickly by editing `model` in `src/config/training.yaml`

## Configuration
Edit `src/config/training.yaml` and `src/config/datasets.yaml` to modify hyperparameters and dataset sources.

## Training
```bash
python src/scripts/train.py
```
Outputs best and final checkpoints in `checkpoints`.

## Inference
```bash
python src/scripts/inference.py checkpoints/final "Once upon a time"
```

## Evaluation
Prepare a text file with one sample per line then:
```bash
python src/scripts/evaluate.py checkpoints/final samples.txt
```

## Reproducibility
All parameters are defined in YAML. No code modifications required for standard runs. Set environment variables `WANDB_API_KEY` for logging and `HF_TOKEN` if private models are used.

## Packaging
No packaging or `setup.py` is included per request. Run scripts directly as shown below.

## Requirements
See `requirements.txt` for pinned library versions.

## License
Define and add a license file if needed.
