# Technical Documentation

## Architecture Overview
- Core modules in `src/llm_finetune/` encapsulate configuration, data preparation, model construction, tokenization, and metrics.
- Executable scripts in `src/scripts/` orchestrate training, inference, and evaluation.
- YAML-driven configuration in `src/config/` defines all hyperparameters and datasets.

## Configurations
- `training.yaml` controls: model, epochs, batch size, learning rate, gradient accumulation, LoRA params, max sequence length, precision, warmup, clipping, output directories, and W&B.
- `datasets.yaml` lists dataset sources (name + optional config). A small sample per dataset is used via `max_samples_per_dataset` for balanced multi-source training.

## Data Flow
1. Load multiple public datasets via Hugging Face Datasets and select up to `max_samples_per_dataset` examples.
2. Extract textual fields with a robust heuristic (`extract_text`) to normalize heterogeneous schemas.
3. Split combined data into train/validation.
4. Tokenize with padding/truncation to `max_seq_length`, label equals input ids for causal LM.

## Model & Training
- Base model: `EleutherAI/gpt-neo-125M` (configurable).
- Tokenizer pads to EOS when no pad token exists.
- LoRA adapters applied using PEFT with configurable rank/alpha/dropout and target modules.
- Optimizer: AdamW; learning rate warmup then linear decay.
- Gradient accumulation and gradient clipping to stabilize training.
- Mixed precision controlled by `precision` (float16 or float32 depending on hardware).
- Validation computes token-level loss, perplexity, bits-per-token, and length-bucketed PPL.
- Checkpointing: saves best and final models under `checkpoints/`.

## Experiment Tracking (W&B)
- If `WANDB_API_KEY` is set, enables online logging.
- `project` and `entity` come from `training.yaml`.
- Logs training/validation metrics, learning rates, and sample generations.

## Inference & Evaluation
- Inference loads `checkpoints/final` (or a provided path) and generates from a prompt.
- Evaluation reads a text file (one sample per line), computes average loss, perplexity, and bits-per-token.
- `src/scripts/evaluate.py` adjusts `sys.path` so imports work when run directly without packaging.

## Reproducibility & Determinism
- All run-critical parameters live in YAML.
- Seeds are applied across `random`, `numpy`, and `torch` where applicable.
- No secrets checked into git; `WANDB_API_KEY` and any `HF_TOKEN` are read from environment.

## Folder Structure
- `src/config/`: YAML configs for training and datasets.
- `src/llm_finetune/`: Core reusable modules.
- `src/scripts/`: CLI entry points for train, inference, and evaluation.
- `checkpoints/`: Model outputs (git-ignored).
- `artifacts/`: Optional logs and run outputs (git-ignored).
- `benchmark_outputs/`: Inference benchmarking results (git-ignored).
- `data/`: Optional local datasets or prepared files.

## Known Constraints
- Some listed datasets can be large; control sample sizes via `max_samples_per_dataset`.
- GPU recommended; CPU can work for smoke tests with reduced samples and sequence lengths.
- On Windows, ensure Visual C++ build tools and compatible CUDA drivers (if using GPU).

## Extending
- Swap model by editing `training.yaml` (`model` field).
- Modify LoRA target modules to fit new architectures.
- Add datasets in `datasets.yaml`; extend `extract_text` if schemas differ.
- Add unit tests and CI as needed; current repo focuses on reproducibility and scripts.
