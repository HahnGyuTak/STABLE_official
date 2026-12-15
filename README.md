# STABLE

Training-free attribute binding for vision-language models, with offline calibration and single-pass evaluation.

## Installation

Use **Python 3.10** and a **CUDA GPU**. Run the commands below from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.0.0 torchvision==0.15.1 \
  --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt

python -c 'import stanza; stanza.download("en", processors="tokenize,pos,lemma,depparse,ner")'
```

Model checkpoints download automatically from Hugging Face on first use. Stanza uses its default resource directory.

## Data

**ColorSwap** downloads automatically from Hugging Face and reuses its cache. Accept the access conditions on the [dataset page](https://huggingface.co/datasets/stanfordnlp/colorswap), then log in:

```bash
python -c 'from huggingface_hub import login; login()'
```

For **ARO, SugarCrepe, and Winoground**, download the data yourself, fill in `dataset_path` and `image_root` in the corresponding JSON under `configs/benchmarks/`, then run. Relative paths are resolved from the repository root.

For ARO and SugarCrepe, provide the held-out IDs file specified by `heldout_ids` in the corresponding benchmark config before running calibration or evaluation.

## Run ColorSwap

Choose a model, then run calibration followed by evaluation with the same model.

```bash
MODEL=qwen2_vl_7b  # or llava1_5_7b
```

### 1. Calibration

Uses the ColorSwap **training split**. No baseline results are required.

```bash
CUDA_VISIBLE_DEVICES=0 python calibrate.py \
  --model "$MODEL" \
  --benchmark colorswap \
  --device cuda:0
```

### 2. Evaluation

Uses the ColorSwap **test split**. Pass the `.pt` file from calibration.

```bash
# qwen2_vl_7b
DIRECTION=artifacts/calibration/qwen2_vl_7b/colorswap/colorswap_image_only_L19.pt
# For llava1_5_7b instead:
# DIRECTION=artifacts/calibration/llava1_5_7b/colorswap/colorswap_image_only_L17.pt

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --model "$MODEL" \
  --benchmark colorswap \
  --direction "$DIRECTION" \
  --device cuda:0
```

### Useful options

- `CUDA_VISIBLE_DEVICES=1`: select physical GPU 1; keep `--device cuda:0` inside that process.
- `--max-samples 2`: add to `evaluate.py` for a quick smoke test.
- `--output-root /path/to/new_run`: use a different location for a new run. Existing run directories are not overwritten.
- `--checkpoint /path/to/checkpoint`: optionally use a local copy of the same supported model; use the same argument for calibration and evaluation.
