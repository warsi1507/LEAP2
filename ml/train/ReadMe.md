# ML-Guided ASIC Technology Mapping – Training & Inference

This repository contains the complete training pipeline for functional encoder pre‑training, implementability classification, and delay prediction, as well as a standalone inference script.

## Folder Structure
```
ml/
├── data/
├── models
│   ├── __init__.py
│   ├── classifier.py
│   ├── delay_predictor.py
│   ├── encoder.py
│   └── weights/
├── train
│   ├── ReadMe.md
│   ├── train_classifier.py
│   ├── train_functional.py
│   └── train_predictor.py
└── utils
    ├── __init__.py
    ├── dataset.py
    ├── inference.py
    └── losses.py

```


## Requirements

- Python 3.8+
- PyTorch and torchvision
- numpy, scikit‑learn, matplotlib, tqdm

Make sure you activate the virtual environment in /LEAP2/ml
Steps to follow to set up the environment: 
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training Pipeline

Run the three steps **in order**. All scripts accept command‑line arguments (see `--help`).

Make sure you are in `/LEAP2`.

### 1. Pre‑train Functional Encoder (contrastive learning)

```bash
python -m ml.train.train_functional \
    --data_dir ./ml/data \
    --output_dir ./ml/models/weights \
    --epochs 20 \
    --batch_size 64 \
    --lr 1e-3
```

### 2. Train Implementability Classifier

```bash
python -m ml.train.train_classifier \
    --data_dir ./ml/data \
    --model_dir ./ml/models/weights \
    --epochs 10 \
    --batch_size 64 \
    --lr 1e-3 \
    --plot
```

### 3. Train Delay Predictor

```bash
python -m ml.train.train_predictor \
    --data_dir ./ml/data \
    --model_dir ./ml/models/weights \
    --epochs 20 \
    --batch_size 64 \
    --lr 1e-3 \
    --num_heads 2 \
    --plot
```

> **Note:** The delay predictor expects exactly **6 nodes (root + 5 leaves)** and **7 structural features per node**. If your data differs, adjust `delay_predictor.py` accordingly.

## Inference on a New `.pt` File

Use the standalone inference script located in `ml/utils/inference.py`. It loads all three trained models, runs the classifier with a configurable threshold (default `0.3`), and measures average inference time per cut.

```bash
python -m ml.utils.inference \
    --data_file ./ml/data/arbiter.pt \
    --model_dir ./ml/models/weights \
    --threshold 0.3 \
    --num_heads 2 \
    --max_samples 40000
```

**Output example:**
```
Total samples evaluated: 40000
Implementable predicted: 24758 (61.9%)
Non-implementable predicted: 15242
Avg time (implementable): 601.48 us
Avg time (non-implementable): 187.80 us
```

## Important Notes

- The classifier threshold is set to **0.3** by default (as requested). You can change it with `--threshold`.
- The `--num_heads` argument for inference must match the value used during delay predictor training (default 2).
- All training scripts automatically use GPU if available, otherwise fall back to CPU.
- The `--plot` flag saves training curves as PNG files inside the weights directory.

## Full Command Reference

| Script | Key arguments |
|--------|----------------|
| `train_functional.py` | `--data_dir`, `--output_dir`, `--epochs`, `--batch_size`, `--lr` |
| `train_classifier.py` | `--data_dir`, `--model_dir`, `--epochs`, `--batch_size`, `--lr`, `--plot` |
| `train_predictor.py`  | `--data_dir`, `--model_dir`, `--epochs`, `--batch_size`, `--lr`, `--num_heads`, `--plot` |
| `inference.py`        | `--data_file`, `--model_dir`, `--threshold`, `--num_heads`, `--max_samples` |

Run any script with `--help` to see all options.