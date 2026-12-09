# CSN-TAD Code and Data

This repository contains the code and processed datasets for context-supported traffic anomaly detection.

## Structure

- `train.py`: training and evaluation entry point.
- `algorithm/context_support_dataset.py`: context summary and memory-bank construction.
- `algorithm/context_diffusion/`: support-guided diffusion model components.
- `data/dataset/`: processed traffic datasets.
- `utils/`: utility functions for logging, paths, and diffusion tensor indexing.

## Environment

The code requires Python 3.9 or later and the following packages:

```bash
pip install -r requirements.txt
```

`easydict` is optional. The training script includes a fallback configuration dictionary when it is unavailable.

## Run

Train on the default Manhattan dataset:

```bash
python train.py --data manhattan
```

Evaluate from a checkpoint:

```bash
python train.py --data manhattan --eval_only true --eval_ckpt path/to/checkpoint.pt
```

Supported dataset names are `manhattan`, `nyc`, and `chicago`.

Outputs are written under `output/model/`, `output/log/`, and `output/forecast/`.
