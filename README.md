# SDAFRec

This repository contains the code for **SDAFRec: Spectral Denoising and Adaptive Modality Fusion for Sequential Recommendation**.

## Overview

SDAFRec is a multimodal sequential recommendation model designed to improve recommendation performance by combining collaborative signals, textual features, and visual features. The implementation provides the training, evaluation, logging, and analysis interfaces needed to reproduce the main experiments.

## Data

The dataset directory is intentionally left empty. The experiments use two types of public datasets:

- Amazon review datasets, including Baby, Beauty, Clothing, and Games: https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/
- MicroLens dataset: https://github.com/westlake-repl/MicroLens/

To run experiments, place each dataset under `dataset/<DatasetName>/` with the following files:

- `<DatasetName>.seq`
- `item_text_feat.npy`
- `item_image_feat.npy`

Example layout:

```text
dataset/
└── Baby/
    ├── Baby.seq
    ├── item_text_feat.npy
    └── item_image_feat.npy
```

## Logs

The `log/` directory stores training and evaluation logs. The current repository may contain logs for reference and reproducibility. If you want to reproduce the experiments from scratch, you can safely delete the contents of:

```text
E:\PythonProj\AAA-mypaper-proj\github\SDAFRec\log
```

New logs will be generated automatically when running the training script.

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train and evaluate SDAFRec:

```bash
python runSDAFRec.py --dataset Baby --device cuda:0
```

You can change the dataset name and device according to your environment:

```bash
python runSDAFRec.py --dataset Beauty --device cuda:0
python runSDAFRec.py --dataset Clothing --device cpu
```

## Output

By default, model checkpoints are saved under `save/`, and logs are saved under `log/<DatasetName>/`.
