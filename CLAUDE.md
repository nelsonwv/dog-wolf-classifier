# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

This project uses the shared virtual environment from the deep learning codealong — not a local venv:

```
/Users/hyperwally/Documents/nodcoding_2026/codealongs/week9/deep_learning/.venv/bin/python
```

Python version: 3.12. Key dependencies: `tensorflow`, `keras`, `numpy`, `opencv-python`, `pillow`, `matplotlib`, `tensorboard`.

To launch Jupyter with the correct kernel, activate that venv first:
```bash
source /Users/hyperwally/Documents/nodcoding_2026/codealongs/week9/deep_learning/.venv/bin/activate
jupyter notebook cnn_dw.ipynb
```

To view training metrics:
```bash
source /Users/hyperwally/Documents/nodcoding_2026/codealongs/week9/deep_learning/.venv/bin/activate
tensorboard --logdir logs
```

## Project Overview

Binary CNN image classifier that distinguishes dogs from wolves.

- **Notebook**: `cnn_dw.ipynb` — full pipeline from data cleaning through training and evaluation
- **Saved model**: `dog_wolf_clf.keras` (~177MB)
- **Training logs**: `logs/train/` and `logs/validation/` (TensorBoard format)
- **Data**: `data/dog/` (578 images) and `data/wolf/` (462 images), 1040 total after cleaning

## Data Pipeline

Images are cleaned before loading: files must be `.jpg`, `.jpeg`, or `.png`, pass `imghdr` validation, and be at least 256×256 pixels. After cleaning, `tf.keras.utils.image_dataset_from_directory("data")` loads them with class names `['dog', 'wolf']` (alphabetical — 0=dog, 1=wolf).

Data is normalized to [0,1] via `data.map(lambda x, y: (x/255, y))`, then split 60/20/20 into train/val/test using `.take()` and `.skip()`.

## Model Architecture

Three Conv2D→MaxPooling2D blocks (16→32→64 filters, 3×3 kernels), followed by Flatten, Dense(256, relu), Dropout(0.5), Dense(1, sigmoid). Compiled with Adam and BinaryCrossentropy.

Trained for 20 epochs with a TensorBoard callback logging to `logs/`.

## Results

Test set (after 20 epochs): Precision ~0.907, Recall ~0.940, Accuracy ~0.932. Final validation accuracy ~0.964.
