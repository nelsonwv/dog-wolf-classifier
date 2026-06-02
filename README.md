# Woof or Wolf?

An AI-powered binary image classifier that distinguishes dogs from wolves, built as a proof-of-concept for wildlife monitoring tools that could support Scandinavian conservation efforts.

## The Problem

Sweden's wolf population was driven to extinction by the 1960s through centuries of hunting. A natural recolonization began in the early 1980s from a founding pair, and the population has grown to approximately 355 wolves in Sweden and 400 across Scandinavia as of the latest winter inventory (2024/2025), according to the [Scandinavian Wolf Research Project Skandulv](https://www.naturvardsverket.se/en/om-miljoarbetet/forskning/viltforskning/research-on-large-carnivores/skandulv-ecology-and-management-of-the-scandinavian-wolf/).

As wolves reclaim forested areas of south-central Sweden, conflicts with livestock farmers are increasing. Fast, accessible tools to identify wolf sightings from camera trap images can help conservationists monitor populations and help farmers take preventive action before losses occur.

## Tech Stack

- **Python 3.12**
- **TensorFlow 2.21** — model training and inference
- **Keras** — CNN architecture
- **Dash 4.2 / Plotly 6** — interactive web dashboard
- **Pillow** — image preprocessing

## Model Architecture

A custom CNN trained from scratch:

```
Input: 256×256 RGB image, normalised to [0, 1]

Conv2D(16, 3×3, relu) → MaxPooling2D
Conv2D(32, 3×3, relu) → MaxPooling2D
Conv2D(64, 3×3, relu) → MaxPooling2D
Flatten
Dense(256, relu)
Dropout(0.5)
Dense(1, sigmoid)
```

- **Loss:** Binary Cross-Entropy
- **Optimizer:** Adam
- **Epochs:** 20
- **Class mapping:** 0 = Dog, 1 = Wolf (alphabetical, set by TensorFlow)

## Dataset

~1,040 images scraped from Unsplash and Google Images:

| Class | Images |
|-------|--------|
| Dog   | 578    |
| Wolf  | 462    |

Images were cleaned to remove corrupted files, non-image formats, and anything smaller than 256×256 px. Split: 60% train / 20% validation / 20% test.

## Performance

Evaluated on the held-out 20% test set:

| Metric    | Score  |
|-----------|--------|
| Precision | 90.7%  |
| Recall    | 93.9%  |
| Accuracy  | 93.2%  |

The slight gap between precision and recall reflects the class imbalance in the training data.

## Running Locally

This project uses the virtual environment from the deep-learning codealong. Activate it before running:

```bash
source /path/to/.venv/bin/activate
```

Or run directly with the venv's Python:

```bash
cd dog_wolf_classifier
/path/to/.venv/bin/python app.py
```

Then open [http://127.0.0.1:8050](http://127.0.0.1:8050) in your browser.

**Dependencies** (install into your venv if needed):

```bash
uv add tensorflow dash plotly pillow numpy opencv-python
```

## App Structure

The dashboard has four tabs:

| Tab | Contents |
|-----|----------|
| **The Problem** | Conservation context, Skandulv citation, key statistics |
| **Try It** | Image upload → real-time classification with confidence score and probability chart |
| **Model Performance** | Precision / Recall / Accuracy cards, model architecture summary |
| **What's Next** | Known challenges and short / medium / long-term roadmap |

## Future Improvements

**Short term**
- Train on actual camera trap images (low light, motion blur, partial visibility)
- Expand dataset to 2,000+ images per class
- Add wolf-dog hybrid as a third class

**Medium term**
- Integrate with camera trap hardware for real-time classification
- SMS alert system to notify farmers when a wolf is detected near livestock
- Geographic tagging to plot sightings on a map over time

**Long term**
- Expand to classify multiple Scandinavian predators — lynx, bear, wolverine
- Publish model weights and dataset openly so other wildlife researchers can fine-tune for their own regions
- Transfer learning with ResNet or EfficientNet on a larger dataset
