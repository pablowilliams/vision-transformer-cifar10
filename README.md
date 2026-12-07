# Vision Transformer on CIFAR-10

**Dashboard:** https://pablowilliams.github.io/vision-transformer-cifar10/

A small ViT (Dosovitskiy et al. 2020) written from scratch in PyTorch. Each
32×32 image is cut into 4×4 patches, giving **64 patch tokens** plus a [CLS]
token. Attention is written out by hand (no `nn.MultiheadAttention`) so the
attention map can be read back and plotted.

```bash
python vit.py            # train 20 epochs (~25 min on an M2), test, write the figure
python vit.py --eval     # rebuild results.json and attention.png from vit.pt
```

## Model

1.81M parameters: patch embedding (linear, 48 → 192), learned position
embeddings, 6 transformer blocks (3 heads, MLP 384, pre-LayerNorm), a linear
head on [CLS]. Trained with AdamW (weight decay 0.05), a one-cycle schedule,
label smoothing 0.1, and random shift-crop and flip augmentation.

## Result (10,000 CIFAR-10 test images)

| | Test accuracy |
|---|---|
| Chance | 10.0% |
| After epoch 1 | 42.03% |
| After epoch 10 | 70.26% |
| **After epoch 20** | **79.53%** |

Accuracy was still rising at epoch 20 (79.25% → 79.37% → 79.53% over the last
three) and had not levelled off. ViTs have no built-in sense that nearby pixels
belong together, unlike a CNN, so on a small dataset like this they must learn
it from the data and need more training to get there.

## Attention map

`attention.png`: top row, the first 8 test images; bottom row, where [CLS] looks
in the last layer (mean of the 3 heads; orange = more attention). The model
gets 7 of the 8 right. On the cat, frogs and car it attends to the object
itself. The one miss is a plane, called a ship, where the attention falls in
the bottom corner and not on the aircraft.

## Scope

A single 20-epoch run with one seed, no hyperparameter search.

## Data

```bash
mkdir -p data/cifar && curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz | tar xz -C data/cifar
```

## Requirements

Python 3.12, torch 2.x, numpy, Pillow. Apple GPU (MPS) when present, CPU otherwise.
