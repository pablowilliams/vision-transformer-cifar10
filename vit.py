"""A small Vision Transformer (Dosovitskiy et al. 2020) on CIFAR-10, from scratch.

Each 32x32 image is cut into 4x4 patches: 64 'patch words' plus a [CLS] token.
Attention is written out by hand so the attention map can be plotted.

    python vit.py              # train (~25 min on an M2), test, write attention figure
    python vit.py --eval       # rebuild results.json and the figure from vit.pt
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "cifar" / "cifar-10-batches-py"
CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def load(split: str):
    files = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    xs, ys = [], []
    for f in files:
        with open(DATA / f, "rb") as fh:
            d = pickle.load(fh, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32)); ys += d[b"labels"]
    return torch.from_numpy(np.concatenate(xs)), torch.tensor(ys)


def normalise(x_uint8: torch.Tensor) -> torch.Tensor:
    return (x_uint8.float() / 255 - MEAN.to(x_uint8.device)) / STD.to(x_uint8.device)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random 4-pixel shift crop and horizontal flip, done on the batch."""
    n = len(x)
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, 2)
    x = x[:, :, i:i + 32, j:j + 32]
    flip = torch.rand(n, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(-1), x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads, self.qkv, self.proj = heads, nn.Linear(dim, dim * 3), nn.Linear(dim, dim)
        self.last_attn = None

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) / (d // self.heads) ** 0.5   # softmax(QK^T / sqrt(d)) V
        attn = attn.softmax(-1)
        self.last_attn = attn.detach()
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp: int, drop: float) -> None:
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Dropout(drop), nn.Linear(mlp, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    def __init__(self, patch=4, dim=192, depth=6, heads=3, mlp=384, drop=0.1, classes=10):
        super().__init__()
        self.patch = patch
        n = (32 // patch) ** 2                                   # N = HW / P^2 = 64
        self.embed = nn.Linear(3 * patch * patch, dim)           # linear projection of flat patches
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp, drop) for _ in range(depth))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, classes)

    def forward(self, x):
        p = self.patch
        patches = x.unfold(2, p, p).unfold(3, p, p)              # B,3,8,8,p,p
        tokens = patches.permute(0, 2, 3, 1, 4, 5).flatten(3).flatten(1, 2)  # B,64,3*p*p
        z = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(tokens)], 1) + self.pos
        for blk in self.blocks:
            z = blk(z)
        return self.head(self.norm(z[:, 0]))                     # y = MLP(z_L^0)


@torch.no_grad()
def accuracy(model, x, y, dev, bs=500):
    model.eval()
    return sum((model(normalise(x[i:i + bs].to(dev))).argmax(1).cpu() == y[i:i + bs]).sum().item()
               for i in range(0, len(x), bs)) / len(x)


@torch.no_grad()
def attention_figure(model, x, y, dev, path, n=8):
    """Top row: test images. Bottom row: where [CLS] looks in the last layer (bright = more)."""
    model.eval()
    imgs = x[:n].to(dev)
    preds = model(normalise(imgs)).argmax(1).cpu()
    a = model.blocks[-1].attn.last_attn.mean(1)[:, 0, 1:]      # CLS -> patches, mean over heads
    side = int(a.shape[-1] ** 0.5)
    a = a.reshape(n, 1, side, side)
    a = F.interpolate(a, size=32, mode="bilinear", align_corners=False).cpu()
    a = (a - a.amin((2, 3), keepdim=True)) / (a.amax((2, 3), keepdim=True) - a.amin((2, 3), keepdim=True) + 1e-8)
    top = imgs.cpu().permute(0, 2, 3, 1).numpy()
    heat = torch.stack([a[:, 0] * 255, a[:, 0] * 80, (1 - a[:, 0]) * 120], -1).numpy()
    bottom = (0.45 * top + 0.55 * heat).clip(0, 255)
    grid = np.concatenate([np.concatenate(list(top), 1), np.concatenate(list(bottom), 1)], 0).astype(np.uint8)
    Image.fromarray(grid).resize((n * 32 * 4, 2 * 32 * 4), Image.NEAREST).save(path)
    return [(CLASSES[int(t)], CLASSES[int(p)]) for t, p in zip(y[:n], preds)]


def main(epochs: int = 20) -> None:
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    xtr, ytr = load("train"); xte, yte = load("test")
    model = ViT().to(dev)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; chance accuracy = 0.100")
    steps = epochs * ((len(xtr) + 127) // 128)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    history = []
    for ep in range(epochs):
        model.train(); start = time.time()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            xb = normalise(augment(xtr[idx].to(dev).float()))
            loss = F.cross_entropy(model(xb), ytr[idx].to(dev), label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        acc = accuracy(model, xte, yte, dev)
        history.append(acc)
        print(f"epoch {ep + 1}/{epochs}  loss {loss.item():.3f}  test acc {acc:.4f}  {time.time() - start:.0f}s", flush=True)
    torch.save(model.state_dict(), HERE / "vit.pt")
    report(model, xte, yte, dev, epochs, history)


def report(model, xte, yte, dev, epochs, history) -> None:
    acc = accuracy(model, xte, yte, dev)
    pairs = attention_figure(model, xte, yte, dev, HERE / "attention.png")
    result = {"test_accuracy": acc, "chance": 0.1, "epochs": epochs, "history": history,
              "attention_examples_true_vs_pred": pairs}
    (HERE / "results.json").write_text(json.dumps(result, indent=2))
    print(f"test accuracy {acc:.4f}; wrote attention.png, results.json")


def evaluate_saved() -> None:
    """Rebuild results and the figure from vit.pt; history is read back from train.log."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = ViT().to(dev)
    model.load_state_dict(torch.load(HERE / "vit.pt", map_location=dev))
    xte, yte = load("test")
    log = (HERE / "train.log").read_text().splitlines()
    history = [float(l.split("test acc ")[1].split()[0]) for l in log if "test acc" in l]
    report(model, xte, yte, dev, len(history), history)


if __name__ == "__main__":
    import sys
    evaluate_saved() if "--eval" in sys.argv else main()
