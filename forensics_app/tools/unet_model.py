"""Set 11.1: a small U-Net for multi-class food segmentation on the Tray Food Segmentation dataset.

Kept apart from the Tkinter tool so that importing the app does not import PyTorch, and so that the
Set 11 notebook (and the command line) can train with exactly the model the app loads:

    python -m forensics_app.tools.unet_model --data datasets/TrayDataset --epochs 30

The checkpoint is a dict: ``state_dict`` plus a ``passport`` (classes, input size, training history and
test metrics), saved to models/set11_models/tray_unet.pt by default.
"""

from __future__ import annotations

import argparse
import copy
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "set11_models"
DEFAULT_MODEL = MODELS_DIR / "tray_unet.pt"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "datasets" / "TrayDataset"

# Same order as TrayDataset/classes.csv: the mask value of a pixel is its index here
CLASS_NAMES = ['background', 'tray', 'cutlery', 'form', 'straw', 'meatball', 'beef', 'roastlamb',
               'beeftomatocasserole', 'ham', 'bean', 'cucumber', 'leaf', 'tomato', 'boiledrice',
               'beefmexicanmeatballs', 'spinachandpumpkinrisotto', 'bakedfish', 'gravy', 'zucchini',
               'carrot', 'broccoli', 'pumpkin', 'celery', 'sandwich', 'sidesalad', 'tartaresauce',
               'jacketpotato', 'creamedpotato', 'bread', 'margarine', 'soup', 'apple', 'cannedfruit',
               'milk', 'vanillayogurt', 'jelly', 'custard', 'lemonsponge', 'juice', 'applejuice',
               'orangejuice', 'water']
FIRST_FOOD = 5            # classes 0-4 (background, tray, cutlery, form, straw) are not food
INPUT_SIZE = (256, 416)   # (H, W): the dataset's own size; both divisible by 8 for three poolings
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------- model

def conv_block(in_ch, out_ch):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Encoder (3 poolings) + bottleneck + decoder with skip connections; one logit per class and pixel."""

    def __init__(self, in_ch=3, num_classes=len(CLASS_NAMES), base=32):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.enc1, self.enc2, self.enc3 = conv_block(in_ch, c1), conv_block(c1, c2), conv_block(c2, c3)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(c3, c4)
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), conv_block(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), conv_block(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), conv_block(c1 * 2, c1)
        self.head = nn.Conv2d(c1, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


# ---------------------------------------------------------------- data

def read_mask(path):
    """Class index per pixel; some masks are saved as RGB with three identical channels."""
    mask = np.array(Image.open(path))
    return mask[..., 0] if mask.ndim == 3 else mask


def mask_path_for(image_path):
    """TrayDataset layout: .../XTrain/x.jpg has its mask in .../yTrain/x.png (same for XTest/yTest)."""
    image_path = Path(image_path)
    folder = image_path.parent
    if not folder.name.startswith("X"):
        return None
    candidate = folder.parent / ("y" + folder.name[1:]) / f"{image_path.stem}.png"
    return candidate if candidate.exists() else None


def list_pairs(image_dir, mask_dir):
    masks = {p.stem: p for p in Path(mask_dir).iterdir() if p.suffix.lower() in IMG_EXT}
    return [(p, masks[p.stem]) for p in sorted(Path(image_dir).iterdir())
            if p.suffix.lower() in IMG_EXT and p.stem in masks]


def to_input(image, size=INPUT_SIZE):
    """PIL image -> (H, W, 3) uint8 at the network size (bilinear)."""
    return np.array(image.convert("RGB").resize((size[1], size[0]), Image.BILINEAR))


def resize_mask(mask, size):
    """NEAREST is essential for masks: interpolation must not invent new class values."""
    return np.array(Image.fromarray(mask.astype(np.uint8)).resize((size[1], size[0]), Image.NEAREST))


def load_pairs(pairs, size=INPUT_SIZE):
    X = np.zeros((len(pairs), *size, 3), dtype=np.uint8)
    Y = np.zeros((len(pairs), *size), dtype=np.uint8)
    for i, (image_path, mask_path) in enumerate(pairs):
        X[i] = to_input(Image.open(image_path), size)
        Y[i] = resize_mask(read_mask(mask_path), size)
    return X, Y


class TrayDataset(torch.utils.data.Dataset):
    """In-memory arrays; random horizontal/vertical flips applied to image and mask together."""

    def __init__(self, X, Y, augment=False):
        self.X, self.Y, self.augment = X, Y, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(self.Y[i]).long()
        if self.augment:
            if random.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if random.random() < 0.5:
                x, y = x.flip(-2), y.flip(-2)
        return x, y


# ---------------------------------------------------------------- metrics and loss

def dice_per_class(pred, target, num_classes=len(CLASS_NAMES)):
    """Hard Dice of every class for one image (integer label maps, numpy or torch).
    NaN for a class absent from both prediction and ground truth, so it does not count in the mean."""
    pred, target = np.asarray(pred), np.asarray(target)
    dice = np.full(num_classes, np.nan)
    for c in range(num_classes):
        p, g = pred == c, target == c
        total = p.sum() + g.sum()
        if total:
            dice[c] = 2 * np.logical_and(p, g).sum() / total
    return dice


def binary_dice(pred, target):
    """Dice of two boolean masks; 1.0 when both are empty."""
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    total = pred.sum() + target.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(pred, target).sum() / total)


def food_dice(pred, target):
    """Dice of the 'any food' region (class >= FIRST_FOOD), the binary task of the course notebook."""
    return binary_dice(np.asarray(pred) >= FIRST_FOOD, np.asarray(target) >= FIRST_FOOD)


def loss_fn(logits, target):
    """Cross-entropy + (1 - soft Dice) averaged over the classes present in the batch."""
    ce = F.cross_entropy(logits, target)
    probs = logits.softmax(dim=1)
    one_hot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    inter = (probs * one_hot).sum(dim=(0, 2, 3))
    total = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    present = one_hot.sum(dim=(0, 2, 3)) > 0
    soft_dice = ((2 * inter + 1e-6) / (total + 1e-6))[present].mean()
    return ce + (1 - soft_dice)


@torch.no_grad()
def predict_batch(model, x):
    model.eval()
    return model(x).argmax(dim=1)


@torch.no_grad()
def evaluate(model, X, Y, device, batch=8):
    """Mean Dice (over classes present per image), food Dice and pixel accuracy, plus per-class Dice."""
    num_classes = model.head.out_channels
    per_image, foods, accs, per_class = [], [], [], []
    for start in range(0, len(X), batch):
        x = torch.from_numpy(X[start:start + batch]).permute(0, 3, 1, 2).float().div(255).to(device)
        pred = predict_batch(model, x).cpu().numpy()
        for p, g in zip(pred, Y[start:start + batch]):
            d = dice_per_class(p, g, num_classes)
            per_class.append(d)
            per_image.append(np.nanmean(d))
            foods.append(food_dice(p, g))
            accs.append((p == g).mean())
    with warnings.catch_warnings():   # classes absent from every image stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        class_dice = np.nanmean(np.array(per_class), axis=0) if per_class else np.full(num_classes, np.nan)
    return {"mean_dice": float(np.mean(per_image)), "food_dice": float(np.mean(foods)),
            "pixel_accuracy": float(np.mean(accs)), "per_class_dice": class_dice}


# ---------------------------------------------------------------- training

def train(data_dir=DEFAULT_DATA, out_path=DEFAULT_MODEL, epochs=30, batch=8, lr=1e-3, base=32,
          size=INPUT_SIZE, val_fraction=0.15, seed=42, device=None, limit=None, log=print):
    """Train on XTrain/yTrain (minus a validation split), keep the best validation epoch, test on XTest/yTest,
    save the checkpoint and return it."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = device or pick_device()
    data_dir = Path(data_dir)
    train_pairs = list_pairs(data_dir / "XTrain", data_dir / "yTrain")[:limit]
    test_pairs = list_pairs(data_dir / "XTest", data_dir / "yTest")
    if not train_pairs:
        raise FileNotFoundError(f"No XTrain/yTrain image pairs in {data_dir}")

    t0 = time.time()
    X_all, Y_all = load_pairs(train_pairs, size)
    X_test, Y_test = load_pairs(test_pairs, size)
    idx = np.random.permutation(len(X_all))
    n_val = max(1, int(val_fraction * len(idx)))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    log(f"Loaded {len(X_all)} train+val and {len(X_test)} test images in {time.time() - t0:.0f}s "
        f"| train {len(train_idx)} | val {n_val} | device {device}")

    loader = torch.utils.data.DataLoader(TrayDataset(X_all[train_idx], Y_all[train_idx], augment=True),
                                         batch_size=batch, shuffle=True)
    model = UNet(num_classes=len(CLASS_NAMES), base=base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_mean_dice": [], "val_food_dice": [], "val_pixel_accuracy": []}
    best_score, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(x)
        scheduler.step()
        val = evaluate(model, X_all[val_idx], Y_all[val_idx], device)
        history["train_loss"].append(running / len(train_idx))
        history["val_mean_dice"].append(val["mean_dice"])
        history["val_food_dice"].append(val["food_dice"])
        history["val_pixel_accuracy"].append(val["pixel_accuracy"])
        if val["mean_dice"] > best_score:
            best_score, best_state, best_epoch = val["mean_dice"], copy.deepcopy(model.state_dict()), epoch
        log(f"Epoch {epoch:2d} | loss {history['train_loss'][-1]:.3f} | val Dice {val['mean_dice']:.3f} "
            f"| food Dice {val['food_dice']:.3f} | acc {val['pixel_accuracy']:.3f} | {time.time() - t0:.0f}s")

    model.load_state_dict(best_state)
    test = evaluate(model, X_test, Y_test, device) if len(X_test) else None
    passport = {
        "name": Path(out_path).stem,
        "dataset": {"name": "Tray Food Segmentation", "samples": {"train": len(train_idx), "validation": n_val,
                                                                  "test": len(X_test)}},
        "class_names": CLASS_NAMES,
        "first_food_class": FIRST_FOOD,
        "preprocessing": {"input_size": list(size), "formula": "RGB, bilinear resize, x / 255.0"},
        "architecture": {"name": "UNet", "base": base, "num_classes": len(CLASS_NAMES),
                         "parameters": sum(p.numel() for p in model.parameters())},
        "training": {"epochs": epochs, "best_epoch": best_epoch, "batch_size": batch, "lr": lr,
                     "loss": "cross-entropy + (1 - soft Dice)", "history": history},
        "evaluation": None if test is None else {
            "test_mean_dice": test["mean_dice"], "test_food_dice": test["food_dice"],
            "test_pixel_accuracy": test["pixel_accuracy"],
            "per_class_dice": {CLASS_NAMES[c]: float(d) for c, d in enumerate(test["per_class_dice"])
                               if not np.isnan(d)}},
    }
    checkpoint = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "passport": passport}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    log(f"Best epoch {best_epoch} (val Dice {best_score:.3f}); saved {out_path}")
    if test is not None:
        log(f"Test: mean Dice {test['mean_dice']:.3f} | food Dice {test['food_dice']:.3f} "
            f"| pixel accuracy {test['pixel_accuracy']:.3f}")
    return checkpoint


# ---------------------------------------------------------------- inference

def load_checkpoint(path=DEFAULT_MODEL, device="cpu"):
    """Rebuild the U-Net described by the checkpoint's passport and load its weights."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    arch = checkpoint["passport"]["architecture"]
    model = UNet(num_classes=arch["num_classes"], base=arch["base"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["passport"]


def segment(model, image, size=INPUT_SIZE, device="cpu"):
    """Label map of the image (H, W) at the network size, plus the per-pixel confidence (max softmax)."""
    x = torch.from_numpy(to_input(image, size)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = model.eval()(x).softmax(dim=1)[0]
    confidence, labels = probs.max(dim=0)
    return labels.cpu().numpy().astype(np.uint8), confidence.cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the Set 11 U-Net on the Tray Food Segmentation dataset.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="folder with XTrain/yTrain/XTest/yTest")
    parser.add_argument("--out", default=str(DEFAULT_MODEL))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=32, help="channels of the first encoder block")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training images")
    args = parser.parse_args(argv)
    train(args.data, args.out, epochs=args.epochs, batch=args.batch, lr=args.lr, base=args.base, limit=args.limit)


if __name__ == "__main__":
    main()
