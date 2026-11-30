"""Set 11.1: segment food on a meal-tray image with the trained U-Net, and show its training passport.

The model is trained with forensics_app/tools/unet_model.py (from notebooks/set11_train_unet.ipynb or the
command line) and saved to models/set11_models/tray_unet.pt. PyTorch is only imported when a tool runs.
"""

import io
from pathlib import Path
from tkinter import filedialog

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image

from .base import ForensicsTool, ToolResult

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "set11_models"
DEFAULT_MODEL = MODELS_DIR / "tray_unet.pt"
OVERLAY_ALPHA = 0.5
_models = {}


def palette(num_classes=43):
    """One distinct colour per class (tab20 + tab20b + tab20c); class 0 (background) is black."""
    colours = np.concatenate([colormaps[name].colors for name in ("tab20", "tab20b", "tab20c")])
    table = np.round(np.array(colours[:num_classes]) * 255).astype(np.uint8)
    table[0] = 0
    return table


PALETTE = palette()


def colorize(labels):
    """(H, W) class indices -> (H, W, 3) uint8 colours."""
    return PALETTE[np.asarray(labels) % len(PALETTE)]


def overlay(image, labels, alpha=OVERLAY_ALPHA):
    """Blend the class colours over the image; background pixels (class 0) are left untouched."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    labels = np.asarray(labels)
    blended = rgb.copy()
    fg = labels > 0
    blended[fg] = (1 - alpha) * rgb[fg] + alpha * colorize(labels)[fg]
    return blended.round().astype(np.uint8)


def upsample_labels(labels, size):
    """Label map back to the original (width, height) with NEAREST, so no new classes appear."""
    return np.array(Image.fromarray(np.asarray(labels, dtype=np.uint8)).resize(size, Image.NEAREST))


def find_model():
    """models/set11_models/tray_unet.pt, or ask for a .pt file; None if cancelled."""
    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL
    path = filedialog.askopenfilename(title="U-Net checkpoint (models/set11_models/tray_unet.pt not found)",
                                      filetypes=[("PyTorch checkpoint", "*.pt *.pth")])
    return Path(path) if path else None


def load_model(path):
    from . import unet_model   # imports torch
    path = Path(path)
    if path not in _models:
        device = unet_model.pick_device()
        model, passport = unet_model.load_checkpoint(path, device)
        _models[path] = (model, passport, device)
    return _models[path]


def figure_to_image(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def legend_handles(class_names, *label_maps):
    present = sorted(set().union(*(np.unique(m).tolist() for m in label_maps)) - {0})
    return [Patch(color=PALETTE[c] / 255, label=class_names[c]) for c in present]


def segmentation_figure(image, predicted, class_names, truth=None, title=""):
    """Original | segmentation mask | overlay (as in the course slide); a second row for the ground truth."""
    rows = 1 if truth is None else 2
    fig = Figure(figsize=(16, 3.8 * rows + 0.6), layout="constrained")
    axes = np.atleast_2d(fig.subplots(rows, 3))
    panels = [("Original image", np.asarray(image.convert("RGB"))), ("Segmentation mask", colorize(predicted)),
              ("Overlayed mask", overlay(image, predicted))]
    if truth is not None:
        errors = np.where((predicted != truth)[..., None], [220, 30, 30], [40, 40, 40]).astype(np.uint8)
        panels += [("Ground-truth mask", colorize(truth)), ("Ground-truth overlay", overlay(image, truth)),
                   ("Wrong pixels (red)", errors)]
    for ax, (name, pixels) in zip(axes.flat, panels):
        ax.imshow(pixels, interpolation="nearest")
        ax.set_title(name)
    handles = legend_handles(class_names, predicted, *(() if truth is None else (truth,)))
    if handles:
        fig.legend(handles=handles, loc="outside right center", fontsize=9, title="Classes")
    fig.suptitle(title)
    return figure_to_image(fig)


def passport_figure(passport):
    """Training loss, validation Dice per epoch and the test Dice of every class seen in the test set."""
    history = passport["training"]["history"]
    fig = Figure(figsize=(16, 5), layout="constrained")
    ax_loss, ax_dice, ax_class = fig.subplots(1, 3)
    ax_loss.plot(history["train_loss"])
    ax_loss.set(title="Training loss (CE + Dice)", xlabel="epoch")
    ax_dice.plot(history["val_mean_dice"], label="mean Dice (classes present)")
    ax_dice.plot(history["val_food_dice"], label="food vs not food Dice")
    ax_dice.plot(history["val_pixel_accuracy"], label="pixel accuracy")
    ax_dice.axvline(passport["training"]["best_epoch"] - 1, color="grey", linestyle="--", label="kept epoch")
    ax_dice.set(title="Validation", xlabel="epoch", ylim=(0, 1))
    ax_dice.legend(fontsize=8)
    evaluation = passport.get("evaluation")
    if evaluation:
        per_class = dict(sorted(evaluation["per_class_dice"].items(), key=lambda kv: -kv[1]))
        ax_class.barh(list(per_class), list(per_class.values()), color="tab:green")
        ax_class.invert_yaxis()
        ax_class.tick_params(axis="y", labelsize=7)
    ax_class.set(xlim=(0, 1), title="Test Dice per class")
    fig.suptitle(f"U-Net passport: {passport['name']}")
    return figure_to_image(fig)


def passport_summary(passport):
    samples, arch = passport["dataset"]["samples"], passport["architecture"]
    training, evaluation = passport["training"], passport.get("evaluation") or {}
    summary = {
        "Model": passport["name"],
        "Dataset": passport["dataset"]["name"],
        "Samples (train/val/test)": f"{samples['train']} / {samples['validation']} / {samples['test']}",
        "Classes": arch["num_classes"],
        "Input size (H×W)": "×".join(map(str, passport["preprocessing"]["input_size"])),
        "Parameters": f"{arch['parameters']:,}",
        "Epochs (kept)": f"{training['epochs']} ({training['best_epoch']})",
        "Loss": training["loss"],
    }
    if evaluation:
        summary.update({"Test mean Dice": f"{evaluation['test_mean_dice']:.3f}",
                        "Test food Dice": f"{evaluation['test_food_dice']:.3f}",
                        "Test pixel accuracy": f"{evaluation['test_pixel_accuracy']:.3f}"})
    return summary


class UNetSegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    title = "Food segmentation (U-Net)"
    category = "Segmentation"
    description = ("Segment a meal-tray image into 43 classes with the trained U-Net: mask, overlay and, "
                   "for TrayDataset images, the ground truth with its Dice.")

    def run(self, parent, document):
        from . import unet_model
        path = find_model()
        if path is None:
            return None
        model, passport, device = load_model(path)
        names = passport["class_names"]
        image = document.current.convert("RGB")
        small, confidence = unet_model.segment(model, image, tuple(passport["preprocessing"]["input_size"]), device)
        predicted = upsample_labels(small, image.size)

        details = {"Operation": "U-Net segmentation", "Model": passport["name"],
                   "Mean confidence": f"{confidence.mean():.2f}",
                   "Predicted food": ", ".join(names[c] for c in np.unique(predicted)
                                               if c >= passport["first_food_class"]) or "none"}
        mask_path = unet_model.mask_path_for(document.path) if document.path else None
        truth = None
        if mask_path is None:
            details["Ground truth"] = "no yTrain/yTest mask for this image"
            message = f"Segmented into {len(np.unique(predicted))} class(es); no ground truth found."
        else:
            truth = unet_model.read_mask(mask_path)
            if truth.shape != predicted.shape:
                truth = upsample_labels(truth, image.size)
            per_class = unet_model.dice_per_class(predicted, truth, len(names))
            mean_dice, food = float(np.nanmean(per_class)), unet_model.food_dice(predicted, truth)
            accuracy = float((predicted == truth).mean())
            details.update({"Ground truth": mask_path.name, "Mean Dice": f"{mean_dice:.3f}",
                            "Food Dice": f"{food:.3f}", "Pixel accuracy": f"{accuracy:.3f}",
                            **{f"Dice {names[c]}": f"{d:.2f}" for c, d in enumerate(per_class)
                               if not np.isnan(d) and c >= passport["first_food_class"]}})
            message = f"Mean Dice {mean_dice:.3f}, food Dice {food:.3f}, pixel accuracy {accuracy:.3f}."

        title = passport["name"] if truth is None else f"{passport['name']}: {message}"
        return ToolResult(image=segmentation_figure(image, predicted, names, truth, title),
                          message=message, details=details)


class UNetPassportTool(ForensicsTool):
    tool_id = "unet_passport"
    title = "U-Net training passport"
    category = "Segmentation"
    description = "Show how the U-Net was trained: loss and validation Dice per epoch, and test Dice per class."
    requires_image = False

    def run(self, parent, document):
        path = find_model()
        if path is None:
            return None
        _, passport, _ = load_model(path)
        return ToolResult(image=passport_figure(passport), message=f"Passport of {passport['name']}",
                          details={"Operation": "U-Net passport", **passport_summary(passport)})
