import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools import unet_segmentation as seg
from forensics_app.tools.unet_model import (CLASS_NAMES, DEFAULT_DATA, FIRST_FOOD, UNet, binary_dice, dice_per_class,
                                            food_dice, load_checkpoint, loss_fn, mask_path_for, read_mask, segment,
                                            train)

TEST_IMAGES = DEFAULT_DATA / "XTest"


def make_dataset(folder, count=4, size=(48, 32)):
    """A tiny TrayDataset: a tray (class 1) with a square of food (class 11) on a dark background."""
    for split, n in (("Train", count), ("Test", 2)):
        (folder / f"X{split}").mkdir(parents=True)
        (folder / f"y{split}").mkdir(parents=True)
        for i in range(n):
            image = np.zeros((size[1], size[0], 3), np.uint8)
            mask = np.zeros((size[1], size[0]), np.uint8)
            image[4:-4, 4:-4], mask[4:-4, 4:-4] = (200, 180, 140), 1
            image[10:20, 10 + i:20 + i], mask[10:20, 10 + i:20 + i] = (30, 160, 30), 11
            Image.fromarray(image).save(folder / f"X{split}" / f"{split}{i}.jpg")
            Image.fromarray(np.stack([mask] * 3, -1)).save(folder / f"y{split}" / f"{split}{i}.png")


class MetricTests(unittest.TestCase):
    def test_dice_per_class_ignores_absent_classes(self):
        pred = np.array([[0, 1], [1, 1]])
        truth = np.array([[0, 1], [0, 1]])
        dice = dice_per_class(pred, truth, num_classes=3)
        self.assertEqual(dice[0], 2 * 1 / 3)
        self.assertEqual(dice[1], 2 * 2 / 5)
        self.assertTrue(np.isnan(dice[2]))

    def test_binary_dice_matches_the_notebook_example(self):
        P = np.array([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        G = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertAlmostEqual(binary_dice(P, G), 0.5)
        self.assertEqual(binary_dice(np.zeros((2, 2)), np.zeros((2, 2))), 1.0)

    def test_food_dice_merges_all_food_classes(self):
        pred = np.array([[FIRST_FOOD, 20], [1, 0]])
        truth = np.array([[30, FIRST_FOOD + 1], [2, 0]])
        self.assertEqual(food_dice(pred, truth), 1.0)
        self.assertEqual(food_dice(np.array([[FIRST_FOOD - 1]]), np.array([[FIRST_FOOD]])), 0.0)

    def test_loss_is_lower_for_the_right_answer(self):
        target = torch.randint(0, 3, (2, 8, 8))
        right = torch.nn.functional.one_hot(target, 3).permute(0, 3, 1, 2).float() * 10
        self.assertLess(loss_fn(right, target).item(), loss_fn(-right, target).item())


class ModelTests(unittest.TestCase):
    def test_unet_keeps_the_size_and_predicts_every_class(self):
        model = UNet(base=4)
        self.assertEqual(model(torch.zeros(2, 3, 32, 48)).shape, (2, len(CLASS_NAMES), 32, 48))

    def test_mask_path_follows_the_dataset_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            make_dataset(Path(folder))
            image = Path(folder) / "XTest" / "Test0.jpg"
            self.assertEqual(mask_path_for(image), Path(folder) / "yTest" / "Test0.png")
            self.assertIsNone(mask_path_for(Path(folder) / "elsewhere" / "Test0.jpg"))
            self.assertEqual(read_mask(mask_path_for(image)).ndim, 2)   # RGB masks become one channel

    def test_train_saves_a_checkpoint_that_loads_and_segments(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            make_dataset(folder / "data")
            out = folder / "tiny.pt"
            train(folder / "data", out, epochs=2, batch=2, base=4, size=(32, 48), device="cpu", log=lambda *_: None)
            model, passport = load_checkpoint(out)
            self.assertEqual(passport["architecture"]["base"], 4)
            self.assertEqual(len(passport["training"]["history"]["train_loss"]), 2)
            self.assertEqual(passport["dataset"]["samples"]["test"], 2)
            labels, confidence = segment(model, Image.new("RGB", (100, 70)), size=(32, 48))
            self.assertEqual((labels.shape, confidence.shape), ((32, 48), (32, 48)))
            self.assertTrue(((confidence > 0) & (confidence <= 1)).all())


class DrawingTests(unittest.TestCase):
    def test_palette_has_a_distinct_colour_per_class_and_black_background(self):
        self.assertEqual(len({tuple(c) for c in seg.PALETTE}), len(CLASS_NAMES))
        self.assertEqual(tuple(seg.PALETTE[0]), (0, 0, 0))

    def test_overlay_leaves_background_untouched(self):
        image = Image.new("RGB", (4, 2), (100, 100, 100))
        labels = np.array([[0, 0, 11, 11], [0, 0, 11, 11]])
        out = seg.overlay(image, labels, alpha=0.5)
        np.testing.assert_array_equal(out[:, :2], 100)
        np.testing.assert_array_equal(out[0, 2], np.round(50 + 0.5 * seg.PALETTE[11].astype(float)))

    def test_upsampling_does_not_invent_classes(self):
        labels = np.array([[0, 5], [11, 42]], np.uint8)
        big = seg.upsample_labels(labels, (40, 30))
        self.assertEqual(big.shape, (30, 40))
        self.assertEqual(set(np.unique(big)), {0, 5, 11, 42})


class ToolTests(unittest.TestCase):
    def setUp(self):
        seg._models.clear()
        self.addCleanup(seg._models.clear)

    def run_tool(self, tool, image_path, model_path):
        old = seg.DEFAULT_MODEL
        seg.DEFAULT_MODEL = model_path
        self.addCleanup(setattr, seg, "DEFAULT_MODEL", old)
        document = ImageDocument()
        document.load(image_path)
        return tool.run(None, document)

    def test_tools_with_a_tiny_model_report_dice_against_the_ground_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            make_dataset(folder / "data")
            out = folder / "tiny.pt"
            train(folder / "data", out, epochs=1, batch=2, base=4, size=(32, 48), device="cpu", log=lambda *_: None)
            result = self.run_tool(seg.UNetSegmentationTool(), folder / "data" / "XTest" / "Test0.jpg", out)
            self.assertIn("Mean Dice", result.details)
            self.assertEqual(result.details["Ground truth"], "Test0.png")
            self.assertIsInstance(result.image, Image.Image)
            passport = self.run_tool(seg.UNetPassportTool(), folder / "data" / "XTest" / "Test0.jpg", out)
            self.assertEqual(passport.details["Samples (train/val/test)"], "3 / 1 / 2")

    @unittest.skipUnless(seg.DEFAULT_MODEL.exists() and TEST_IMAGES.exists(),
                         "models/set11_models/tray_unet.pt or datasets/TrayDataset missing")
    def test_trained_model_segments_the_test_trays(self):
        model, passport = load_checkpoint(seg.DEFAULT_MODEL)
        size = tuple(passport["preprocessing"]["input_size"])
        foods = []
        for path in sorted(TEST_IMAGES.glob("*.jpg")):
            labels, _ = segment(model, Image.open(path), size)
            truth = read_mask(mask_path_for(path))
            foods.append(food_dice(seg.upsample_labels(labels, truth.shape[::-1]), truth))
        self.assertGreater(np.mean(foods), 0.6)


if __name__ == "__main__":
    unittest.main()
