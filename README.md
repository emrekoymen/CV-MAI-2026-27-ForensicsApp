# ForensicsApp course starter

ForensicsApp is the semester project shell for the MSc Computer Vision course.  
Students add a small, demonstrable image-forensics feature as the course moves  
from classical image processing to deep learning and interpretability.

The starter already provides:

- a Tkinter desktop interface with tool, image, and results areas;
- opening and exporting common image formats;
- a fit-to-window image preview;
- undo, redo, and reset-to-original behavior;
- a tiny plug-in-style contract for adding course functionality;
- one analysis example and one image-processing example.

## Quick start

Python 3.10 or newer is recommended.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py
```

On some Linux distributions, Tkinter is a separate system package. For example,  
Ubuntu/Debian users may first need `sudo apt install python3-tk`.

The complete student handout is [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md).

## Set 6 (faces) setup

- Face detection: copy `face_detection_yunet_2023mar.onnx` from the Set 6 materials into `models/`.
  Webcam: the *Face detection (webcam)* tool, or `python -m forensics_app.tools.face_detection` (press q to quit).
- Eigenface builder: pick a folder (default `datasets/lfw/`); if it has no `train/`, LFW is downloaded
  and saved as `train|test/<Person_Name>/<index>.png`. The model (mean, eigenfaces, coefficients, names)
  is saved there as `eigenfaces.npz`.
- Face recognition: open an image from `datasets/lfw/test/...`; the model is found in the folders above it.

## Set 7 (bag of visual words) setup

- Copy the Caltech 101 subset from the Set 7 materials into `datasets/Caltech_101_subset/`,
  one subfolder per class (`butterfly/`, `dalmatian/`, `kangaroo/`).
- K-means clustering: pick that folder (the default); the codebook is built on first use and saved there
  as `codebook.joblib`. Word histogram and classification reuse it, and the classifier is trained on first
  use and saved as `classifier.joblib`. Neither file is committed; delete them to rebuild.

## Set 8 (CNN classification) setup

- Train the models in Colab with `notebooks/set8_train_models.ipynb` (GPU runtime, Run all). It downloads
  `set8_models.zip`; unzip it into `models/` so the files are in `models/set8_models/`:
  `cifar10_small_cnn` (CNN from scratch) and `cifar10_inceptionv3` (transfer learning), each as `.keras`
  (architecture + weights), `.passport.json` (dataset, sample sizes, class names, preprocessing, training
  history, test accuracy) and `.test_features.npz` (feature vectors of the 10,000 CIFAR-10 test images).
  Only the passports are committed; the `.keras` and `.npz` files come from the notebook.
- *Model passport*: shows the passport and the training curves of a model.
- *CNN classification*: classifies the loaded image, preprocessed exactly as the passport says.
- *Feature projection (t-SNE, UMAP)*: projects the saved test-set features to 2D; needs no TensorFlow.

## Set 9 (object detection) setup

Needs `ultralytics` (in `requirements.txt`; it also installs PyTorch). Nothing below is committed.

- Object detection (YOLO11): copy `yolo11n.pt` (COCO-pretrained) from the Set 9 materials into `models/`.
  Works on any image.
- Blood cell detection (YOLO11): training stays in the Set 9 notebook. Copy its
  `runs/detect/<run>/weights/best.pt` into `models/` as `blood_cells_yolo11n.pt`, and the dataset's
  `test/` split (`images/` and `labels/`) into `datasets/blood_cells/test/`.
  Open an image from `datasets/blood_cells/test/images/`: the ground truth is read from the matching
  `labels/` file and shown next to the prediction, with per-image precision and recall (IoU >= 0.5).

## Set 10 (CLIP zero-shot classification) setup

Needs `transformers` and `torch` (both via `requirements.txt`). Nothing is trained or exported: the pretrained
`openai/clip-vit-base-patch32` (~600 MB) is downloaded by Hugging Face the first time the tool runs and cached
in `~/.cache/huggingface`; later runs load it from there.

- *CLIP zero-shot classification*: write the classes (one per line, as many as you want) and a caption template
  such as `a photo of a {}.`, or tick prompt ensembling to average five photo templates. The result shows the
  probability of every class and, in the details, the raw cosine similarity. Softmax always picks one of the
  classes, so add an `other`-style class when none may fit.
- Optional, to work offline: save the model once into `models/clip-vit-base-patch32/` and the tool uses it:
  `python -c "from transformers import CLIPModel, CLIPProcessor as P; n='openai/clip-vit-base-patch32'; d='models/clip-vit-base-patch32'; CLIPModel.from_pretrained(n).save_pretrained(d); P.from_pretrained(n).save_pretrained(d)"`

## Set 11 (U-Net segmentation) setup

Needs `torch` (in `requirements.txt`). Nothing below is committed.

- Copy the Set 11 `TrayDataset.zip` into `datasets/` and unzip it so the folders are
  `datasets/TrayDataset/XTrain`, `yTrain`, `XTest`, `yTest`.
- Train in Colab with `notebooks/set11_train_unet.ipynb` (self-contained; GPU runtime, upload `TrayDataset.zip`,
  Run all). It downloads `set11_models.zip`; unzip it into `models/` so the file is `models/set11_models/tray_unet.pt`.
  Locally the same training runs with `python -m forensics_app.tools.unet_model --epochs 30`. The checkpoint holds
  the weights plus a passport with the classes, input size, training history and test Dice. The 43-class U-Net
  (~1.9 M parameters) runs at the dataset's native 256×416 and trains with cross-entropy + Dice loss.
- *Food segmentation (U-Net)*: shows the original image, the segmentation mask and the overlay, with a legend of
  the classes found. For an image from `datasets/TrayDataset/X*/`, the ground-truth mask from `y*/` is shown too,
  with the mean Dice, the food-vs-not-food Dice, pixel accuracy and the Dice of each food class.
- *U-Net training passport*: training loss, validation Dice per epoch and test Dice per class.

## Useful commands

```
python -m forensics_app
python -m unittest discover -s tests -v
python -m compileall forensics_app
```

## Course roadmap

The shell is intentionally neutral about the algorithms. Possible tool modules  
can follow the syllabus: filtering and edges, HOG, SIFT, bag of visual words,  
face detection/recognition, CNN classification and detection, transformers,  
semantic segmentation, and visualization/interpretability. Model weights and  
datasets should not be committed to the starter repository; document where they  
come from and keep paths configurable.
