# EmotionDetect_Transformer

## Overview

EmotionDetect_Transformer is a real-time facial emotion recognition demo built around a Swin Transformer classifier and OpenCV webcam input.

The current repository state is focused on inference:

- a trained checkpoint is stored in `models/`
- the runnable application is `src/webcam_demo.py`
- a Colab notebook is available in `colab/` for related experimentation

The model predicts one label for each detected face:

- Surprise
- Fear
- Disgust
- Happiness
- Sadness
- Anger

## Current Project Structure

```text
EmotionDetect_Transformer/
|-- README.md
|-- requirements.txt
|-- improve_accuracy_strategy.md
|-- models/
|   `-- swin_basic6.pth
|-- src/
|   `-- webcam_demo.py
|-- colab/
|   `-- motion_recognition.ipynb
`-- venv/
```

## Main Components

### Emotion Classifier

- Backbone: Swin-T from `torchvision`
- Task: single-label facial emotion classification
- Number of classes: 6
- Checkpoint path: `models/swin_basic6.pth`

### Webcam Demo

`src/webcam_demo.py` performs the following steps:

- opens the selected webcam
- detects faces in each frame
- crops the detected face region
- runs emotion classification on each cropped face
- overlays the predicted label, confidence, and top probabilities on screen

The script supports:

- `--self-test` to validate model loading and face detector initialization
- `--camera-index` to select another webcam
- `--detector` to choose `yunet` or `haar`

## Environment

The project currently runs with:

- Python 3.10
- PyTorch
- TorchVision
- OpenCV
- NumPy
- Pillow

Install dependencies with:

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you do not already have a virtual environment, create one with:

```powershell
py -3.10 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Demo

Quick verification:

```powershell
venv\Scripts\python.exe src\webcam_demo.py --self-test
```

Run the webcam demo:

```powershell
venv\Scripts\python.exe src\webcam_demo.py
```

Run the webcam demo with YuNet explicitly:

```powershell
venv\Scripts\python.exe src\webcam_demo.py --detector yunet
```

If your machine has multiple cameras:

```powershell
venv\Scripts\python.exe src\webcam_demo.py --camera-index 1
```

## Controls

While the webcam window is open:

- Press `q` to quit
- Press `s` to save a screenshot
- Press `h` to show or hide the help text

## Notes

- The current repository is inference-oriented and does not include the full original training pipeline described in older drafts of the project.
- This README is aligned with the files that exist in the repository now.
- The webcam demo expects a valid checkpoint inside `models/`.
- YuNet is the default face detector. If the ONNX file is missing, the script will download it into `models/` on first use.
