# Pneumonia Detection Using Chest X-ray Images and CNNs

Educational research project: baseline CNN compared with MobileNetV2 and ResNet50 transfer learning. This is **not a medical diagnostic tool**.

## 1. Setup in VS Code (Windows PowerShell)

Open the `Pneumonia_Detection` folder in VS Code, then open Terminal → New Terminal. Install Python 3.10–3.12, then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, select `.venv\Scripts\python.exe` as your interpreter and use that Python executable directly.

## 2. Dataset

Download **Chest X-Ray Images (Pneumonia)** from https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia and extract it locally. Arrange:

```text
Pneumonia_Detection/
  project.py
  requirements.txt
  dataset/
    chest_xray/
      train/
        NORMAL/
        PNEUMONIA/
      val/
        NORMAL/
        PNEUMONIA/
      test/
        NORMAL/
        PNEUMONIA/
```

If your extracted archive already contains `chest_xray`, move that folder inside `dataset`. Dataset images and trained weights are deliberately not included in this zip.

## 3. Train and evaluate

```powershell
python project.py train --model cnn
python project.py evaluate --model cnn
python project.py train --model mobilenetv2
python project.py evaluate --model mobilenetv2
python project.py train --model resnet50
python project.py evaluate --model resnet50
```

Models save under `results/`; each evaluation writes `*_test_metrics.json` and `*_test_predictions.csv`. The confusion matrix has rows = true NORMAL/PNEUMONIA and columns = predicted NORMAL/PNEUMONIA. Compare pneumonia precision, recall, F1, ROC AUC and accuracy. Models may take a long time on a CPU. Transfer learning downloads ImageNet weights on first use.

## 4. Predict and explain an image

```powershell
python project.py predict --model cnn --image "dataset/chest_xray/test/NORMAL/IM-0001-0001.jpeg"
python project.py explain --model cnn --image "dataset/chest_xray/test/NORMAL/IM-0001-0001.jpeg"
```

Replace the example filename with a real image path. `explain` saves an occlusion map. It shows sensitivity to covering image regions; it is **not SHAP** and does not prove which features caused disease. Do not use test images to tune models.

## Methodology

Dataset → verify class folders → resize to 224×224 → training-only augmentation → train baseline CNN / pretrained MobileNetV2 / pretrained ResNet50 → select checkpoint by validation loss → evaluate once on test split → compare metrics → predict and inspect occlusion maps.

The provided validation folder is very small (16 images in this dataset), so validation-based model selection is noisy. For stronger experiments, create a larger patient-separated validation split from training data while preserving the original test set. Check patient overlap and dataset provenance before making claims about clinical performance. Report **measured** accuracy, never the proposed 93–98% range as a result.

## Progress notes template

- Planned: baseline CNN, two pretrained networks, test evaluation and interpretability.
- Completed: fill in only after each command finishes; attach actual terminal output and metrics files.
- Current: name the model or analysis you are running.
- Next: compare the three test reports, document errors and limitations; attention mechanism is a future extension, not implemented here.

## Your methodology PDF: corrections before presenting

The supplied flowchart says **70/15/15 splitting**, **four CNN convolution layers**, **SHAP**, **PDF report dispatch**, and **ResNet50 recall 98.4%**. Those are proposals or claims in the document, not demonstrated outcomes in this package. The Kaggle dataset already has train/val/test folders; this code uses those folders without claiming a 70/15/15 split. This baseline has three convolution layers. Its explanation is occlusion sensitivity, not SHAP, and it writes JSON/CSV metrics rather than dispatching a report. Do not state 98.4% recall or declare ResNet50 the best model unless your own independent test results show that. Horizontal flips are omitted because mirroring anatomical laterality can be misleading. You can add SHAP, a carefully constructed patient-separated 70/15/15 split, attention, and PDF export as future extensions.
