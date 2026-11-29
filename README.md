# 🫁 LungLens
### AI-Based Pneumonia Detection from Chest X-rays

LungLens is a deep-learning-based chest X-ray screening application designed to classify X-ray images as **NORMAL** or **PNEUMONIA**. It combines image validation and a MobileNetV2-based classification model with a simple desktop interface.

> ⚠️ This project is developed for educational and research purposes only. It is not a medical device and must not be used for clinical diagnosis.

## ✨ Features

- Pneumonia classification from chest X-ray images
- MobileNetV2 deep-learning model
- Chest X-ray image validation gate
- Rejection of unsupported images
- Image preprocessing for prediction
- Desktop GUI built with Tkinter
- Model evaluation and performance analysis

## 🛠️ Tech Stack

- Python
- TensorFlow
- Keras
- MobileNetV2
- OpenCV
- NumPy
- Tkinter

## 📁 Project Structure

```text
LungLens/
├── app.py
├── gate.py
├── train_pooled.py
├── train_chest_gate.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/risheethabheemireddy-gif/LungLens.git
cd LungLens
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it (Windows):

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Usage

Ensure the required trained model files are available in the `results/` directory, then run:

```bash
python app.py
```

Upload a chest X-ray image to view the screening result.

## 🧠 Workflow

1. Input a chest X-ray image.
2. Image validation gate checks the input.
3. Unsupported images are rejected.
4. Valid images are processed by the pneumonia classification model.
5. The application displays a NORMAL or PNEUMONIA prediction.

## 🏋️ Model Training

Train the pneumonia classifier:

```bash
python train_pooled.py --dataset dataset/chest_xray
```

Train the chest image validation gate:

```bash
python train_chest_gate.py --dataset dataset/chest_xray
```

## 📊 Evaluation

Model performance is assessed using:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## 🔮 Future Scope

- Improve model generalization and reliability
- Explore lightweight deep-learning architectures
- Incorporate attention mechanisms
- Add explainable AI visualization
- Develop a web-based interface

## 👩‍💻 Author

**Risheetha Bheemireddy**  
Computer Science & Engineering | Aspiring AI/ML Developer

GitHub: [@risheethabheemireddy-gif](https://github.com/risheethabheemireddy-gif)
