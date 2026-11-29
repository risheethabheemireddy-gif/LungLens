# 🫁 LungLens
### AI-Based Pneumonia Detection from Chest X-rays

LungLens is a deep-learning-based chest X-ray screening application that classifies chest X-ray images into **NORMAL** or **PNEUMONIA**. It combines an image validation gate with a MobileNetV2-based classification model and a user-friendly desktop interface.

> ⚠️ **Disclaimer:** This project is intended for educational and research purposes only. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

## 🖥️ Application Preview

![LungLens Dashboard](Screenshots.png)

## ✨ Features

- AI-based pneumonia classification from chest X-ray images
- MobileNetV2 deep-learning architecture
- Chest X-ray image validation gate
- Rejection of unsupported or non-chest images
- Image preprocessing for model inference
- Desktop graphical user interface using Tkinter
- Prediction results and probability visualization
- Session history
- Report export functionality
- Model evaluation and performance analysis

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep-learning framework |
| Keras | Model development and inference |
| MobileNetV2 | Image classification architecture |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Tkinter | Desktop user interface |

## 📂 Project Structure

```text
LungLens/
├── app.py
├── gate.py
├── train_pooled.py
├── train_chest_gate.py
├── requirements.txt
├── README.md
├── Screenshots.png
└── .gitignore
```

## 🧠 How It Works

1. The user uploads a chest X-ray image.
2. The image validation gate checks whether the input is suitable for screening.
3. Unsupported images are rejected.
4. Valid images are preprocessed and passed to the pneumonia classification model.
5. The model predicts NORMAL or PNEUMONIA.
6. The application displays the result and related probability information.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/risheethabheemireddy-gif/LungLens.git
cd LungLens
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Ensure the required trained model files are available in the expected `results/` directory.

Start LungLens:

```bash
python app.py
```

Upload a chest X-ray image to begin screening.

## 🏋️ Model Training

### Train the pneumonia classification model

```bash
python train_pooled.py --dataset dataset/chest_xray
```

### Train the chest X-ray validation gate

```bash
python train_chest_gate.py --dataset dataset/chest_xray
```

Training requires the dataset to be available locally in the expected directory structure.

## 📊 Evaluation Metrics

Model performance is evaluated using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

## 🔮 Future Scope

- Improve model generalization across datasets
- Explore lightweight CNN architectures
- Integrate attention mechanisms
- Add explainable AI visualizations
- Develop a web-based application
- Improve robustness of chest X-ray image validation

## 👩‍💻 Author

**Risheetha Bheemireddy**

Computer Science & Engineering Student  
Aspiring AI/ML Developer

[GitHub Profile](https://github.com/risheethabheemireddy-gif)

---

⭐ If you find this project interesting, feel free to explore the repository.
