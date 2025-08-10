# 🐟 Fish Species Classification using Deep Learning

## 📌 Project Overview
This project aims to classify fish species from images using Convolutional Neural Networks (CNN) and several pre-trained deep learning models.  
It demonstrates an end-to-end **Machine Learning workflow** — from training to deployment — and includes a **Streamlit web app** for real-time predictions.

---

## 🎯 Problem Statement
Fish species identification is a crucial task in fisheries management, marine biology, and environmental conservation.  
Manual identification is:
- **Time-consuming** – Requires expert knowledge and visual inspection.
- **Prone to errors** – Especially with species that look very similar.
- **Not scalable** – Difficult to process large volumes of images.

---

## 💡 Proposed Solution
We propose a **deep learning-based fish classification system** that:
1. **Trains a custom CNN model** and fine-tunes multiple **pre-trained models**.
2. Evaluates each model based on **Accuracy**, **Precision**, **Recall**, and **F1-score**.
3. Saves the best-performing models for deployment.
4. Provides a **Streamlit app** to allow users to:
   - Upload a fish image
   - Select a trained model
   - View predicted species and confidence score
   
---

## 📊 Models Trained
The following models were trained and evaluated:
- ✅ **CNN** (Custom)
- ✅ **VGG16**
- ✅ **ResNet50**
- ✅ **MobileNetV2**
- ✅ **InceptionV3**
- ✅ **EfficientNetB0** *(optional, can be added to app)*

---

## 📈 Model Performance
| Model        | Test Accuracy | Precision | Recall | F1-score |
|--------------|--------------|-----------|--------|----------|
| CNN          | 96.08%       | 0.90      | 0.88   | 0.89     |
| VGG16        | 99.03%       | 0.99      | 0.91   | 0.92     |
| ResNet50     | 20.46%       | 0.06      | 0.15   | 0.08     |
| MobileNetV2  | 99.15%       | 0.97      | 0.94   | 0.95     |
| InceptionV3  | 97.99%       | 0.98      | 0.90   | 0.91     |

---

## 🖥️ Streamlit App Features
- **Model Selection** – Choose between CNN, VGG16, ResNet50, MobileNetV2, and InceptionV3.
- **Image Upload** – Upload `.jpg`, `.jpeg`, or `.png` images.
- **Prediction Output** – View predicted class and confidence percentage.
- **Auto Model Download** – Models are stored on Google Drive and downloaded automatically if not found locally.

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/fish-image-classification.git
cd fish-image-classification

📦 Model Files
Models are stored on Google Drive.

The app will automatically download them to the models/ directory when first used.

If you train new models:

Upload them to Google Drive

Update their IDs in recommend.py

📜 Dataset
The dataset used is a Fish Image Dataset containing multiple species such as:

Animal Fish

Bass

Black Sea Sprat

Gilt Head Bream

Horse Mackerel

Red Mullet

Red Sea Bream

Sea Bass

Shrimp

Striped Red Mullet

Trout

The dataset should be stored locally or in Google Drive for training.

📌 Future Enhancements