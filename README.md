# 📰 Fake & Real News Detection System (Machine Learning)

An end-to-end **Machine Learning–based Fake and Real News Detection System** that classifies news articles as **Fake** or **Real** using **text preprocessing and TF-IDF vectorization techniques** along with supervised learning algorithms.

The system is designed as a **decision-support tool** to help users identify potentially misleading news content.

---

## 🚀 Project Motivation

With the rapid spread of misinformation on digital platforms, fake news has become a serious social issue.  
Manual verification of news articles is time-consuming and often impractical.

This project focuses on:
- Automated fake and real news classification  
- Text-based machine learning using TF-IDF vectorization  
- Simple, efficient, and interpretable classification model  
- Deployment of the trained model using a web application 
---

## 🎯 Problem Statement

Given a news article text, predict whether the news is:

🟢 **Real News**  
🔴 **Fake News**

using machine learning techniques trained on labeled news data.

---

## 📊 Dataset

**Source:** Kaggle – Fake and Real News Dataset by Nitish Jolly  
🔗 https://www.kaggle.com/datasets/nitishjolly/news-detection-fake-or-real-dataset  

**Dataset Characteristics:**
- Type: Text-based news articles  
- Labels: `Fake`, `Real`  
- Suitable for supervised learning  
- Widely used in academic and research projects  

---

## 🧠 Machine Learning Approach

### 🔹 Text Preprocessing
- Lowercasing text  
- Removing special characters and punctuation  
- Stopword removal  
- Removing unnecessary spaces  

### 🔹 Feature Extraction
- **TF-IDF Vectorization**
  - Assigns importance to words based on frequency
  - Reduces impact of less informative words

### 🔹 Models Trained
| Model | Purpose |
|------|--------|
| Logistic Regression | **Final deployed model** |
| Support Vector Machine (SVM) | Model comparison |

### 🔹 Final Model Selection
**Logistic Regression** was selected due to:
- Highest accuracy
- Excellent performance on high-dimensional text data
- Faster training and prediction
- Lower computational complexity

---

## 📈 Model Evaluation

**Evaluation Metric: Accuracy**

| Model | Accuracy |
|------|----------|
| Logistic Regression | **99.14%** |
| Support Vector Machine | 99% |


📌 Logistic Regression achieved the best overall performance and was selected for deployment.

---

## 🖥️ Web Application

### 🔹 Framework
- **Flask (Python)**

### 🔹 Application Features
- News text input via web interface  
- Real-time prediction (Fake / Real)  
- Clean and simple user interface  
- Fast inference using pre-trained model  

### 🔹 Saved Models
- `Fake_Real_news_predictor.pkl` – Trained Logistic Regression model  
- `tfidf_Vectorizer.pkl` – TF-IDF vectorizer  

---

## 🛠️ Tech Stack

- Python  
- Pandas, NumPy  
- Scikit-learn  
- TF-IDF Vectorization  
- Flask  
- HTML, CSS  
- GitHub  
