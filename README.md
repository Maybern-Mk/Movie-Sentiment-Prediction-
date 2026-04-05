# Movie Sentiment Prediction System

## Overview  
This project implements an end-to-end sentiment analysis system for movie reviews using NLP and deep learning.  

It predicts whether a review is positive or negative based on text content, integrates with SQL Server for data storage, and demonstrates deployment readiness via saved preprocessing pipelines and TensorFlow models.

---

## Problem Statement  
Understanding audience sentiment helps streaming platforms, production houses, and marketers evaluate movie reception.  

The objective is to build a full pipeline:

- Text preprocessing and vectorization  
- Deep neural network model training  
- Model evaluation  
- Saving preprocessing objects and model for deployment  
- Storing review data in SQL Server for analytics  

---

## Datasets Used  

### 1️⃣ Cornell Movie Review Dataset  
- Source: [Cornell Movie Review Dataset](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes)  
- Features:  
  - `text` – Movie review content  
  - `label` – Sentiment (0 = negative, 1 = positive)  
- Total rows: ~8,530  

### 2️⃣ PolyAI Minds14 Dataset (Optional)  
- Used for multilingual sentiment analysis exploration  

---

## Tools & Technologies  
- **Python**  
- **TensorFlow / Keras** – Deep learning  
- **Scikit-learn** – TF-IDF vectorization, scaling, train-test split  
- **Hugging Face datasets** – Dataset loading and exploration  
- **SQL Server + SQLAlchemy + pyodbc** – Database integration  
- **Joblib** – Saving vectorizers and scalers  

---

## Workflow  

### 1️⃣ Data Loading & Exploration  
- Load datasets via Hugging Face `datasets` library  
- Convert to Pandas DataFrame for preprocessing and EDA  

### 2️⃣ Preprocessing  
- Vectorize text using **TF-IDF Vectorizer**  
- Scale features with **MaxAbsScaler**  
- Split data into training and testing sets  

### 3️⃣ Model Architecture  
- Deep Feedforward Neural Network with multiple dense layers  
- Batch normalization and dropout for regularization  
- Output layer: Sigmoid activation for binary classification  

**Example Architecture:**  
Input → Dense(256) → BatchNorm → Dropout → Dense(222) → ... → Dense(1, Sigmoid)

### 4️⃣ Training & Evaluation  
- Loss: **Binary Cross-Entropy**  
- Optimizer: **Adam**  
- Epochs: 40  
- Evaluation Metric: **Accuracy**  

### 5️⃣ Saving & Loading Models  
- TF-IDF Vectorizer, MaxAbsScaler, and TensorFlow model saved to disk  
- Reloadable for real-time inference and deployment  

### 6️⃣ Database Integration  
- SQL Server database: `movie_sentiment_management_system`  
- Reviews stored in table `Users` for analytics or BI integration  

---

## Sample Prediction  
```python
review = ["This movie holds one of the best cinematography and music in last 20 years"]
review_vec = Vectorization.transform(review)
review_scaled = scaler.transform(review_vec)
prediction = model.predict(review_scaled)

if prediction[0][0] > 0.5:
    print("Positive")
else:
    print("Negative")
##Install Dependencies
pip install datasets scikit-learn tensorflow pyodbc sqlalchemy pandas joblib

---

If you want, I can **also create a “Portfolio README”** where all your projects—from Titanic to Airbnb to Movie Sentiment—are **combined into a single professional GitHub landing page**, ready for recruiters to browse.  

Do you want me to do that next?
