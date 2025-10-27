# 🐦 Twitter Sentiment Analysis using Machine Learning
⭐ NLP Project | Scikit-learn | Text Classification

## 📊 Project Overview
This project focuses on classifying Twitter sentiment as positive or negative using **Machine Learning** models. The dataset contains 1.6 million tweets with sentiment labels, providing a robust foundation for sentiment analysis.

The models learn to distinguish between positive and negative sentiments from tweet text, enabling automated sentiment classification that can be valuable for brand monitoring, market research, and social media analysis.

## 🎯 Objectives
* Load and preprocess Twitter data for sentiment analysis.
* Build and compare multiple ML models for sentiment classification.
* Evaluate model performance with accuracy and classification metrics.
* Generate predictions on new tweet data.
* Analyze feature importance and model interpretability.

## 🛠️ Tech Stack
* **Programming Language:** Python
* **Libraries:**
    * `pandas`, `numpy` → Data manipulation
    * `scikit-learn` → Machine Learning models & preprocessing
    * `matplotlib`, `seaborn` → Data visualization (if used)
    * `jupyter` → Interactive notebook environment

## 📁 Dataset
* **Source:** Sentiment140 Dataset (https://www.kaggle.com/datasets/kazanova/sentiment140)
* **Description:**
    * The dataset contains 1.6 million tweets with sentiment labels.
    * Each tweet is labeled as positive (4) or negative (0).

| Feature | Type | Description |
| :--- | :--- | :--- |
| `polarity` | Binary (0, 1) | Sentiment label (0: Negative, 1: Positive) |
| `text` | String | Raw tweet text |
| `clean_text` | String | Preprocessed tweet text |

## 🔬 Methodology & Steps
1️⃣ **Data Loading & Exploration**
* Loaded the dataset from CSV with proper encoding.
* Inspected data structure and distribution.
* Handled class imbalance and verified data integrity.

2️⃣ **Data Preprocessing**
* Filtered and mapped sentiment labels (0 → Negative, 4 → Positive).
* Applied text cleaning (lowercasing, etc.).
* Split data into train (80%) and test (20%) sets.

3️⃣ **Feature Engineering**
* Used TF-IDF Vectorizer with 5000 features.
* Applied n-gram range (1,2) for better context capture.
* Transformed text data into numerical features.

4️⃣ **Model Training & Comparison**
```python
# Three models were trained and compared:
- Bernoulli Naive Bayes
- Support Vector Machine (LinearSVC)
- Logistic Regression
```
* **Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score

5️⃣ **Model Evaluation**
* Evaluated all models on test set using multiple metrics.
* Compared performance across different algorithms.
* Generated classification reports for detailed analysis.

6️⃣ **Prediction & Deployment**
* Tested models on sample tweets.
* All models showed consistent predictions on test cases.

## 📈 Results

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **79.58%** | 0.80 | 0.80 | 0.80 |
| **SVM (LinearSVC)** | **79.53%** | 0.80 | 0.80 | 0.80 |
| **Bernoulli Naive Bayes** | **76.65%** | 0.77 | 0.77 | 0.77 |

* ✅ **Best Performing Model:** Logistic Regression (79.58% accuracy)
* ✅ **Feature Extraction:** TF-IDF with 5000 features
* ✅ **Text Preprocessing:** Lowercasing and cleaning
* ✅ **Balanced Dataset:** 800,000 samples per class

## 🚀 How to Run

1.  **Clone the repository**

    ```bash
    git clone https://github.com/hvlr2111/Twitter-Sentiment-Analysis.git
    ```

2.  **Navigate to the project folder**

    ```bash
    cd twitter-sentiment-analysis
    ```

3.  **Install dependencies**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the dataset**
    * Download from: https://www.kaggle.com/datasets/kazanova/sentiment140
    * Place the CSV file in the project directory

5.  **Run the notebook**

    ```bash
    jupyter notebook Twitter_Sentiment_Analysis.ipynb
    ```
## 🧠 Future Improvements
* Implement more advanced text preprocessing (stopword removal, stemming, lemmatization).
* Experiment with deep learning models (LSTM, BERT).
* Add emoji and slang sentiment analysis.
* Create a real-time sentiment analysis web application.
* Implement hyperparameter tuning for optimal performance.
* Add multilingual sentiment analysis support.

## 👤 Author
* H.V.L. Ranasinghe
* LinkedIn: https://www.linkedin.com/in/lakshika-ranasinghe-1404ab34a/
