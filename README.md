# Consumer Complaint Classification Using Machine Learning

## 📌 Project Overview

This project uses Machine Learning and Natural Language Processing (NLP) to automatically classify customer complaints into their respective product categories based on the complaint text. The application helps organizations process large volumes of customer complaints quickly and accurately.

---

## 🚀 Features

* Classifies customer complaints into product categories.
* Performs text preprocessing using NLP techniques.
* Converts text into numerical features using TF-IDF Vectorization.
* Compares multiple Machine Learning algorithms.
* Interactive Streamlit web application for real-time predictions.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn
* Joblib
* Streamlit

---

## 📂 Dataset

**Dataset:** Consumer Financial Complaints Dataset

**Input Feature**

* Consumer Complaint Narrative

**Target Feature**

* Product

---

## 🔄 Project Workflow

1. Data Collection
2. Data Cleaning
3. Text Preprocessing
4. Exploratory Data Analysis (EDA)
5. TF-IDF Feature Extraction
6. Model Training
7. Model Evaluation
8. Streamlit Deployment

---

## 🧹 Text Preprocessing

* Convert text to lowercase
* Remove punctuation and special characters
* Remove stopwords
* Lemmatization
* TF-IDF Vectorization

---

## 🤖 Machine Learning Models

* Logistic Regression
* Decision Tree
* Random Forest (Final Model)

---

## 📊 Model Evaluation

Evaluation metrics used:

* Accuracy
* Precision
* Recall
* F1-Score
* Classification Report

---

## 📁 Project Structure

```
Consumer-Complaint-Classification/
│── app.py
│── random_forest_model.pkl
│── tfidf_vectorizer.pkl
│── label_encoder.pkl
│── requirements.txt
│── README.md
│── complaint_dataset.csv
└── notebooks/
```

---

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Consumer-Complaint-Classification.git
```

Move to the project folder:

```bash
cd Consumer-Complaint-Classification
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

---

## 💻 Application

Enter a customer complaint in the text box, click **Predict**, and the model will display the predicted complaint category.

---

## 📈 Future Improvements

* Deep Learning (LSTM/BERT)
* Multi-language complaint classification
* Explainable AI (SHAP/LIME)
* Cloud deployment using AWS or Azure
* REST API using FastAPI

---

## 👨‍💻 Author

**Shaik Ruhul Ameen**

* Data Science & AI Enthusiast
* Python | Machine Learning | NLP | Streamlit

---

## 📄 License

This project is licensed under the MIT License.
