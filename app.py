import streamlit as st
import joblib
import re
import string
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------------------------
# Download NLTK Resources
# ---------------------------------

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# ---------------------------------
# Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Consumer Financial Complaint Classifier",
    page_icon="💳",
    layout="wide"
)

# ---------------------------------
# Custom CSS
# ---------------------------------

st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#0F2027,#203A43,#2C5364);
}

.main{
padding-top:15px;
}

.block-container{
background:rgba(255,255,255,0.08);
padding:30px;
border-radius:18px;
backdrop-filter: blur(12px);
box-shadow:0px 10px 25px rgba(0,0,0,0.35);
}

.title{
font-size:42px;
font-weight:bold;
text-align:center;
color:white;
}

.subtitle{
text-align:center;
font-size:18px;
color:#F1F1F1;
margin-bottom:25px;
}

div.stButton > button{
width:100%;
height:55px;
background:#00C9A7;
color:white;
font-size:18px;
font-weight:bold;
border-radius:10px;
border:none;
}

div.stButton > button:hover{
background:#0abde3;
color:white;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------
# Sidebar
# ---------------------------------

st.sidebar.title("💳 Complaint Classifier")

st.sidebar.markdown("---")

st.sidebar.header("📌 Project")

st.sidebar.write("""
Consumer Financial Complaint Classification
using Machine Learning.
""")

st.sidebar.markdown("---")

st.sidebar.header("🤖 Model")

st.sidebar.success("Logistic Regression")

st.sidebar.write("Vectorizer : TF-IDF")

st.sidebar.write("Accuracy : 87.69 %")

st.sidebar.markdown("---")

st.sidebar.header("📂 Complaint Categories")

st.sidebar.success("💳 Credit Card")

st.sidebar.success("📈 Credit Reporting")

st.sidebar.success("💰 Debt Collection")

st.sidebar.success("🏠 Mortgages & Loans")

st.sidebar.success("🏦 Retail Banking")

st.sidebar.markdown("---")

examples = {

"Credit Card":
"I was charged an annual fee on my credit card without my consent.",

"Credit Reporting":
"My credit report contains incorrect information and my credit score has dropped.",

"Debt Collection":
"A debt collector keeps calling me for a debt that does not belong to me.",

"Mortgages & Loans":
"My mortgage company charged an incorrect interest rate on my home loan.",

"Retail Banking":
"Money was deducted twice from my savings account after an ATM withdrawal."

}

choice = st.sidebar.selectbox(

"📝 Select Example",

["None",
 "Credit Card",
 "Credit Reporting",
 "Debt Collection",
 "Mortgages & Loans",
 "Retail Banking"]

)

default_text=""

if choice!="None":

    default_text=examples[choice]

st.sidebar.markdown("---")

st.sidebar.info("Developed using Streamlit + Scikit-Learn")

# ---------------------------------
# Load Model
# ---------------------------------

model = joblib.load("text_classifier_model.pkl")

vectorizer = joblib.load("tfidf_vectorizer.pkl")

label_encoder = joblib.load("label_encoder.pkl")

# ---------------------------------
# Text Preprocessing
# ---------------------------------

stop_words=set(stopwords.words("english"))

lemmatizer=WordNetLemmatizer()

def preprocess_text(text):

    text=text.lower()

    text=re.sub(r"<.*?>"," ",text)

    text=re.sub(r"http\S+|www\S+"," ",text)

    text=re.sub(r"\S+@\S+"," ",text)

    text=re.sub(r"\d+"," ",text)

    text=text.translate(str.maketrans("","",string.punctuation))

    text=re.sub(r"\s+"," ",text).strip()

    words=[

        lemmatizer.lemmatize(word)

        for word in text.split()

        if word not in stop_words

    ]

    return " ".join(words)

# ---------------------------------
# Title
# ---------------------------------

st.markdown(

"<div class='title'>💳 Consumer Financial Complaint Classifier</div>",

unsafe_allow_html=True

)

st.markdown(

"<div class='subtitle'>Predict Financial Product Category from Customer Complaint Text Developed by Ruhulameen</div>",

unsafe_allow_html=True

)
# ---------------------------------
# Complaint Input
# ---------------------------------

complaint = st.text_area(
    "📝 Enter Customer Complaint",
    value=default_text,
    height=220,
    placeholder="Enter customer complaint here..."
)

# ---------------------------------
# Prediction
# ---------------------------------

if st.button("🔍 Predict Category"):

    if complaint.strip() == "":

        st.warning("⚠ Please enter a complaint.")

    else:

        # Preprocess
        clean_text = preprocess_text(complaint)

        # TF-IDF Vectorization
        vector = vectorizer.transform([clean_text])

        # Prediction
        prediction = model.predict(vector)

        category = label_encoder.inverse_transform(prediction)[0]

        # Display Prediction
        st.success(f"## ✅ Predicted Category")

        st.markdown(
            f"""
            <div style="
            background:#00C9A7;
            padding:18px;
            border-radius:12px;
            text-align:center;
            font-size:28px;
            font-weight:bold;
            color:white;">
            {category.upper()}
            </div>
            """,
            unsafe_allow_html=True
        )

        # ---------------------------------
        # Confidence Score
        # ---------------------------------

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(vector)[0]

            confidence = max(probabilities) * 100

            st.write("")

            st.subheader("🎯 Confidence Score")

            st.progress(float(max(probabilities)))

            st.success(f"{confidence:.2f}%")

            # ---------------------------------
            # Probability Table
            # ---------------------------------

            st.subheader("📊 Prediction Probabilities")

            prob_df = pd.DataFrame({

                "Category": label_encoder.classes_,

                "Probability (%)": [
                    round(i * 100, 2)
                    for i in probabilities
                ]

            })

            prob_df = prob_df.sort_values(
                by="Probability (%)",
                ascending=False
            )

            st.dataframe(
                prob_df,
                use_container_width=True,
                hide_index=True
            )

            # ---------------------------------
            # Bar Chart
            # ---------------------------------

            st.subheader("📈 Probability Distribution")

            chart_df = prob_df.set_index("Category")

            st.bar_chart(chart_df)

# ---------------------------------
# Footer
# ---------------------------------

st.write("")

st.markdown("---")

st.markdown(
"""
<div style='text-align:center;color:white;'>

### 💳 Consumer Financial Complaint Classification

Built using

**Streamlit | Scikit-Learn | TF-IDF | Logistic Regression**

---

👩‍💻 Machine Learning Capstone Project

</div>
""",
unsafe_allow_html=True
)