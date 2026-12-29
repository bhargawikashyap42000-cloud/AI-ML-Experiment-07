import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Experiment 07 | Logistic Regression", page_icon="🧪", layout="wide")
st.title("Experiment 07: Logistic Regression")
st.caption("AI & Machine Learning Lab • Breast Cancer Dataset")

st.warning(
    "Educational demonstration only. This model is not a medical diagnostic tool "
    "and must not be used to make healthcare decisions."
)

@st.cache_resource
def train_model():
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = LogisticRegression(max_iter=2000)
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    prob = model.predict_proba(X_test_scaled)
    return data, scaler, model, X_test, y_test, pred, prob

data, scaler, model, X_test, y_test, y_pred, y_prob = train_model()

st.subheader("1. Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total records", f"{data.data.shape[0]:,}")
c2.metric("Input features", data.data.shape[1])
c3.metric("Test accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")

with st.expander("Understand the dataset"):
    st.write("X contains 30 tumour measurements (input features).")
    st.write("y contains the target class: 0 = malignant, 1 = benign.")
    st.dataframe(pd.DataFrame(data.data, columns=data.feature_names).head(10), use_container_width=True)

st.subheader("2. Model evaluation")
left, right = st.columns(2)
with left:
    st.write("**Confusion matrix**")
    cm = confusion_matrix(y_test, y_pred)
    st.dataframe(pd.DataFrame(cm, index=["Actual malignant (0)", "Actual benign (1)"],
                              columns=["Predicted malignant (0)", "Predicted benign (1)"]))
with right:
    st.write("**Classification report**")
    report = classification_report(y_test, y_pred, target_names=data.target_names, output_dict=True)
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

st.subheader("3. Try a prediction")
st.write("Choose a sample from the held-out test set to see the model's prediction.")
sample_idx = st.slider("Test sample number", 0, len(X_test)-1, 0)
sample = X_test[sample_idx].reshape(1, -1)
scaled_sample = scaler.transform(sample)
prediction = int(model.predict(scaled_sample)[0])
probability = model.predict_proba(scaled_sample)[0]
actual = int(y_test[sample_idx])
label = data.target_names[prediction]
actual_label = data.target_names[actual]

a, b, c = st.columns(3)
a.metric("Predicted class", label.title())
b.metric("Probability of benign", f"{probability[1]*100:.1f}%")
c.metric("Actual class", actual_label.title())
if prediction == actual:
    st.success("The prediction matches the actual dataset label.")
else:
    st.error("The prediction does not match the actual dataset label.")

st.subheader("4. Key concepts")
st.markdown("""
- **Train-test split:** separates data used for learning from data used for evaluation.
- **StandardScaler:** standardizes features using the training-set mean and standard deviation.
- **Logistic Regression:** estimates class probabilities for a classification task.
- **Decision threshold:** by default, a probability of 0.5 is used to choose between the two classes.
""")
