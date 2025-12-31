import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Outpatient Attendance Prediction", layout="centered")

st.title("Predictive Analysis of Outpatient Appointment Attendance")
st.write("Decision Tree vs Naive Bayes")

uploaded_file = st.file_uploader("Upload Medical Appointment Dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Clean target column
    df['No-show'] = df['No-show'].str.strip()
    df['No-show'] = df['No-show'].map({'Yes': 1, 'No': 0})
    df = df.dropna()

    # Encode categorical
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])

    # Features and target
    X = df[['Gender','Age','Scholarship','Hipertension',
            'Diabetes','Alcoholism','Handcap','SMS_received']]
    y = df['No-show']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_pred)

    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_pred)

    st.subheader("Model Accuracy")
    st.write(f"Decision Tree Accuracy: **{dt_acc:.2f}**")
    st.write(f"Naive Bayes Accuracy: **{nb_acc:.2f}**")

    # Accuracy comparison graph
    st.subheader("Accuracy Comparison Graph")
    plt.figure()
    plt.bar(["Decision Tree", "Naive Bayes"], [dt_acc, nb_acc])
    plt.ylabel("Accuracy")
    plt.xlabel("Algorithm")
    st.pyplot(plt)

    # Prediction comparison graph
    st.subheader("Prediction Outcome Comparison")
    dt_counts = pd.Series(dt_pred).value_counts()
    nb_counts = pd.Series(nb_pred).value_counts()

    plt.figure()
    plt.bar(["DT Show", "DT No-Show"], dt_counts.sort_index())
    plt.bar(["NB Show", "NB No-Show"], nb_counts.sort_index())
    plt.ylabel("Prediction Count")
    st.pyplot(plt)

    # Conclusion
    st.subheader("Conclusion")
    if dt_acc > nb_acc:
        st.success("Decision Tree performs better with higher accuracy for predicting appointment attendance.")
    else:
        st.success("Naive Bayes performs better for this dataset.")
