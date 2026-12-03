from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Crop Recommendation (SVM)", page_icon="🌱", layout="centered")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


@st.cache_resource
def load_model():
    here = Path(__file__).parent
    path = here / "Crop_recommendation.csv"
    if not path.exists():
        path = here / "data" / "Crop_recommendation.csv"
    df = pd.read_csv(path)
    X, y = df[FEATURES], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1, gamma=1, probability=True, random_state=42)),
    ]).fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc, df


model, acc, df = load_model()

st.title("🌱 Soil Fertility & Crop Recommendation")
st.write("Enter soil and weather values. The SVM model will suggest the best crop.")
st.caption(f"Model: SVM (RBF kernel, C=1, gamma=1)  |  Test accuracy: {acc * 100:.2f}%")

st.subheader("Soil nutrients")
c1, c2, c3 = st.columns(3)
N = c1.slider("Nitrogen (N)", 0, 140, 90)
P = c2.slider("Phosphorus (P)", 5, 145, 42)
K = c3.slider("Potassium (K)", 5, 205, 43)

st.subheader("Weather and soil pH")
c4, c5 = st.columns(2)
temperature = c4.slider("Temperature (°C)", 8.0, 44.0, 21.0, 0.1)
humidity = c5.slider("Humidity (%)", 14.0, 100.0, 82.0, 0.1)
c6, c7 = st.columns(2)
ph = c6.slider("Soil pH", 3.5, 10.0, 6.5, 0.1)
rainfall = c7.slider("Rainfall (mm)", 20.0, 300.0, 200.0, 1.0)

if st.button("Recommend crop", type="primary"):
    row = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=FEATURES)
    probs = pd.Series(model.predict_proba(row)[0], index=model.classes_).sort_values(ascending=False)
    st.success(f"Recommended crop: **{probs.index[0].title()}**")
    st.write("Top 3 matches")
    top = probs.head(3).rename("Confidence")
    st.bar_chart(top)
    for crop, p in top.items():
        st.write(f"- {crop.title()}: {p * 100:.1f}%")

with st.expander("About this project"):
    st.write(
        f"Dataset: {len(df):,} records, {df['label'].nunique()} crops. "
        "Inputs: N, P, K, temperature, humidity, pH, rainfall. "
        "Data is scaled with StandardScaler before the SVM."
    )
