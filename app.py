import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# ==========================
# Judul
# ==========================
st.set_page_config(page_title="Iris Flower Classification", page_icon="🌸")

st.title("🌸 Iris Flower Classification")
st.write("**Tugas Sesi 14 - Muhammad Nadjariel Baldan**")

# ==========================
# Load Dataset
# ==========================
@st.cache_data
def load_data():
    iris = load_iris()

    X = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    y = iris.target

    return X, y, iris.target_names

X, y, target_names = load_data()

# ==========================
# Training Model
# ==========================
@st.cache_resource
def train_model():
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model

model = train_model()

# ==========================
# Sidebar
# ==========================
st.sidebar.header("Input Nilai")

sepal_length = st.sidebar.slider(
    "Sepal Length (cm)",
    min_value=float(X.iloc[:,0].min()),
    max_value=float(X.iloc[:,0].max()),
    value=float(X.iloc[:,0].mean())
)

sepal_width = st.sidebar.slider(
    "Sepal Width (cm)",
    min_value=float(X.iloc[:,1].min()),
    max_value=float(X.iloc[:,1].max()),
    value=float(X.iloc[:,1].mean())
)

petal_length = st.sidebar.slider(
    "Petal Length (cm)",
    min_value=float(X.iloc[:,2].min()),
    max_value=float(X.iloc[:,2].max()),
    value=float(X.iloc[:,2].mean())
)

petal_width = st.sidebar.slider(
    "Petal Width (cm)",
    min_value=float(X.iloc[:,3].min()),
    max_value=float(X.iloc[:,3].max()),
    value=float(X.iloc[:,3].mean())
)

# ==========================
# Data Input
# ==========================
input_data = pd.DataFrame(
    [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]],
    columns=X.columns
)

st.subheader("Data Input")

st.write(input_data)

# ==========================
# Prediksi
# ==========================
if st.button("Predict"):

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    st.success(
        f"Hasil Prediksi : **{target_names[prediction[0]]}**"
    )

    st.subheader("Probabilitas")

    prob_df = pd.DataFrame(
        probability.T,
        index=target_names,
        columns=["Probability"]
    )

    st.bar_chart(prob_df)

else:

    st.info("Silakan masukkan nilai pada sidebar kemudian klik tombol Predict.")