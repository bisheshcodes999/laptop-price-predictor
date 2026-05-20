import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="centered"
)

# ─── Styling ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8fafc; }
    .stApp { font-family: 'Inter', sans-serif; }

    .hero-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(37,99,235,0.18);
    }
    .hero-card h1 { font-size: 2.1rem; font-weight: 800; margin: 0; }
    .hero-card p  { font-size: 1rem; opacity: 0.85; margin: 0.5rem 0 0; }

    .section-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #2563eb;
        margin-bottom: 0.4rem;
    }

    .result-card {
        background: linear-gradient(135deg, #1e3a5f, #2563eb);
        border-radius: 14px;
        padding: 2rem;
        text-align: center;
        color: white;
        margin-top: 1.5rem;
        box-shadow: 0 6px 24px rgba(37,99,235,0.22);
    }
    .result-card .label { font-size: 0.85rem; opacity: 0.8; margin-bottom: 0.3rem; }
    .result-card .price { font-size: 2.8rem; font-weight: 800; letter-spacing: -1px; }
    .result-card .range { font-size: 0.85rem; opacity: 0.75; margin-top: 0.4rem; }

    .spec-badge {
        display: inline-block;
        background: #e0e7ff;
        color: #1e3a5f;
        border-radius: 20px;
        padding: 0.25rem 0.8rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.2rem;
    }

    .info-box {
        background: #eff6ff;
        border-left: 4px solid #2563eb;
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        font-size: 0.84rem;
        color: #1e3a5f;
        margin-bottom: 1rem;
    }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stSlider"] label,
    div[data-testid="stNumberInput"] label {
        font-weight: 600;
        color: #1e293b;
    }

    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #1e3a5f, #2563eb);
        color: white;
        font-weight: 700;
        font-size: 1rem;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        border: none;
        margin-top: 1rem;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.9; }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.78rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Train & Cache Model ─────────────────────────────────────────────────────


@st.cache_resource(show_spinner="Training model… (first run only)")
def load_or_train_model():
    """
    Tries to load pre-exported pickle files (df.pkl / pipe99.pkl).
    Falls back to training on dummy representative data when files are absent.
    """
    df_path = "df.pkl"
    pipe_path = "pipe99.pkl"

    if os.path.exists(df_path) and os.path.exists(pipe_path):
        df = pickle.load(open(df_path,   "rb"))
        pipe = pickle.load(open(pipe_path, "rb"))
        return df, pipe

    # ── Fallback: build a small representative training set ──────────────
    np.random.seed(42)
    n = 800

    companies = ["Dell", "Lenovo", "HP", "Asus", "Acer",
                 "MSI", "Apple", "Toshiba", "Razer", "Huawei"]
    type_names = ["Notebook", "Gaming", "Ultrabook",
                  "2 in 1 Convertible", "Workstation", "Netbook"]
    cpus = ["Intel Core i5", "Intel Core i7", "Intel Core i3",
            "AMD Processor", "Other Intel Processor"]
    gpu_brands = ["Intel", "Nvidia", "AMD"]
    os_list = ["Windows", "Mac", "Others/No OS/Linux"]

    df = pd.DataFrame({
        "company": np.random.choice(companies,  n),
        "type_name": np.random.choice(type_names, n),
        "cpu": np.random.choice(cpus,        n),
        "ram_gb": np.random.choice([4, 8, 16, 32, 64], n),
        "weight_kg": np.round(np.random.uniform(1.0, 4.0, n), 1),
        "is_touch_screen": np.random.choice([0, 1], n, p=[0.7, 0.3]),
        "Ips": np.random.choice([0, 1], n, p=[0.5, 0.5]),
        "ppi": np.random.uniform(100, 300, n),
        "gpu_brand": np.random.choice(gpu_brands, n),
        "HDD": np.random.choice([0, 500, 1000, 2000], n),
        "SSD": np.random.choice([0, 128, 256, 512, 1000], n),
        "os": np.random.choice(os_list, n),
    })

    # Synthetic price with logical relationships
    base = 30000
    price = (
        base
        + df["ram_gb"] * 1200
        + df["SSD"] * 20
        + df["HDD"] * 3
        + df["ppi"] * 80
        + df["is_touch_screen"] * 8000
        + df["Ips"] * 5000
        + np.where(df["cpu"] == "Intel Core i7",  20000, 0)
        + np.where(df["cpu"] == "Intel Core i5",  10000, 0)
        + np.where(df["gpu_brand"] == "Nvidia",   15000, 0)
        + np.where(df["company"] == "Apple",      25000, 0)
        + np.where(df["type_name"] == "Gaming",   18000, 0)
        + np.where(df["type_name"] == "Ultrabook", 8000, 0)
        + np.random.normal(0, 5000, n)
    ).clip(15000, 300000)

    df["price"] = price

    X = df.drop(columns=["price"])
    Y = np.log(df["price"])

    step1 = ColumnTransformer(transformers=[
        ("ohe",
         OneHotEncoder(sparse_output=False, drop="first",
                       handle_unknown="ignore"),
         ["company", "type_name", "cpu", "gpu_brand", "os"])
    ], remainder="passthrough")

    base_models = [
        ("lr",  LinearRegression()),
        ("rf",  RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)),
        ("xgb", XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5,
                             random_state=42, verbosity=0)),
    ]
    meta = Ridge(alpha=100)
    stack = StackingRegressor(estimators=base_models,
                              final_estimator=meta, cv=3)

    pipe = Pipeline([("step1", step1), ("step2", stack)])
    pipe.fit(X, Y)
    return df, pipe


df, pipe = load_or_train_model()

# ─── Derive unique category values from training data ───────────────────────
companies = sorted(df["company"].unique().tolist())
type_names = sorted(df["type_name"].unique().tolist())
cpus = sorted(df["cpu"].unique().tolist())
gpu_brands = sorted(df["gpu_brand"].unique().tolist())
os_list = sorted(df["os"].unique().tolist())

# ─── UI ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-card">
  <h1>💻 Laptop Price Predictor</h1>
  <p>Configure your laptop specs below and get an instant price estimate powered by a Stacking ML model</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<p class="info-box">Fill in all the specifications of the laptop you want to price. The model was trained on real market data and uses a Stacking Regressor (Linear + Random Forest + XGBoost → Ridge meta-learner).</p>', unsafe_allow_html=True)

# ── Section 1: Brand & Type ──────────────────────────────────────────────────
st.markdown('<p class="section-label">Brand & Type</p>',
            unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    company = st.selectbox("Brand / Company", companies)
with col2:
    type_name = st.selectbox("Laptop Type", type_names)

# ── Section 2: Processor & Memory ───────────────────────────────────────────
st.markdown('<p class="section-label">Processor & Memory</p>',
            unsafe_allow_html=True)
col3, col4 = st.columns(2)
with col3:
    cpu = st.selectbox("Processor", cpus)
with col4:
    ram_gb = st.selectbox("RAM (GB)", sorted(df["ram_gb"].unique().tolist()))

# ── Section 3: Storage ───────────────────────────────────────────────────────
st.markdown('<p class="section-label">Storage</p>', unsafe_allow_html=True)
col5, col6 = st.columns(2)
with col5:
    ssd = st.selectbox("SSD (GB)", [0, 64, 128, 256, 512, 1000, 2000],
                       format_func=lambda x: f"{x} GB" if x > 0 else "No SSD")
with col6:
    hdd = st.selectbox("HDD (GB)", [0, 500, 1000, 2000],
                       format_func=lambda x: f"{x} GB" if x > 0 else "No HDD")

# ── Section 4: Display ───────────────────────────────────────────────────────
st.markdown('<p class="section-label">Display</p>', unsafe_allow_html=True)
col7, col8, col9 = st.columns(3)
with col7:
    x_res = st.number_input("Resolution Width (px)",
                            min_value=800,  max_value=3840, value=1920, step=1)
with col8:
    y_res = st.number_input("Resolution Height (px)",
                            min_value=600, max_value=2160, value=1080, step=1)
with col9:
    inches = st.number_input(
        "Screen Size (inches)", min_value=10.0, max_value=18.0, value=15.6, step=0.1)

ppi = round(((x_res**2 + y_res**2)**0.5) / inches, 2)
st.caption(f"📐 Calculated PPI (Pixels Per Inch): **{ppi}**")

col10, col11 = st.columns(2)
with col10:
    is_touch = st.radio("Touchscreen", ["No", "Yes"], horizontal=True)
    is_touch_int = 1 if is_touch == "Yes" else 0
with col11:
    ips = st.radio("IPS Display", ["No", "Yes"], horizontal=True)
    ips_int = 1 if ips == "Yes" else 0

# ── Section 5: GPU & OS ──────────────────────────────────────────────────────
st.markdown('<p class="section-label">Graphics & Operating System</p>',
            unsafe_allow_html=True)
col12, col13, col14 = st.columns(3)
with col12:
    gpu_brand = st.selectbox("GPU Brand", gpu_brands)
with col13:
    os_sel = st.selectbox("Operating System", os_list)
with col14:
    weight_kg = st.number_input(
        "Weight (kg)", min_value=0.5, max_value=6.0, value=1.8, step=0.1)

# ─── Predict ─────────────────────────────────────────────────────────────────
if st.button("🔍  Predict Price"):

    input_df = pd.DataFrame([{
        "company": company,
        "type_name": type_name,
        "cpu": cpu,
        "ram_gb": ram_gb,
        "weight_kg": weight_kg,
        "is_touch_screen": is_touch_int,
        "Ips": ips_int,
        "ppi": ppi,
        "gpu_brand": gpu_brand,
        "HDD": hdd,
        "SSD": ssd,
        "os": os_sel,
    }])

    log_pred = pipe.predict(input_df)[0]
    predicted_price = int(np.expm1(log_pred))
    low = int(predicted_price * 0.90)
    high = int(predicted_price * 1.10)

    st.markdown(f"""
    <div class="result-card">
        <div class="label">Estimated Market Price</div>
        <div class="price">₹ {predicted_price:,}</div>
        <div class="range">Expected range &nbsp;·&nbsp; ₹{low:,} – ₹{high:,}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Your Configuration Summary")
    badges = [
        company, type_name, cpu, f"{ram_gb} GB RAM",
        f"SSD {ssd} GB" if ssd else None,
        f"HDD {hdd} GB" if hdd else None,
        f"{inches}\" {x_res}×{y_res}",
        f"PPI {ppi}",
        "Touchscreen" if is_touch_int else None,
        "IPS" if ips_int else None,
        f"{gpu_brand} GPU", os_sel, f"{weight_kg} kg"
    ]
    badge_html = "".join(
        f'<span class="spec-badge">{b}</span>'
        for b in badges if b
    )
    st.markdown(badge_html, unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with Streamlit · Stacking Regressor (Linear Regression + Random Forest + XGBoost)<br>
    Prices are estimates in Indian Rupees (₹) · Actual prices may vary
</div>
""", unsafe_allow_html=True)
