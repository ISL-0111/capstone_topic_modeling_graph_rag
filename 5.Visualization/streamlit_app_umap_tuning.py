import streamlit as st
import pandas as pd
import numpy as np
import umap
import plotly.express as px
import os

st.set_page_config(layout="wide", page_title="UMAP Tuner Pro")

# --- PATH CONFIGURATION ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

GMM_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "4.Clustering", "1.GMM", "output_train")
FROZEN_DIR = os.path.join(PROJECT_ROOT, "3.Dimensionality_Reduction", "1.PCA+UMAP", "output", "frozen_reducers_2324")

st.title("GMM Cluster Visualizer: Advanced UMAP Tuner")
st.sidebar.header("1. UMAP Geometry Settings")

# --- LOAD DATA ---
@st.cache_data
def load_data():
    emb_path = os.path.join(FROZEN_DIR, "embeddings_2324_pca256_umap30.npy")
    X = np.load(emb_path)
    csv_path = os.path.join(GMM_OUTPUT_DIR, "gmm_soft_probabilities_K100.csv")
    df = pd.read_csv(csv_path)
    return X, df

try:
    X, df_gmm = load_data()
    st.sidebar.success("Data Loaded Successfully")
except FileNotFoundError as e:
    st.error(f"Files not found. Check: {e}")
    st.stop()

# --- SIDEBAR CONTROLS ---
n_neighbors = st.sidebar.slider("n_neighbors (Global vs Local)", 5, 200, 60)
min_dist = st.sidebar.slider("min_dist (Clumpiness)", 0.0, 0.5, 0.0, 0.01)
metric = st.sidebar.selectbox("Distance Metric", ["correlation", "cosine", "euclidean"])

st.sidebar.header("2. Connectivity Settings")
local_con = st.sidebar.slider("local_connectivity", 1, 10, 1)
spread = st.sidebar.slider("spread", 0.1, 3.0, 1.0, 0.1)

st.sidebar.header("3. Visual Noise Filter")
# This filters points by GMM confidence
min_conf = st.sidebar.slider("Min GMM Confidence", 0.0, 1.0, 0.45)
use_subset = st.sidebar.checkbox("Use subset (10k rows) for speed", value=True)

# --- UMAP CALCULATION ---
@st.cache_data
def compute_umap(data, n, md, met, lc, sp):
    reducer = umap.UMAP(
        n_neighbors=n,
        min_dist=md,
        metric=met,
        local_connectivity=lc,
        spread=sp,
        set_op_mix_ratio=1.0, # Focuses on local fuzzy geometry
        random_state=42,
        n_jobs=-1
    )
    return reducer.fit_transform(data)

# Subset logic
if use_subset and len(X) > 10000:
    X_input = X[:10000]
    df_input = df_gmm.iloc[:10000].copy()
else:
    X_input = X
    df_input = df_gmm.copy()

with st.spinner(f"Computing 2D Projection..."):
    embedding_2d = compute_umap(X_input, n_neighbors, min_dist, metric, local_con, spread)

# --- DATAFRAME PREP & FILTERING ---
viz_df = pd.DataFrame({
    "UMAP 1": embedding_2d[:, 0],
    "UMAP 2": embedding_2d[:, 1],
    "Cluster": df_input["gmm_hard_label"].astype(str),
    "Confidence": df_input["max_probability"],
    "Company": df_input["companyname"] if "companyname" in df_input else "Unknown",
    "Text": df_input["text"].str.slice(0, 200) + "..."
})

# Filter out the "noise" (points where GMM isn't sure)
filtered_df = viz_df[viz_df["Confidence"] >= min_conf]

# --- PLOTTING ---
st.subheader(f"Showing {len(filtered_df)} points (Hidden {len(viz_df) - len(filtered_df)} low-confidence points)")

fig = px.scatter(
    filtered_df, x="UMAP 1", y="UMAP 2", 
    color="Cluster",
    hover_data=["Company", "Confidence", "Text"],
    height=800,
    template="plotly_dark",
    color_discrete_sequence=px.colors.qualitative.Alphabet # Better for many clusters
)

fig.update_traces(marker=dict(size=4)) # Smaller markers look cleaner
st.plotly_chart(fig, use_container_width=True)

# --- SAVE BUTTON ---
if st.button("Save these Coordinates"):
    save_path = os.path.join(GMM_OUTPUT_DIR, "embedding_2d_K100_TUNED.npy")
    # Note: If saving from a filtered view, you might want to reconsider 
    # if you need coordinates for the WHOLE dataset or just the high-conf ones.
    # Here we save the current computed batch.
    np.save(save_path, embedding_2d)
    st.success(f"Saved to {save_path}")