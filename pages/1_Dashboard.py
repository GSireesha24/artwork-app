import streamlit as st
import plotly.express as px
import pandas as pd
from model import load_data, train_model

st.set_page_config(layout="wide")

# Load data
df, le_style, le_medium = load_data()
model, features, acc = train_model(df)

# Load original data for labels
original_df = pd.read_csv("data/artwork_metadata.csv")

# ================= TITLE =================
st.markdown(
    "<h1 style='color:#6C63FF;'>🎨 Artwork Analytics Dashboard</h1>",
    unsafe_allow_html=True
)

# ============================================================
# 🎛 FILTERS (ONLY 2)
# ============================================================

st.sidebar.title("🎛 Filters")

selected_styles = st.sidebar.multiselect(
    "Art Style",
    options=original_df["art_style"].unique(),
    default=original_df["art_style"].unique()
)

selected_mediums = st.sidebar.multiselect(
    "Medium",
    options=original_df["medium"].unique(),
    default=original_df["medium"].unique()
)

# Encode for filtering
style_encoded = [le_style.transform([s])[0] for s in selected_styles]
medium_encoded = [le_medium.transform([m])[0] for m in selected_mediums]

# Apply filters
filtered_df = df[
    (df["art_style"].isin(style_encoded)) &
    (df["medium"].isin(medium_encoded))
].copy()

# Convert encoded → labels
filtered_df["art_style_label"] = filtered_df["art_style"].map(
    dict(enumerate(le_style.classes_))
)

filtered_df["medium_label"] = filtered_df["medium"].map(
    dict(enumerate(le_medium.classes_))
)

# ============================================================
# KPI SECTION (NO ACCURACY)
# ============================================================

col1, col2, col3 = st.columns(3)

col1.metric("🎯 Total Artworks", len(filtered_df))
col2.metric("🛒 Sold Artworks", int(filtered_df["sold_flag"].sum()))
col3.metric("❌ Not Sold", int(len(filtered_df) - filtered_df["sold_flag"].sum()))



# ============================================================
# 🎨 ARTIST & PROFILE OVERVIEW
# ============================================================

st.subheader("🎨 Artist & Profile Overview")

col1, col2 = st.columns(2)

# Art Style Bar Chart
style_counts = filtered_df["art_style_label"].value_counts().reset_index()
style_counts.columns = ["Art Style", "Count"]

fig1 = px.bar(
    style_counts,
    x="Art Style",
    y="Count",
    title="Art Style vs Number of Artworks",
    template="plotly_dark"
)
col1.plotly_chart(fig1, use_container_width=True)

# Medium Donut Chart
medium_counts = filtered_df["medium_label"].value_counts().reset_index()
medium_counts.columns = ["Medium", "Count"]

fig2 = px.pie(
    medium_counts,
    names="Medium",
    values="Count",
    hole=0.5,
    title="Medium Distribution",
    template="plotly_dark"
)
col2.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# ============================================================
# 📊 ENGAGEMENT PERFORMANCE
# ============================================================

st.subheader("📊 Artwork Engagement Performance")

sold_counts = filtered_df["sold_flag"].value_counts().reset_index()
sold_counts.columns = ["Sold Flag", "Count"]

fig3 = px.pie(
    sold_counts,
    names="Sold Flag",
    values="Count",
    title="Sold vs Not Sold Artworks",
    template="plotly_dark",
    color="Sold Flag",
    color_discrete_map={0: "red", 1: "green"}
)

st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# ============================================================
# 🔮 POPULARITY INSIGHTS
# ============================================================

st.subheader("🔮 Artwork Popularity Insights")

filtered_df["experience_group"] = pd.cut(
    filtered_df["artist_experience_years"],
    bins=[0, 5, 10, 20, 50],
    labels=["Beginner", "Intermediate", "Experienced", "Expert"]
)

exp_group = filtered_df.groupby("experience_group")["likes"].mean().reset_index()

fig4 = px.bar(
    exp_group,
    x="experience_group",
    y="likes",
    title="Engagement Score by Artist Experience Group",
    template="plotly_dark"
)

st.plotly_chart(fig4, use_container_width=True)