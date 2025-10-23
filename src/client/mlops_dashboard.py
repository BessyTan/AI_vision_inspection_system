import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import random
from PIL import Image

st.set_page_config(page_title="AI Vision Inspection Dashboard", layout="wide")
st.title("🧠 AI Vision Inspection System Dashboard")

# ------------------------
# Paths (can be adjusted)
# ------------------------
label_csv = st.text_input("📄 Path to labels.csv", "data/labels.csv")
image_dir = st.text_input("🖼️ Path to labeled images", "data/unlabeled_images")
training_log = st.text_input("📈 Path to training log file", "logs/training_metrics.csv")

st.markdown("---")

# ------------------------
# 1️⃣ Labeling Progress
# ------------------------
st.header("📦 Labeling Progress")

if os.path.exists(label_csv):
    df = pd.read_csv(label_csv, header=None, names=["filename", "label"])
    total = len(df)
    defects = len(df[df["label"] == 1])
    no_defects = len(df[df["label"] == 0])

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Labeled", total)
    col2.metric("Defect Images", defects)
    col3.metric("No Defect Images", no_defects)

    st.subheader("📸 Sample Images")
    for label, label_name in [(1, "Defect"), (0, "No Defect")]:
        subset = df[df["label"] == label]
        st.markdown(f"#### {label_name}")
        if len(subset) > 0:
            samples = random.sample(list(subset["filename"]), min(3, len(subset)))
            cols = st.columns(len(samples))
            for col, img_name in zip(cols, samples):
                img_path = os.path.join(image_dir, img_name)
                if os.path.exists(img_path):
                    col.image(Image.open(img_path), caption=img_name, width=150)
        else:
            st.write(f"No {label_name.lower()} images yet.")
else:
    st.warning("⚠️ labels.csv not found. Please provide a valid path.")

st.markdown("---")

# ------------------------
# 2️⃣ Training Performance
# ------------------------
st.header("📊 Training Performance")

if os.path.exists(training_log):
    df_metrics = pd.read_csv(training_log)

    st.write("### Training Metrics Summary")
    last_row = df_metrics.iloc[-1]
    st.metric("Final Accuracy", f"{last_row['val_acc']*100:.2f}%")
    st.metric("Final Loss", f"{last_row['loss']:.4f}")

    # Plot accuracy and loss over epochs
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(df_metrics["epoch"], df_metrics["val_acc"], marker='o', color='green')
    ax[0].set_title("Validation Accuracy")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")

    ax[1].plot(df_metrics["epoch"], df_metrics["loss"], marker='o', color='red')
    ax[1].set_title("Training Loss")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")

    st.pyplot(fig)
else:
    st.warning("⚠️ No training log found yet. Run training to generate metrics.")

st.markdown("---")

st.info("💡 Tip: Keep this dashboard open while labeling or training — it updates in real-time!")
