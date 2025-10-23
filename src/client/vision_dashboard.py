import os
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from torchvision import models

# -------------------------------
# Dashboard setup
# -------------------------------
st.set_page_config(page_title="AI Vision Inspection System", layout="wide")
st.title("🧠 AI Vision Inspection Dashboard")

st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Model path", "models/defect_detection_model.pth")
training_log = st.sidebar.text_input("Training log", "logs/training_metrics.csv")
label_csv = st.sidebar.text_input("Label CSV", "data/labels.csv")

# -------------------------------
# Load trained model
# -------------------------------
@st.cache_resource
def load_model(model_path):
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

if os.path.exists(model_path):
    model = load_model(model_path)
    st.sidebar.success("✅ Model loaded successfully.")
else:
    st.sidebar.warning("⚠️ Model file not found.")
    model = None

# -------------------------------
# 1️⃣ Labeling progress section
# -------------------------------
st.header("📦 Labeling Progress")

if os.path.exists(label_csv):
    df_labels = pd.read_csv(label_csv, header=None, names=["filename", "label"])
    total = len(df_labels)
    defects = len(df_labels[df_labels["label"] == 1])
    no_defects = len(df_labels[df_labels["label"] == 0])

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Labeled", total)
    c2.metric("Defect", defects)
    c3.metric("No Defect", no_defects)
else:
    st.warning("No label file found.")

st.markdown("---")

# -------------------------------
# 2️⃣ Training performance section
# -------------------------------
st.header("📈 Training Metrics")

if os.path.exists(training_log):
    df_metrics = pd.read_csv(training_log)
    if "epoch" in df_metrics.columns:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3))
        ax[0].plot(df_metrics["epoch"], df_metrics["val_acc"], color="green", marker="o")
        ax[0].set_title("Validation Accuracy")
        ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Accuracy")

        ax[1].plot(df_metrics["epoch"], df_metrics["loss"], color="red", marker="o")
        ax[1].set_title("Training Loss")
        ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Loss")

        st.pyplot(fig)
    else:
        st.warning("Training log format invalid.")
else:
    st.warning("No training metrics found.")

st.markdown("---")

# -------------------------------
# 3️⃣ Live vision inspection section
# -------------------------------
st.header("🎥 Real-Time Vision Inspection")

st.markdown("Click **Start Camera** to begin real-time defect detection.")

if model:
    start = st.button("▶️ Start Camera")
    stop_placeholder = st.empty()
    frame_placeholder = st.empty()

    if start:
        cap = cv2.VideoCapture(0)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        labels = ["No Defect", "Defect"]

        st.info("Press `Stop Camera` to end the live stream.")
        stop = stop_placeholder.button("⏹ Stop Camera")

        while cap.isOpened() and not stop:
            ret, frame = cap.read()
            if not ret:
                st.error("Camera feed not available.")
                break

            # Convert and predict
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img)
            input_tensor = transform(pil_img).unsqueeze(0)
            with torch.no_grad():
                outputs = model(input_tensor)
                _, pred = torch.max(outputs, 1)
                label = labels[pred.item()]

            # Draw prediction
            color = (0, 255, 0) if label == "No Defect" else (255, 0, 0)
            cv2.putText(frame, f"{label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.rectangle(frame, (10, 10), (300, 60), color, 2)

            # Display
            frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            stop = stop_placeholder.button("⏹ Stop Camera")

        cap.release()
        cv2.destroyAllWindows()
        st.success("Camera stopped.")
else:
    st.warning("Load a valid model to start inference.")
