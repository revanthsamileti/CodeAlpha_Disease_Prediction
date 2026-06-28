---
title: CodeAlpha Disease Prediction
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: streamlit
app_file: app.py
pinned: false
---

# Task 4: Disease Prediction

🎉 **Live Interactive Demo:** [CodeAlpha Disease Prediction App on Hugging Face](https://huggingface.co/spaces/rexrevanth/CodeAlpha-Disease-Prediction)

This folder contains the solution for the Disease Prediction task.from Medical Data task.

## Objective
Predict the possibility of diseases based on patient data (Breast Cancer).

## Features & Uniqueness
- **Dataset**: Utilizes the Breast Cancer Wisconsin dataset (loaded automatically via `scikit-learn`).
- **Advanced Ensemble Model**: Instead of using a single algorithm, we built a **Voting Classifier** that combines the predictions of Logistic Regression, Support Vector Machine (SVM), Random Forest, and XGBoost to achieve maximum accuracy.
- **Interactive Dashboard**: The final model is integrated into a modern **Streamlit** dashboard. You can adjust patient metrics (like mean radius, texture, etc.) using interactive sliders and see a real-time risk assessment along with a visual probability gauge chart.

## How to Run

### Step 1: Train the Model
First, run the training script to evaluate the Voting Classifier and save the model to a `.pkl` file.
```bash
python train_model.py
```

### Step 2: Launch the Interactive Dashboard
Once the model is saved, run the Streamlit application to start the web dashboard:
```bash
streamlit run app.py
```
This will open a new tab in your browser where you can interact with the disease prediction model!
