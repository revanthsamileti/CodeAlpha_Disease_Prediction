import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go

# Set page config
st.set_page_config(page_title="Disease Prediction Dashboard", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;1,600&family=Courier+Prime&display=swap');
    
    .stApp {
        background-color: #f4ecd8;
        background-image: url("https://www.transparenttextures.com/patterns/old-wall.png");
        color: #3e3222;
        font-family: 'Courier Prime', monospace;
    }
    .main-header {
        font-family: 'Playfair Display', serif;
        color: #4a3c31;
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 10px;
        text-shadow: 1px 1px 2px #d3c5b3;
        border-bottom: 2px solid #8b7355;
        padding-bottom: 15px;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #5c4e40;
        margin-bottom: 40px;
        font-style: italic;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0px;
        height: 3em;
        font-weight: bold;
        background-color: #c4a482;
        color: #3e3222 !important;
        border: 2px solid #8b7355;
        box-shadow: 4px 4px 0px #8b7355;
        transition: all 0.1s;
    }
    .stButton>button:hover {
        transform: translate(2px, 2px);
        box-shadow: 2px 2px 0px #8b7355;
        background-color: #c4a482;
        color: #3e3222 !important;
        border: 2px solid #8b7355;
    }
    /* Streamlit Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #faeedd !important;
        border-right: 2px solid #8b7355;
    }
    /* Metric boxes */
    [data-testid="stMetric"] {
        background-color: #fdfaf4;
        border: 2px solid #8b7355;
        padding: 15px;
        box-shadow: 4px 4px 0px rgba(139, 115, 85, 0.4);
    }
    p, label {
        color: #3e3222 !important;
    }
</style>
<h1 class="main-header">🏥 Disease Prediction Dashboard</h1>
<p class="sub-header">Predict tumor malignancy in real-time using an advanced Voting Classifier Ensemble.</p>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    if not os.path.exists('disease_model.pkl'):
        return None
    return joblib.load('disease_model.pkl')

model_data = load_model()

if model_data is None:
    st.error("Model not found! Please run `python train_model.py` first.")
else:
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    # Sidebar for inputs
    st.sidebar.header("Input Patient Data")
    st.sidebar.markdown("Adjust the values below to see real-time predictions.")
    
    # To avoid clutter, we'll only take the 'mean' features as inputs and fill the rest with mean dataset values
    # Or we group them. The dataset has 30 features (mean, error, worst) for 10 attributes.
    # Let's provide sliders for the 10 'mean' attributes and set others to average.
    
    mean_features = [f for f in feature_names if 'mean' in f]
    other_features = [f for f in feature_names if 'mean' not in f]
    
    input_data = {}
    
    for f in mean_features:
        # Generic ranges based on typical breast cancer dataset values
        input_data[f] = st.sidebar.slider(f, min_value=0.0, max_value=30.0, value=15.0, step=0.1)
        
    # Fill others with somewhat standard dummy values for the sake of the dashboard
    for f in other_features:
        input_data[f] = 0.5 
        
    # Prepare input array
    input_df = pd.DataFrame([input_data])[feature_names] # Ensure correct order
    
    # Predict Button
    if st.button("Predict Disease Probability", type="primary"):
        # Scale
        scaled_input = scaler.transform(input_df)
        
        # Predict
        prob = model.predict_proba(scaled_input)[0]
        malignant_prob = prob[1] * 100
        benign_prob = prob[0] * 100
        
        # Display Results
        st.markdown("### Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if malignant_prob > 50:
                st.error(f"**High Risk**: The tumor is predicted to be Malignant.")
            else:
                st.success(f"**Low Risk**: The tumor is predicted to be Benign.")
                
            st.metric("Malignant Probability", f"{malignant_prob:.1f}%")
            st.metric("Benign Probability", f"{benign_prob:.1f}%")
            
        with col2:
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = malignant_prob,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Malignancy Risk (%)"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkred" if malignant_prob > 50 else "darkgreen"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgreen"},
                        {'range': [50, 100], 'color': "lightcoral"}],
                }
            ))
            st.plotly_chart(fig)
            
    st.markdown("---")
    st.markdown("**Note:** This dashboard is for educational purposes as part of the CodeAlpha ML Internship.")
