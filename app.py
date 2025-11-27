import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import tensorflow as tf
from pathlib import Path
import json
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import base64

# Import our custom modules
import sys
sys.path.append('src')
from model import LightweightFractureModel
from medical_guidance import FractureGuidanceSystem

# Page config
st.set_page_config(
    page_title="Fracture Detection AI",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .success-box {
        background-color: #e8f5e8;
        border-left: 5px solid #4caf50;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .info-box {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained fracture detection model"""
    try:
        model_path = Path("models/fracture_model.h5")
        if model_path.exists():
            model = tf.keras.models.load_model(str(model_path))
            
            # Load label encoder
            encoder_path = Path("models/label_encoder.pkl")
            if encoder_path.exists():
                label_encoder = joblib.load(str(encoder_path))
                return model, label_encoder
            else:
                # Create default label encoder
                from sklearn.preprocessing import LabelEncoder
                label_encoder = LabelEncoder()
                label_encoder.classes_ = np.array(['normal', 'fractured'])
                return model, label_encoder
        else:
            st.warning("⚠️ Trained model not found. Please train the model first by running `python src/train_model.py`")
            return None, None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

@st.cache_resource
def load_guidance_system():
    """Load the medical guidance system"""
    return FractureGuidanceSystem()

def preprocess_image(image):
    """Preprocess uploaded image for model prediction"""
    try:
        # Convert PIL image to numpy array
        img_array = np.array(image)
        
        # Resize to model input size
        img_resized = cv2.resize(img_array, (224, 224))
        
        # Normalize pixel values
        img_normalized = img_resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        return img_batch
    except Exception as e:
        st.error(f"Error preprocessing image: {e}")
        return None

def make_prediction(model, label_encoder, image):
    """Make fracture prediction on uploaded image"""
    try:
        processed_image = preprocess_image(image)
        if processed_image is None:
            return None
        
        # Make prediction
        prediction = model.predict(processed_image, verbose=0)
        
        # Get predicted class and confidence
        predicted_class_idx = np.argmax(prediction[0])
        confidence = float(np.max(prediction[0]))
        
        # Get class label
        predicted_class = label_encoder.classes_[predicted_class_idx]
        
        # Get all probabilities
        probabilities = {
            label_encoder.classes_[i]: float(prediction[0][i]) 
            for i in range(len(label_encoder.classes_))
        }
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities
        }
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None

def display_prediction_results(prediction_result):
    """Display prediction results with visualizations"""
    if prediction_result is None:
        return
    
    # Main prediction display
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🔍 Detection Results")
        
        # Determine if fracture is detected
        is_fracture = prediction_result['predicted_class'] == 'fractured'
        confidence = prediction_result['confidence']
        
        if is_fracture:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.markdown(f"**⚠️ FRACTURE DETECTED**")
            st.markdown(f"**Confidence:** {confidence:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.markdown(f"**✅ NO FRACTURE DETECTED**")
            st.markdown(f"**Confidence:** {confidence:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 📊 Prediction Confidence")
        
        # Create confidence chart
        labels = list(prediction_result['probabilities'].keys())
        values = list(prediction_result['probabilities'].values())
        
        fig = px.bar(
            x=labels,
            y=values,
            title="Model Confidence Scores",
            color=values,
            color_continuous_scale="RdYlGn_r"
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    return is_fracture, confidence

def display_medical_guidance(is_fracture, confidence):
    """Display medical guidance based on prediction"""
    guidance_system = load_guidance_system()
    
    st.markdown("---")
    st.markdown("## 🏥 Medical Guidance")
    
    if is_fracture and confidence > 0.7:
        # High confidence fracture detection
        st.markdown('<div class="warning-box">', unsafe_allow_html=True)
        st.markdown("**⚠️ POTENTIAL FRACTURE DETECTED - SEEK IMMEDIATE MEDICAL ATTENTION**")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Default to ankle fracture with medium severity for demo
        fracture_type = "ankle_fracture"
        severity = "medium" if confidence > 0.8 else "low"
        
        guidance = guidance_system.get_guidance(fracture_type, severity)
        
        # Display guidance in tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🚨 Immediate Actions", 
            "💊 Medications", 
            "📋 Treatment Plan", 
            "⚠️ Warning Signs", 
            "📞 Emergency Contacts"
        ])
        
        with tab1:
            st.markdown("### Immediate Actions to Take:")
            for i, action in enumerate(guidance.immediate_actions, 1):
                st.markdown(f"{i}. {action}")
        
        with tab2:
            st.markdown("### Recommended Medications:")
            for med in guidance.medications:
                st.markdown(f"**{med['name']}**")
                st.markdown(f"- Dosage: {med['dosage']}")
                st.markdown(f"- Purpose: {med['purpose']}")
                st.markdown("---")
        
        with tab3:
            st.markdown("### Treatment Plan:")
            for i, treatment in enumerate(guidance.treatment_plan, 1):
                st.markdown(f"{i}. {treatment}")
            st.markdown(f"**Expected Recovery Time:** {guidance.recovery_time}")
        
        with tab4:
            st.markdown("### Watch for These Warning Signs:")
            for sign in guidance.warning_signs:
                st.markdown(f"⚠️ {sign}")
            
            st.markdown("### When to Seek Emergency Help:")
            for help_sign in guidance.when_to_seek_help:
                st.markdown(f"🚨 {help_sign}")
        
        with tab5:
            st.markdown("### Emergency Contacts:")
            contacts = guidance_system.get_emergency_contacts()
            for contact, number in contacts.items():
                st.markdown(f"**{contact}:** {number}")
    
    elif is_fracture and confidence <= 0.7:
        # Lower confidence - advise caution
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**ℹ️ POSSIBLE FRACTURE - RECOMMEND MEDICAL EVALUATION**")
        st.markdown("While the AI detected a potential fracture, the confidence is moderate. We recommend consulting with a healthcare professional for a proper diagnosis.")
        st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        # No fracture detected
        st.markdown('<div class="success-box">', unsafe_allow_html=True)
        st.markdown("**✅ NO FRACTURE DETECTED**")
        st.markdown("The AI analysis suggests no fracture is present. However, if you're experiencing pain or discomfort, consider consulting with a healthcare professional.")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Always show disclaimer
    st.markdown("---")
    st.markdown("### ⚠️ Medical Disclaimer")
    disclaimer = guidance_system.get_disclaimer()
    st.markdown(disclaimer)

def main():
    """Main Streamlit application"""
    # Header
    st.markdown('<div class="main-header">🦴 Fracture Detection AI</div>', unsafe_allow_html=True)
    st.markdown("### Upload an X-ray image to detect potential fractures and receive medical guidance")
    
    # Sidebar
    st.sidebar.markdown("## 📋 Instructions")
    st.sidebar.markdown("""
    1. Upload an X-ray image (JPG, PNG, JPEG)
    2. Wait for AI analysis
    3. Review detection results
    4. Follow medical guidance provided
    5. **Always consult a healthcare professional**
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("## ⚙️ Model Information")
    
    # Load model and guidance system
    model, label_encoder = load_model()
    
    if model is None:
        st.error("❌ Model not loaded. Please train the model first.")
        st.markdown("### 🚀 Getting Started")
        st.markdown("""
        To use this application:
        1. Install dependencies: `pip install -r requirements.txt`
        2. Train the model: `python src/train_model.py`
        3. Run this app: `streamlit run app.py`
        """)
        return
    
    st.sidebar.success("✅ Model loaded successfully")
    st.sidebar.markdown(f"**Classes:** {', '.join(label_encoder.classes_)}")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an X-ray image...",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a clear X-ray image for analysis"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 📸 Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded X-ray", use_column_width=True)
            
            # Image info
            st.markdown(f"**Filename:** {uploaded_file.name}")
            st.markdown(f"**Size:** {image.size}")
            st.markdown(f"**Mode:** {image.mode}")
        
        with col2:
            st.markdown("### 🤖 AI Analysis")
            
            # Make prediction
            with st.spinner("Analyzing image..."):
                prediction_result = make_prediction(model, label_encoder, image)
            
            if prediction_result:
                # Display results
                is_fracture, confidence = display_prediction_results(prediction_result)
                
                # Store results in session state for guidance
                st.session_state.prediction_result = prediction_result
                st.session_state.is_fracture = is_fracture
                st.session_state.confidence = confidence
        
        # Display medical guidance if prediction is available
        if hasattr(st.session_state, 'prediction_result'):
            display_medical_guidance(st.session_state.is_fracture, st.session_state.confidence)
    
    # Footer
    st.markdown("---")
    st.markdown("### 📊 About This Application")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**🎯 Purpose**")
        st.markdown("AI-powered fracture detection to assist in medical diagnosis and provide immediate guidance.")
    
    with col2:
        st.markdown("**🧠 Technology**")
        st.markdown("Lightweight MobileNetV2 model optimized for fast inference and medical image analysis.")
    
    with col3:
        st.markdown("**⚕️ Medical Support**")
        st.markdown("Comprehensive treatment guidance including medications, recovery plans, and emergency protocols.")

if __name__ == "__main__":
    main()
