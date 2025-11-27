import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import sys
import random
import cv2

# Import our custom modules
sys.path.append('src')
from medical_guidance import FractureGuidanceSystem

# Page config
st.set_page_config(
    page_title="Fracture Detection AI - Demo",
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
    .demo-note {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_guidance_system():
    """Load the medical guidance system"""
    return FractureGuidanceSystem()

def simulate_fracture_location(image, fracture_type):
    """Simulate fracture location detection with bounding boxes"""
    width, height = image.size
    
    # Define typical fracture locations based on type
    fracture_locations = {
        'ankle_fracture': {
            'x': int(width * 0.4),
            'y': int(height * 0.7),
            'w': int(width * 0.2),
            'h': int(height * 0.15)
        },
        'wrist_fracture': {
            'x': int(width * 0.3),
            'y': int(height * 0.4),
            'w': int(width * 0.25),
            'h': int(height * 0.2)
        },
        'leg_fracture': {
            'x': int(width * 0.35),
            'y': int(height * 0.3),
            'w': int(width * 0.3),
            'h': int(height * 0.4)
        },
        'arm_fracture': {
            'x': int(width * 0.2),
            'y': int(height * 0.2),
            'w': int(width * 0.25),
            'h': int(height * 0.5)
        },
        'rib_fracture': {
            'x': int(width * 0.3),
            'y': int(height * 0.25),
            'w': int(width * 0.4),
            'h': int(height * 0.3)
        }
    }
    
    if fracture_type in fracture_locations:
        return fracture_locations[fracture_type]
    else:
        # Default location
        return {
            'x': int(width * 0.3),
            'y': int(height * 0.3),
            'w': int(width * 0.4),
            'h': int(height * 0.4)
        }

def draw_fracture_detection(image, fracture_location, confidence, fracture_type):
    """Draw bounding box and labels on the image"""
    # Create a copy of the image to draw on
    image_with_detection = image.copy()
    draw = ImageDraw.Draw(image_with_detection)
    
    # Extract coordinates
    x, y, w, h = fracture_location['x'], fracture_location['y'], fracture_location['w'], fracture_location['h']
    
    # Draw bounding box
    box_color = "red" if confidence > 0.8 else "orange"
    box_width = 3
    
    # Draw rectangle
    draw.rectangle([x, y, x + w, y + h], outline=box_color, width=box_width)
    
    # Prepare label text
    label_text = f"Fracture: {confidence:.1%}"
    if fracture_type:
        fracture_name = fracture_type.replace('_', ' ').title()
        label_text = f"{fracture_name}: {confidence:.1%}"
    
    # Try to load a font, fall back to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    # Calculate text size and position
    bbox = draw.textbbox((0, 0), label_text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Position label above the box
    label_x = x
    label_y = max(0, y - text_height - 5)
    
    # Draw background rectangle for text
    draw.rectangle(
        [label_x - 2, label_y - 2, label_x + text_width + 4, label_y + text_height + 2],
        fill=box_color,
        outline=box_color
    )
    
    # Draw text
    draw.text((label_x, label_y), label_text, fill="white", font=font)
    
    # Add confidence indicator
    confidence_text = f"Confidence: {confidence:.1%}"
    conf_bbox = draw.textbbox((0, 0), confidence_text, font=font)
    conf_text_width = conf_bbox[2] - conf_bbox[0]
    conf_text_height = conf_bbox[3] - conf_bbox[1]
    
    conf_label_x = x
    conf_label_y = y + h + 5
    
    # Ensure confidence label doesn't go off the image
    if conf_label_y + conf_text_height > image.size[1]:
        conf_label_y = y - conf_text_height - 25
    
    draw.rectangle(
        [conf_label_x - 2, conf_label_y - 2, conf_label_x + conf_text_width + 4, conf_label_y + conf_text_height + 2],
        fill="black",
        outline="black"
    )
    
    draw.text((conf_label_x, conf_label_y), confidence_text, fill="white", font=font)
    
    return image_with_detection

def simulate_prediction(image):
    """Simulate fracture prediction (for demo purposes)"""
    # Simulate a realistic prediction based on image properties
    random.seed(42)  # For reproducible results
    
    # Simulate different scenarios
    scenarios = [
        {'predicted_class': 'fractured', 'confidence': 0.87, 'fracture_type': 'ankle_fracture', 'severity': 'medium'},
        {'predicted_class': 'normal', 'confidence': 0.92, 'fracture_type': None, 'severity': None},
        {'predicted_class': 'fractured', 'confidence': 0.76, 'fracture_type': 'wrist_fracture', 'severity': 'low'},
        {'predicted_class': 'fractured', 'confidence': 0.94, 'fracture_type': 'leg_fracture', 'severity': 'high'},
    ]
    
    # Select scenario based on image characteristics (simulated)
    scenario = random.choice(scenarios)
    
    # Create probability distribution
    if scenario['predicted_class'] == 'fractured':
        probabilities = {
            'normal': 1.0 - scenario['confidence'],
            'fractured': scenario['confidence']
        }
        # Add fracture location if fracture detected
        fracture_location = simulate_fracture_location(image, scenario['fracture_type'])
    else:
        probabilities = {
            'normal': scenario['confidence'],
            'fractured': 1.0 - scenario['confidence']
        }
        fracture_location = None
    
    return {
        'predicted_class': scenario['predicted_class'],
        'confidence': scenario['confidence'],
        'probabilities': probabilities,
        'fracture_type': scenario['fracture_type'],
        'severity': scenario['severity'],
        'fracture_location': fracture_location
    }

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
            if prediction_result.get('fracture_type'):
                st.markdown(f"**Type:** {prediction_result['fracture_type'].replace('_', ' ').title()}")
            if prediction_result.get('severity'):
                st.markdown(f"**Severity:** {prediction_result['severity'].title()}")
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
    
    return is_fracture, confidence, prediction_result.get('fracture_type'), prediction_result.get('severity')

def display_medical_guidance(is_fracture, confidence, fracture_type, severity):
    """Display medical guidance based on prediction"""
    guidance_system = load_guidance_system()
    
    st.markdown("---")
    st.markdown("## 🏥 Medical Guidance")
    
    if is_fracture and confidence > 0.7:
        # High confidence fracture detection
        st.markdown('<div class="warning-box">', unsafe_allow_html=True)
        st.markdown("**⚠️ POTENTIAL FRACTURE DETECTED - SEEK IMMEDIATE MEDICAL ATTENTION**")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Use predicted fracture type and severity or defaults
        if not fracture_type:
            fracture_type = "ankle_fracture"
        if not severity:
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
    st.markdown('<div class="main-header">🦴 Fracture Detection AI - Demo</div>', unsafe_allow_html=True)
    
    # Demo notice
    st.markdown('<div class="demo-note">', unsafe_allow_html=True)
    st.markdown("**📝 Demo Mode:** This is a demonstration version that simulates AI predictions. In the full version, a trained TensorFlow model would analyze X-ray images for fracture detection.")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("### Upload an X-ray image to simulate fracture detection and receive medical guidance")
    
    # Sidebar
    st.sidebar.markdown("## 📋 Instructions")
    st.sidebar.markdown("""
    1. Upload an X-ray image (JPG, PNG, JPEG)
    2. Wait for simulated AI analysis
    3. Review detection results
    4. Follow medical guidance provided
    5. **Always consult a healthcare professional**
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("## ⚙️ Demo Information")
    st.sidebar.markdown("**Status:** Demo Mode")
    st.sidebar.markdown("**Model:** Simulated predictions")
    st.sidebar.markdown("**Classes:** normal, fractured")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an X-ray image...",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a clear X-ray image for simulated analysis"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 📸 Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, caption="Original X-ray", use_column_width=True)
            
            # Image info
            st.markdown(f"**Filename:** {uploaded_file.name}")
            st.markdown(f"**Size:** {image.size}")
            st.markdown(f"**Mode:** {image.mode}")
        
        with col2:
            st.markdown("### 🤖 Simulated AI Analysis")
            
            # Make simulated prediction
            with st.spinner("Simulating AI analysis..."):
                import time
                time.sleep(2)  # Simulate processing time
                prediction_result = simulate_prediction(image)
            
            if prediction_result:
                # Display results
                is_fracture, confidence, fracture_type, severity = display_prediction_results(prediction_result)
                
                # Store results in session state for guidance
                st.session_state.prediction_result = prediction_result
                st.session_state.is_fracture = is_fracture
                st.session_state.confidence = confidence
                st.session_state.fracture_type = fracture_type
                st.session_state.severity = severity
        
        # Show fracture detection visualization if fracture is detected
        if hasattr(st.session_state, 'prediction_result') and st.session_state.is_fracture:
            st.markdown("---")
            st.markdown("### 🎯 Fracture Localization")
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### Original Image")
                st.image(image, caption="Original X-ray", use_column_width=True)
            
            with col2:
                st.markdown("#### Detected Fracture Location")
                fracture_location = st.session_state.prediction_result.get('fracture_location')
                if fracture_location:
                    # Draw bounding box on image
                    image_with_detection = draw_fracture_detection(
                        image, 
                        fracture_location, 
                        st.session_state.confidence, 
                        st.session_state.fracture_type
                    )
                    st.image(image_with_detection, caption="Fracture Detection with Bounding Box", use_column_width=True)
                    
                    # Show coordinates
                    st.markdown("**Detection Details:**")
                    st.markdown(f"- **Location:** ({fracture_location['x']}, {fracture_location['y']})")
                    st.markdown(f"- **Size:** {fracture_location['w']} × {fracture_location['h']} pixels")
                    st.markdown(f"- **Confidence:** {st.session_state.confidence:.1%}")
                else:
                    st.warning("Fracture location data not available")
        
        # Display medical guidance if prediction is available
        if hasattr(st.session_state, 'prediction_result'):
            display_medical_guidance(
                st.session_state.is_fracture, 
                st.session_state.confidence,
                st.session_state.fracture_type,
                st.session_state.severity
            )
    
    # Footer
    st.markdown("---")
    st.markdown("### 📊 About This Demo Application")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**🎯 Purpose**")
        st.markdown("Demo of AI-powered fracture detection system with comprehensive medical guidance.")
    
    with col2:
        st.markdown("**🧠 Technology**")
        st.markdown("Simulated lightweight MobileNetV2 model for fast inference and medical image analysis.")
    
    with col3:
        st.markdown("**⚕️ Medical Support**")
        st.markdown("Comprehensive treatment guidance including medications, recovery plans, and emergency protocols.")

    # Technical notes
    st.markdown("---")
    st.markdown("### 🛠️ Technical Notes")
    st.markdown("""
    **Full Version Requirements:**
    - Python 3.11 or earlier (for TensorFlow compatibility)
    - TensorFlow 2.13+
    - Trained fracture detection model
    
    **Current Demo Features:**
    - Medical guidance system (fully functional)
    - Simulated AI predictions
    - Complete UI/UX demonstration
    - Emergency protocols and medication guidance
    """)

if __name__ == "__main__":
    main()
