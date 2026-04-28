"""
INEB - Drunk/Sober Detection Web Application
"""

import os
import sys

# Get the absolute path of the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Move up one level to the project root, then into 'src'
src_path = os.path.join(os.path.dirname(current_dir), 'src')

if src_path not in sys.path:
    sys.path.insert(0, src_path)

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

from ineb import features, model
from ineb.features import visualize_landmarks, get_landmarks

MODEL_PATH = "models/detection_model.pkl"

# Professional color palette - Deep Navy Blue
NAVY_DARK = "#0d1b2a"
NAVY_MEDIUM = "#1b263b"
NAVY_LIGHT = "#415a77"
NAVY_ACCENT = "#778da9"
CREAM = "#e0e1dd"
WHITE = "#ffffff"
GOLD = "#d4a574"

# Enhanced CSS for attractive UI
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    * {{
        font-family: 'Poppins', sans-serif;
    }}
    
    /* Main background with gradient */
    .stApp {{
        background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY_MEDIUM} 50%, {NAVY_LIGHT} 100%);
        min-height: 100vh;
    }}
    
    /* Main content area with panel border */
    .main-content {{
        background: rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        border: 2px solid rgba(255, 255, 255, 0.15);
        padding: 25px;
        margin: 10px;
    }}
    
    /* Glassmorphism cards */
    .glass-card {{
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }}
    
    .glass-card-dark {{
        background: rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }}
    
    /* Lighter text colors */
    p, li, span, div {{
        color: #cbd5e1 !important;
    }}
    
    /* Light label text */
    label {{
        color: #94a3b8 !important;
    }}
    
    /* File uploader text */
    .stFileUploader label {{
        color: #94a3b8 !important;
    }}
    
    /* Light text for expander */
    .streamlit-expanderHeader {{
        color: #cbd5e1 !important;
    }}
    
    /* Animated gradient buttons */
    .stButton > button {{
        background: linear-gradient(45deg, {NAVY_LIGHT}, {NAVY_ACCENT});
        border: none;
        border-radius: 25px;
        padding: 12px 30px;
        color: {WHITE};
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(65, 90, 119, 0.4);
    }}
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(65, 90, 119, 0.6);
    }}
    
    /* Custom title */
    .main-title {{
        font-size: 48px;
        font-weight: 700;
        background: linear-gradient(90deg, {WHITE}, {GOLD});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 10px;
        animation: fadeIn 1s ease;
    }}
    
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(-20px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    
    @keyframes pulse {{
        0%, 100% {{ transform: scale(1); }}
        50% {{ transform: scale(1.02); }}
    }}
    
    /* Prediction boxes with animation */
    .pred-drunk {{
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(135deg, #e63946 0%, #d62828 50%, #9d0208 100%);
        color: {WHITE};
        text-align: center;
        animation: pulse 2s infinite;
        box-shadow: 0 10px 40px rgba(230, 57, 70, 0.5);
    }}
    
    .pred-sober {{
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(135deg, {NAVY_LIGHT} 0%, {NAVY_ACCENT} 100%);
        color: {WHITE};
        text-align: center;
        animation: pulse 2s infinite;
        box-shadow: 0 10px 40px rgba(65, 90, 119, 0.5);
    }}
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {NAVY_DARK} 0%, {NAVY_MEDIUM} 100%);
    }}
    
    /* Sidebar boxes */
    .sidebar-box {{
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 20px;
        margin-bottom: 15px;
    }}
    
    .sidebar-box h3, .sidebar-box h4 {{
        color: #d4a574 !important;
        margin-bottom: 10px;
    }}
    
    .sidebar-box p, .sidebar-box li, .sidebar-box ul {{
        color: #cbd5e1 !important;
        font-size: 14px;
        line-height: 1.6;
    }}
    
    .sidebar-box strong {{
        color: #f8fafc !important;
    }}
    
    /* Step cards */
    .step-card {{
        background: linear-gradient(135deg, {NAVY_LIGHT}, {NAVY_MEDIUM});
        border-radius: 20px;
        padding: 25px;
        text-align: center;
        color: {WHITE};
        transition: all 0.3s ease;
        box-shadow: 0 5px 20px rgba(0, 0, 0, 0.3);
    }}
    .step-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
    }}
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: rgba(255, 255, 255, 0.1);
        border-radius: 15px 15px 0 0;
        padding: 15px 30px;
        color: {WHITE};
        border: none;
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, {NAVY_LIGHT}, {NAVY_ACCENT});
        box-shadow: 0 -5px 20px rgba(0, 0, 0, 0.2);
    }}
    
    /* Headers */
    h1, h2, h3, h4 {{
        color: #e2e8f0 !important;
    }}
    
    /* Info boxes */
    .stInfo {{
        background: rgba(65, 90, 119, 0.3);
        border-radius: 15px;
        color: {WHITE};
    }}
    
    /* Progress bars */
    .stProgress > div > div > div {{
        background: linear-gradient(90deg, {NAVY_LIGHT}, {GOLD});
    }}
    
    /* Metrics */
    [data-testid="stMetricValue"] {{
        color: #e2e8f0;
    }}
    [data-testid="stMetricLabel"] {{
        color: #94a3b8;
    }}
    
    /* DataFrame styling */
    [data-testid="stDataFrame"] {{
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
    }}
    
    /* Divider */
    hr {{
        border-color: rgba(255, 255, 255, 0.2);
    }}
    
    /* Error and success messages */
    .stError {{
        background: rgba(239, 68, 68, 0.2);
        color: #fca5a5 !important;
        border-radius: 10px;
    }}
    
    .stSuccess {{
        background: rgba(34, 197, 94, 0.2);
        color: #86efac !important;
        border-radius: 10px;
    }}
    
    .stInfo {{
        background: rgba(59, 130, 246, 0.2);
        color: #93c5fd !important;
        border-radius: 10px;
    }}
</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="INEB - Drunk/Sober Detection", page_icon="🧠", layout="wide")


def load_model_func():
    try:
        return model.load_model(MODEL_PATH)
    except:
        return None


def load_image(uploaded_file):
    """Load an uploaded image file into OpenCV format."""
    uploaded_file.seek(0)
    file_bytes = uploaded_file.read()
    img_array = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        import io
        from PIL import Image
        pil_img = Image.open(io.BytesIO(file_bytes))
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return img


def process_image(uploaded_file):
    img = load_image(uploaded_file)
    if img is None:
        return None, "Could not decode image"
    try:
        extracted_features = features.extract_features(img)
        if extracted_features is None:
            return None, "No face detected"
        detector = load_model_func()
        if detector is None:
            return None, "Model not found"
        result = detector.predict_with_details(extracted_features)
        feature_details = features.extract_features_with_details(img)
        return {"result": result, "features": feature_details, "image": img}, None
    except Exception as e:
        return None, f"Error: {str(e)}"


def display_prediction_card(result, features_data, image, title="Image"):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f'<div class="glass-card"><h3 style="margin:0; color:white !important;">{title}</h3></div>', unsafe_allow_html=True)
        st.image(image_rgb, width='stretch')
    with col2:
        st.markdown(f'<div class="glass-card"><h3 style="margin:0; color:white !important;">Prediction Results</h3></div>', unsafe_allow_html=True)
        prediction = result["prediction"]
        confidence = result["confidence"]
        
        # Animated prediction box
        if prediction == "drunk":
            st.markdown(f"""
            <div class="pred-drunk">
                <h2 style="margin:0; font-size:36px;">DRUNK</h2>
                <p style="font-size:20px; margin-top:10px;">Confidence: {confidence*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="pred-sober">
                <h2 style="margin:0; font-size:36px;">SOBER</h2>
                <p style="font-size:20px; margin-top:10px;">Confidence: {confidence*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Progress bars
        probs = result["probabilities"]
        st.markdown('<div class="glass-card-dark">', unsafe_allow_html=True)
        st.markdown("**Sober:**")
        st.progress(probs["sober"])
        st.markdown(f"_{probs['sober']*100:.1f}%_")
        st.markdown("**Drunk:**")
        st.progress(probs["drunk"])
        st.markdown(f"_{probs['drunk']*100:.1f}%_")
        
        if features_data:
            st.markdown("### Features")
            for name, value in features_data.items():
                st.metric(name.replace("_", " ").title(), f"{value:.4f}")
        st.markdown('</div>', unsafe_allow_html=True)


def show_how_it_works():
    """Display How It Works section."""
    st.markdown('<div class="glass-card"><h2 style="margin:0;">How It Works</h2></div>', unsafe_allow_html=True)
    
    # Animated steps
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="step-card">
            <h3>1</h3>
            <h4>Image Input</h4>
            <p>Upload clear face photos</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="step-card">
            <h3>2</h3>
            <h4>Face Detection</h4>
            <p>468 facial landmarks</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="step-card">
            <h3>3</h3>
            <h4>Feature Extract</h4>
            <p>5 key features</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="step-card">
            <h3>4</h3>
            <h4>ML Prediction</h4>
            <p>Random Forest</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Feature extraction details - single column with expanders
    st.markdown('<div class="glass-card"><h3 style="margin:0;">Feature Extraction</h3></div>', unsafe_allow_html=True)
    st.markdown("Our system extracts 5 key facial features that indicate intoxication:")
    
    features_info = [
        ("Eye Aspect Ratio (EAR)", 
         "Measures eye openness. Lower values indicate drowsiness or fatigue.",
         "Range: 0.0 - 0.35"),
        ("Cheek Redness", 
         "Detects facial flushing. Alcohol causes blood vessels to dilate.",
         "Range: 0.0 - 0.1"),
        ("Mouth Opening", 
         "Measures vertical distance between lips. Indicates jaw relaxation.",
         "Range: 0 - 50 pixels"),
        ("Eye Circularity", 
         "Analyzes how round the eye opening is. Lower values indicate drooping.",
         "Range: 0.0 - 0.5"),
        ("Lip Line Curvature", 
         "Measures the curvature of lip position. Indicates muscle relaxation.",
         "Range: 0 - 30 pixels")
    ]
    
    for i, (name, desc, range_val) in enumerate(features_info, 1):
        with st.expander(f"{i}. {name}", expanded=False):
            st.markdown(f"""
            <div class="glass-card-dark">
                <h4>{name}</h4>
                <p>{desc}</p>
                <p><strong>Typical Range:</strong> {range_val}</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown(f"""
    <div class="glass-card">
        <h3>Model: Random Forest Classifier</h3>
        <p>Trained on images from drunk and sober individuals.</p>
    </div>
    """, unsafe_allow_html=True)


def show_about():
    """Display About section."""
    st.markdown('<div class="glass-card"><h2 style="margin:0;">About INEB</h2></div>', unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="glass-card-dark">
        <h2>INEB - Facial Intoxication Detection</h2>
        <p>A machine learning application that uses facial feature analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Disclaimer
    st.markdown('<div class="glass-card"><h3>Disclaimer</h3></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="glass-card-dark">
        <p><strong>For educational and research purposes only.</strong></p>
        <p>Do not use for important decisions about fitness to drive or work.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Use Cases
    st.markdown('<div class="glass-card"><h3>Use Cases</h3></div>', unsafe_allow_html=True)
    
    use_cases = [
        ("Gated Communities", "Screen delivery personnel and visitors"),
        ("Factories", "Check employees before machinery"),
        ("Healthcare", "Verify medical staff fitness"),
        ("Transportation", "Screen drivers before vehicles"),
        ("Security", "Verify alertness of security personnel")
    ]
    
    for title, desc in use_cases:
        with st.expander(title):
            st.markdown(f"**{title}**: {desc}")
    
    st.markdown("---")
    
    # Tech Stack
    st.markdown('<div class="glass-card"><h3>Technology Stack</h3></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="glass-card-dark">
        <ul>
            <li><strong>Frontend:</strong> Streamlit</li>
            <li><strong>ML:</strong> Scikit-learn (Random Forest)</li>
            <li><strong>CV:</strong> OpenCV, Mediapipe</li>
            <li><strong>Language:</strong> Python</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.caption("INEB v1.0.0")


def main():
    st.markdown('<div class="main-title">INEB</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; color:#778da9; font-size:18px;">Facial Intoxication Detection System</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Detection", "How It Works", "About"])
    
    with tab1:
        # Sidebar with glassmorphism
        st.sidebar.markdown("""
        <div class="sidebar-box">
            <h3 style="margin:0;">About</h3>
            <p>INEB detects drunk/sober status from facial features using machine learning.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.sidebar.markdown("""
        <div class="sidebar-box">
            <h4 style="margin:0;">Quick Tips</h4>
            <ul>
                <li>Use clear, well-lit photos</li>
                <li>Face should be directly visible</li>
                <li>No sunglasses or masks</li>
                <li>Neutral expression preferred</li>
                <li>Same person in both photos</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.sidebar.markdown("""
        <div class="sidebar-box">
            <h4 style="margin:0;">Use Cases</h4>
            <p><strong>Gated Communities</strong><br>Screen delivery personnel</p>
            <p><strong>Factories</strong><br>Check employees</p>
            <p><strong>Healthcare</strong><br>Verify staff fitness</p>
            <p><strong>Transportation</strong><br>Screen drivers</p>
            <p><strong>Security</strong><br>Night shift verification</p>
        </div>
        """, unsafe_allow_html=True)
        
        if not os.path.exists(MODEL_PATH):
            st.error("Model not found! Please train first.")
            if st.button("Train Model"):
                try:
                    with st.spinner("Training..."):
                        result = model.train_model(data_dir="../data", model_path=MODEL_PATH)
                    st.success(f"Done! Accuracy: {result['accuracy']*100:.1f}%")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {str(e)}")
            return
        
        st.markdown('<div class="glass-card"><h2 style="margin:0;">Upload Face Images</h2></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<h3 style="color:white !important;">Image 1</h3>', unsafe_allow_html=True)
            uploaded_file1 = st.file_uploader("Choose first image", type=['jpg', 'jpeg', 'png'], key="file1")
        with col2:
            st.markdown('<h3 style="color:white !important;">Image 2</h3>', unsafe_allow_html=True)
            uploaded_file2 = st.file_uploader("Choose second image", type=['jpg', 'jpeg', 'png'], key="file2")
        
        results = []
        if uploaded_file1:
            result1, error1 = process_image(uploaded_file1)
            if error1: st.error(f"Image 1: {error1}")
            elif result1: results.append(("Image 1", result1))
        if uploaded_file2:
            result2, error2 = process_image(uploaded_file2)
            if error2: st.error(f"Image 2: {error2}")
            elif result2: results.append(("Image 2", result2))
        
        if results:
            st.markdown("---")
            
            # Show both images side by side with their results
            if len(results) == 2:
                # Both images uploaded - show side by side
                col1, col2 = st.columns(2)
                
                # Image 1
                with col1:
                    st.markdown('<div class="glass-card"><h3 style="margin:0;">Image 1</h3></div>', unsafe_allow_html=True)
                    img1_rgb = cv2.cvtColor(results[0][1]["image"], cv2.COLOR_BGR2RGB)
                    st.image(img1_rgb, width='stretch')
                    
                    # Show facial landmarks visualization
                    landmarks1 = get_landmarks(results[0][1]["image"])
                    if landmarks1:
                        vis_img1 = visualize_landmarks(results[0][1]["image"].copy(), landmarks1)
                        vis_img1_rgb = cv2.cvtColor(vis_img1, cv2.COLOR_BGR2RGB)
                        st.markdown('<div class="glass-card"><h4 style="margin:0;">Facial Landmarks</h4></div>', unsafe_allow_html=True)
                        st.image(vis_img1_rgb, width='stretch')
                    
                    # Prediction for Image 1
                    result1 = results[0][1]["result"]
                    prediction1 = result1["prediction"]
                    confidence1 = result1["confidence"]
                    
                    if prediction1 == "drunk":
                        st.markdown(f'<div class="pred-drunk"><h2 style="margin:0;">DRUNK</h2><p>{confidence1*100:.1f}%</p></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="pred-sober"><h2 style="margin:0;">SOBER</h2><p>{confidence1*100:.1f}%</p></div>', unsafe_allow_html=True)
                    
                    probs1 = result1["probabilities"]
                    st.progress(probs1["sober"])
                    st.markdown(f'Sober: {probs1["sober"]*100:.1f}% | Drunk: {probs1["drunk"]*100:.1f}%')
                
                # Image 2
                with col2:
                    st.markdown('<div class="glass-card"><h3 style="margin:0;">Image 2</h3></div>', unsafe_allow_html=True)
                    img2_rgb = cv2.cvtColor(results[1][1]["image"], cv2.COLOR_BGR2RGB)
                    st.image(img2_rgb, width='stretch')
                    
                    # Show facial landmarks visualization
                    landmarks2 = get_landmarks(results[1][1]["image"])
                    if landmarks2:
                        vis_img2 = visualize_landmarks(results[1][1]["image"].copy(), landmarks2)
                        vis_img2_rgb = cv2.cvtColor(vis_img2, cv2.COLOR_BGR2RGB)
                        st.markdown('<div class="glass-card"><h4 style="margin:0;">Facial Landmarks</h4></div>', unsafe_allow_html=True)
                        st.image(vis_img2_rgb, width='stretch')
                    
                    # Prediction for Image 2
                    result2 = results[1][1]["result"]
                    prediction2 = result2["prediction"]
                    confidence2 = result2["confidence"]
                    
                    if prediction2 == "drunk":
                        st.markdown(f'<div class="pred-drunk"><h2 style="margin:0;">DRUNK</h2><p>{confidence2*100:.1f}%</p></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="pred-sober"><h2 style="margin:0;">SOBER</h2><p>{confidence2*100:.1f}%</p></div>', unsafe_allow_html=True)
                    
                    probs2 = result2["probabilities"]
                    st.progress(probs2["sober"])
                    st.markdown(f'Sober: {probs2["sober"]*100:.1f}% | Drunk: {probs2["drunk"]*100:.1f}%')
            else:
                # Only one image - show normally
                for title, r in results:
                    display_prediction_card(r["result"], r["features"], r["image"], title)
            
            st.markdown("---")
            
            # Feature comparison if both images uploaded
            if len(results) == 2:
                st.markdown('<div class="glass-card"><h3 style="margin:0;">Feature Comparison</h3></div>', unsafe_allow_html=True)
                
                feat1 = results[0][1]["features"]
                feat2 = results[1][1]["features"]
                
                if feat1 and feat2:
                    df = pd.DataFrame({
                        "Feature": [k.replace("_", " ").title() for k in feat1.keys()],
                        "Image 1": list(feat1.values()),
                        "Image 2": list(feat2.values()),
                        "Change": [feat2[k] - feat1[k] for k in feat1.keys()],
                        "Change %": [((feat2[k] - feat1[k]) / feat1[k] * 100) if feat1[k] != 0 else 0 for k in feat1.keys()]
                    })
                    
                    st.dataframe(
                        df.style.background_gradient(subset=["Change %"], cmap="Blues")
                        .format({"Image 1": "{:.4f}", "Image 2": "{:.4f}", "Change": "{:+.4f}", "Change %": "{:+.1f}%"}),
                        use_container_width=True
                    )
                    
                    # Bar chart
                    st.markdown("### Feature Chart")
                    fig, ax = plt.subplots(figsize=(10, 4))
                    short_names = ["EAR", "Cheek Red", "Mouth Open", "Eye Circ", "Lip Curve"]
                    x = np.arange(len(short_names))
                    width = 0.35
                    
                    ax.bar(x - width/2, list(feat1.values()), width, label='Image 1', color='#415a77', edgecolor='white')
                    ax.bar(x + width/2, list(feat2.values()), width, label='Image 2', color='#778da9', edgecolor='white')
                    
                    ax.set_ylabel('Value', color='white')
                    ax.set_title('Feature Comparison', color='white')
                    ax.set_xticks(x)
                    ax.set_xticklabels(short_names, rotation=0, color='white')
                    ax.legend()
                    ax.grid(axis='y', alpha=0.3)
                    ax.set_facecolor('#1b263b')
                    fig.patch.set_facecolor('#1b263b')
                    st.pyplot(fig)
                    
                    # Summary
                    st.markdown('<div class="glass-card"><h3 style="margin:0;">Summary</h3></div>', unsafe_allow_html=True)
                    pred1 = results[0][1]["result"]["prediction"]
                    pred2 = results[1][1]["result"]["prediction"]
                    conf1 = results[0][1]["result"]["confidence"]
                    conf2 = results[1][1]["result"]["confidence"]
                    
                    sum_col1, sum_col2, sum_col3 = st.columns(3)
                    with sum_col1:
                        st.metric("Image 1", pred1.upper(), f"{conf1:.0%}")
                    with sum_col2:
                        st.metric("Image 2", pred2.upper(), f"{conf2:.0%}")
                    with sum_col3:
                        status = "Changed" if pred1 != pred2 else "Same"
                        st.metric("Status", status)
        
        if not uploaded_file1 and not uploaded_file2:
            st.info("Upload images to analyze.")
    
    with tab2:
        show_how_it_works()
    
    with tab3:
        show_about()


if __name__ == "__main__":
    main()
