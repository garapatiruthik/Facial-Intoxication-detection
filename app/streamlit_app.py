"""
INEB - Drunk/Sober Detection Web Application
"""

import os
import sys
from io import BytesIO

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(APP_DIR)
SRC_DIR = os.path.join(PROJECT_DIR, "src")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "detection_model.pkl")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import streamlit as st

st.set_page_config(page_title="INEB - Facial Feature Demo", page_icon="🧠", layout="wide")

import cv2
import numpy as np
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

from ineb import features, model
from ineb.features import visualize_landmarks, get_landmarks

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


@st.cache_resource
def load_model_func(model_path, modified_at):
    return model.load_model(model_path)


def load_image(uploaded_file):
    """Load an uploaded image file into OpenCV format."""
    uploaded_file.seek(0)
    file_bytes = uploaded_file.read()
    img_array = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        with Image.open(BytesIO(file_bytes)) as pil_img:
            img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def process_image(uploaded_file, detector):
    try:
        img = load_image(uploaded_file)
        if img is None:
            return None, "Could not decode image"
        landmarks = get_landmarks(img)
        if landmarks is None:
            return None, "No face detected"
        extracted_features = features.extract_features(img, landmarks=landmarks)
        if extracted_features is None:
            return None, "No face detected"
        result = detector.predict_with_details(extracted_features)
        feature_details = dict(zip(features.get_feature_names(), extracted_features))
        return {
            "result": result,
            "features": feature_details,
            "image": img,
            "landmarks": landmarks,
        }, None
    except Exception as e:
        return None, f"Error: {str(e)}"


def display_prediction_result(result):
    prediction = result["prediction"]
    confidence = result["confidence"]
    card_class = "pred-drunk" if prediction == "drunk" else "pred-sober"
    st.markdown(
        f"""
        <div class="{card_class}">
            <h2 style="margin:0; font-size:36px;">{prediction.upper()}</h2>
            <p style="font-size:20px; margin-top:10px;">Confidence: {confidence:.1%}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    probabilities = result["probabilities"]
    for label in ("sober", "drunk"):
        st.markdown(f"**{label.title()} probability:**")
        st.progress(probabilities[label])
        st.caption(f"{probabilities[label]:.1%}")


def display_face_images(image, landmarks, title):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    st.image(image_rgb, width="stretch", caption=f"{title} uploaded face image.")
    if landmarks:
        overlay = visualize_landmarks(image.copy(), landmarks)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        st.image(
            overlay_rgb,
            width="stretch",
            caption=f"{title} face mesh overlay: yellow mesh lines and magenta feature contours.",
        )


def display_prediction_card(result, features_data, image, landmarks, title="Image"):
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f'<div class="glass-card"><h3 style="margin:0; color:white !important;">{title}</h3></div>', unsafe_allow_html=True)
        display_face_images(image, landmarks, title)
    with col2:
        st.markdown(f'<div class="glass-card"><h3 style="margin:0; color:white !important;">Prediction Results</h3></div>', unsafe_allow_html=True)
        display_prediction_result(result)
        if features_data:
            st.markdown("### Features")
            for name, value in features_data.items():
                st.metric(name.replace("_", " ").title(), f"{value:.4f}")


def display_comparison_card(result, image, landmarks, title):
    st.markdown(
        f'<div class="glass-card"><h3 style="margin:0;">{title}</h3></div>',
        unsafe_allow_html=True,
    )
    display_face_images(image, landmarks, title)
    display_prediction_result(result)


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
            <p>10 key features</p>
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
    st.markdown(
        "The model uses 10 experimental image features. None is a validated measure "
        "of intoxication; values are affected by pose, lighting, and image quality."
    )
    
    features_info = [
        ("Eye Aspect Ratio (EAR)", "Ratio of vertical to horizontal eye landmarks."),
        ("Cheek Redness", "Red-hue pixel ratio across the image; lighting and skin tone affect it."),
        ("Mouth Opening", "Vertical mouth opening normalized by eye distance."),
        ("Eye Circularity", "Ratio of vertical to horizontal eye landmarks."),
        ("Lip Line Curvature", "Lip-center offset normalized by eye distance."),
        ("Facial Symmetry Score", "Difference between selected left/right mouth and eye landmarks."),
        ("Sclera Redness Score", "Red-hue pixel ratio inside approximate eye landmark regions."),
        ("Glossiness Score", "Bright-pixel ratio in an approximate forehead-and-cheek region."),
        ("Cheek Puffiness Score", "Ratio of cheek landmark width to forehead-to-chin distance."),
        ("Eye Opening Score", "Average vertical-to-horizontal ratio across both eyes.")
    ]
    
    for i, (name, desc) in enumerate(features_info, 1):
        with st.expander(f"{i}. {name}", expanded=False):
            st.markdown(f"""
            <div class="glass-card-dark">
                <h4>{name}</h4>
                <p>{desc}</p>
                <p>Experimental image measurement only; not a clinical or impairment indicator.</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown(f"""
    <div class="glass-card">
        <h3>Model: Random Forest Classifier</h3>
        <p>Trained on image-level class labels; not independently or clinically validated.</p>
    </div>
    """, unsafe_allow_html=True)


def show_about():
    """Display About section."""
    st.markdown('<div class="glass-card"><h2 style="margin:0;">About INEB</h2></div>', unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="glass-card-dark">
        <h2>INEB - Experimental Facial Feature Demo</h2>
        <p>An educational image-classification demo using experimental facial features.</p>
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
    
    st.markdown('<div class="glass-card"><h3>Intended use</h3></div>', unsafe_allow_html=True)
    st.info(
        "For software and machine-learning education only. Do not use the output "
        "to assess a real person's impairment or fitness for any activity."
    )
    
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


def show_training_prompt(message):
    st.error(message)
    if st.button("Train or retrain model"):
        try:
            with st.spinner("Extracting features and training the model..."):
                result = model.train_model(data_dir=DATA_DIR, model_path=MODEL_PATH)
            st.success(
                "Training complete. Held-out balanced accuracy: "
                f"{result['balanced_accuracy']:.1%} "
                f"({result['n_test']} test images)."
            )
            load_model_func.clear()
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")


def main():
    st.markdown('<div class="main-title">INEB</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; color:#778da9; font-size:18px;">Experimental facial feature classification</p>', unsafe_allow_html=True)
    st.warning(
        "Experimental image classification only—not an intoxication test. "
        "Never use these predictions for decisions about a person."
    )
    st.markdown("---")
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Detection", "How It Works", "About"])
    
    with tab1:
        # Sidebar with glassmorphism
        st.sidebar.markdown("""
        <div class="sidebar-box">
            <h3 style="margin:0;">About</h3>
            <p>INEB produces experimental drunk/sober class estimates from image features.</p>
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
            <h4 style="margin:0;">Important</h4>
            <p>Do not use this demo to assess, screen, or make decisions about people.</p>
        </div>
        """, unsafe_allow_html=True)
        
        if not os.path.exists(MODEL_PATH):
            show_training_prompt(
                f"Model not found at {MODEL_PATH}. Train a model to continue."
            )
            return

        try:
            detector = load_model_func(MODEL_PATH, os.path.getmtime(MODEL_PATH))
        except Exception as exc:
            show_training_prompt(f"Model cannot be used: {exc}")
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
            result1, error1 = process_image(uploaded_file1, detector)
            if error1: st.error(f"Image 1: {error1}")
            elif result1: results.append(("Image 1", result1))
        if uploaded_file2:
            result2, error2 = process_image(uploaded_file2, detector)
            if error2: st.error(f"Image 2: {error2}")
            elif result2: results.append(("Image 2", result2))
        
        if results:
            st.markdown("---")
            
            # Show both images side by side with their results
            if len(results) == 2:
                col1, col2 = st.columns(2)
                with col1:
                    title, image_result = results[0]
                    display_comparison_card(
                        image_result["result"],
                        image_result["image"],
                        image_result["landmarks"],
                        title,
                    )
                with col2:
                    title, image_result = results[1]
                    display_comparison_card(
                        image_result["result"],
                        image_result["image"],
                        image_result["landmarks"],
                        title,
                    )
            else:
                for title, r in results:
                    display_prediction_card(
                        r["result"],
                        r["features"],
                        r["image"],
                        r["landmarks"],
                        title,
                    )
            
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
                    
                    st.caption("Feature values and percent changes between the two uploaded images.")
                    st.dataframe(
                        df.style.background_gradient(subset=["Change %"], cmap="Blues")
                        .format({"Image 1": "{:.4f}", "Image 2": "{:.4f}", "Change": "{:+.4f}", "Change %": "{:+.1f}%"}),
                        width="stretch",
                    )
                    
                    # Bar chart
                    st.markdown("### Feature Chart")
                    fig, ax = plt.subplots(figsize=(10, 4))
                    label_names = {
                        "eye_aspect_ratio": "EAR",
                        "cheek_redness": "Cheek red",
                        "mouth_opening": "Mouth open",
                        "eye_circularity": "Eye shape",
                        "lip_line_curvature": "Lip curve",
                        "facial_symmetry_score": "Symmetry",
                        "sclera_redness_score": "Eye redness",
                        "glossiness_score": "Gloss",
                        "cheek_puffiness_score": "Cheek size",
                        "eye_opening_score": "Eye opening",
                    }
                    short_names = [label_names.get(name, name) for name in feat1]
                    x = np.arange(len(short_names))
                    width = 0.35
                    
                    ax.bar(x - width/2, list(feat1.values()), width, label='Image 1', color='#415a77', edgecolor='white')
                    ax.bar(x + width/2, list(feat2.values()), width, label='Image 2', color='#778da9', edgecolor='white')
                    
                    ax.set_ylabel('Value', color='white')
                    ax.set_title('Feature Comparison', color='white')
                    ax.set_xticks(x)
                    ax.set_xticklabels(short_names, rotation=35, ha="right", color="white")
                    ax.legend()
                    ax.grid(axis='y', alpha=0.3)
                    ax.set_facecolor('#1b263b')
                    fig.patch.set_facecolor('#1b263b')
                    st.caption("Side-by-side comparison of all extracted features for both images.")
                    st.pyplot(fig)
                    plt.close(fig)
                    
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
