# INEB - Drunk/Sober Detection

An educational demo that extracts facial features and classifies images against the dataset's drunk/sober labels.

## Project Overview

INEB (INEB is Not Evidence-based Research) is an educational demonstration that extracts facial features and produces an experimental Random Forest prediction. It does not determine intoxication and is not validated for real-world decisions.

## Features

- **Face Mesh Extraction**: Uses MediaPipe Face Mesh landmarks
- **10 Experimental Features**:
  - Eye Aspect Ratio (EAR) - vertical-to-horizontal landmark ratio
  - Cheek Redness - red-hue pixel ratio across the image
  - Mouth Opening - mouth opening normalized by eye distance
  - Eye Circularity - vertical-to-horizontal eye landmark ratio
  - Lip Line Curvature - lip-center offset normalized by eye distance
  - Facial Symmetry Score - difference between selected facial landmarks
  - Sclera Redness Score - red-hue pixel ratio in approximate eye regions
  - Glossiness Score - bright-pixel ratio in an approximate face region
  - Cheek Puffiness Score - cheek width relative to face height
  - Eye Opening Score - average eye opening ratio
- **Random Forest Classifier**: Class-balanced training with held-out metrics
- **Web Interface**: Streamlit-based user interface for easy testing
- **CLI Support**: Command-line tools for training and prediction

## Project Structure

```
inerb/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt         # Python dependencies
├── requirements-dev.txt     # Test dependencies
├── setup.py                 # Package installation
├── .gitignore               # Git ignore patterns
├── runtime.txt              # Streamlit Cloud Python version
├── packages.txt             # Streamlit Cloud OS packages
├── src/
│   └── ineb/
│       ├── __init__.py      # Package initialization
│       ├── features.py      # Feature extraction module
│       ├── model.py         # Model training and prediction
│       ├── dataset.py       # Dataset handling
│       └── utils.py         # Utility functions
├── models/
│   └── detection_model.pkl  # Trained 10-feature model
├── data/
│   ├── drunk/               # Dataset images with the "drunk" dataset label
│   └── sober/               # Dataset images with the "sober" dataset label
├── app/
│   ├── __init__.py          # App package marker
│   └── streamlit_app.py     # Streamlit web interface
├── tests/
│   ├── test_app.py          # App and image-upload tests
│   ├── test_features.py     # Feature and dataset tests
│   └── test_model.py        # Training and model compatibility tests
├── scripts/
│   └── benchmark.py         # Local inference/feature latency benchmark
└── notebooks/
    └── training.ipynb       # Training notebook using the shared pipeline
```

## Installation

### Prerequisites

- Python 3.11 or 3.12 (required by the supported MediaPipe Face Mesh API)
- pip package manager

The Streamlit and MediaPipe versions are pinned together for compatibility with MediaPipe's legacy Face Mesh API and protobuf. Starlette is constrained below 1.0 because newer Starlette versions can prevent Streamlit 1.60 from serving JPEG media responses.

### Install Dependencies

```bash
# Clone this project if you have not already
git clone https://github.com/garapatiruthik/Facial-Intoxication-detection.git
cd Facial-Intoxication-detection

# Install runtime and test dependencies
python -m pip install -r requirements-dev.txt

# Install the package and its CLI commands
python -m pip install -e .
```

## Deployment

### Deploy to Streamlit Cloud (Recommended)

Streamlit Cloud is free for public repositories and is the easiest way to deploy your app.

1. **Push your code to GitHub**
   Stage and review only the files needed for deployment. Do not commit private images, credentials, or other sensitive data.

2. **Deploy on Streamlit Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with your GitHub account
   - Click "New app"
   - Select `garapatiruthik/Facial-Intoxication-detection`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
   - Set the Python version to 3.11 and deploy

3. Streamlit Cloud will provide the deployed app URL after deployment.

### Local Deployment

```bash
streamlit run app/streamlit_app.py
```

## Usage

### 1. Prepare Training Data

Create two directories for training data:
- `data/drunk/` - Place images of drunk faces (JPG format)
- `data/sober/` - Place images of sober faces (JPG format)

**Tips for good training data:**
- Use clear, well-lit photos
- Front-facing photos work best
- Include various angles and lighting conditions
- Aim for at least 10+ images per class

### 2. Train the Model

#### Option A: Using Python CLI

```bash
inerb-train --data-dir data --model-path models/detection_model.pkl
```

#### Option B: Using the Training Notebook

```bash
jupyter notebook notebooks/training.ipynb
```

#### Option C: Using Streamlit

Run the web app - it will prompt you to train if the saved model is missing or incompatible:

```bash
streamlit run app/streamlit_app.py
```

### 3. Run the Web Application

```bash
streamlit run app/streamlit_app.py
```

This will open a web interface where you can:
- Upload one or two face images
- See predictions with confidence scores
- View extracted feature values

### 4. Use the Python API

```python
import cv2
from ineb import features, model

# Extract features from an image
img = cv2.imread("face.jpg")
features_list = features.extract_features(img)

# Load model and predict
detector = model.load_model("models/detection_model.pkl")
result = detector.predict_with_details(features_list)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Probabilities: {result['probabilities']}")
```

## Model information

- **Algorithm**: Random Forest Classifier with class balancing
- **Features**: 10 facial features (see `features.get_feature_names()`)
- **Training data**: Images in `data/drunk` and `data/sober`
- **Evaluation**: Stratified holdout reporting accuracy, balanced accuracy, precision, recall, and F1
- **Retraining**: Required whenever the feature pipeline changes; the app reports incompatible saved models and prompts for retraining

The bundled model is trained with the current 10-feature pipeline using 2,423 images with extractable faces (2,023 labeled `drunk` and 400 labeled `sober`). On a stratified random image-level holdout (485 images: 405 `drunk`, 80 `sober`), it scored 97.1% accuracy, 95.8% balanced accuracy, 98.8% precision, 97.8% recall, and 98.3% F1. These are exploratory dataset metrics only. The split is image-level rather than person-level, so repeated people or related images can inflate performance. Dataset labels do not establish intoxication, and predictions must never be used to assess or make decisions about people.

## Benchmark

Run the local benchmark from the project root after installing the dependencies:

```bash
python scripts/benchmark.py
```

It reports face-feature extraction latency and model-only inference latency for a sample image. Use `--image PATH`, `--feature-iterations N`, and `--prediction-iterations N` to select the image and workload. The report excludes app startup and image upload/network time; results depend on the machine and should be treated as local measurements, not service-level guarantees.

### Verified local results

Verified with Python 3.11.16, MediaPipe 0.10.21, scikit-learn 1.9.1, Streamlit 1.60.0, and Starlette 0.52.1. All **17 tests passed**. Browser verification confirmed the original and face-mesh overlay images load in both the single-image and two-image flows; all four images loaded with nonzero dimensions. The app displayed all 10 feature values, processed the comparison flow, and returned HTTP 200 from the `/` page and Streamlit health endpoint.

Benchmark timing from `python scripts/benchmark.py` on this machine:

Measured on a 200 x 200 sample image with 5 feature-extraction iterations and 100 prediction iterations:

| Operation | Mean | Median | p95 |
|---|---:|---:|---:|
| Face-feature extraction | 18.01 ms | 18.25 ms | 19.37 ms |
| Model inference only | 49.57 ms | 39.97 ms | 97.51 ms |

These results describe software behavior and dataset fit only; they do not validate intoxication detection.

## Testing

Run the test suite from this project directory:

```bash
python -m pytest
```

The test suite checks feature/model validation, compatibility handling, Streamlit startup, and uploading an image through the app.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This project is for educational and research purposes only. Facial appearance is not a reliable measure of alcohol impairment. Do not use predictions for legal, medical, employment, access-control, driving, or other safety-critical decisions; use qualified assessment instead.
