"""Measure local face-feature extraction and trained-model inference latency."""

import argparse
import importlib.metadata
import json
import math
import statistics
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ineb.features import extract_features
from ineb.model import load_model


def summarize(samples):
    ordered = sorted(samples)
    p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
    return {
        "mean_ms": statistics.mean(samples) * 1000,
        "median_ms": statistics.median(samples) * 1000,
        "p95_ms": ordered[p95_index] * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Face image to use; defaults to the first sober JPG")
    parser.add_argument("--feature-iterations", type=int, default=5)
    parser.add_argument("--prediction-iterations", type=int, default=100)
    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        candidates = sorted((PROJECT_ROOT / "data" / "sober").glob("*.jpg"))
        if not candidates:
            parser.error("No default sample found; provide --image.")
        image_path = candidates[0]
    if args.feature_iterations < 1 or args.prediction_iterations < 1:
        parser.error("Iteration counts must be positive.")

    image = cv2.imread(str(image_path))
    if image is None:
        parser.error(f"Could not read image: {image_path}")
    detector = load_model(str(PROJECT_ROOT / "models" / "detection_model.pkl"))

    features = extract_features(image)
    if features is None:
        parser.error(f"No face detected in sample image: {image_path}")
    detector.predict_with_details(features)

    feature_times = []
    for _ in range(args.feature_iterations):
        started = time.perf_counter()
        features = extract_features(image)
        feature_times.append(time.perf_counter() - started)
        if features is None:
            parser.error(f"Face detection failed during benchmark: {image_path}")

    prediction_times = []
    for _ in range(args.prediction_iterations):
        started = time.perf_counter()
        detector.predict_with_details(features)
        prediction_times.append(time.perf_counter() - started)

    report = {
        "sample": image_path.name,
        "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "iterations": {
            "feature_extraction": args.feature_iterations,
            "model_inference": args.prediction_iterations,
        },
        "feature_extraction": summarize(feature_times),
        "model_inference_only": summarize(prediction_times),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("mediapipe", "numpy", "scikit-learn", "streamlit")
        },
        "note": "Local latency only; inference timing excludes image decoding and feature extraction.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
