"""
Model module for INEB drunk/sober detection.

This module handles model training, saving, loading, and prediction
using a Random Forest classifier.
"""

import os
import math
import warnings
import cv2
import numpy as np
import joblib
from typing import Tuple, List, Optional, Dict, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from .features import extract_features, get_feature_names


# Default model path
DEFAULT_MODEL_PATH = "models/detection_model.pkl"


class DetectionModel:
    """Drunk/Sober detection model wrapper."""
    
    def __init__(self, model: Optional[RandomForestClassifier] = None):
        """
        Initialize the detection model.
        
        Args:
            model: Pre-trained RandomForestClassifier. If None, must be loaded or trained.
        """
        self.model = model
        self.feature_names = get_feature_names()
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_estimators: int = 100,
        random_state: int = 42,
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Train the detection model.
        
        Args:
            X: Feature matrix (n_samples, n_features).
            y: Target labels (0=sober, 1=drunk).
            n_estimators: Number of trees in the forest.
            random_state: Random state for reproducibility.
            test_size: Fraction of data reserved for stratified evaluation.
            
        Returns:
            Dictionary with training results and metrics.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected a feature matrix with {len(self.feature_names)} columns."
            )
        if y.ndim != 1 or len(X) != len(y):
            raise ValueError("Features and labels must contain the same number of samples.")
        if not np.isfinite(X).all():
            raise ValueError("Feature data contains non-finite values.")
        if not 0 < test_size < 1:
            raise ValueError("test_size must be greater than 0 and less than 1.")

        classes, class_counts = np.unique(y, return_counts=True)
        if not np.array_equal(classes, np.array([0, 1])):
            raise ValueError("Training data must contain both labels: 0 (sober) and 1 (drunk).")
        if np.any(class_counts < 2):
            raise ValueError("At least two valid samples per class are required for evaluation.")

        n_test = math.ceil(len(y) * test_size)
        if n_test < 2 or len(y) - n_test < 2:
            raise ValueError("Not enough samples for a stratified train/test split.")

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=random_state,
                stratify=y,
            )
        except ValueError as exc:
            raise ValueError(f"Cannot create a stratified train/test split: {exc}") from exc
        
        # Train the model
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        
        # Report held-out metrics before refitting the deployable model on all data.
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        test_class_counts = {
            "sober": int(np.count_nonzero(y_test == 0)),
            "drunk": int(np.count_nonzero(y_test == 1)),
        }

        self.model.fit(X, y)
        self.model.n_jobs = 1
        
        return {
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_samples": len(X),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "test_class_counts": test_class_counts,
            "feature_importances": dict(zip(
                self.feature_names,
                self.model.feature_importances_.tolist()
            ))
        }
    
    def predict(self, features: List[float]) -> Tuple[int, float]:
        """
        Make a prediction on a single set of features.
        
        Args:
            features: List of 10 feature values.
            
        Returns:
            Tuple of (prediction, confidence).
            prediction: 0 for sober, 1 for drunk.
            confidence: Probability of the predicted class.
        """
        if self.model is None:
            raise ValueError("Model not loaded or trained")
        
        features_array = self._prepare_features(features)
        
        # Get prediction and probabilities
        prediction = self.model.predict(features_array)[0]
        probabilities = self.model.predict_proba(features_array)[0]
        confidence = max(probabilities)
        
        return int(prediction), float(confidence)
    
    def predict_with_details(self, features: List[float]) -> Dict[str, Any]:
        """
        Make a prediction with detailed probability information.
        
        Args:
            features: List of 10 feature values.
            
        Returns:
            Dictionary with prediction results and probabilities.
        """
        if self.model is None:
            raise ValueError("Model not loaded or trained")
        
        features_array = self._prepare_features(features)
        
        prediction = self.model.predict(features_array)[0]
        probabilities = self.model.predict_proba(features_array)[0]
        class_probabilities = {
            int(label): float(probability)
            for label, probability in zip(self.model.classes_, probabilities)
        }
        if set(class_probabilities) != {0, 1}:
            raise ValueError("The loaded model must support both sober and drunk classes.")
        
        return {
            "prediction": "drunk" if prediction == 1 else "sober",
            "prediction_code": int(prediction),
            "confidence": float(class_probabilities[int(prediction)]),
            "probabilities": {
                "sober": class_probabilities[0],
                "drunk": class_probabilities[1],
            }
        }

    def _prepare_features(self, features: List[float]) -> np.ndarray:
        """Validate one feature vector before passing it to scikit-learn."""
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 1 or values.size != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} feature values; received {values.size}."
            )
        if not np.isfinite(values).all():
            raise ValueError("Feature values must all be finite numbers.")
        return values.reshape(1, -1)
    
    def save(self, path: str) -> None:
        """
        Save the model to a file.
        
        Args:
            path: Path to save the model.
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        # Create directory if it doesn't exist
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        
        joblib.dump(self.model, path)
    
    def load(self, path: str) -> None:
        """
        Load a model from a file.
        
        Args:
            path: Path to the saved model.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        with warnings.catch_warnings(record=True) as compatibility_warnings:
            warnings.simplefilter("always", InconsistentVersionWarning)
            loaded_model = joblib.load(path)
        version_warning = next(
            (
                warning.message
                for warning in compatibility_warnings
                if isinstance(warning.message, InconsistentVersionWarning)
            ),
            None,
        )
        if version_warning is not None:
            raise ValueError(
                "The saved model was trained with scikit-learn "
                f"{version_warning.original_sklearn_version}, but this environment uses "
                f"{version_warning.current_sklearn_version}. Retrain it in this environment."
            )
        if not isinstance(loaded_model, RandomForestClassifier):
            raise ValueError("The model file does not contain a RandomForestClassifier.")
        if getattr(loaded_model, "n_features_in_", None) != len(self.feature_names):
            actual = getattr(loaded_model, "n_features_in_", "unknown")
            raise ValueError(
                f"Incompatible model: it expects {actual} features, but this application "
                f"extracts {len(self.feature_names)}. Retrain the model with the current "
                "feature pipeline."
            )
        if set(int(label) for label in loaded_model.classes_) != {0, 1}:
            raise ValueError("The model must be trained with both sober and drunk classes.")
        loaded_model.n_jobs = 1
        self.model = loaded_model


# Module-level functions for convenience

def train_model(
    data_dir: str = "data",
    model_path: str = DEFAULT_MODEL_PATH,
    n_estimators: int = 100,
    test_size: float = 0.2
) -> Dict[str, Any]:
    """
    Train the detection model from images in data directories.
    
    Args:
        data_dir: Root directory containing 'drunk' and 'sober' subdirectories.
        model_path: Path to save the trained model.
        n_estimators: Number of trees in the forest.
        test_size: Fraction of data to use for testing.
        
    Returns:
        Dictionary with training results.
    """
    from .dataset import load_dataset

    X, y = load_dataset(data_dir)
    detector = DetectionModel()
    result = detector.train(
        X,
        y,
        n_estimators=n_estimators,
        test_size=test_size,
    )
    
    # Save the model
    detector.save(model_path)
    result["model_path"] = model_path
    
    return result


def predict(image_path: str, model_path: str = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """
    Make a prediction on a single image.
    
    Args:
        image_path: Path to the input image.
        model_path: Path to the trained model.
        
    Returns:
        Dictionary with prediction results.
    """
    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Extract features
    features = extract_features(img)
    if features is None:
        raise ValueError(f"No face detected in image: {image_path}")
    
    # Load model and predict
    detector = DetectionModel()
    detector.load(model_path)
    
    return detector.predict_with_details(features)


def save_model(model: RandomForestClassifier, path: str) -> None:
    """
    Save a trained model to a file.
    
    Args:
        model: Trained RandomForestClassifier.
        path: Path to save the model.
    """
    detector = DetectionModel(model=model)
    detector.save(path)


def load_model(path: str = DEFAULT_MODEL_PATH) -> DetectionModel:
    """
    Load a trained model from a file.
    
    Args:
        path: Path to the saved model.
        
    Returns:
        Loaded DetectionModel instance.
    """
    detector = DetectionModel()
    detector.load(path)
    return detector


# CLI entry points

def main_train():
    """Command-line interface for training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train INERB detection model")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Model output path")
    parser.add_argument("--n-estimators", type=int, default=100, help="Number of trees")
    
    args = parser.parse_args()
    
    result = train_model(
        data_dir=args.data_dir,
        model_path=args.model_path,
        n_estimators=args.n_estimators
    )
    
    print(f"Training complete!")
    print(f"Accuracy: {result['accuracy']:.2f}")
    print(f"Samples: {result['n_samples']}")
    print(f"Model saved to: {result['model_path']}")


def main_predict():
    """Command-line interface for prediction."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Predict drunk/sober from image")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Model path")
    
    args = parser.parse_args()
    
    result = predict(args.image_path, args.model_path)
    
    print(f"Image: {args.image_path}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Probabilities: Sober={result['probabilities']['sober']:.2%}, "
          f"Drunk={result['probabilities']['drunk']:.2%}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        # Remove 'predict' from arguments and call main_predict
        sys.argv.pop(1)
        main_predict()
    else:
        main_train()
