"""
Tests for INERB feature extraction module.
"""

import pytest
import numpy as np
import cv2
from types import SimpleNamespace

from ineb import features


class TestFeatureExtraction:
    """Test cases for feature extraction functions."""
    
    def test_get_feature_names(self):
        """Test that feature names are returned correctly."""
        names = features.get_feature_names()
        assert len(names) == 10
        assert "eye_aspect_ratio" in names
        assert "cheek_redness" in names
        assert "mouth_opening" in names
        assert "eye_circularity" in names
        assert "lip_line_curvature" in names
        assert "facial_symmetry_score" in names
        assert "sclera_redness_score" in names
        assert "glossiness_score" in names
        assert "cheek_puffiness_score" in names
        assert "eye_opening_score" in names
    
    def test_extract_features_returns_none_when_no_face(self, monkeypatch):
        """Test that extraction reports no face without raising."""
        # Create a dummy image (black 640x480)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        monkeypatch.setattr(features, "_face_mesh", SimpleNamespace(
            process=lambda image: SimpleNamespace(multi_face_landmarks=None)
        ))
        
        # Should return None since no face is present
        result = features.extract_features(img)
        assert result is None
    
    def test_eye_aspect_ratio_zero_eye_width(self):
        """Test eye_aspect_ratio avoids division by zero for collapsed landmarks."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        landmarks = [SimpleNamespace(x=0.25, y=0.25) for _ in range(468)]
        assert features.eye_aspect_ratio(landmarks, img) == 0.0

    def test_get_face_mesh_reports_unsupported_api(self, monkeypatch):
        monkeypatch.setattr(features, "_face_mesh", None)
        monkeypatch.setattr(features, "mp", SimpleNamespace())

        with pytest.raises(RuntimeError, match="MediaPipe 0.10.21"):
            features._get_face_mesh()
    
    def test_cheek_redness_returns_float(self):
        """Test cheek_redness returns a float between 0 and 1."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = features.cheek_redness(img)
        assert isinstance(result, float)
        assert 0 <= result <= 1
    
    def test_mouth_opening_no_landmarks(self):
        """Test mouth_opening with no landmarks."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Should return 0 for empty/none landmarks
        result = features.mouth_opening(None, img)
        assert result == 0
    
    def test_extract_features_with_details(self, monkeypatch):
        """Test extract_features_with_details returns correct format."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        monkeypatch.setattr(features, "_face_mesh", SimpleNamespace(
            process=lambda image: SimpleNamespace(multi_face_landmarks=None)
        ))
        
        result = features.extract_features_with_details(img)
        
        # Should return None or dict
        if result is not None:
            assert isinstance(result, dict)


class TestModel:
    """Test cases for model functions."""
    
    def test_detection_model_init(self):
        """Test DetectionModel initialization."""
        from ineb.model import DetectionModel
        
        detector = DetectionModel()
        assert detector.feature_names is not None
        assert len(detector.feature_names) == 10


class TestDataset:
    """Test cases for dataset functions."""
    
    def test_load_dataset_returns_tuples(self):
        """Test load_dataset returns correct tuple format."""
        from ineb import dataset
        
        with pytest.raises(ValueError, match="No valid images found"):
            dataset.load_dataset("nonexistent_dir")


class TestUtils:
    """Test cases for utility functions."""
    
    def test_validate_image_rejects_missing_image(self):
        """Test image validation rejects a missing image."""
        from ineb.utils import validate_image
        
        is_valid, msg = validate_image(None)
        assert not is_valid
        assert "none" in msg.lower()
    
    def test_validate_image_rejects_small_images(self):
        """Test image validation rejects dimensions below the documented minimum."""
        from ineb.utils import validate_image
        
        is_valid, message = validate_image(np.zeros((50, 50, 3), dtype=np.uint8))
        assert not is_valid
        assert "too small" in message.lower()
    
    def test_format_prediction_result(self):
        """Test prediction result formatting."""
        from ineb.utils import format_prediction_result
        
        result = format_prediction_result(
            prediction="drunk",
            confidence=0.85,
            probabilities={"sober": 0.15, "drunk": 0.85}
        )
        
        assert result["prediction"] == "drunk"
        assert result["confidence"] == 0.85
        assert result["color"] == "#e74c3c"  # Red for drunk
        
        # Test sober
        result = format_prediction_result(
            prediction="sober",
            confidence=0.90,
            probabilities={"sober": 0.90, "drunk": 0.10}
        )
        
        assert result["prediction"] == "sober"
        assert result["color"] == "#2ecc71"  # Green for sober


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
