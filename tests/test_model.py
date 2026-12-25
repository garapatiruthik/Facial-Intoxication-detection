import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from ineb.model import DetectionModel, predict


def test_training_uses_stratified_holdout_and_refits_all_samples():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 10))
    y = np.array([0] * 5 + [1] * 5)

    detector = DetectionModel()
    result = detector.train(X, y, n_estimators=10, test_size=0.2)

    assert result["n_samples"] == 10
    assert result["n_test"] == 2
    assert result["test_class_counts"] == {"sober": 1, "drunk": 1}
    assert 0 <= result["balanced_accuracy"] <= 1
    assert detector.model.n_features_in_ == 10
    assert len(detector.model.estimators_) == 10
    assert detector.model.n_jobs == 1
    prediction = detector.predict_with_details(X[0].tolist())
    assert prediction["prediction"] in {"sober", "drunk"}
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0)


def test_training_rejects_missing_class_and_wrong_feature_count():
    detector = DetectionModel()

    with pytest.raises(ValueError, match="both labels"):
        detector.train(np.zeros((4, 10)), np.zeros(4, dtype=int))

    with pytest.raises(ValueError, match="10 columns"):
        detector.train(np.zeros((4, 5)), np.array([0, 0, 1, 1]))


def test_loading_rejects_model_trained_with_old_feature_schema(tmp_path):
    legacy_model = RandomForestClassifier(n_estimators=2, random_state=0)
    legacy_model.fit(np.zeros((4, 5)), np.array([0, 0, 1, 1]))
    model_path = tmp_path / "legacy_model.pkl"
    joblib.dump(legacy_model, model_path)

    with pytest.raises(ValueError, match="expects 5 features"):
        DetectionModel().load(str(model_path))


def test_predict_loads_image_features_and_trained_model(tmp_path, monkeypatch):
    classifier = RandomForestClassifier(n_estimators=2, random_state=0)
    classifier.fit(np.zeros((4, 10)), np.array([0, 0, 1, 1]))
    model_path = tmp_path / "model.pkl"
    DetectionModel(model=classifier).save(str(model_path))
    loaded_detector = DetectionModel()
    loaded_detector.load(str(model_path))
    assert loaded_detector.model.n_jobs == 1

    monkeypatch.setattr(
        "ineb.model.cv2.imread",
        lambda _: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    monkeypatch.setattr("ineb.model.extract_features", lambda _: [0.0] * 10)

    result = predict("sample.jpg", str(model_path))

    assert result["prediction"] in {"sober", "drunk"}
    assert set(result["probabilities"]) == {"sober", "drunk"}
