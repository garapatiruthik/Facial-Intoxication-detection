"""
Feature extraction module for INEB drunk/sober detection.

This module uses Mediapipe face mesh to extract facial landmarks and compute
various features used for drunk/sober classification.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import List, Optional, Any


# Initialize Mediapipe FaceMesh (lazy loading)
_face_mesh = None


def _get_face_mesh():
    """Get or initialize the Mediapipe FaceMesh instance."""
    global _face_mesh
    if _face_mesh is None:
        solutions = getattr(mp, "solutions", None)
        if solutions is None:
            raise RuntimeError(
                "This project requires MediaPipe 0.10.21 (the legacy Face Mesh API). "
                "Install dependencies from requirements.txt using Python 3.11."
            )
        _face_mesh = solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
    return _face_mesh


def get_landmarks(img: np.ndarray) -> Optional[List[Any]]:
    """
    Extract facial landmarks from an image using Mediapipe FaceMesh.

    Args:
        img: Input image in BGR format (OpenCV format).

    Returns:
        List of landmark points if face is detected, None otherwise.
    """
    if img is None:
        return None

    # Convert to RGB for Mediapipe
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process the image
    results = _get_face_mesh().process(rgb_img)

    # Return landmarks if face detected
    if results.multi_face_landmarks and len(results.multi_face_landmarks) > 0:
        return results.multi_face_landmarks[0].landmark

    return None


def _distance(point1: Any, point2: Any, img_height: int, img_width: int) -> float:
    """Calculate Euclidean distance between two normalized landmark points."""
    return np.linalg.norm([
        (point1.x - point2.x) * img_width,
        (point1.y - point2.y) * img_height
    ])


def eye_aspect_ratio(landmarks: List[Any], img: np.ndarray) -> float:
    """Calculate the Eye Aspect Ratio (EAR)."""
    ih, iw = img.shape[:2]

    vertical_opening = (
        _distance(landmarks[159], landmarks[153], ih, iw) +
        _distance(landmarks[158], landmarks[144], ih, iw)
    ) / 2

    horizontal_opening = _distance(landmarks[33], landmarks[133], ih, iw)

    if horizontal_opening == 0:
        return 0.0

    return vertical_opening / horizontal_opening


def cheek_redness(img: np.ndarray) -> float:
    """Calculate cheek redness by analyzing hue in HSV color space."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Create mask for red hues (0-10 degrees)
    mask = cv2.inRange(hsv[:, :, 0], 0, 10)

    return mask.sum() / 255 / img.size


def mouth_opening(landmarks: List[Any], img: np.ndarray) -> float:
    """Calculate mouth opening distance."""
    if landmarks is None:
        return 0.0

    ih = img.shape[0]
    return abs(landmarks[13].y - landmarks[14].y) * ih


def eye_circularity(landmarks: List[Any], img: np.ndarray) -> float:
    """Calculate eye circularity."""
    ih, iw = img.shape[:2]

    left_eye_top = landmarks[159]
    left_eye_bottom = landmarks[145]
    left_eye_left = landmarks[33]
    left_eye_right = landmarks[133]

    vertical = abs(left_eye_top.y - left_eye_bottom.y) * ih
    horizontal = abs(left_eye_right.x - left_eye_left.x) * iw

    if horizontal == 0:
        return 0.0

    return vertical / horizontal


def lip_line_curvature(landmarks: List[Any], img: np.ndarray) -> float:
    """Calculate lip line curvature."""
    ih, iw = img.shape[:2]

    left_corner = landmarks[61]
    right_corner = landmarks[291]
    center = landmarks[13]

    left_y = left_corner.y * ih
    right_y = right_corner.y * ih
    center_y = center.y * ih

    return abs((left_y + right_y) / 2 - center_y)


def facial_symmetry_score(landmarks: List[Any], img: np.ndarray) -> float:
    """
    Calculate facial symmetry score by comparing left and right facial features.
    Returns a value where lower indicates more symmetry (higher asymmetry when value is larger).
    """
    ih, iw = img.shape[:2]

    # Mouth corners: left (61) and right (291)
    left_mouth_y = landmarks[61].y * ih
    right_mouth_y = landmarks[291].y * ih
    mouth_asymmetry = abs(left_mouth_y - right_mouth_y)

    # Eye heights: left eye top (159) and right eye top (386)
    left_eye_top_y = landmarks[159].y * ih
    right_eye_top_y = landmarks[386].y * ih
    eye_asymmetry = abs(left_eye_top_y - right_eye_top_y)

    # Normalize by face width (inter-pupillary distance) to make it scale-invariant
    left_pupil = landmarks[33]   # left eye left corner
    right_pupil = landmarks[263] # right eye right corner
    face_width = abs((right_pupil.x - left_pupil.x) * iw)

    if face_width < 1:
        face_width = 1

    # Combined asymmetry score (normalized)
    symmetry_score = (mouth_asymmetry + eye_asymmetry) / face_width
    return symmetry_score


def sclera_redness_score(img: np.ndarray, landmarks: List[Any]) -> float:
    """
    Calculate redness in the sclera (white part of eyes) using HSV color space.
    Returns ratio of red pixels in eye regions.
    """
    ih, iw = img.shape[:2]

    # Eye regions: left eye (33, 133, 159, 145, 158, 153, 144) and right eye (362, 263, 386, 374, 380, 384, 387)
    # We'll use the bounding box of each eye for efficiency
    left_eye_points = [landmarks[33], landmarks[133], landmarks[159], landmarks[145]]
    right_eye_points = [landmarks[362], landmarks[263], landmarks[386], landmarks[374]]

    def get_eye_mask(eye_points):
        # Convert normalized landmarks to pixel coordinates
        points = np.array([(int(p.x * iw), int(p.y * ih)) for p in eye_points], dtype=np.int32)
        # Create mask for the eye region
        mask = np.zeros((ih, iw), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)
        return mask

    left_mask = get_eye_mask(left_eye_points)
    right_mask = get_eye_mask(right_eye_points)
    eye_mask = cv2.bitwise_or(left_mask, right_mask)

    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Define range for red color in HSV (two ranges because red wraps around)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])

    # Create masks for red pixels
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    # Apply eye mask to focus on eye regions
    eye_red_mask = cv2.bitwise_and(red_mask, eye_mask)

    # Calculate ratio of red pixels in eye region
    eye_pixels = cv2.countNonZero(eye_mask)
    red_pixels = cv2.countNonZero(eye_red_mask)

    if eye_pixels == 0:
        return 0.0

    return red_pixels / eye_pixels


def glossiness_score(img: np.ndarray, landmarks: List[Any]) -> float:
    """
    Detect glossiness/sweat by finding specular highlights on forehead and cheeks.
    Returns ratio of highlight pixels to skin pixels in T-zone region.
    """
    ih, iw = img.shape[:2]

    # Forehead points: 10 (forehead glabella), 9, 8 (between eyebrows)
    # Cheek points: 234 (left cheek), 454 (right cheek)
    forehead_points = [landmarks[10], landmarks[9], landmarks[8]]
    cheek_points = [landmarks[234], landmarks[454]]
    tzone_points = forehead_points + cheek_points

    # Create mask for T-zone region (simplified as convex hull)
    points = np.array([(int(p.x * iw), int(p.y * ih)) for p in tzone_points], dtype=np.int32)
    if len(points) < 3:
        return 0.0

    mask = np.zeros((ih, iw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, points, 255)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Use adaptive threshold to find bright pixels (specular highlights)
    # We'll use a high threshold: top 5% of pixel intensities in T-zone
    tzone_pixels = gray[mask > 0]
    if len(tzone_pixels) == 0:
        return 0.0

    threshold = np.percentile(tzone_pixels, 95)
    highlight_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]

    # Apply T-zone mask
    highlight_mask = cv2.bitwise_and(highlight_mask, mask)

    # Calculate ratio
    total_tzone = cv2.countNonZero(mask)
    highlight_pixels = cv2.countNonZero(highlight_mask)

    if total_tzone == 0:
        return 0.0

    return highlight_pixels / total_tzone


def cheek_puffiness_score(landmarks: List[Any], img: np.ndarray) -> float:
    """
    Calculate cheek puffiness as ratio of cheek width to face height.
    """
    ih, iw = img.shape[:2]

    # Cheek width: distance between left cheek (234) and right cheek (454)
    left_cheek_x = landmarks[234].x * iw
    right_cheek_x = landmarks[454].x * iw
    cheek_width = abs(right_cheek_x - left_cheek_x)

    # Face height: from chin (152) to forehead (10)
    chin_y = landmarks[152].y * ih
    forehead_y = landmarks[10].y * ih
    face_height = abs(forehead_y - chin_y)

    if face_height < 1:
        face_height = 1

    return cheek_width / face_height


def eye_opening_score(landmarks: List[Any], img: np.ndarray) -> float:
    """
    Measure vertical eye opening height normalized by eye width.
    """
    ih, iw = img.shape[:2]

    # Left eye: top (159) and bottom (145) landmarks
    left_eye_top = landmarks[159].y * ih
    left_eye_bottom = landmarks[145].y * ih
    left_eye_height = abs(left_eye_top - left_eye_bottom)

    # Left eye width: outer (33) to inner (133) corners
    left_eye_outer = landmarks[33].x * iw
    left_eye_inner = landmarks[133].x * iw
    left_eye_width = abs(left_eye_outer - left_eye_inner)

    # Right eye: top (386) and bottom (374)
    right_eye_top = landmarks[386].y * ih
    right_eye_bottom = landmarks[374].y * ih
    right_eye_height = abs(right_eye_top - right_eye_bottom)

    # Right eye width: outer (362) to inner (263)
    right_eye_outer = landmarks[362].x * iw
    right_eye_inner = landmarks[263].x * iw
    right_eye_width = abs(right_eye_outer - right_eye_inner)

    # Avoid division by zero
    if left_eye_width < 1:
        left_eye_width = 1
    if right_eye_width < 1:
        right_eye_width = 1

    # Calculate opening ratio for each eye and average
    left_ratio = left_eye_height / left_eye_width
    right_ratio = right_eye_height / right_eye_width

    return (left_ratio + right_ratio) / 2.0


def extract_features(
    img: np.ndarray,
    landmarks: Optional[List[Any]] = None,
) -> Optional[List[float]]:
    """Extract all 10 features from a face image."""
    if landmarks is None:
        landmarks = get_landmarks(img)

    if landmarks is None:
        return None

    ih, iw = img.shape[:2]

    # Use inter-eye distance as normalization factor
    eye_dist = _distance(landmarks[33], landmarks[133], ih, iw)
    if eye_dist < 1:
        eye_dist = 1

    # Original 5 features
    ear = eye_aspect_ratio(landmarks, img)
    mouth = mouth_opening(landmarks, img)
    circ = eye_circularity(landmarks, img)
    lip = lip_line_curvature(landmarks, img)
    red = cheek_redness(img)

    # Normalize original features by eye distance
    mouth_norm = mouth / eye_dist if eye_dist > 0 else 0
    lip_norm = lip / eye_dist if eye_dist > 0 else 0

    # New 5 features
    symmetry = facial_symmetry_score(landmarks, img)
    sclera_red = sclera_redness_score(img, landmarks)
    gloss = glossiness_score(img, landmarks)
    cheek_puff = cheek_puffiness_score(landmarks, img)
    eye_open = eye_opening_score(landmarks, img)

    features = [
        ear,              # Eye aspect ratio (0.2-0.4 normal)
        red,              # Cheek redness
        mouth_norm,       # Normalized mouth opening
        circ,             # Eye circularity
        lip_norm,         # Normalized lip curvature
        symmetry,         # Facial symmetry score
        sclera_red,       # Sclera redness score
        gloss,            # Glossiness/sweat score
        cheek_puff,       # Cheek puffiness ratio
        eye_open          # Eye opening height ratio
    ]

    return features


def get_feature_names() -> List[str]:
    """Get the names of all extracted features."""
    return [
        "eye_aspect_ratio",
        "cheek_redness",
        "mouth_opening",
        "eye_circularity",
        "lip_line_curvature",
        "facial_symmetry_score",
        "sclera_redness_score",
        "glossiness_score",
        "cheek_puffiness_score",
        "eye_opening_score"
    ]


def extract_features_with_details(
    img: np.ndarray,
    landmarks: Optional[List[Any]] = None,
) -> Optional[dict]:
    """Extract features and return them with their names and values."""
    features = extract_features(img, landmarks=landmarks)

    if features is None:
        return None

    feature_names = get_feature_names()
    return dict(zip(feature_names, features))


def visualize_landmarks(img: np.ndarray, landmarks: List[Any]) -> np.ndarray:
    """
    Draw a visible face-mesh overlay and facial-feature contours.

    Args:
        img: Input image in BGR format.
        landmarks: List of facial landmarks from Mediapipe.

    Returns:
        Image with drawn landmarks.
    """
    if img is None or landmarks is None:
        return img

    h, w = img.shape[:2]

    # Create a copy to draw on
    vis_img = img.copy()

    points = np.array(
        [(int(point.x * w), int(point.y * h)) for point in landmarks],
        dtype=np.int32,
    )
    mesh_connections = mp.solutions.face_mesh.FACEMESH_TESSELATION
    contour_connections = mp.solutions.face_mesh.FACEMESH_CONTOURS

    for start, end in mesh_connections:
        if start < len(points) and end < len(points):
            cv2.line(
                vis_img,
                tuple(points[start]),
                tuple(points[end]),
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    for start, end in contour_connections:
        if start < len(points) and end < len(points):
            cv2.line(
                vis_img,
                tuple(points[start]),
                tuple(points[end]),
                (255, 0, 255),
                2,
                cv2.LINE_AA,
            )

    key_indices = [33, 133, 159, 153, 144, 158,  # Left eye
                    362, 263, 386, 374, 380, 384,  # Right eye
                    61, 291, 13, 14,  # Mouth
                    234, 454,  # Cheeks
                    10, 338, 297, 332,  # Nose
                    70, 90, 180, 85, 315]  # Eyebrows

    for idx in key_indices:
        if idx < len(landmarks):
            cv2.circle(vis_img, tuple(points[idx]), 3, (0, 255, 0), -1, cv2.LINE_AA)

    # Draw eye contours
    # Left eye
    left_eye_indices = [33, 160, 158, 133, 153, 144]
    left_eye_points = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                       for i in left_eye_indices if i < len(landmarks)]
    if len(left_eye_points) >= 3:
        cv2.polylines(
            vis_img,
            [np.array(left_eye_points)],
            True,
            (0, 128, 255),
            2,
            cv2.LINE_AA,
        )

    # Right eye
    right_eye_indices = [362, 387, 384, 263, 373, 380]
    right_eye_points = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                        for i in right_eye_indices if i < len(landmarks)]
    if len(right_eye_points) >= 3:
        cv2.polylines(
            vis_img,
            [np.array(right_eye_points)],
            True,
            (0, 128, 255),
            2,
            cv2.LINE_AA,
        )

    # Draw mouth contour
    mouth_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 291, 13, 14]
    mouth_points = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                   for i in mouth_indices if i < len(landmarks)]
    if len(mouth_points) >= 3:
        cv2.polylines(
            vis_img,
            [np.array(mouth_points)],
            True,
            (0, 128, 255),
            2,
            cv2.LINE_AA,
        )

    return vis_img
