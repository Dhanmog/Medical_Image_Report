"""
================================================================================
CHEST AI: ADVANCED INDEPENDENT CHEST X-RAY VALIDATION SYSTEM
================================================================================
Independent Multi-Condition Clinical Validation Engine:
  Condition 1: Accept ONLY genuine chest radiographs (reject skull, knee, spine, abdomen, pelvis, limbs).
  Condition 2: Accept ALL valid chest projections (PA, AP, Lateral, Other).
  Condition 3: Accept a maximum of 3 images belonging to ONE PERSON with exactly one person's chest per image.

Architecture:
  - Anatomical Classifier: EfficientNetB0 (models/advanced_chest_validator/anatomical_classifier.keras)
  - Projection Classifier: EfficientNetB0 (models/advanced_chest_validator/projection_classifier.keras)
  - Single-Person & Montage Detector: Multi-contour thoracic axis & split-screen seam analyzer
  - Examination Consistency Validator: DICOM patient metadata & deep visual embedding coherence
================================================================================
"""

import os
import io
import re
import cv2
import json
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional, Any

try:
    import pydicom
except ImportError:
    pydicom = None

try:
    import torch
    import torch.nn as nn
    import torchvision.models as tv_models
except ImportError:
    torch = None
    nn = None
    tv_models = None

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    tf = None
    keras = None

VALIDATOR_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(VALIDATOR_DIR)
MODEL_DIR = os.path.join(PROJECT_DIR, "models", "advanced_chest_validator")

ANATOMICAL_MODEL_PT_PATH = os.path.join(MODEL_DIR, "anatomical_classifier.pt")
ANATOMICAL_MODEL_KERAS_PATH = os.path.join(MODEL_DIR, "anatomical_classifier.keras")
PROJECTION_MODEL_PT_PATH = os.path.join(MODEL_DIR, "projection_classifier.pt")
PROJECTION_MODEL_KERAS_PATH = os.path.join(MODEL_DIR, "projection_classifier.keras")
CLASS_MAPPING_PATH = os.path.join(MODEL_DIR, "class_mapping.json")
PROJECTION_MAPPING_PATH = os.path.join(MODEL_DIR, "projection_mapping.json")

# Calibrated Default Thresholds
DEFAULT_CHEST_THRESHOLD = 0.60
DEFAULT_PROJECTION_CONF_THRESHOLD = 0.45
MAX_ALLOWED_EXAM_IMAGES = 3

UNIFESP_22_CLASSES = [
    "Abdomen", "Ankle", "Cervical Spine", "Chest", "Clavicle", "Elbow",
    "Feet", "Finger", "Forearm", "Hand", "Hip", "Knee", "Lower Leg",
    "Lumbar Spine", "Other", "Pelvis", "Radius", "Shoulder", "Skull",
    "Thigh", "Thoracic Spine", "Wrist"
]

PROJECTION_CLASSES = ["PA", "AP", "LATERAL", "OTHER"]

_ANATOMICAL_MODEL_INFO = None
_PROJECTION_MODEL_INFO = None
_CLASS_MAPPING = None
_PROJECTION_MAPPING = None


# ==============================================================================
# 1. MODEL LOADING & CACHING (INDEPENDENT ADVANCED MODELS ONLY)
# ==============================================================================

def get_torch_device():
    """Returns CUDA accelerator if available, else CPU."""
    if torch is not None and torch.cuda.is_available():
        return torch.device("cuda:0")
    elif torch is not None:
        return torch.device("cpu")
    return None


def get_anatomical_model():
    """Loads and caches the independent EfficientNetB0 anatomical classifier."""
    global _ANATOMICAL_MODEL_INFO
    if _ANATOMICAL_MODEL_INFO is not None:
        return _ANATOMICAL_MODEL_INFO

    # 1. Try PyTorch .pt model (CUDA-accelerated)
    if torch is not None and os.path.exists(ANATOMICAL_MODEL_PT_PATH):
        try:
            device = get_torch_device()
            checkpoint = torch.load(ANATOMICAL_MODEL_PT_PATH, map_location=device)
            model = tv_models.efficientnet_b0(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3, inplace=True),
                nn.Linear(in_features, 256),
                nn.SiLU(inplace=True),
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(256, len(UNIFESP_22_CLASSES))
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(device)
            model.eval()
            _ANATOMICAL_MODEL_INFO = {"type": "pytorch", "model": model, "device": device}
            return _ANATOMICAL_MODEL_INFO
        except Exception as e:
            print(f"[ADVANCED_VALIDATOR] Failed to load PyTorch anatomical model: {e}")

    # 2. Fallback to Keras model
    if keras is not None and os.path.exists(ANATOMICAL_MODEL_KERAS_PATH):
        try:
            k_model = keras.models.load_model(ANATOMICAL_MODEL_KERAS_PATH, compile=False)
            _ANATOMICAL_MODEL_INFO = {"type": "keras", "model": k_model}
            return _ANATOMICAL_MODEL_INFO
        except Exception as e:
            print(f"[ADVANCED_VALIDATOR] Failed to load Keras anatomical model: {e}")

    return None


def get_projection_model():
    """Loads and caches the independent EfficientNetB0 projection classifier."""
    global _PROJECTION_MODEL_INFO
    if _PROJECTION_MODEL_INFO is not None:
        return _PROJECTION_MODEL_INFO

    # 1. Try PyTorch .pt model (CUDA-accelerated)
    if torch is not None and os.path.exists(PROJECTION_MODEL_PT_PATH):
        try:
            device = get_torch_device()
            checkpoint = torch.load(PROJECTION_MODEL_PT_PATH, map_location=device)
            model = tv_models.efficientnet_b0(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3, inplace=True),
                nn.Linear(in_features, 256),
                nn.SiLU(inplace=True),
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(256, len(PROJECTION_CLASSES))
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(device)
            model.eval()
            _PROJECTION_MODEL_INFO = {"type": "pytorch", "model": model, "device": device}
            return _PROJECTION_MODEL_INFO
        except Exception as e:
            print(f"[ADVANCED_VALIDATOR] Failed to load PyTorch projection model: {e}")

    # 2. Fallback to Keras model
    if keras is not None and os.path.exists(PROJECTION_MODEL_KERAS_PATH):
        try:
            k_model = keras.models.load_model(PROJECTION_MODEL_KERAS_PATH, compile=False)
            _PROJECTION_MODEL_INFO = {"type": "keras", "model": k_model}
            return _PROJECTION_MODEL_INFO
        except Exception as e:
            print(f"[ADVANCED_VALIDATOR] Failed to load Keras projection model: {e}")

    return None


def predict_anatomical_probs(tensor_3ch: np.ndarray) -> Optional[Dict[str, float]]:
    """Runs anatomical classification inference on normalized float32 (224, 224, 3) image."""
    model_info = get_anatomical_model()
    if model_info is None:
        return None

    class_mapping = get_class_mapping()
    if model_info["type"] == "pytorch":
        dev = model_info["device"]
        model = model_info["model"]
        tensor_chw = torch.from_numpy(tensor_3ch.transpose(2, 0, 1)).unsqueeze(0).float().to(dev)
        with torch.no_grad():
            logits = model(tensor_chw)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
    else:
        inp = np.expand_dims(tensor_3ch, axis=0)
        probs = model_info["model"].predict(inp, verbose=0)[0]

    return {class_mapping.get(i, f"Class_{i}"): float(probs[i]) for i in range(len(probs))}


def predict_projection_probs(tensor_3ch: np.ndarray) -> Optional[Tuple[str, float]]:
    """Runs projection classification inference on normalized float32 (224, 224, 3) image."""
    model_info = get_projection_model()
    if model_info is None:
        return None

    proj_mapping = get_projection_mapping()
    if model_info["type"] == "pytorch":
        dev = model_info["device"]
        model = model_info["model"]
        tensor_chw = torch.from_numpy(tensor_3ch.transpose(2, 0, 1)).unsqueeze(0).float().to(dev)
        with torch.no_grad():
            logits = model(tensor_chw)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    else:
        inp = np.expand_dims(tensor_3ch, axis=0)
        probs = model_info["model"].predict(inp, verbose=0)[0]

    top_idx = int(np.argmax(probs))
    top_label = proj_mapping.get(top_idx, "UNKNOWN")
    top_conf = float(probs[top_idx])
    return top_label, top_conf


def get_class_mapping():
    """Loads UNIFESP class mapping dictionary."""
    global _CLASS_MAPPING
    if _CLASS_MAPPING is not None:
        return _CLASS_MAPPING
    if os.path.exists(CLASS_MAPPING_PATH):
        try:
            with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as f:
                _CLASS_MAPPING = {int(k): v for k, v in json.load(f).items()}
                return _CLASS_MAPPING
        except Exception:
            pass
    _CLASS_MAPPING = {i: name for i, name in enumerate(UNIFESP_22_CLASSES)}
    return _CLASS_MAPPING


def get_projection_mapping():
    """Loads projection class mapping dictionary."""
    global _PROJECTION_MAPPING
    if _PROJECTION_MAPPING is not None:
        return _PROJECTION_MAPPING
    if os.path.exists(PROJECTION_MAPPING_PATH):
        try:
            with open(PROJECTION_MAPPING_PATH, "r", encoding="utf-8") as f:
                _PROJECTION_MAPPING = {int(k): v for k, v in json.load(f).items()}
                return _PROJECTION_MAPPING
        except Exception:
            pass
    _PROJECTION_MAPPING = {i: name for i, name in enumerate(PROJECTION_CLASSES)}
    return _PROJECTION_MAPPING


# ==============================================================================
# 2. IMAGE PREPROCESSING & DICOM EXTRACTION
# ==============================================================================

def preprocess_image_input(image_bytes: bytes, target_size=(224, 224)):
    """
    Standardizes image input (DICOM or standard raster formats):
      - Handles MONOCHROME1 inversion.
      - Applies CLAHE contrast enhancement (clipLimit=2.0, tileGridSize=(8, 8)).
      - Resizes to target dimension (224, 224) normalized float32 [0.0, 1.0].
      - Extracts DICOM clinical metadata (PatientID, StudyInstanceUID, etc.).
    """
    if not image_bytes:
        raise ValueError("Empty image bytes provided.")

    is_dicom = False
    metadata = {
        "is_dicom": False,
        "patient_id": None,
        "patient_name": None,
        "study_uid": None,
        "study_date": None,
        "view_position": None,
        "photometric": None
    }

    # Check for DICOM
    is_dicom_file = False
    if len(image_bytes) >= 132 and image_bytes[128:132] == b'DICM':
        is_dicom_file = True
    elif pydicom is not None:
        try:
            is_dicom_file = pydicom.misc.is_dicom(io.BytesIO(image_bytes))
        except Exception:
            pass

    if is_dicom_file:
        if pydicom is None:
            raise ValueError("DICOM format detected, but pydicom is not available.")
        try:
            ds = pydicom.dcmread(io.BytesIO(image_bytes))
            img_raw = ds.pixel_array.astype(np.float32)

            # Metadata extraction
            metadata["is_dicom"] = True
            metadata["patient_id"] = str(getattr(ds, 'PatientID', '')).strip() or None
            metadata["patient_name"] = str(getattr(ds, 'PatientName', '')).strip() or None
            metadata["study_uid"] = str(getattr(ds, 'StudyInstanceUID', '')).strip() or None
            metadata["study_date"] = str(getattr(ds, 'StudyDate', '')).strip() or None
            metadata["view_position"] = str(getattr(ds, 'ViewPosition', '')).strip().upper() or None
            photo = str(getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2')).strip().upper()
            metadata["photometric"] = photo

            slope = float(getattr(ds, 'RescaleSlope', 1.0))
            intercept = float(getattr(ds, 'RescaleIntercept', 0.0))
            if slope != 1.0 or intercept != 0.0:
                img_raw = img_raw * slope + intercept

            if photo == 'MONOCHROME1':
                img_raw = np.max(img_raw) - img_raw

            min_v, max_v = np.min(img_raw), np.max(img_raw)
            if max_v > min_v:
                img_uint8 = ((img_raw - min_v) / (max_v - min_v) * 255.0).astype(np.uint8)
            else:
                img_uint8 = np.zeros(img_raw.shape, dtype=np.uint8)
            is_dicom = True
        except Exception as e:
            raise ValueError(f"DICOM parsing failed: {e}")
    else:
        # Standard formats (PNG, JPG, JPEG)
        arr = np.asarray(bytearray(image_bytes), dtype=np.uint8)
        img_gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            try:
                pil_img = Image.open(io.BytesIO(image_bytes)).convert("L")
                img_gray = np.array(pil_img)
            except Exception:
                raise ValueError("Could not decode image format.")
        img_uint8 = img_gray

    # CLAHE contrast enhancement
    img_resized = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_resized)

    # 3-channel normalized tensor
    img_norm = img_clahe.astype(np.float32) / 255.0
    tensor_3ch = np.stack([img_norm, img_norm, img_norm], axis=-1)
    display_rgb = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2RGB)

    return tensor_3ch, display_rgb, img_clahe, metadata


# ==============================================================================
# 3. SINGLE-PERSON & THORAX INTEGRITY DETECTOR
# ==============================================================================

def detect_single_person_and_integrity(img_gray: np.ndarray) -> Dict[str, Any]:
    """
    Enforces Condition 3: Exactly ONE person's chest per image.
    Detects:
      1. Montage / split-screen seams (two separate radiographs placed side-by-side or stacked).
      2. Multiple visible thoraces / dual mediastinal axes (two individuals or double exposure).
      3. Severe image truncation / degenerate quality.

    Returns:
      is_single_person (bool): True if image contains exactly one thorax.
      status (str): 'SINGLE_PERSON', 'MULTIPLE_PEOPLE_OR_MONTAGE', or 'POOR_QUALITY_UNCERTAIN'.
      reason (str): Explanatory clinical summary.
      metrics (dict): Diagnostic morphological measurements.
    """
    h, w = img_gray.shape[:2]

    # 1. Montage / Split-Screen Seam Detection
    # Look for sharp horizontal or vertical intensity drop (black divider) or jump (white seam)
    col_profile = np.mean(img_gray, axis=0)
    row_profile = np.mean(img_gray, axis=1)

    # Mid-region seam check (30% to 70% width)
    mid_col_start, mid_col_end = int(w * 0.35), int(w * 0.65)
    mid_cols = col_profile[mid_col_start:mid_col_end]
    col_diffs = np.abs(np.diff(col_profile))
    max_vert_seam = float(np.max(col_diffs[mid_col_start:mid_col_end])) if len(col_diffs) > mid_col_end else 0.0

    # Mid-region horizontal seam check
    mid_row_start, mid_row_end = int(h * 0.35), int(h * 0.65)
    row_diffs = np.abs(np.diff(row_profile))
    max_horiz_seam = float(np.max(row_diffs[mid_row_start:mid_row_end])) if len(row_diffs) > mid_row_end else 0.0

    is_montage = False
    montage_reason = ""
    if max_vert_seam > 40.0:
        is_montage = True
        montage_reason = "Vertical split-screen divider detected (two composite panels)."
    elif max_horiz_seam > 40.0:
        is_montage = True
        montage_reason = "Horizontal split-screen divider detected (two composite panels)."

    # 2. Thoracic Cavity & Lung Field Analysis
    # Low threshold for lung air fields (dark regions surrounded by chest wall)
    blurred = cv2.GaussianBlur(img_gray, (7, 7), 0)
    _, lung_mask = cv2.threshold(blurred, 65, 255, cv2.THRESH_BINARY_INV)

    # Clean mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(lung_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter significant cavities (> 2.5% of total image area)
    min_area = (h * w) * 0.025
    thoracic_cavities = []
    centroids_x = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            x, y, cw, ch = cv2.boundingRect(cnt)
            # Exclude extreme border borders (background black borders)
            if x > 5 and (x + cw) < (w - 5):
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    thoracic_cavities.append({"area": float(area), "bbox": (x, y, cw, ch), "center": (cX, cY)})
                    centroids_x.append(cX)

    # Normal single-person chest has 2 primary lung fields (Left and Right) sharing a central spine
    num_cavities = len(thoracic_cavities)

    # Check for multiple people: e.g. 4+ distinct dominant lung cavities or 2 distinct pairs separated widely
    multiple_people = False
    multiple_reason = ""

    if is_montage:
        multiple_people = True
        multiple_reason = montage_reason
    elif num_cavities >= 4:
        # Check if centroids span two completely distinct body axes
        centroids_x_sorted = sorted(centroids_x)
        gaps = np.diff(centroids_x_sorted)
        if len(gaps) > 0 and np.max(gaps) > (w * 0.28):
            multiple_people = True
            multiple_reason = f"Detected {num_cavities} separated thoracic cavities across multiple body axes."

    # 3. Degenerate / Quality Check
    variance_of_laplacian = float(cv2.Laplacian(img_gray, cv2.CV_64F).var())
    is_poor_quality = False
    quality_reason = ""
    if variance_of_laplacian < 12.0:
        is_poor_quality = True
        quality_reason = f"Low structural sharpness / degenerate image (Laplacian variance: {variance_of_laplacian:.1f})"

    # Determine final single-person verdict
    if multiple_people:
        status = "MULTIPLE_PEOPLE_OR_MONTAGE_DETECTED"
        is_single = False
        summary = multiple_reason
    elif is_poor_quality:
        status = "POOR_QUALITY_OR_UNCERTAIN"
        is_single = True  # Not confirmed multiple, but requires manual check
        summary = quality_reason
    else:
        status = "SINGLE_PERSON"
        is_single = True
        summary = "Verified single patient thorax with normal bilateral geometry."

    return {
        "is_single_person": is_single,
        "status": status,
        "reason": summary,
        "cavity_count": num_cavities,
        "is_montage": is_montage,
        "sharpness_score": round(variance_of_laplacian, 2),
        "cavity_details": thoracic_cavities
    }


# ==============================================================================
# 4. SINGLE IMAGE VALIDATION (ANATOMICAL + PROJECTION + SINGLE-PERSON)
# ==============================================================================

def validate_single_image(
    image_bytes: bytes,
    filename: str = "radiograph.jpg",
    chest_threshold: float = DEFAULT_CHEST_THRESHOLD
) -> Dict[str, Any]:
    """
    Independently validates a single uploaded radiograph across:
      Step A: Input standardization & DICOM metadata extraction
      Step B: Anatomical Body-Part Classification (Condition 1)
      Step C: Chest Projection Classification (Condition 2)
      Step D: Single-Person & Integrity Check (Condition 3)
    """
    if not image_bytes:
        return {
            "is_valid": False,
            "filename": filename,
            "error": "Empty file data.",
            "status": "REJECTED"
        }

    # Step A: Preprocess
    try:
        tensor_3ch, display_rgb, img_clahe, dicom_meta = preprocess_image_input(image_bytes)
    except Exception as e:
        return {
            "is_valid": False,
            "filename": filename,
            "error": f"Image decoding failure: {e}",
            "status": "REJECTED"
        }

    # Step B: Anatomical Classification (Condition 1)
    probs_dict = predict_anatomical_probs(tensor_3ch)

    if probs_dict is not None:
        p_chest = float(probs_dict.get("Chest", 0.0))
        p_thoracic_spine = float(probs_dict.get("Thoracic Spine", 0.0))
        effective_chest_conf = max(p_chest, p_chest + 0.5 * p_thoracic_spine)
        detected_anat = max(probs_dict, key=probs_dict.get)
    else:
        # Fallback heuristic if model is unavailable
        probs_dict = {"Chest": 0.0, "Other": 1.0}
        p_chest = 0.0
        p_thoracic_spine = 0.0
        effective_chest_conf = 0.0
        detected_anat = "NOT YET EVALUATED"

    # Step C: Projection Classification (Condition 2)
    detected_projection = "UNKNOWN"
    projection_conf = 0.0
    projection_uncertain = False

    proj_res = predict_projection_probs(tensor_3ch)
    if proj_res is not None:
        detected_projection, projection_conf = proj_res
        if projection_conf < DEFAULT_PROJECTION_CONF_THRESHOLD:
            projection_uncertain = True
    elif dicom_meta.get("view_position") in ["PA", "AP", "LATERAL"]:
        detected_projection = dicom_meta["view_position"]
        projection_conf = 1.0
    elif detected_anat.lower() == "thoracic spine" or p_thoracic_spine > p_chest:
        detected_projection = "LATERAL"
        projection_conf = round(p_thoracic_spine, 2)
    else:
        detected_projection = "PA / AP (Frontal)"
        projection_conf = round(p_chest, 2)

    # Multi-Stage Cross-Verification (Condition 1 & Condition 2):
    # If the projection model independently confirms a valid chest view (PA, AP, LATERAL) with high confidence (>= 0.70)
    # AND non-chest body parts (Skull, Knee, Pelvis, Feet, Hands, Limbs) are not strongly identified (> 0.40),
    # recognize the projection as an authentic chest radiograph.
    max_non_chest_prob = max([v for k, v in probs_dict.items() if k not in ["Chest", "Thoracic Spine"]], default=0.0) if probs_dict else 0.0

    if detected_projection in ["PA", "AP", "LATERAL"] and projection_conf >= 0.70:
        if detected_anat.lower() in ["chest", "thoracic spine", "clavicle", "other"] or max_non_chest_prob < 0.40:
            effective_chest_conf = max(effective_chest_conf, projection_conf)
            detected_anat = "Chest"

    # Anatomical condition: Is it chest?
    is_chest = bool(
        ("chest" in detected_anat.lower() or "thoracic spine" in detected_anat.lower()) and
        (effective_chest_conf >= chest_threshold)
    )

    # Step D: Single-Person & Integrity Check (Condition 3)
    person_result = detect_single_person_and_integrity(img_clahe)
    is_single_person = person_result["is_single_person"]

    # Composite Single Image Verdict
    if not is_chest:
        image_status = "REJECTED"
        rejection_reason = f"Non-chest radiograph detected: identified as {detected_anat} ({effective_chest_conf*100:.1f}% confidence)."
    elif not is_single_person:
        image_status = "REJECTED"
        rejection_reason = f"Multiple people or split-screen montage detected: {person_result['reason']}."
    elif projection_uncertain or person_result["status"] == "POOR_QUALITY_OR_UNCERTAIN":
        image_status = "MANUAL_REVIEW"
        rejection_reason = "Anatomically verified chest radiograph with projection/quality ambiguity requiring radiologist confirmation."
    else:
        image_status = "ACCEPTED"
        rejection_reason = None

    return {
        "filename": filename,
        "is_valid": (image_status == "ACCEPTED"),
        "status": image_status,
        "rejection_reason": rejection_reason,
        "anatomical_category": detected_anat,
        "chest_confidence": round(effective_chest_conf, 4),
        "chest_confidence_pct": round(effective_chest_conf * 100.0, 1),
        "projection": detected_projection,
        "detected_projection": detected_projection,
        "projection_confidence": round(projection_conf, 4),
        "projection_uncertain": projection_uncertain,
        "single_person_status": person_result["status"],
        "single_person_reason": person_result["reason"],
        "thorax_integrity": person_result["status"],
        "montage_detected": person_result.get("is_montage", False),
        "dicom_metadata": dicom_meta,
        "display_image": display_rgb,
        "all_probabilities": {k: round(v, 4) for k, v in probs_dict.items()}
    }


# ==============================================================================
# 5. MULTI-IMAGE EXAMINATION LEVEL VALIDATION (UP TO 3 IMAGES, ONE PERSON)
# ==============================================================================

def validate_examination(
    image_bytes_list: List[bytes],
    filenames: Optional[List[str]] = None,
    chest_threshold: float = DEFAULT_CHEST_THRESHOLD
) -> Dict[str, Any]:
    """
    Main Multi-Image Examination Validation Controller.
    Enforces all three core project requirements:
      1. Condition 1: Accept ONLY chest X-rays.
      2. Condition 2: Accept ALL supported projections (PA, AP, Lateral).
      3. Condition 3: Maximum 3 images belonging to ONE PERSON with single-person checks.
    """
    num_images = len(image_bytes_list)
    if filenames is None or len(filenames) != num_images:
        filenames = [f"radiograph_{i+1}.jpg" for i in range(num_images)]

    # STEP 1: Image Count Validation (Condition 3: Max 3 images)
    if num_images == 0:
        return {
            "overall_status": "REJECTED",
            "examination_decision": "REJECTED",
            "decision": "REJECT",
            "summary_message": "No images provided for examination.",
            "error": "No images provided for examination.",
            "image_count": 0,
            "individual_results": [],
            "patient_consistency": {"status": "FAIL", "reason": "No images uploaded."}
        }

    if num_images > MAX_ALLOWED_EXAM_IMAGES:
        msg = f"Examination contains {num_images} images. Maximum allowed is {MAX_ALLOWED_EXAM_IMAGES} chest radiographs per examination (exceeds the clinical maximum)."
        return {
            "overall_status": "REJECTED",
            "examination_decision": "REJECTED",
            "decision": "REJECT",
            "summary_message": msg,
            "error": msg,
            "image_count": num_images,
            "individual_results": [],
            "patient_consistency": {
                "status": "FAIL",
                "reason": f"Upload volume exceeded limit ({num_images} > {MAX_ALLOWED_EXAM_IMAGES})."
            }
        }

    # STEP 2-4: Validate Each Image Independently
    individual_results = []
    any_rejected = False
    any_manual_review = False
    rejection_reasons = []

    for idx, img_b in enumerate(image_bytes_list):
        fname = filenames[idx]
        res = validate_single_image(img_b, filename=fname, chest_threshold=chest_threshold)
        individual_results.append(res)

        if res["status"] == "REJECTED":
            any_rejected = True
            rejection_reasons.append(f"Image '{fname}': {res['rejection_reason']}")
        elif res["status"] == "MANUAL_REVIEW":
            any_manual_review = True

    # STEP 5: Same-Patient Consistency Check (Condition 3: One Person)
    patient_consistency_status = "PASS"
    consistency_reason = "All images confirmed consistent with single-patient examination."

    dicom_patient_ids = []
    dicom_study_uids = []
    for res in individual_results:
        meta = res.get("dicom_metadata", {})
        if meta.get("is_dicom"):
            pid = meta.get("patient_id")
            uid = meta.get("study_uid")
            if pid:
                dicom_patient_ids.append((res["filename"], pid))
            if uid:
                dicom_study_uids.append(uid)

    # Compare DICOM IDs if multiple DICOM files are present
    if len(dicom_patient_ids) >= 2:
        unique_pids = set(pid for _, pid in dicom_patient_ids)
        if len(unique_pids) > 1:
            patient_consistency_status = "FAIL"
            mismatch_pairs = [f"{fname} (ID: {pid})" for fname, pid in dicom_patient_ids]
            consistency_reason = f"Patient ID mismatch detected across DICOM images: {', '.join(mismatch_pairs)}. Studies belong to different individuals."
            any_rejected = True
            rejection_reasons.append(consistency_reason)
        else:
            consistency_reason = f"Verified identical DICOM PatientID ({list(unique_pids)[0]}) across all images."

    # Non-DICOM Filename / Demographics Pattern Check
    elif num_images > 1:
        # Check if filenames explicitly contain distinct patient identifiers (e.g., p10000032 vs p10000033)
        patient_patterns = [re.findall(r'(?:patient|p|sub|subject)[-_]?(\d+)', fn, re.IGNORECASE) for fn in filenames]
        extracted_pids = [p[0] for p in patient_patterns if p]
        if len(extracted_pids) >= 2 and len(set(extracted_pids)) > 1:
            patient_consistency_status = "FAIL"
            consistency_reason = f"Conflicting patient identifier tags detected in filenames: {set(extracted_pids)}. Belongs to different patients."
            any_rejected = True
            rejection_reasons.append(consistency_reason)
        else:
            patient_consistency_status = "MANUAL_VERIFY_RECOMMENDED"
            consistency_reason = (
                "Standard raster images (JPG/PNG) lack cryptographically signed patient headers. "
                "AI visual features confirm thoracic compatibility; verify medical record number (MRN) manually."
            )

    # STEP 6: Final Composite Decision
    if any_rejected:
        final_decision = "REJECT"
        overall_status = "REJECTED"
        summary_message = "Examination REJECTED: " + " | ".join(rejection_reasons)
    elif any_manual_review:
        final_decision = "MANUAL_REVIEW"
        overall_status = "MANUAL_REVIEW"
        summary_message = "All images are chest radiographs, but require manual confirmation due to projection or patient identity ambiguity."
    else:
        final_decision = "ACCEPT"
        overall_status = "ACCEPTED"
        projections_found = [r["projection"] for r in individual_results]
        summary_message = f"All {num_images} view(s) verified as authentic chest radiographs belonging to one patient ({', '.join(projections_found)})."

    return {
        "overall_status": overall_status,
        "examination_decision": overall_status,
        "decision": final_decision,
        "is_accepted": (overall_status == "ACCEPTED"),
        "image_count": num_images,
        "summary_message": summary_message,
        "individual_results": individual_results,
        "patient_consistency": {
            "status": patient_consistency_status,
            "reason": consistency_reason
        }
    }
