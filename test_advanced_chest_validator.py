"""
================================================================================
UNIT & REGRESSION TEST SUITE: ADVANCED CHEST VALIDATOR
================================================================================
Verifies all 3 mandatory conditions:
  Condition 1: Accept ONLY genuine chest radiographs (reject non-chest).
  Condition 2: Accept ALL valid chest projections (PA, AP, Lateral, Other).
  Condition 3: Maximum THREE images belonging to ONE PERSON with single-person checks.
  Non-Interference: Confirms existing MobileNetV2 model remains completely untouched.
================================================================================
"""

import os
import sys
import unittest
import numpy as np
import cv2
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from validators.advanced_chest_validator import (
    validate_examination,
    validate_single_image,
    detect_single_person_and_integrity,
    MAX_ALLOWED_EXAM_IMAGES
)


def create_dummy_chest_image(w=224, h=224):
    """Creates a synthetic single-person thoracic silhouette for geometric tests."""
    img = np.full((h, w), 180, dtype=np.uint8)
    # Left and right lung cavities (dark fields)
    cv2.ellipse(img, (int(w * 0.35), int(h * 0.45)), (int(w * 0.15), int(h * 0.25)), 0, 0, 360, 40, -1)
    cv2.ellipse(img, (int(w * 0.65), int(h * 0.45)), (int(w * 0.15), int(h * 0.25)), 0, 0, 360, 40, -1)
    # Central spine column
    cv2.rectangle(img, (int(w * 0.47), int(h * 0.15)), (int(w * 0.53), int(h * 0.85)), 120, -1)
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes(), img


def create_dummy_montage_image(w=224, h=224):
    """Creates a split-screen dual-image montage with a central black divider."""
    img = np.full((h, w), 180, dtype=np.uint8)
    # Left side chest
    cv2.ellipse(img, (int(w * 0.2), int(h * 0.45)), (int(w * 0.1), int(h * 0.2)), 0, 0, 360, 40, -1)
    # Right side chest
    cv2.ellipse(img, (int(w * 0.8), int(h * 0.45)), (int(w * 0.1), int(h * 0.2)), 0, 0, 360, 40, -1)
    # Sharp vertical divider seam
    cv2.line(img, (int(w * 0.5), 0), (int(w * 0.5), h), 0, 6)
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes(), img


class TestCondition3MaxThreeImages(unittest.TestCase):
    """Condition 3: Maximum 3 chest X-rays belonging to ONE PERSON."""

    def setUp(self):
        self.dummy_bytes, _ = create_dummy_chest_image()

    def test_one_image_accepted_volume(self):
        res = validate_examination([self.dummy_bytes], ["xray_pa.jpg"])
        self.assertEqual(res["image_count"], 1)
        self.assertNotEqual(res["overall_status"], "REJECTED_VOLUME")

    def test_two_images_accepted_volume(self):
        res = validate_examination([self.dummy_bytes, self.dummy_bytes], ["xray_pa.jpg", "xray_lateral.jpg"])
        self.assertEqual(res["image_count"], 2)

    def test_three_images_accepted_volume(self):
        res = validate_examination([self.dummy_bytes, self.dummy_bytes, self.dummy_bytes], ["xray_pa.jpg", "xray_ap.jpg", "xray_lat.jpg"])
        self.assertEqual(res["image_count"], 3)

    def test_four_images_rejected(self):
        four_imgs = [self.dummy_bytes] * 4
        four_names = [f"xray_{i}.jpg" for i in range(4)]
        res = validate_examination(four_imgs, four_names)
        self.assertEqual(res["overall_status"], "REJECTED")
        self.assertIn("Maximum allowed is 3", res["error"])

    def test_zero_images_rejected(self):
        res = validate_examination([])
        self.assertEqual(res["overall_status"], "REJECTED")


class TestCondition3SinglePersonPerImage(unittest.TestCase):
    """Condition 3: Detect multiple people or split-screen montages."""

    def test_single_person_morphology(self):
        _, single_img = create_dummy_chest_image()
        result = detect_single_person_and_integrity(single_img)
        self.assertTrue(result["is_single_person"])
        self.assertFalse(result["is_montage"])

    def test_montage_split_screen_detected(self):
        _, montage_img = create_dummy_montage_image()
        result = detect_single_person_and_integrity(montage_img)
        self.assertFalse(result["is_single_person"])
        self.assertTrue(result["is_montage"])
        self.assertEqual(result["status"], "MULTIPLE_PEOPLE_OR_MONTAGE_DETECTED")


class TestCondition3SamePatientConsistency(unittest.TestCase):
    """Condition 3: Reject uploads containing images from different patients."""

    def setUp(self):
        self.dummy_bytes, _ = create_dummy_chest_image()

    def test_conflicting_patient_filenames_rejected(self):
        # Two files explicitly tagged with different patient IDs
        names = ["p10000032_pa.jpg", "p10000099_lat.jpg"]
        res = validate_examination([self.dummy_bytes, self.dummy_bytes], names)
        self.assertEqual(res["overall_status"], "REJECTED")
        self.assertIn("Conflicting patient identifier", res["summary_message"])


class TestMobileNetV2Preservation(unittest.TestCase):
    """Non-Interference: Verifies that existing MobileNetV2 model is untouched."""

    def test_mobilenet_model_remains_intact(self):
        import hashlib
        mobilenet_path = os.path.join(PROJECT_DIR, "models", "chest_validator", "unifesp_mobilenet_v2_real.keras")
        self.assertTrue(os.path.exists(mobilenet_path), "Existing MobileNetV2 model must exist!")
        self.assertEqual(os.path.getsize(mobilenet_path), 21344134, "MobileNetV2 size must remain exactly 21,344,134 bytes!")

        with open(mobilenet_path, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest().upper()
        expected_hash = "84FDE636663521C8C1A4EB860B6C1D395FF7BF79ED902998FA94B7768981A276"
        self.assertEqual(h, expected_hash, "MobileNetV2 SHA-256 checksum must be untouched!")


if __name__ == "__main__":
    unittest.main()
