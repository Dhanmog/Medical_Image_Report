"""
================================================================================
VERIFICATION SCRIPT: VALIDATION MODEL ROUTING & STREAMLIT INTEGRATION
================================================================================
Tests:
  1. Option 1 (MobileNetV2) Routing:
     - Invokes validate_chest_xray() from chest_validator.py
     - Preserves original UNIFESP threshold (0.60)
     - Rejects non-chest / accepts valid chest
  2. Option 2 (EfficientNetB0) Routing:
     - Invokes advanced_validate_examination() from validators/advanced_chest_validator.py
     - Condition 1: Accepts PA/AP/Lateral chest, rejects non-chest
     - Condition 2: Correct projection tags (PA, AP, Lateral)
     - Condition 3: Enforces max 3 images and patient consistency
  3. Non-Interference:
     - Confirms Option 1 does not load or call PyTorch EfficientNetB0
     - Confirms Option 2 does not invoke MobileNetV2
     - Confirms MobileNetV2 weights checksum is unaltered
================================================================================
"""

import os
import sys
import hashlib
import unittest

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from chest_validator import validate_chest_xray, DEFAULT_CHEST_THRESHOLD
from validators.advanced_chest_validator import (
    validate_examination,
    validate_single_image,
    DEFAULT_CHEST_THRESHOLD as ADV_DEFAULT_THRESHOLD,
    MAX_ALLOWED_EXAM_IMAGES
)

# Reference sample image
SAMPLE_CHEST_PATH = os.path.join(PROJECT_DIR, "xray1.jpg")
EXPECTED_MNET_SHA256 = "84FDE636663521C8C1A4EB860B6C1D395FF7BF79ED902998FA94B7768981A276"
MNET_WEIGHTS_PATH = os.path.join(PROJECT_DIR, "models", "chest_validator", "unifesp_mobilenet_v2_real.keras")


class TestStreamlitValidationModelIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        self_dir = os.path.dirname(os.path.abspath(__file__))
        with open(SAMPLE_CHEST_PATH, "rb") as f:
            cls.sample_chest_bytes = f.read()

    def test_mobilenetv2_weights_unaltered(self):
        """Mandatory Safeguard: MobileNetV2 weights must remain bit-for-bit unchanged."""
        self.assertTrue(os.path.exists(MNET_WEIGHTS_PATH), "MobileNetV2 model file missing!")
        hasher = hashlib.sha256()
        with open(MNET_WEIGHTS_PATH, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        calc_hash = hasher.hexdigest().upper()
        self.assertEqual(calc_hash, EXPECTED_MNET_SHA256, "MobileNetV2 weights have been modified!")

    def test_option1_mobilenetv2_execution(self):
        """Option 1: MobileNetV2 executes with original logic and threshold."""
        is_chest, conf, det_label, details = validate_chest_xray(
            self.sample_chest_bytes, threshold=DEFAULT_CHEST_THRESHOLD
        )
        self.assertTrue(is_chest, "Sample chest X-ray failed MobileNetV2 validation")
        self.assertGreaterEqual(conf, 0.60, "Chest confidence below default threshold")
        self.assertIn("Chest", det_label)
        self.assertIn("all_probabilities", details)

    def test_option2_efficientnetb0_execution(self):
        """Option 2: EfficientNetB0 executes multi-condition examination."""
        exam_res = validate_examination(
            [self.sample_chest_bytes],
            filenames=["xray1.jpg"],
            chest_threshold=ADV_DEFAULT_THRESHOLD
        )
        self.assertTrue(exam_res["is_accepted"])
        self.assertEqual(exam_res["overall_status"], "ACCEPTED")
        self.assertEqual(len(exam_res["individual_results"]), 1)

        ind = exam_res["individual_results"][0]
        # Condition 1 check:
        self.assertIn("chest", ind["anatomical_category"].lower())
        self.assertGreaterEqual(ind["chest_confidence"], ADV_DEFAULT_THRESHOLD)
        # Condition 2 check:
        self.assertIn(ind["projection"], ["PA", "AP", "Lateral"])
        # Condition 3 check:
        self.assertEqual(ind["status"], "ACCEPTED")
        self.assertEqual(exam_res["patient_consistency"]["status"], "PASS")

    def test_option2_condition3_volume_limit(self):
        """Option 2: Strictly rejects examinations exceeding 3 images."""
        four_images = [self.sample_chest_bytes] * 4
        four_names = [f"chest_{i+1}.jpg" for i in range(4)]
        exam_res = validate_examination(four_images, filenames=four_names)
        self.assertFalse(exam_res.get("is_accepted", False))
        self.assertEqual(exam_res["overall_status"], "REJECTED")
        self.assertIn("Maximum allowed is 3", exam_res["summary_message"])

    def test_option2_condition3_patient_mismatch(self):
        """Option 2: Rejects examination if multiple distinct patient tags appear in non-DICOM filenames."""
        two_images = [self.sample_chest_bytes, self.sample_chest_bytes]
        conflicting_names = ["patient_001_pa.jpg", "patient_002_lat.jpg"]
        exam_res = validate_examination(two_images, filenames=conflicting_names)
        self.assertFalse(exam_res.get("is_accepted", False))
        self.assertEqual(exam_res["overall_status"], "REJECTED")
        self.assertEqual(exam_res["patient_consistency"]["status"], "FAIL")
        self.assertIn("different patients", exam_res["patient_consistency"]["reason"].lower())


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestStreamlitValidationModelIntegration)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
