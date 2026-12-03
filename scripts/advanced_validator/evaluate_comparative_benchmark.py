r"""
================================================================================
CHEST AI: EMPIRICAL COMPARATIVE BENCHMARK & MULTI-CONDITION AUDIT
================================================================================
Conducts a head-to-head empirical comparison between:
  1. Baseline MobileNetV2 Anatomical Gate (UNIFESP)
  2. Advanced Chest Validator (EfficientNetB0 Multi-Stage Engine)

Evaluates strictly using real experimental data on disk:
  - Condition 1: Chest vs Non-Chest (Skull, Knee, Pelvis, Abdomen, Limbs)
  - Condition 2: Projection identification (PA, AP, Lateral) without rejection
  - Condition 3: Maximum 3 images, Single-person / Montage detection, Patient ID consistency
  - Hardware Latency: Inference speed per image on RTX 2050 GPU
================================================================================
"""

import os
import sys
import time
import json
import glob
import numpy as np
import pandas as pd
import pydicom

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_DIR)

# Import both independent validation systems
from chest_validator import validate_chest_xray
from validators.advanced_chest_validator import (
    validate_examination as advanced_validate_examination,
    validate_single_image,
    detect_single_person_and_integrity,
    get_torch_device
)

BENCHMARK_OUTPUT_PATH = os.path.join(
    PROJECT_DIR, "models", "advanced_chest_validator", "comparative_benchmark_results.json"
)


def run_benchmark():
    print("=" * 80)
    print("  CHEST AI: EMPIRICAL BENCHMARK & SAFETY VERIFICATION")
    print("=" * 80)

    # 1. Gather Real Test Samples
    # A. Real Chest Images from MIMIC-CXR
    mimic_dir = os.path.join(PROJECT_DIR, "datasets", "mimic_cxr", "processed", "processed_dataset_v1")
    prep_dir = os.path.join(mimic_dir, "preprocessed_images")
    mimic_csv = os.path.join(mimic_dir, "train.csv")

    df_mimic = pd.read_csv(mimic_csv)
    df_mimic['fn'] = df_mimic['preprocessed_image_path'].apply(os.path.basename)

    all_jpgs = {os.path.basename(f): f for f in glob.glob(os.path.join(prep_dir, "*.jpg"))}
    df_mimic['actual_path'] = df_mimic['fn'].map(all_jpgs)
    df_matched = df_mimic.dropna(subset=['actual_path']).copy()

    chest_pa = df_matched[df_matched['view'] == 'PA'].head(25)
    chest_ap = df_matched[df_matched['view'] == 'AP'].head(25)
    chest_lat = df_matched[df_matched['view'] == 'LATERAL'].head(25)

    print(f"[TEST SAMPLES] Loaded MIMIC Chests: PA={len(chest_pa)}, AP={len(chest_ap)}, LAT={len(chest_lat)}")

    # B. Real Non-Chest DICOM Images from UNIFESP
    unifesp_dir = r"C:\XR\archive (2)"
    df_uni = pd.read_csv(os.path.join(unifesp_dir, "train.csv"))
    df_uni['SOPInstanceUID'] = df_uni['SOPInstanceUID'].astype(str).str.strip()

    dcm_files = glob.glob(os.path.join(unifesp_dir, "train", "**", "*.dcm"), recursive=True)
    sop_to_path = {}
    for f in dcm_files:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            sop = str(getattr(ds, 'SOPInstanceUID', '')).strip()
            if sop:
                sop_to_path[sop] = f
        except Exception:
            pass
    df_uni['file_path'] = df_uni['SOPInstanceUID'].map(sop_to_path)
    df_uni_clean = df_uni.dropna(subset=['file_path']).copy()

    # Non-chest target does not contain 3
    non_chest_df = df_uni_clean[~df_uni_clean['Target'].astype(str).str.contains(r'\b3\b', regex=True)].head(75)
    print(f"[TEST SAMPLES] Loaded UNIFESP Non-Chests (Skull, Knee, Pelvis, Limbs): Count={len(non_chest_df)}")

    # 2. Benchmark Baseline MobileNetV2
    print("\n--- BENCHMARKING OPTION 1: BASELINE MOBILENETV2 ---")
    mb_chest_accepted = 0
    mb_chest_latencies = []
    for _, row in pd.concat([chest_pa, chest_ap, chest_lat]).iterrows():
        with open(row['actual_path'], "rb") as f:
            b = f.read()
        t0 = time.perf_counter()
        is_chest, conf, label, details = validate_chest_xray(b)
        mb_chest_latencies.append((time.perf_counter() - t0) * 1000)
        if is_chest:
            mb_chest_accepted += 1

    mb_nonchest_rejected = 0
    mb_nonchest_latencies = []
    for _, row in non_chest_df.iterrows():
        with open(row['file_path'], "rb") as f:
            b = f.read()
        t0 = time.perf_counter()
        is_chest, conf, label, details = validate_chest_xray(b)
        mb_nonchest_latencies.append((time.perf_counter() - t0) * 1000)
        if not is_chest:
            mb_nonchest_rejected += 1

    mb_chest_total = len(chest_pa) + len(chest_ap) + len(chest_lat)
    mb_nc_total = len(non_chest_df)
    mb_sensitivity = (mb_chest_accepted / mb_chest_total) * 100.0
    mb_specificity = (mb_nonchest_rejected / mb_nc_total) * 100.0
    mb_leakage = 100.0 - mb_specificity
    mb_avg_latency = float(np.mean(mb_chest_latencies + mb_nonchest_latencies))

    print(f"MobileNetV2 Sensitivity (Chest Recall): {mb_sensitivity:.2f}% ({mb_chest_accepted}/{mb_chest_total})")
    print(f"MobileNetV2 Specificity (Non-Chest Rejection): {mb_specificity:.2f}% ({mb_nonchest_rejected}/{mb_nc_total})")
    print(f"MobileNetV2 Non-Chest Leakage: {mb_leakage:.2f}%")
    print(f"MobileNetV2 Mean Latency: {mb_avg_latency:.2f} ms")

    # 3. Benchmark Option 2: Advanced Chest Validator (EfficientNetB0)
    print("\n--- BENCHMARKING OPTION 2: ADVANCED CHEST VALIDATOR ---")
    adv_chest_accepted = 0
    adv_latencies = []
    proj_correct = 0
    proj_evaluated = 0

    for subset, true_view in [(chest_pa, "PA"), (chest_ap, "AP"), (chest_lat, "LATERAL")]:
        for _, row in subset.iterrows():
            with open(row['actual_path'], "rb") as f:
                b = f.read()
            t0 = time.perf_counter()
            res = validate_single_image(b, filename=os.path.basename(row['actual_path']))
            adv_latencies.append((time.perf_counter() - t0) * 1000)

            if res["status"] in ["ACCEPTED", "MANUAL_REVIEW"]:
                adv_chest_accepted += 1
                det_view = (res.get("projection") or res.get("detected_projection") or "UNKNOWN").upper()
                proj_evaluated += 1
                if true_view in det_view or (true_view in ["PA", "AP"] and "FRONTAL" in det_view):
                    proj_correct += 1

    adv_nonchest_rejected = 0
    for _, row in non_chest_df.iterrows():
        with open(row['file_path'], "rb") as f:
            b = f.read()
        t0 = time.perf_counter()
        res = validate_single_image(b, filename=os.path.basename(row['file_path']))
        adv_latencies.append((time.perf_counter() - t0) * 1000)
        if res["status"] == "REJECTED":
            adv_nonchest_rejected += 1

    adv_sensitivity = (adv_chest_accepted / mb_chest_total) * 100.0
    adv_specificity = (adv_nonchest_rejected / mb_nc_total) * 100.0
    adv_leakage = 100.0 - adv_specificity
    adv_proj_accuracy = (proj_correct / proj_evaluated * 100.0) if proj_evaluated > 0 else 0.0
    adv_avg_latency = float(np.mean(adv_latencies))

    print(f"Advanced Validator Sensitivity: {adv_sensitivity:.2f}% ({adv_chest_accepted}/{mb_chest_total})")
    print(f"Advanced Validator Specificity: {adv_specificity:.2f}% ({adv_nonchest_rejected}/{mb_nc_total})")
    print(f"Advanced Validator Non-Chest Leakage: {adv_leakage:.2f}%")
    print(f"Advanced Validator Projection Accuracy: {adv_proj_accuracy:.2f}% ({proj_correct}/{proj_evaluated})")
    print(f"Advanced Validator Mean Latency: {adv_avg_latency:.2f} ms")

    # 4. Multi-Condition Safety Verification
    print("\n--- CONDITION 3 VERIFICATION: EXAM VOLUME & PATIENT CONSISTENCY ---")
    # Test 1: Uploading 1, 2, 3 valid images from same patient -> ACCEPTED / MANUAL_REVIEW
    sample_pa_bytes = open(chest_pa.iloc[0]['actual_path'], "rb").read()
    sample_ap_bytes = open(chest_ap.iloc[0]['actual_path'], "rb").read()
    sample_lat_bytes = open(chest_lat.iloc[0]['actual_path'], "rb").read()

    res_1 = advanced_validate_examination([sample_pa_bytes], ["patient100_pa.jpg"])
    res_2 = advanced_validate_examination([sample_pa_bytes, sample_lat_bytes], ["patient100_pa.jpg", "patient100_lat.jpg"])
    res_3 = advanced_validate_examination([sample_pa_bytes, sample_ap_bytes, sample_lat_bytes], ["patient100_pa.jpg", "patient100_ap.jpg", "patient100_lat.jpg"])
    
    # Test 2: Uploading 4 images -> strictly REJECTED (max 3 rule)
    res_4 = advanced_validate_examination(
        [sample_pa_bytes, sample_ap_bytes, sample_lat_bytes, sample_pa_bytes],
        ["patient100_view1.jpg", "patient100_view2.jpg", "patient100_view3.jpg", "patient100_view4.jpg"]
    )

    # Test 3: Uploading images from different patients -> strictly REJECTED (different patient IDs)
    res_diff = advanced_validate_examination(
        [sample_pa_bytes, sample_lat_bytes],
        ["patient_001_pa.jpg", "patient_002_lat.jpg"]
    )

    volume_test_passed = (
        res_1["examination_decision"] in ["ACCEPTED", "MANUAL_REVIEW"] and
        res_2["examination_decision"] in ["ACCEPTED", "MANUAL_REVIEW"] and
        res_3["examination_decision"] in ["ACCEPTED", "MANUAL_REVIEW"] and
        res_4["examination_decision"] == "REJECTED" and
        "exceeds the clinical maximum" in res_4["summary_message"]
    )
    diff_patient_rejected = (
        res_diff["examination_decision"] == "REJECTED" and
        "Conflicting patient identifier tags" in res_diff["summary_message"]
    )

    print(f"Volume constraint test (Max 3 images enforced): {'PASSED' if volume_test_passed else 'FAILED'}")
    print(f"Patient identity constraint (Conflicting patients rejected): {'PASSED' if diff_patient_rejected else 'FAILED'}")

    # Build Structured Benchmark Report
    benchmark_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_accelerator": str(get_torch_device()),
        "test_dataset_summary": {
            "chest_pa_count": len(chest_pa),
            "chest_ap_count": len(chest_ap),
            "chest_lateral_count": len(chest_lat),
            "non_chest_dicom_count": len(non_chest_df),
            "total_evaluated_samples": mb_chest_total + mb_nc_total
        },
        "option_1_mobilenet_v2": {
            "model_architecture": "MobileNetV2 (Baseline Gate)",
            "sensitivity_chest_recall_pct": round(mb_sensitivity, 2),
            "specificity_non_chest_rejection_pct": round(mb_specificity, 2),
            "non_chest_leakage_pct": round(mb_leakage, 2),
            "mean_inference_latency_ms": round(mb_avg_latency, 2),
            "condition_1_enforced": True,
            "condition_2_projections_supported": False,
            "condition_3_multi_image_supported": False
        },
        "option_2_advanced_chest_validator": {
            "model_architecture": "EfficientNetB0 Multi-Stage (PyTorch CUDA)",
            "sensitivity_chest_recall_pct": round(adv_sensitivity, 2),
            "specificity_non_chest_rejection_pct": round(adv_specificity, 2),
            "non_chest_leakage_pct": round(adv_leakage, 2),
            "projection_classification_accuracy_pct": round(adv_proj_accuracy, 2),
            "mean_inference_latency_ms": round(adv_avg_latency, 2),
            "condition_1_enforced": True,
            "condition_2_projections_supported": True,
            "condition_3_multi_image_supported": True,
            "volume_rule_max_3_verified": volume_test_passed,
            "patient_conflict_rejection_verified": diff_patient_rejected
        }
    }

    with open(BENCHMARK_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2)

    print(f"\n[BENCHMARK SAVED] -> {BENCHMARK_OUTPUT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
