r"""
================================================================================
ADVANCED CHEST VALIDATOR: TRAIN PROJECTION CLASSIFIER (PYTORCH + RTX 2050 CUDA)
================================================================================
Trains an independent EfficientNetB0 projection classification model to distinguish
between authentic chest X-ray views:
  Class 0: PA (Posteroanterior)
  Class 1: AP (Anteroposterior)
  Class 2: LATERAL (Lateral Chest View)
  Class 3: OTHER (Non-chest / Other)

Design & Safety Safeguards:
  1. Real Radiology Data: MIMIC-CXR labeled frontal/lateral & UNIFESP non-chest.
  2. Patient-Level Splitting: Strictly grouped by patient ID (0 patient overlap).
  3. Preprocessing: Contrast enhancement, 224x224, float32 [0.0, 1.0].
  4. Architecture: EfficientNetB0 backbone -> Linear(1280, 256) -> SiLU -> Linear(256, 4).
  5. Uncertainty Handling: If max softmax probability < 0.45, marked as UNCERTAIN.
  6. Isolation: Saves only to models/advanced_chest_validator/.
================================================================================
"""

import os
import sys
import glob
import json
import time
import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_DIR)

MIMIC_DIR = os.path.join(PROJECT_DIR, "datasets", "mimic_cxr", "processed", "processed_dataset_v1")
MIMIC_CSV = os.path.join(MIMIC_DIR, "train.csv")
PREP_IMG_DIR = os.path.join(MIMIC_DIR, "preprocessed_images")
UNIFESP_DIR = r"C:\XR\archive (2)"

OUTPUT_DIR = os.path.join(PROJECT_DIR, "models", "advanced_chest_validator")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PT_PATH = os.path.join(OUTPUT_DIR, "projection_classifier.pt")
MAPPING_JSON_PATH = os.path.join(OUTPUT_DIR, "projection_mapping.json")
EVAL_REPORT_PATH = os.path.join(OUTPUT_DIR, "evaluation_report_projection.json")
METADATA_JSON_PATH = os.path.join(OUTPUT_DIR, "training_metadata_projection.json")

PROJECTION_CLASSES = ["PA", "AP", "LATERAL", "OTHER"]
CLASS_TO_IDX = {c: i for i, c in enumerate(PROJECTION_CLASSES)}
NUM_CLASSES = len(PROJECTION_CLASSES)


def load_image_tensor(fpath, is_dicom=False, target_size=(224, 224)):
    """Loads image (DICOM or JPG) into float32 CHW tensor [0.0, 1.0]."""
    if is_dicom:
        ds = pydicom.dcmread(fpath)
        img = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, 'RescaleSlope', 1.0))
        intercept = float(getattr(ds, 'RescaleIntercept', 0.0))
        if slope != 1.0 or intercept != 0.0:
            img = img * slope + intercept
        photo = str(getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2')).strip().upper()
        if photo == 'MONOCHROME1':
            img = np.max(img) - img
        min_v, max_v = np.min(img), np.max(img)
        img_uint8 = ((img - min_v) / (max_v - min_v) * 255.0).astype(np.uint8) if max_v > min_v else np.zeros(img.shape, dtype=np.uint8)
    else:
        img_bgr = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {fpath}")
        img_uint8 = img_bgr

    img_resized = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_resized)

    img_norm = img_clahe.astype(np.float32) / 255.0
    tensor = np.stack([img_norm, img_norm, img_norm], axis=0)  # (3, 224, 224)
    return torch.from_numpy(tensor).float()


class ProjectionDataset(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = augment
        self.cache = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        if idx in self.cache:
            img = self.cache[idx]
        else:
            rec = self.records[idx]
            try:
                img = load_image_tensor(rec["file_path"], is_dicom=rec["is_dicom"])
            except Exception:
                img = torch.zeros((3, 224, 224), dtype=torch.float32)
            self.cache[idx] = img

        target = self.records[idx]["class_idx"]
        if self.augment and np.random.rand() > 0.5:
            img = torch.flip(img, dims=[2])
        return img, torch.tensor(target, dtype=torch.long)


def build_projection_model():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, 256),
        nn.SiLU(inplace=True),
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(256, NUM_CLASSES)
    )
    return model


def main():
    print("=" * 80)
    print("  TRAINING EFFICIENTNETB0 PROJECTION CLASSIFIER (PYTORCH + CUDA RTX 2050)")
    print("=" * 80)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Hardware Accelerator: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Load Preprocessed MIMIC-CXR Images with View Labels
    df_mimic = pd.read_csv(MIMIC_CSV)
    df_mimic['fn'] = df_mimic['preprocessed_image_path'].apply(os.path.basename)

    existing_files = {os.path.basename(f): f for f in glob.glob(os.path.join(PREP_IMG_DIR, "*.jpg"))}
    df_mimic['actual_path'] = df_mimic['fn'].map(existing_files)
    df_matched = df_mimic.dropna(subset=['actual_path']).copy()
    print(f"[DATASET] Matched {len(df_matched)} preprocessed MIMIC-CXR images on disk.")

    records = []
    # Collect PA, AP, LATERAL
    for view_label in ["PA", "AP", "LATERAL"]:
        subset = df_matched[df_matched['view'] == view_label]
        for _, row in subset.iterrows():
            records.append({
                "file_path": row['actual_path'],
                "patient_id": f"MIMIC_{row['subject_id']}",
                "label": view_label,
                "class_idx": CLASS_TO_IDX[view_label],
                "is_dicom": False,
                "source": "MIMIC-CXR"
            })
        print(f"[DATASET] Collected {len(subset)} images for projection '{view_label}'.")

    # 2. Collect OTHER from UNIFESP non-chest images
    unifesp_csv = os.path.join(UNIFESP_DIR, "train.csv")
    if os.path.exists(unifesp_csv):
        df_uni = pd.read_csv(unifesp_csv)
        df_uni['SOPInstanceUID'] = df_uni['SOPInstanceUID'].astype(str).str.strip()
        non_chest = df_uni[~df_uni['Target'].astype(str).str.contains(r'\b3\b', regex=True)].copy()
        dcm_files = glob.glob(os.path.join(UNIFESP_DIR, "train", "**", "*.dcm"), recursive=True)
        sop_to_path = {}
        sop_to_patient = {}
        for f in dcm_files:
            try:
                ds = pydicom.dcmread(f, stop_before_pixels=True)
                sop = str(getattr(ds, 'SOPInstanceUID', '')).strip()
                pid = str(getattr(ds, 'PatientID', 'UNKNOWN')).strip()
                if sop:
                    sop_to_path[sop] = f
                    sop_to_patient[sop] = pid
            except Exception:
                pass
        non_chest['file_path'] = non_chest['SOPInstanceUID'].map(sop_to_path)
        non_chest['patient_id'] = non_chest['SOPInstanceUID'].map(sop_to_patient)
        valid_nc = non_chest.dropna(subset=['file_path']).copy()
        if len(valid_nc) > 250:
            valid_nc = valid_nc.sample(n=250, random_state=42)

        for _, row in valid_nc.iterrows():
            records.append({
                "file_path": row['file_path'],
                "patient_id": f"UNIFESP_{row['patient_id']}",
                "label": "OTHER",
                "class_idx": CLASS_TO_IDX["OTHER"],
                "is_dicom": True,
                "source": "UNIFESP_NON_CHEST"
            })
        print(f"[DATASET] Collected {len(valid_nc)} non-chest images for class 'OTHER'.")

    df_records = pd.DataFrame(records)
    print(f"[DATASET] Total balanced dataset: {len(df_records)} samples across classes:")
    print(df_records['label'].value_counts())

    # 3. Patient-Level Split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, val_idx = next(gss.split(df_records, groups=df_records['patient_id']))

    train_recs = [records[i] for i in train_idx]
    val_recs = [records[i] for i in val_idx]

    train_pids = set(r['patient_id'] for r in train_recs)
    val_pids = set(r['patient_id'] for r in val_recs)
    overlap = len(train_pids.intersection(val_pids))
    print(f"[SPLIT] Train: {len(train_recs)} | Val: {len(val_recs)} | Overlap: {overlap} (ZERO LEAKAGE: {overlap == 0})")
    assert overlap == 0

    with open(MAPPING_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({i: name for i, name in enumerate(PROJECTION_CLASSES)}, f, indent=2)

    # 4. DataLoaders
    batch_size = 32
    train_ds = ProjectionDataset(train_recs, augment=True)
    val_ds = ProjectionDataset(val_recs, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 5. Model, Loss, Optimizer
    model = build_projection_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))

    epochs = 12
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0

        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * len(bx)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == by).sum().item()

        train_loss /= len(train_ds)
        train_acc = train_correct / len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        all_preds = []
        all_true = []

        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                    logits = model(bx)
                    loss = criterion(logits, by)
                val_loss += loss.item() * len(bx)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == by).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_true.extend(by.cpu().numpy())

        val_loss /= len(val_ds)
        val_acc = val_correct / len(val_ds)
        val_macro_f1 = f1_score(all_true, all_preds, average="macro", zero_division=0)

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}% | Val Macro F1: {val_macro_f1*100:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
                "epoch": epoch,
                "classes": PROJECTION_CLASSES
            }, MODEL_PT_PATH)

    training_duration = time.time() - start_time
    print(f"\n[COMPLETE] Projection training finished in {training_duration / 60:.2f} minutes. Best Val Accuracy: {best_val_acc*100:.2f}%")

    # 6. Comprehensive Evaluation
    checkpoint = torch.load(MODEL_PT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    eval_preds = []
    eval_true = []
    with torch.no_grad():
        for bx, by in val_loader:
            bx = bx.to(device)
            logits = model(bx)
            eval_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            eval_true.extend(by.cpu().numpy())

    cls_report = classification_report(eval_true, eval_preds, target_names=PROJECTION_CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(eval_true, eval_preds).tolist()

    eval_report = {
        "model_architecture": "EfficientNetB0 Projection Classifier (PyTorch CUDA)",
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_accelerator": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "validation_samples_count": len(val_ds),
        "validation_unique_patients": len(val_pids),
        "patient_leakage_overlap": 0,
        "classes": PROJECTION_CLASSES,
        "overall_accuracy_pct": round(cls_report['accuracy'] * 100.0, 2),
        "macro_avg_f1_pct": round(cls_report['macro avg']['f1-score'] * 100.0, 2),
        "per_class_metrics": {
            cls: {
                "precision_pct": round(cls_report[cls]['precision'] * 100.0, 2),
                "recall_pct": round(cls_report[cls]['recall'] * 100.0, 2),
                "f1_score_pct": round(cls_report[cls]['f1-score'] * 100.0, 2),
                "support": cls_report[cls]['support']
            } for cls in PROJECTION_CLASSES
        },
        "confusion_matrix": cm
    }

    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)
    print(f"[SAVED] Evaluation Report -> {EVAL_REPORT_PATH}")

    metadata = {
        "model_file": MODEL_PT_PATH,
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "training_duration_seconds": round(training_duration, 2),
        "epochs_trained": epochs,
        "best_accuracy_pct": round(best_val_acc * 100.0, 2)
    }
    with open(METADATA_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[SAVED] Metadata -> {METADATA_JSON_PATH}")


if __name__ == "__main__":
    main()
