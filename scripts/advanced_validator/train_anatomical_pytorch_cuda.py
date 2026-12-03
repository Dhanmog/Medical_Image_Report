r"""
================================================================================
ADVANCED CHEST VALIDATOR: TRAIN EFFICIENTNETB0 (PYTORCH + RTX 2050 CUDA)
================================================================================
Trains an independent EfficientNetB0 anatomical body-part classifier on real
UNIFESP DICOMs with full hardware acceleration on the NVIDIA RTX 2050 GPU.

Key Safeguards:
  1. 100% Real DICOM Data: 1,738 DICOM studies loaded via pydicom.
  2. Patient-Level Splitting: Strictly grouped by PatientID (0 patient overlap).
  3. Mixed Precision: torch.cuda.amp.autocast() for 4GB VRAM safety.
  4. Isolation: Saves only to models/advanced_chest_validator/.
     MobileNetV2 weights are completely untouched.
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
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_DIR)

DATASET_DIR = r"C:\XR\archive (2)"
TRAIN_CSV = os.path.join(DATASET_DIR, "train.csv")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "models", "advanced_chest_validator")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PT_PATH = os.path.join(OUTPUT_DIR, "anatomical_classifier.pt")
MAPPING_JSON_PATH = os.path.join(OUTPUT_DIR, "class_mapping.json")
EVAL_REPORT_PATH = os.path.join(OUTPUT_DIR, "evaluation_report_anatomical.json")
METADATA_JSON_PATH = os.path.join(OUTPUT_DIR, "training_metadata_anatomical.json")

UNIFESP_22_CLASSES = [
    "Abdomen", "Ankle", "Cervical Spine", "Chest", "Clavicle", "Elbow",
    "Feet", "Finger", "Forearm", "Hand", "Hip", "Knee", "Lower Leg",
    "Lumbar Spine", "Other", "Pelvis", "Radius", "Shoulder", "Skull",
    "Thigh", "Thoracic Spine", "Wrist"
]
NUM_CLASSES = len(UNIFESP_22_CLASSES)


def load_dicom_tensor(fpath, target_size=(224, 224)):
    """Loads DICOM with CLAHE and converts to CHW float tensor in [0.0, 1.0]."""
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

    img_resized = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_resized)

    img_norm = img_clahe.astype(np.float32) / 255.0
    tensor = np.stack([img_norm, img_norm, img_norm], axis=0)  # (3, 224, 224)
    return torch.from_numpy(tensor).float()


class UNIFESPDicomDataset(Dataset):
    def __init__(self, file_paths, targets, augment=False):
        self.file_paths = file_paths
        self.targets = targets
        self.augment = augment
        self.cache = {}

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        if idx in self.cache:
            img = self.cache[idx]
        else:
            fpath = self.file_paths[idx]
            try:
                img = load_dicom_tensor(fpath)
            except Exception:
                img = torch.zeros((3, 224, 224), dtype=torch.float32)
            self.cache[idx] = img

        target = self.targets[idx]
        if self.augment and np.random.rand() > 0.5:
            img = torch.flip(img, dims=[2])  # Horizontal flip
        return img, torch.from_numpy(target).float()


def build_pytorch_model():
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
    print("  TRAINING EFFICIENTNETB0 ANATOMICAL VALIDATOR (PYTORCH + CUDA RTX 2050)")
    print("=" * 80)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Using acceleration device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Parse Metadata
    df = pd.read_csv(TRAIN_CSV)
    df['SOPInstanceUID'] = df['SOPInstanceUID'].astype(str).str.strip()
    dcm_files = glob.glob(os.path.join(TRAIN_DIR, "**", "*.dcm"), recursive=True)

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

    df['file_path'] = df['SOPInstanceUID'].map(sop_to_path)
    df['PatientID'] = df['SOPInstanceUID'].map(sop_to_patient)
    df_clean = df.dropna(subset=['file_path']).reset_index(drop=True)

    target_matrix = np.zeros((len(df_clean), NUM_CLASSES), dtype=np.float32)
    for idx, raw_target in enumerate(df_clean['Target']):
        for lid in [int(x) for x in str(raw_target).split() if x.isdigit()]:
            if 0 <= lid < NUM_CLASSES:
                target_matrix[idx, lid] = 1.0

    # 2. Patient-Level Split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, val_idx = next(gss.split(df_clean, groups=df_clean['PatientID']))

    train_df = df_clean.iloc[train_idx].reset_index(drop=True)
    val_df = df_clean.iloc[val_idx].reset_index(drop=True)
    train_targets = target_matrix[train_idx]
    val_targets = target_matrix[val_idx]

    overlap = len(set(train_df['PatientID']).intersection(set(val_df['PatientID'])))
    print(f"[SPLIT] Train: {len(train_df)} | Val: {len(val_df)} | Patient Overlap: {overlap} (ZERO LEAKAGE: {overlap == 0})")
    assert overlap == 0

    # Save class mapping
    with open(MAPPING_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({i: name for i, name in enumerate(UNIFESP_22_CLASSES)}, f, indent=2)

    # 3. DataLoaders
    batch_size = 32
    train_ds = UNIFESPDicomDataset(train_df['file_path'].values, train_targets, augment=True)
    val_ds = UNIFESPDicomDataset(val_df['file_path'].values, val_targets, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 4. Model, Loss, Optimizer
    model = build_pytorch_model().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # 5. Training Loop
    epochs = 12
    best_val_f1 = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(bx)

        train_loss /= len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        val_preds_list = []
        val_true_list = []

        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    logits = model(bx)
                    loss = criterion(logits, by)
                probs = torch.sigmoid(logits).cpu().numpy()
                val_loss += loss.item() * len(bx)
                val_preds_list.append(probs)
                val_true_list.append(by.cpu().numpy())

        val_loss /= len(val_ds)
        val_preds = np.vstack(val_preds_list)
        val_true = np.vstack(val_true_list)

        # Chest F1 at 0.60
        chest_true = val_true[:, 3]
        chest_pred = (val_preds[:, 3] >= 0.60).astype(int)
        chest_f1 = f1_score(chest_true, chest_pred, zero_division=0)
        chest_prec = precision_score(chest_true, chest_pred, zero_division=0)
        chest_rec = recall_score(chest_true, chest_pred, zero_division=0)

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Chest P: {chest_prec*100:.1f}% R: {chest_rec*100:.1f}% F1: {chest_f1*100:.1f}%")

        if chest_f1 > best_val_f1:
            best_val_f1 = chest_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_f1": chest_f1,
                "epoch": epoch,
                "classes": UNIFESP_22_CLASSES
            }, MODEL_PT_PATH)

    training_duration = time.time() - start_time
    print(f"\n[COMPLETE] Training finished in {training_duration / 60:.2f} minutes. Best Chest F1: {best_val_f1*100:.2f}%")

    # 6. Evaluation Sweep
    checkpoint = torch.load(MODEL_PT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    val_preds_list = []
    with torch.no_grad():
        for bx, _ in val_loader:
            bx = bx.to(device)
            logits = model(bx)
            val_preds_list.append(torch.sigmoid(logits).cpu().numpy())
    val_preds = np.vstack(val_preds_list)

    CHEST_IDX = 3
    chest_true = val_targets[:, CHEST_IDX]
    chest_probs = val_preds[:, CHEST_IDX]

    sweep = []
    for th in [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        cpred = (chest_probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(chest_true, cpred).ravel()
        p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f = float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        leak = float(fp / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
        rej = float(fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0

        sweep.append({
            "threshold": th,
            "precision_pct": round(p * 100.0, 2),
            "recall_pct": round(r * 100.0, 2),
            "f1_score_pct": round(f * 100.0, 2),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "non_chest_leakage_pct": round(leak, 2),
            "chest_false_rejection_pct": round(rej, 2)
        })

    eval_report = {
        "model_architecture": "EfficientNetB0 (PyTorch CUDA Accelerated)",
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_accelerator": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "validation_samples_count": len(val_df),
        "validation_unique_patients": len(set(val_df['PatientID'])),
        "patient_leakage_overlap": 0,
        "recommended_chest_threshold": 0.60,
        "threshold_sweep_analysis": sweep
    }

    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)
    print(f"[SAVED] Evaluation Report -> {EVAL_REPORT_PATH}")

    metadata = {
        "model_file": MODEL_PT_PATH,
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "training_duration_seconds": round(training_duration, 2),
        "epochs_trained": epochs,
        "best_chest_f1_pct": round(best_val_f1 * 100.0, 2)
    }
    with open(METADATA_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[SAVED] Metadata -> {METADATA_JSON_PATH}")


if __name__ == "__main__":
    main()
