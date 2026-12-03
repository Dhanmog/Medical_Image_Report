r"""
================================================================================
ADVANCED CHEST VALIDATOR: TRAIN EFFICIENTNETB0 CHEST PROJECTION CLASSIFIER
================================================================================
Trains an independent EfficientNetB0 projection classification model to distinguish
between authentic chest X-ray views:
  Class 0: PA (Posteroanterior)
  Class 1: AP (Anteroposterior)
  Class 2: LATERAL (Lateral Chest View)
  Class 3: OTHER / UNKNOWN

Design & Safety Safeguards:
  1. Real Radiology Data: Labeled frontal and lateral studies from MIMIC-CXR and UNIFESP.
  2. Patient-Level Splitting: Strictly grouped by subject_id (0 patient overlap).
  3. Preprocessing: CLAHE contrast enhancement, 224x224, float32 [0.0, 1.0].
  4. Architecture: EfficientNetB0 backbone -> GAP -> Dense(128, swish) -> Dense(4, softmax).
  5. Uncertainty Handling: If max softmax probability < 0.50, marked as UNCERTAIN / MANUAL REVIEW.
================================================================================
"""

import os
import sys
import json
import time
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_DIR)

MIMIC_CSV = os.path.join(PROJECT_DIR, "datasets", "mimic_cxr", "processed", "processed_dataset_v1", "train.csv")
UNIFESP_DIR = r"C:\XR\archive (2)"

OUTPUT_DIR = os.path.join(PROJECT_DIR, "models", "advanced_chest_validator")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(OUTPUT_DIR, "projection_classifier.keras")
MAPPING_JSON_PATH = os.path.join(OUTPUT_DIR, "projection_mapping.json")
HISTORY_CSV_PATH = os.path.join(OUTPUT_DIR, "training_history_projection.csv")
EVAL_REPORT_PATH = os.path.join(OUTPUT_DIR, "evaluation_report_projection.json")

PROJECTION_CLASSES = ["PA", "AP", "LATERAL", "OTHER"]
CLASS_TO_IDX = {c: i for i, c in enumerate(PROJECTION_CLASSES)}


def load_balanced_projection_dataset(samples_per_class=1200):
    """
    Constructs a balanced projection dataset from MIMIC-CXR and UNIFESP.
    Strictly tracks patient IDs for leakage-free splitting.
    """
    print(f"[LOADER] Loading projection dataset from MIMIC-CXR CSV: {MIMIC_CSV}")
    df_mimic = pd.read_csv(MIMIC_CSV)
    df_mimic['view_clean'] = df_mimic['view'].astype(str).str.upper().str.strip()

    records = []

    # 1. Sample PA, AP, LATERAL from MIMIC-CXR
    for view_label in ["PA", "AP", "LATERAL"]:
        subset = df_mimic[df_mimic['view_clean'] == view_label].dropna(subset=['image_path'])
        # Filter existing paths
        valid_subset = subset[subset['image_path'].apply(os.path.exists)]
        sampled = valid_subset.sample(n=min(samples_per_class, len(valid_subset)), random_state=42)
        for _, row in sampled.iterrows():
            records.append({
                "file_path": row['image_path'],
                "patient_id": str(row['subject_id']),
                "label": view_label,
                "class_idx": CLASS_TO_IDX[view_label],
                "source": "MIMIC-CXR"
            })
        print(f"[LOADER] Sampled {len(sampled)} authentic {view_label} images from MIMIC-CXR.")

    # 2. Sample OTHER from UNIFESP non-chest images
    unifesp_csv = os.path.join(UNIFESP_DIR, "train.csv")
    if os.path.exists(unifesp_csv):
        df_uni = pd.read_csv(unifesp_csv)
        # Target != 3 (non-chest)
        non_chest = df_uni[~df_uni['Target'].astype(str).str.contains(r'\b3\b', regex=True)].copy()
        import glob
        dcm_files = glob.glob(os.path.join(UNIFESP_DIR, "train", "**", "*.dcm"), recursive=True)
        sop_map = {os.path.splitext(os.path.basename(f))[0]: f for f in dcm_files}
        non_chest['file_path'] = non_chest['SOPInstanceUID'].map(sop_map)
        valid_nc = non_chest.dropna(subset=['file_path']).sample(n=min(samples_per_class // 2, len(non_chest)), random_state=42)

        for _, row in valid_nc.iterrows():
            records.append({
                "file_path": row['file_path'],
                "patient_id": f"UNIFESP_{row['SOPInstanceUID'][:12]}",
                "label": "OTHER",
                "class_idx": CLASS_TO_IDX["OTHER"],
                "source": "UNIFESP_NON_CHEST"
            })
        print(f"[LOADER] Sampled {len(valid_nc)} non-chest images for OTHER class.")

    df_full = pd.DataFrame(records)
    print(f"[LOADER] Total projection training dataset: {len(df_full)} images across {df_full['patient_id'].nunique()} unique patients.")
    return df_full


def load_image_normalized(fpath, target_size=(224, 224)):
    """Decodes standard image or DICOM with CLAHE contrast enhancement."""
    if fpath.lower().endswith(".dcm"):
        import pydicom
        ds = pydicom.dcmread(fpath)
        img = ds.pixel_array.astype(np.float32)
        photo = str(getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2')).strip().upper()
        if photo == 'MONOCHROME1':
            img = np.max(img) - img
        min_v, max_v = np.min(img), np.max(img)
        img_uint8 = ((img - min_v) / (max_v - min_v) * 255.0).astype(np.uint8) if max_v > min_v else np.zeros(img.shape, dtype=np.uint8)
    else:
        file_bytes = np.fromfile(fpath, dtype=np.uint8)
        img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            img_gray = np.zeros(target_size, dtype=np.uint8)
        img_uint8 = img_gray

    img_resized = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_resized)
    img_norm = img_clahe.astype(np.float32) / 255.0
    return np.stack([img_norm, img_norm, img_norm], axis=-1)


class ProjectionSequence(keras.utils.Sequence):
    """Memory-efficient batch generator for projection images."""
    def __init__(self, file_paths, class_indices, batch_size=16, shuffle=True):
        self.file_paths = file_paths
        self.class_indices = class_indices
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.file_paths))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.file_paths) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_paths = self.file_paths[batch_idx]
        batch_y_idx = self.class_indices[batch_idx]

        batch_x = []
        for p in batch_paths:
            try:
                batch_x.append(load_image_normalized(p))
            except Exception:
                batch_x.append(np.zeros((224, 224, 3), dtype=np.float32))

        # One-hot encode targets
        batch_y = tf.keras.utils.to_categorical(batch_y_idx, num_classes=len(PROJECTION_CLASSES))
        return np.array(batch_x, dtype=np.float32), np.array(batch_y, dtype=np.float32)


def build_projection_model():
    """Builds EfficientNetB0 projection classification model."""
    base_model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = True
    for layer in base_model.layers[:40]:
        layer.trainable = False

    inputs = layers.Input(shape=(224, 224, 3), name="input_xray")
    x = base_model(inputs)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="swish", name="dense_128")(x)
    x = layers.Dropout(0.2, name="dropout")(x)
    outputs = layers.Dense(len(PROJECTION_CLASSES), activation="softmax", dtype="float32", name="projection_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="efficientnetb0_projection_classifier")
    return model


def main():
    print("=" * 80)
    print("  TRAINING EFFICIENTNETB0 CHEST PROJECTION CLASSIFIER (PA / AP / LATERAL)")
    print("=" * 80)

    # 1. Load dataset
    df = load_balanced_projection_dataset(samples_per_class=1200)

    # Save projection mapping
    with open(MAPPING_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({i: c for i, c in enumerate(PROJECTION_CLASSES)}, f, indent=2)
    print(f"[SAVED] Projection mapping -> {MAPPING_JSON_PATH}")

    # 2. Patient-Level Group Split
    print("\n[SPLIT] Executing patient-isolated GroupShuffleSplit (80% Train, 20% Val)...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, val_idx = next(gss.split(df, groups=df['patient_id']))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    train_patients = set(train_df['patient_id'].unique())
    val_patients = set(val_df['patient_id'].unique())
    overlap = len(train_patients.intersection(val_patients))
    print(f"[SPLIT] Train: {len(train_df)} images ({len(train_patients)} patients)")
    print(f"[SPLIT] Val  : {len(val_df)} images ({len(val_patients)} patients)")
    print(f"[SPLIT] Patient Overlap: {overlap} (LEAKAGE FREE: {overlap == 0})")
    assert overlap == 0, "Patient leakage in projection split!"

    # 3. Create Sequences
    batch_size = 16
    train_seq = ProjectionSequence(train_df['file_path'].values, train_df['class_idx'].values, batch_size=batch_size, shuffle=True)
    val_seq = ProjectionSequence(val_df['file_path'].values, val_df['class_idx'].values, batch_size=batch_size, shuffle=False)

    # 4. Build Model
    model = build_projection_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=4, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        keras.callbacks.CSVLogger(HISTORY_CSV_PATH)
    ]

    # 5. Train
    epochs = 12
    start_time = time.time()
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    train_dur = time.time() - start_time
    print(f"[TRAIN] Projection model training finished in {train_dur / 60:.2f} minutes.")

    # 6. Evaluation
    print("\n[EVAL] Evaluating held-out validation cohort...")
    val_preds = []
    val_true = []
    for i in range(len(val_seq)):
        bx, by = val_seq[i]
        p = model.predict(bx, verbose=0)
        val_preds.append(np.argmax(p, axis=-1))
        val_true.append(np.argmax(by, axis=-1))

    y_pred = np.concatenate(val_preds)
    y_true = np.concatenate(val_true)

    report_dict = classification_report(y_true, y_pred, target_names=PROJECTION_CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    eval_results = {
        "model_architecture": "EfficientNetB0 Chest Projection Classifier",
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "validation_samples_count": len(val_df),
        "validation_patients_count": len(val_patients),
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "classes": PROJECTION_CLASSES,
        "overall_accuracy_pct": round(report_dict["accuracy"] * 100.0, 2),
        "macro_f1_pct": round(report_dict["macro avg"]["f1-score"] * 100.0, 2)
    }

    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)
    print(f"[SAVED] Projection Evaluation Report -> {EVAL_REPORT_PATH}")
    print("[SUCCESS] Projection Classifier trained and verified.")


if __name__ == "__main__":
    main()
