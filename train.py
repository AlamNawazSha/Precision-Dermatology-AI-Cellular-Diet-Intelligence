"""
🔬 DermAI 360° — Production Training Pipeline for Precision Dermatology AI
Supports training on:
 1. Full 12 Clinical Pathologies (Melanoma, Basal Cell, Actinic Keratosis, Nevi, Benign Keratosis,
    Dermatofibroma, Vascular Lesions, Acne, Eczema, Psoriasis, Vitiligo, Rosacea)
 2. 7 Core HAM10000 / ISIC Neoplasm Classes
 3. Multiple Backbones: EfficientNetB3 (Clinical State-of-the-Art), MobileNetV3 (Ultra-Fast CPU), ResNet50
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

# Force UTF-8 on Windows terminal to prevent UnicodeEncodeErrors
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ──────────────────────────────────────────────────────────
# CLASS DEFINITIONS
# ──────────────────────────────────────────────────────────
CLASSES_12 = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc', 'acne', 'ecz', 'psor', 'vit', 'ros']
CLASSES_7 = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

CONFIG = {
    "data_dir": "data/HAM10000",
    "model_save_path": "models/saved/skin_model.keras",
    "metadata_save_path": "models/saved/metadata.json",
    "backbone": "efficientnetb3",
    "batch_size": 32,
    "image_size": (224, 224),
    "epochs": 20,
    "fine_tune_epochs": 8,
    "learning_rate": 1e-4,
    "fine_tune_lr": 1e-5,
    "val_split": 0.2,
    "test_split": 0.1,
    "seed": 42
}


def check_dependencies():
    missing = []
    for pkg in ['tensorflow', 'sklearn', 'PIL', 'pandas', 'matplotlib', 'seaborn']:
        try:
            __import__(pkg if pkg != 'PIL' else 'PIL.Image')
        except ImportError:
            missing.append(pkg)
    return missing


def load_and_split_data(data_dir, target_classes):
    """Load metadata and partition into stratified train/val/test splits."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    meta_path = os.path.join(data_dir, "HAM10000_metadata.csv")
    if not os.path.exists(meta_path):
        alt_meta = os.path.join(data_dir, "metadata.csv")
        if os.path.exists(alt_meta):
            meta_path = alt_meta
        else:
            print(f"❌ Dataset metadata not found at {meta_path}")
            print(f"   Ensure HAM10000_metadata.csv is located in {data_dir}/")
            print("   Tip: Run `python download_real_world_data.py` to fetch real-world data directly.")
            sys.exit(1)

    df = pd.read_csv(meta_path)

    # Standardize image_id format
    if 'image_id' in df.columns and len(df) > 0:
        if not str(df['image_id'].iloc[0]).lower().endswith(('.jpg', '.jpeg', '.png')):
            df['image_id'] = df['image_id'].astype(str) + '.jpg'

    # Filter to requested classes
    initial_count = len(df)
    df = df[df['dx'].isin(target_classes)].reset_index(drop=True)
    if len(df) < initial_count:
        print(f"ℹ️  Filtered dataset to {len(df)} samples matching selected {len(target_classes)} classes (from {initial_count} total).")

    # Filter only images actually present in images/
    img_dir = os.path.join(data_dir, "images")
    if os.path.exists(img_dir):
        available_files = set(os.listdir(img_dir))
        df = df[df['image_id'].isin(available_files)].reset_index(drop=True)

    if len(df) == 0:
        print(f"❌ No matching images found in {img_dir} for entries in {meta_path}")
        print("   Tip: Run `python download_real_world_data.py` to download genuine clinical images.")
        sys.exit(1)

    print(f"\n✅ Ingested {len(df)} valid samples across {df['dx'].nunique()} active classes:")
    counts = df['dx'].value_counts()
    for c, cnt in counts.items():
        print(f"   • {c.upper():<6} : {cnt} images")

    # Determine if stratification is safe (minimum samples per class >= 3)
    min_count = counts.min()
    use_stratify = min_count >= 3
    strat_col = df['dx'] if use_stratify else None

    # Train / Test Split
    train_df, test_df = train_test_split(
        df, test_size=CONFIG["test_split"], stratify=strat_col, random_state=CONFIG["seed"]
    )
    # Train / Val Split
    strat_train = train_df['dx'] if (use_stratify and train_df['dx'].value_counts().min() >= 2) else None
    train_df, val_df = train_test_split(
        train_df, test_size=CONFIG["val_split"], stratify=strat_train, random_state=CONFIG["seed"]
    )

    print(f"\n   📊 Split Breakdown: Train = {len(train_df)} | Val = {len(val_df)} | Test = {len(test_df)}")
    return train_df, val_df, test_df


def create_data_generators(train_df, val_df, test_df, img_dir, target_classes):
    """Build robust real-time augmented generators with Keras."""
    import tensorflow as tf
    try:
        ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
    except AttributeError:
        from keras.src.legacy.preprocessing.image import ImageDataGenerator

    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    eval_gen = ImageDataGenerator(rescale=1./255)

    train_flow = train_gen.flow_from_dataframe(
        train_df, directory=img_dir, x_col='image_id',
        y_col='dx', target_size=CONFIG["image_size"],
        batch_size=CONFIG["batch_size"], class_mode='categorical',
        classes=target_classes, shuffle=True
    )
    val_flow = eval_gen.flow_from_dataframe(
        val_df, directory=img_dir, x_col='image_id',
        y_col='dx', target_size=CONFIG["image_size"],
        batch_size=CONFIG["batch_size"], class_mode='categorical',
        classes=target_classes, shuffle=False
    )
    test_flow = eval_gen.flow_from_dataframe(
        test_df, directory=img_dir, x_col='image_id',
        y_col='dx', target_size=CONFIG["image_size"],
        batch_size=CONFIG["batch_size"], class_mode='categorical',
        classes=target_classes, shuffle=False
    )
    return train_flow, val_flow, test_flow


def compute_class_weights(train_df, target_classes):
    """Compute balanced inverse frequency weights to counteract class skew."""
    from sklearn.utils.class_weight import compute_class_weight
    classes_idx = np.array(range(len(target_classes)))
    class_to_idx = {c: i for i, c in enumerate(target_classes)}
    y = train_df['dx'].map(class_to_idx).values
    weights = compute_class_weight('balanced', classes=classes_idx, y=y)
    return dict(enumerate(weights))


def build_backbone_model(backbone_name, num_classes, image_size):
    """Construct deep feature extractor with transfer learning."""
    import keras
    from keras import layers, Model

    input_shape = (*image_size, 3)
    backbone_name = backbone_name.lower()

    if backbone_name == 'mobilenetv3':
        from keras.applications import MobileNetV3Large
        base = MobileNetV3Large(include_top=False, weights='imagenet', input_shape=input_shape)
    elif backbone_name == 'resnet50':
        from keras.applications import ResNet50
        base = ResNet50(include_top=False, weights='imagenet', input_shape=input_shape)
    else:  # Default: EfficientNetB3
        from keras.applications import EfficientNetB3
        base = EfficientNetB3(include_top=False, weights='imagenet', input_shape=input_shape)

    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D(name='global_pooling')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(512, activation='relu', name='dense_feature_head')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu', name='dense_sub_head')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='prediction_probabilities')(x)

    model = Model(inputs=base.input, outputs=outputs, name=f"DermAI_{backbone_name}_{num_classes}class")
    return model, base


def build_and_train(train_flow, val_flow, class_weights, target_classes):
    """Execute two-phase transfer learning and fine-tuning."""
    import keras
    from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard

    num_classes = len(target_classes)
    model, base = build_backbone_model(CONFIG["backbone"], num_classes, CONFIG["image_size"])

    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["learning_rate"]),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )

    os.makedirs(os.path.dirname(CONFIG["model_save_path"]), exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    print(f"\n🔥 Phase 1: Training Classification Head ({num_classes} Pathologies, Backbone: {CONFIG['backbone'].upper()})...")
    callbacks_p1 = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor='val_auc', mode='max'),
        ReduceLROnPlateau(factor=0.5, patience=2, monitor='val_loss', min_lr=1e-6),
        ModelCheckpoint(CONFIG["model_save_path"], save_best_only=True, monitor='val_auc', mode='max')
    ]

    history1 = model.fit(
        train_flow,
        validation_data=val_flow,
        epochs=CONFIG["epochs"],
        class_weight=class_weights,
        callbacks=callbacks_p1
    )

    print("\n🔥 Phase 2: Fine-Tuning Top Convolutional Layers...")
    base.trainable = True
    # Freeze initial layers, fine-tune top 25 layers
    freeze_until = max(len(base.layers) - 25, 0)
    for layer in base.layers[:freeze_until]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["fine_tune_lr"]),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )

    callbacks_p2 = [
        EarlyStopping(patience=4, restore_best_weights=True, monitor='val_auc', mode='max'),
        ReduceLROnPlateau(factor=0.5, patience=2, monitor='val_loss', min_lr=1e-7),
        ModelCheckpoint(CONFIG["model_save_path"], save_best_only=True, monitor='val_auc', mode='max')
    ]

    history2 = model.fit(
        train_flow,
        validation_data=val_flow,
        epochs=CONFIG["fine_tune_epochs"],
        class_weight=class_weights,
        callbacks=callbacks_p2
    )

    return model, history1, history2


def evaluate_model(model, test_flow, target_classes):
    """Evaluate diagnostic model on held-out test data and render confusion matrix."""
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns

    print("\n📊 Evaluating model on held-out test set...")
    test_flow.reset()
    preds = model.predict(test_flow, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_flow.classes

    print("\n" + "=" * 60)
    print("  📋 Clinical Classification Report")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=target_classes, zero_division=0))

    try:
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=target_classes, yticklabels=target_classes, cmap='Blues')
        plt.title(f'Confusion Matrix — DermAI 360 ({len(target_classes)} Pathologies)')
        plt.ylabel('Ground Truth Pathologic Entity')
        plt.xlabel('AI Predicted Category')
        plt.tight_layout()
        cm_path = 'models/saved/confusion_matrix.png'
        plt.savefig(cm_path, dpi=160)
        print(f"✅ Confusion matrix saved to {cm_path}")
    except Exception as e:
        print(f"⚠️ Could not save confusion matrix plot: {e}")


def save_training_metadata(target_classes):
    """Save comprehensive metadata schema for inference engine."""
    from models.skin_disease_model import DISEASE_CLASSES
    class_descriptions = {}
    for code in target_classes:
        match = next((d for d in DISEASE_CLASSES.values() if d["code"] == code), None)
        if match:
            class_descriptions[code] = {
                "name": match["name"],
                "severity": match["severity"],
                "color": match.get("color", "#4ECDC4")
            }

    meta = {
        "classes": target_classes,
        "num_classes": len(target_classes),
        "backbone": CONFIG["backbone"],
        "class_info": class_descriptions,
        "config": CONFIG,
        "input_shape": [*CONFIG["image_size"], 3]
    }
    os.makedirs(os.path.dirname(CONFIG["metadata_save_path"]), exist_ok=True)
    with open(CONFIG["metadata_save_path"], 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"✅ Metadata saved to {CONFIG['metadata_save_path']}")


def main():
    parser = argparse.ArgumentParser(description="DermAI 360° Training Pipeline (Real-World Dermatology AI)")
    parser.add_argument("--classes", type=str, choices=['12', '7', 'all', 'core'], default='12', help="Target pathology set: 12 (comprehensive) or 7 (HAM10000 core)")
    parser.add_argument("--backbone", choices=['efficientnetb3', 'mobilenetv3', 'resnet50'], default='efficientnetb3', help="CNN architecture backbone (use mobilenetv3 for fast CPU training)")
    parser.add_argument("--data-dir", default=CONFIG["data_dir"], help="Dataset directory containing HAM10000_metadata.csv and images/")
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"], help="Phase 1 epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=CONFIG["fine_tune_epochs"], help="Phase 2 epochs")
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"], help="Training batch size")
    parser.add_argument("--lr", type=float, default=CONFIG["learning_rate"], help="Phase 1 initial learning rate")
    parser.add_argument("--dry-run", action="store_true", help="Validate data loading, augmentation pipeline, and model graph without fitting")
    args = parser.parse_args()

    # Determine classes
    target_classes = CLASSES_12 if args.classes in ('12', 'all') else CLASSES_7
    CONFIG["data_dir"] = args.data_dir
    CONFIG["backbone"] = args.backbone
    CONFIG["epochs"] = args.epochs
    CONFIG["fine_tune_epochs"] = args.fine_tune_epochs
    CONFIG["batch_size"] = args.batch_size
    CONFIG["learning_rate"] = args.lr

    print("=" * 66)
    print("  🔬 DermAI 360° — Precision Dermatology AI Training Engine")
    print(f"  Target Classes ({len(target_classes)}): {', '.join(target_classes)}")
    print(f"  Architecture Backbone : {CONFIG['backbone'].upper()}")
    print(f"  Dataset Directory     : {CONFIG['data_dir']}")
    print("=" * 66)

    missing = check_dependencies()
    if missing:
        print(f"❌ Missing required ML packages: {missing}")
        print("   Install via: pip install -r requirements.txt")
        sys.exit(1)

    img_dir = os.path.join(CONFIG["data_dir"], "images")
    train_df, val_df, test_df = load_and_split_data(CONFIG["data_dir"], target_classes)
    train_flow, val_flow, test_flow = create_data_generators(train_df, val_df, test_df, img_dir, target_classes)
    class_weights = compute_class_weights(train_df, target_classes)

    print("\n⚖️  Computed Inverse Class Weights:")
    for i, c in enumerate(target_classes):
        print(f"   • {c.upper():<6} : {class_weights.get(i, 1.0):.2f}")

    if args.dry_run:
        print("\n✨ Dry-run validation successful! Generator pipelines and class mappings verified.")
        sys.exit(0)

    model, h1, h2 = build_and_train(train_flow, val_flow, class_weights, target_classes)
    evaluate_model(model, test_flow, target_classes)
    save_training_metadata(target_classes)

    print("\n" + "=" * 66)
    print("  🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"  Trained Model Saved: {CONFIG['model_save_path']}")
    print(f"  Metadata Saved     : {CONFIG['metadata_save_path']}")
    print("  Launch Dashboard   : python app.py")
    print("=" * 66)


if __name__ == "__main__":
    # If launched with zero CLI args, show welcome selector
    if len(sys.argv) == 1:
        print("=" * 68)
        print("  🔬 DermAI 360° — Precision Dermatology Training & Inference Suite")
        print("=" * 68)
        print("  Select an action:\n")
        print("  [1] Train 12-Class Model with EfficientNetB3 (Recommended, State-of-the-Art)")
        print("  [2] Train 12-Class Model with MobileNetV3 (Fast CPU Training)")
        print("  [3] Train 7-Class HAM10000 Core Dermoscopy Model")
        print("  [4] Download Real-World Images from ISIC Archive API (download_real_world_data.py)")
        print("  [5] Validate Dataset & Data Generators (--dry-run)")
        print("  [6] Launch Interactive Clinical Diagnosis (predict_cli.py)")
        print("  [7] Launch Web Dashboard (app.py)")
        print("  [8] Exit\n")
        try:
            choice = input("Enter selection [1-8] (default: 1): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            sys.exit(0)

        if choice in ('', '1'):
            sys.argv.extend(['--classes', '12', '--backbone', 'efficientnetb3'])
        elif choice == '2':
            sys.argv.extend(['--classes', '12', '--backbone', 'mobilenetv3', '--epochs', '15', '--batch-size', '16'])
        elif choice == '3':
            sys.argv.extend(['--classes', '7', '--backbone', 'efficientnetb3'])
        elif choice == '4':
            import subprocess
            subprocess.run([sys.executable, "download_real_world_data.py"])
            sys.exit(0)
        elif choice == '5':
            sys.argv.append('--dry-run')
        elif choice == '6':
            import subprocess
            subprocess.run([sys.executable, "predict_cli.py"])
            sys.exit(0)
        elif choice == '7':
            import subprocess
            subprocess.run([sys.executable, "app.py"])
            sys.exit(0)
        elif choice == '8':
            print("Exiting.")
            sys.exit(0)

    main()
