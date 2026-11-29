"""
HepatoAI 360° — Production Training Pipeline for Clinical Liver Disease Intelligence
Trains and benchmarks multi-model classifiers:
  - Random Forest Classifier (n_estimators=100)
  - Logistic Regression (multinomial)
  - Support Vector Classifier (RBF kernel, calibrated probabilities)
  - Decision Tree, K-Nearest Neighbors, Gaussian Naive Bayes
  - XGBoost & LightGBM (when available)

Computes:
  - 5-Fold Stratified Cross-Validation
  - Held-out Test Set Classification Report (Precision, Recall, F1)
  - Confusion Matrix
  - Model Artifact Persistence (models/saved/liver_models.joblib)
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Force UTF-8 on Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

from models.liver_disease_model import (
    DATA_PATH, MODEL_FILE, FEATURE_NAMES, CATEGORY_INFO,
    load_and_preprocess_dataset, train_liver_models
)


def main():
    parser = argparse.ArgumentParser(description="HepatoAI 360° Liver Pathology Model Training")
    parser.add_argument("--data-path", default=DATA_PATH, help="Path to liver_disease.csv dataset")
    parser.add_argument("--save-plot", action="store_true", help="Generate and save confusion matrix heatmap")
    args = parser.parse_args()

    print("=" * 70)
    print("  🫀 HepatoAI 360° — Clinical Liver Disease Model Training Engine")
    print(f"  Dataset Path : {args.data_path}")
    print(f"  Save Target  : {MODEL_FILE}")
    print("=" * 70)

    if not os.path.exists(args.data_path):
        print(f"❌ Error: Dataset file not found at {args.data_path}")
        sys.exit(1)

    print("\n[1/3] Ingesting and preprocessing clinical cohort data...")
    df_clean, X, X_scaled, y, le_category, scaler = load_and_preprocess_dataset(args.data_path)
    print(f"      Cohort size: {len(df_clean)} patients across {len(le_category.classes_)} hepatic pathologies:")
    for cls in le_category.classes_:
        count = (df_clean['category'] == cls).sum()
        desc = CATEGORY_INFO.get(cls, {}).get('name', cls)
        print(f"      • {cls:<16} : {count:3d} records ({desc})")

    print("\n[2/3] Training and cross-validating multi-model classifier suite...")
    artifacts = train_liver_models(save_artifacts=True)
    results = artifacts["results"]

    print("\n" + "=" * 70)
    print(f"  📊 Diagnostic Benchmark Summary (Held-out Test Set)")
    print("=" * 70)
    print(f"  {'Model':<25} | {'Test Accuracy':<15} | {'5-Fold CV Mean':<15}")
    print("  " + "-" * 62)
    for model_name, res in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        print(f"  {model_name:<25} | {res['accuracy'] * 100:6.2f}%         | {res['cv_mean'] * 100:6.2f}%")

    best_name = artifacts["best_model_name"]
    print("=" * 70)
    print(f"🏆 Best Performing Model: {best_name} (Accuracy: {results[best_name]['accuracy'] * 100:.2f}%)")

    best_report = results[best_name]["report"]
    print("\nDetailed Clinical Classification Report:")
    for cls_name in artifacts["classes"]:
        if cls_name in best_report:
            m = best_report[cls_name]
            print(f"  • {cls_name:<16}: Precision={m['precision']:.2f}, Recall={m['recall']:.2f}, F1={m['f1-score']:.2f}")

    if args.save_plot:
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            cm = np.array(results[best_name]["confusion_matrix"])
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=artifacts["classes"], yticklabels=artifacts["classes"])
            plt.title(f'Confusion Matrix — HepatoAI ({best_name})')
            plt.xlabel('Predicted Pathology')
            plt.ylabel('Actual Clinical Ground Truth')
            plt.tight_layout()
            out_img = os.path.join("models", "saved", "liver_confusion_matrix.png")
            plt.savefig(out_img, dpi=160)
            print(f"✅ Confusion matrix plot saved to {out_img}")
        except Exception as e:
            print(f"⚠️ Could not generate confusion matrix plot: {e}")

    print("\n✨ Training and model artifact serialization complete!")


if __name__ == "__main__":
    main()
