# Model Files

This directory contains the trained machine learning models for the churn prediction system.

## Files (Not included in Git - too large)

Due to file size limitations, the following model files are excluded from the repository:

- `best_model.pkl` - Trained XGBoost classifier (~20MB)
- `preprocessor.pkl` - Data preprocessing pipeline (~5MB)
- `kmeans_model.pkl` - Customer segmentation model (~2MB)
- `feature_names.pkl` - Original feature names
- `feature_names_encoded.pkl` - Encoded feature names after preprocessing

## How to Generate Models

Run the training pipeline to generate these files:

```bash
python src/train_pipeline.py
```

This will:
1. Load the dataset from `data/`
2. Train the model
3. Save all model files to this directory
4. Generate SHAP visualizations

## Files Included in Git

- `model_comparison.csv` - Model performance metrics
- `shap_summary.png` - Global SHAP feature importance plot
- `senior_tenure_analysis.png` - Customer analysis visualization

## Download Pre-trained Models (Optional)

If you want to skip training, you can download pre-trained models from:
[Add your Google Drive/Dropbox link here after uploading]
