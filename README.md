# Customer Churn Prediction System

An end-to-end Machine Learning project to predict customer churn, provide explainability (SHAP), segment customers, and recommend retention strategies. Built with Python, Scikit-Learn, XGBoost, FastAPI, and HTML/Bootstrap.

## Features
- **ML Pipeline**: Logistic Regression, Random Forest, XGBoost comparison.
- **Explainability**: SHAP values for global and individual feature importance.
- **Segmentation**: K-Means clustering to identify customer groups.
- **Recommendation Engine**: Automated retention actions based on churn probability.
- **Interactive UI**: Single prediction form, batch CSV upload, and dashboard.
- **API**: RESTful API built with FastAPI.

## Project Structure
```
├── api/
│   └── main.py              # FastAPI backend
├── data/
│   └── ...                  # Dataset
├── frontend/
│   ├── index.html           # Frontend UI
│   └── app.js               # Frontend logic
├── models/
│   └── ...                  # Trained models and artifacts
├── src/
│   ├── train_pipeline.py    # ML training script
│   ├── explainability.py    # SHAP logic
│   ├── recommendation.py    # Retention logic
│   └── generate_shap.py     # SHAP plot generator
├── requirements.txt         # Dependencies
├── Procfile                 # Deployment config
└── README.md                # Documentation
```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd mini_projec_churn_prediction
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Model**
   Run the training pipeline to generate models and artifacts:
   ```bash
   python src/train_pipeline.py
   ```
   Generate SHAP summary plot:
   ```bash
   python -m src.generate_shap
   ```

4. **Run the Application**
   Start the FastAPI server (which also serves the frontend):
   ```bash
   uvicorn api.main:app --reload
   ```

5. **Access the UI**
   Open your browser and navigate to: `http://127.0.0.1:8000`

## Deployment

### Railway / Render
1. Push the code to GitHub.
2. Connect your repository to Railway or Render.
3. The `Procfile` is included, so the start command should be detected automatically (`uvicorn api.main:app --host 0.0.0.0 --port $PORT`).
4. Ensure the build command installs dependencies (`pip install -r requirements.txt`).

## Resume Description
**End-to-End Customer Churn Prediction System**
- Developed a full-stack ML application to predict telecom customer churn using XGBoost and Scikit-Learn, achieving optimized F1-score.
- Implemented SHAP for model explainability and K-Means clustering for customer segmentation.
- Built a REST API with FastAPI serving a responsive HTML/Bootstrap frontend for real-time and batch predictions.
- Designed a retention recommendation engine to automate business actions based on risk probability.
