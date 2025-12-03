from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import io
import os
import logging
from datetime import datetime
from src.recommendation import get_retention_recommendation
from src.explainability import explain_prediction
from src.pdf_generator import create_single_customer_pdf, create_batch_pdf

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Customer Churn Prediction API")

# CORS - Production-ready configuration
# Set ALLOWED_ORIGINS environment variable for production (comma-separated)
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
os.makedirs('frontend', exist_ok=True)
app.mount("/static", StaticFiles(directory="models"), name="static")
app.mount("/app", StaticFiles(directory="frontend"), name="frontend")

@app.get("/")
async def read_index():
    return FileResponse('frontend/index.html')

logger.info("Loading models...")
model = joblib.load('models/best_model.pkl')
feature_names = joblib.load('models/feature_names.pkl')
kmeans = joblib.load('models/kmeans_model.pkl')
preprocessor = joblib.load('models/preprocessor.pkl')
logger.info("Models loaded successfully")

# Load encoded feature names (generated after one-hot encoding)
try:
    feature_names_encoded = joblib.load('models/feature_names_encoded.pkl')
except FileNotFoundError:
    # Fallback: generate from preprocessor
    num_features = list(preprocessor.named_transformers_['num'].feature_names_in_)
    cat_encoder = preprocessor.named_transformers_['cat']
    if hasattr(cat_encoder, 'get_feature_names_out'):
        cat_features = list(cat_encoder.get_feature_names_out())
    else:
        cat_features = list(cat_encoder.get_feature_names())
    feature_names_encoded = num_features + cat_features
    joblib.dump(feature_names_encoded, 'models/feature_names_encoded.pkl')

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/health")
def health_check():
    """Health check endpoint for deployment platforms"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "Customer Churn Prediction API"
    }

@app.post("/predict")
def predict(data: CustomerData):
    try:
        # Convert to DataFrame
        df = pd.DataFrame([data.dict()])
        
        # Predict Churn Probability
        churn_prob = model.predict_proba(df)[0][1]
        churn_pred = int(churn_prob > 0.5)
        
        # Calculate risk level based on thresholds
        if churn_prob > 0.7:
            risk_level = "High Risk"
        elif churn_prob > 0.4:
            risk_level = "Medium Risk"
        else:
            risk_level = "Safe"
        
        # Segment
        # We need to transform data for KMeans using the saved preprocessor
        # Note: The preprocessor in the pipeline handles the transformation for the classifier.
        # But for KMeans we need to transform explicitly if we use the standalone kmeans model.
        # The preprocessor saved in models/preprocessor.pkl was fitted on X_train.
        X_processed = preprocessor.transform(df)
        cluster = int(kmeans.predict(X_processed)[0])
        
        # SHAP Explanation (Individual)
        # We need to pass the classifier and the transformed data
        classifier = model.named_steps['classifier']
        shap_values = explain_prediction(classifier, X_processed)
        
        # Recommendation (Enhanced with SHAP analysis)
        recommendation = get_retention_recommendation(
            churn_prob=churn_prob,
            shap_values=shap_values,
            feature_names=feature_names_encoded,
            customer_data=data.dict()
        )
        
        return {
            "churn_probability": float(churn_prob),
            "churn_prediction": "Yes" if churn_pred == 1 else "No",
            "risk_level": risk_level,
            "cluster": cluster,
            "recommendation": recommendation,
            "shap_values": shap_values,
            "feature_names": feature_names_encoded
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_batch")
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Ensure columns match (basic check)
        # In real app, we should validate schema strictly
        
        # Handle TotalCharges if needed (same preprocessing as training)
        if 'TotalCharges' in df.columns:
             df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
             df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)
        
        # Predict
        probs = model.predict_proba(df)[:, 1]
        preds = (probs > 0.5).astype(int)
        
        # Calculate risk levels
        risk_levels = []
        for prob in probs:
            if prob > 0.7:
                risk_levels.append("High Risk")
            elif prob > 0.4:
                risk_levels.append("Medium Risk")
            else:
                risk_levels.append("Safe")
        
        # Recommendations
        recommendations = [get_retention_recommendation(churn_prob=p) for p in probs]
        
        # Add results to DataFrame
        df['Churn_Probability'] = probs
        df['Churn_Prediction'] = preds
        df['Risk_Level'] = risk_levels
        df['Recommendation'] = recommendations
        
        # Return as JSON (or CSV file)
        # For API, JSON is easier for frontend table
        return df.to_dict(orient='records')
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/pdf")
def predict_pdf(data: CustomerData):
    """Generate PDF report for single customer prediction"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([data.dict()])
        
        # Predict Churn Probability
        churn_prob = model.predict_proba(df)[0][1]
        churn_pred = int(churn_prob > 0.5)
        
        # Segment
        X_processed = preprocessor.transform(df)
        cluster = int(kmeans.predict(X_processed)[0])
        
        # Recommendation
        recommendation = get_retention_recommendation(churn_prob)
        
        # SHAP Explanation (Individual)
        classifier = model.named_steps['classifier']
        shap_values = explain_prediction(classifier, X_processed)
        
        prediction_result = {
            "churn_probability": float(churn_prob),
            "churn_prediction": "Yes" if churn_pred == 1 else "No",
            "cluster": cluster,
            "recommendation": recommendation,
            "shap_values": shap_values
        }
        
        # Generate PDF
        pdf_buffer = create_single_customer_pdf(data.dict(), prediction_result)
        
        return StreamingResponse(
            pdf_buffer,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=churn_prediction_report.pdf"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_batch/pdf")
async def predict_batch_pdf(file: UploadFile = File(...)):
    """Generate PDF report for batch predictions"""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Handle TotalCharges if needed
        if 'TotalCharges' in df.columns:
             df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
             df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)
        
        # Predict
        probs = model.predict_proba(df)[:, 1]
        preds = (probs > 0.5).astype(int)
        
        # Recommendations
        recommendations = [get_retention_recommendation(churn_prob=p) for p in probs]
        
        # Prepare results
        results = []
        for i in range(len(df)):
            results.append({
                'Churn_Probability': probs[i],
                'Churn_Prediction': int(preds[i]),
                'Recommendation': recommendations[i]
            })
        
        # Generate PDF
        pdf_buffer = create_batch_pdf(results)
        
        return StreamingResponse(
            pdf_buffer,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=batch_churn_predictions.pdf"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
