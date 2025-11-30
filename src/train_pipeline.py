import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.cluster import KMeans
import joblib
import os
# from src.explainability import explain_model_global # Commented out to avoid import errors if run from root without package setup, will fix path

# Ensure directories exist
os.makedirs('models', exist_ok=True)

def load_data(filepath):
    df = pd.read_csv(filepath)
    # specific to Telco dataset
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)
    df = df.drop(['customerID'], axis=1)
    
    # Convert Churn to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df

def train_models():
    print("Loading data...")
    df = load_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns
    
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Models
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_model = None
    best_f1 = 0
    results = {}
    
    print("Training models...")
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', model)])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'AUC': auc}
        print(f"{name} - F1: {f1:.4f}, AUC: {auc:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with F1: {best_f1:.4f}")
    
    # Save Best Model
    joblib.dump(best_model, 'models/best_model.pkl')
    print("Saved best model to models/best_model.pkl")
    
    # Save Column Names for API usage (to reconstruct DataFrame)
    joblib.dump(list(X.columns), 'models/feature_names.pkl')
    
    # Customer Segmentation (K-Means)
    print("Performing Customer Segmentation...")
    # Use only numerical features for segmentation for simplicity, or preprocessed features
    # Let's use preprocessed features of the whole dataset
    X_processed = preprocessor.fit_transform(X) # Re-fit on whole data for clustering? Or just use train. 
    # Better to just use numerical cols for interpretable segmentation or full processed.
    # Let's use full processed.
    
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_processed)
    df['Cluster'] = clusters
    
    # Save KMeans model
    joblib.dump(kmeans, 'models/kmeans_model.pkl')
    # Save the preprocessor separately if needed, but it's inside the pipeline. 
    # However, for K-Means we need the preprocessor. 
    # The best_model pipeline has the preprocessor fitted on X_train.
    # We should save a preprocessor fitted on X (or just use the one from pipeline if we accept X_train fit)
    # Let's save the preprocessor fitted on X_train (consistent with model)
    joblib.dump(best_model.named_steps['preprocessor'], 'models/preprocessor.pkl')
    
    print("Segmentation complete. Saved KMeans and Preprocessor.")
    
    # Save results
    pd.DataFrame(results).T.to_csv('models/model_comparison.csv')

if __name__ == "__main__":
    train_models()
