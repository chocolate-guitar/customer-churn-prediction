import shap
import matplotlib.pyplot as plt
import joblib
import pandas as pd

def generate_shap():
    """
    Generates a global SHAP summary plot using the trained model and saves it.
    """
    print("Generating SHAP summary plot...")
    
    # Load the best model and preprocessor
    model = joblib.load('models/best_model.pkl')
    preprocessor = joblib.load('models/preprocessor.pkl')
    
    # Load original data
    df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)
    df = df.drop(['customerID'], axis=1)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    X = df.drop('Churn', axis=1)
    
    # Get encoded feature names
    try:
        feature_names_encoded = joblib.load('models/feature_names_encoded.pkl')
    except FileNotFoundError:
        # Generate from preprocessor
        num_features = list(preprocessor.named_transformers_['num'].feature_names_in_)
        cat_encoder = preprocessor.named_transformers_['cat']
        if hasattr(cat_encoder, 'get_feature_names_out'):
            cat_features = list(cat_encoder.get_feature_names_out())
        else:
            cat_features = list(cat_encoder.get_feature_names())
        feature_names_encoded = num_features + cat_features
    
    # Transform data
    X_transformed = preprocessor.transform(X)
    
    # Create DataFrame with proper column names
    X_df = pd.DataFrame(X_transformed, columns=feature_names_encoded)
    
    # Get the classifier from the pipeline
    classifier = model.named_steps['classifier']
    
    # Create SHAP explainer
    explainer = shap.Explainer(classifier, X_df)
    
    # Calculate SHAP values (use a sample for speed)
    sample_size = min(500, len(X_df))
    X_sample = X_df.sample(n=sample_size, random_state=42)
    shap_values = explainer(X_sample)
    
    # Clean up feature names for better display
    cleaned_names = []
    for name in feature_names_encoded:
        # Replace underscores with spaces and improve readability
        cleaned = name.replace('_', ' ')
        # Capitalize each word
        cleaned = ' '.join(word.capitalize() for word in cleaned.split())
        cleaned_names.append(cleaned)
    
    # Rename columns in the sample DataFrame
    X_sample.columns = cleaned_names
    
    # Create and save the summary plot with better formatting
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
    
    # Improve y-axis label alignment
    ax = plt.gca()
    ax.tick_params(axis='y', labelsize=10)
    plt.subplots_adjust(left=0.35, right=0.95, top=0.95, bottom=0.08)
    
    plt.savefig('models/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("SHAP summary plot saved to models/shap_summary.png")

if __name__ == "__main__":
    generate_shap()
