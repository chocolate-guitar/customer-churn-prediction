import shap
import matplotlib.pyplot as plt
import os

def explain_model_global(model, X_train, output_path="models/shap_summary.png"):
    """
    Generates and saves a global SHAP summary plot.
    """
    # Create object that can calculate shap values
    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(X_train)

    # Plot summary
    plt.figure()
    shap.summary_plot(shap_values, X_train, show=False)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

import numpy as np

def explain_prediction(model, X_input):
    """
    Returns SHAP values for a single prediction.
    This is a simplified version for the API.
    """
    try:
        if hasattr(model, 'coef_'):
            # Linear Model (Logistic Regression)
            # Assuming StandardScaler was used, background can be approx zeros
            # X_input is (1, n_features)
            background = np.zeros((1, X_input.shape[1]))
            explainer = shap.LinearExplainer(model, background)
            shap_values = explainer.shap_values(X_input)
            
            # LinearExplainer.shap_values returns list for classification? 
            # Or just array. For binary LogReg, it often returns array (1, n_features) 
            # or list of 2 arrays.
            if isinstance(shap_values, list):
                # Return positive class
                return shap_values[1][0].tolist()
            else:
                return shap_values[0].tolist()
                
        else:
            # Tree Model (RF, XGBoost)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(X_input)
            
            if len(shap_values.values.shape) == 3:
                # (samples, features, classes)
                return shap_values.values[0, :, 1].tolist()
            else:
                return shap_values.values[0].tolist()
                
    except Exception as e:
        print(f"SHAP Error: {e}")
        # Fallback: return zeros if SHAP fails to avoid API crash
        return [0.0] * X_input.shape[1]
