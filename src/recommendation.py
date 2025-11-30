import numpy as np

def get_retention_recommendation(churn_prob, shap_values=None, feature_names=None, customer_data=None):
    """
    Generates personalized retention recommendations based on churn probability
    and the top risk factors (SHAP values) for the customer.
    
    Args:
        churn_prob: Predicted churn probability (0-1)
        shap_values: List of SHAP values for each feature
        feature_names: List of feature names corresponding to SHAP values
        customer_data: Original customer data dictionary
    
    Returns:
        Detailed retention recommendation string
    """
    # Base recommendation by risk level
    if churn_prob > 0.7:
        risk_level = "High Risk"
        urgency = "IMMEDIATE ACTION REQUIRED"
    elif churn_prob > 0.4:
        risk_level = "Medium Risk"
        urgency = "Proactive intervention recommended"
    else:
        risk_level = "Low Risk"
        urgency = "Maintain service quality"
    
    # If SHAP values available, provide targeted recommendations
    if shap_values is not None and feature_names is not None:
        # Get top 3 risk factors (highest positive SHAP values)
        shap_array = np.array(shap_values)
        top_indices = np.argsort(shap_array)[::-1][:5]  # Top 5 for analysis
        
        recommendations = []
        
        # Analyze top risk factors and provide specific actions
        for idx in top_indices:
            if shap_array[idx] > 0:  # Only positive contributors to churn
                feature = feature_names[idx].lower()
                
                # Contract-related risks
                if 'contract_month-to-month' in feature or 'contract_month' in feature:
                    recommendations.append("Offer 1-year or 2-year contract upgrade with 15% discount")
                
                # Payment method risks
                elif 'paymentmethod_electronic' in feature or 'electronic check' in feature:
                    recommendations.append("Promote automatic payment (credit card/bank transfer) with $5/month discount")
                
                # Internet service risks
                elif 'internetservice_fiber' in feature:
                    recommendations.append("Review competitive fiber pricing; offer bundle discount or speed upgrade")
                
                # Support services
                elif 'techsupport_no' in feature or 'tech support no' in feature:
                    recommendations.append("Offer complimentary tech support for 3 months")
                
                elif 'onlinesecurity_no' in feature:
                    recommendations.append("Bundle online security at discounted rate")
                
                # Tenure-related (new customers)
                elif 'tenure' in feature and customer_data and customer_data.get('tenure', 100) < 12:
                    recommendations.append("Implement new customer onboarding program with milestone rewards")
                
                # Senior citizen
                elif 'seniorcitizen' in feature and customer_data and customer_data.get('SeniorCitizen') == 1:
                    recommendations.append("Provide senior-specific support and simplified billing options")
                
                # Monthly charges
                elif 'monthlycharges' in feature:
                    recommendations.append("Review pricing competitiveness; consider loyalty discount")
                
                # Streaming services
                elif 'streaming' in feature and 'no' in feature:
                    recommendations.append("Offer streaming bundle (TV + Movies) at promotional rate")
                
                # Paperless billing
                elif 'paperlessbilling_no' in feature:
                    recommendations.append("Incentivize paperless billing with $2/month credit")
        
        # Combine recommendations
        if recommendations:
            # Limit to top 3 most actionable
            top_recs = recommendations[:3]
            recommendation_text = f"{risk_level}: {urgency}. "
            recommendation_text += "Top Actions: " + "; ".join(top_recs)
        else:
            # Fallback to general recommendation
            recommendation_text = get_general_recommendation(churn_prob, risk_level, urgency)
    else:
        # Fallback to general recommendation
        recommendation_text = get_general_recommendation(churn_prob, risk_level, urgency)
    
    return recommendation_text


def get_general_recommendation(churn_prob, risk_level, urgency):
    """
    Provides general recommendations when SHAP analysis is not available.
    """
    if churn_prob > 0.7:
        return f"{risk_level}: {urgency}. Offer loyalty rewards, contract upgrade, or personalized retention package. Schedule immediate retention call."
    elif churn_prob > 0.4:
        return f"{risk_level}: {urgency}. Send targeted email with special offers. Consider contract upgrade incentives or service bundle discounts."
    else:
        return f"{risk_level}: {urgency}. Continue regular engagement. Send customer satisfaction survey and loyalty appreciation message."
