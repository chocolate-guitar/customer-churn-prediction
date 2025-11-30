from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from datetime import datetime
import io
import matplotlib.pyplot as plt
import numpy as np

def create_single_customer_pdf(customer_data, prediction_result):
    """
    Creates a PDF report for a single customer prediction.
    
    Args:
        customer_data: dict with customer information
        prediction_result: dict with prediction results including churn_probability, 
                          churn_prediction, cluster, recommendation, shap_values
    
    Returns:
        BytesIO object containing the PDF
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=72, leftMargin=72,
                           topMargin=72, bottomMargin=18)
    
    # Container for PDF elements
    elements = []
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#6366f1'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#4f46e5'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    # Title
    elements.append(Paragraph("Customer Churn Prediction Report", title_style))
    elements.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))
    
    # Prediction Summary
    elements.append(Paragraph("Prediction Summary", heading_style))
    
    churn_status = prediction_result['churn_prediction']
    churn_prob = prediction_result['churn_probability'] * 100
    
    summary_data = [
        ['Metric', 'Value'],
        ['Churn Risk', churn_status],
        ['Churn Probability', f'{churn_prob:.2f}%'],
        ['Risk Level', 'High' if churn_prob > 70 else 'Medium' if churn_prob > 40 else 'Low']
    ]
    
    summary_table = Table(summary_data, colWidths=[3*inch, 3*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#6366f1')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
    ]))
    
    elements.append(summary_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Recommendation
    elements.append(Paragraph("Retention Recommendation", heading_style))
    elements.append(Paragraph(prediction_result['recommendation'], styles['BodyText']))
    elements.append(Spacer(1, 0.3*inch))
    
    # Customer Details
    elements.append(Paragraph("Customer Details", heading_style))
    
    # Split customer data into chunks for better table layout
    customer_items = list(customer_data.items())
    customer_data_formatted = []
    
    for i in range(0, len(customer_items), 2):
        row = []
        for j in range(2):
            if i + j < len(customer_items):
                key, value = customer_items[i + j]
                row.extend([key.replace('_', ' ').title(), str(value)])
            else:
                row.extend(['', ''])
        customer_data_formatted.append(row)
    
    customer_table = Table(customer_data_formatted, colWidths=[1.5*inch, 1.5*inch, 1.5*inch, 1.5*inch])
    customer_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e0e7ff')),
        ('BACKGROUND', (2, 0), (2, -1), colors.HexColor('#e0e7ff')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    
    elements.append(customer_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # SHAP Values Top Features
    elements.append(Paragraph("Top Feature Impacts (SHAP Analysis)", heading_style))
    
    # Get feature names from API response
    if 'feature_names' in prediction_result and prediction_result['feature_names']:
        feature_names = prediction_result['feature_names']
    else:
        # Fallback to customer data keys (will be incorrect for encoded features)
        feature_names = list(customer_data.keys())[:len(prediction_result['shap_values'])]
    
    # Pair features with SHAP values and sort by absolute value
    feature_importance = list(zip(feature_names, prediction_result['shap_values']))
    feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
    top_features = feature_importance[:10]
    
    shap_data = [['Feature', 'Impact', 'Direction']]
    for feature, value in top_features:
        # Clean up feature name for display
        display_name = feature.replace('_', ' ').title()
        direction = '↑ Increases Risk' if value > 0 else '↓ Decreases Risk'
        shap_data.append([display_name, f'{abs(value):.4f}', direction])
    
    shap_table = Table(shap_data, colWidths=[2.5*inch, 1.5*inch, 2*inch])
    shap_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#6366f1')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.white),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
    ]))
    
    elements.append(shap_table)
    
    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer


def create_batch_pdf(results, summary_stats=None):
    """
    Creates a PDF report for batch predictions.
    
    Args:
        results: list of dicts with prediction results
        summary_stats: optional dict with summary statistics
    
    Returns:
        BytesIO object containing the PDF
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=50, leftMargin=50,
                           topMargin=50, bottomMargin=18)
    
    elements = []
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=22,
        textColor=colors.HexColor('#6366f1'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#4f46e5'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    # Title
    elements.append(Paragraph("Batch Churn Prediction Report", title_style))
    elements.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Paragraph(f"Total Customers: {len(results)}", styles['Normal']))
    elements.append(Spacer(1, 0.2*inch))
    
    # Summary Statistics
    if summary_stats is None:
        # Calculate summary stats
        churn_count = sum(1 for r in results if r.get('Churn_Prediction') == 1)
        avg_prob = np.mean([r.get('Churn_Probability', 0) for r in results]) * 100
        high_risk = sum(1 for r in results if r.get('Churn_Probability', 0) > 0.7)
        
        summary_stats = {
            'total': len(results),
            'churn': churn_count,
            'safe': len(results) - churn_count,
            'avg_probability': avg_prob,
            'high_risk': high_risk
        }
    
    elements.append(Paragraph("Summary Statistics", heading_style))
    
    stats_data = [
        ['Metric', 'Value'],
        ['Total Customers', str(summary_stats.get('total', len(results)))],
        ['Predicted to Churn', str(summary_stats.get('churn', 0))],
        ['Safe Customers', str(summary_stats.get('safe', 0))],
        ['Average Churn Probability', f"{summary_stats.get('avg_probability', 0):.2f}%"],
        ['High Risk (>70%)', str(summary_stats.get('high_risk', 0))]
    ]
    
    stats_table = Table(stats_data, colWidths=[3.5*inch, 2*inch])
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#6366f1')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    
    elements.append(stats_table)
    elements.append(Spacer(1, 0.2*inch))
    
    # General Recommendations for Batch
    elements.append(Paragraph("General Recommendations", heading_style))
    
    high_risk_count = summary_stats.get('high_risk', 0)
    medium_risk_count = sum(1 for r in results if 0.4 < r.get('Churn_Probability', 0) <= 0.7)
    low_risk_count = len(results) - high_risk_count - medium_risk_count
    
    general_rec_text = f"""
    Based on the analysis of {len(results)} customers:<br/><br/>
    
    • <b>High Risk ({high_risk_count} customers)</b>: Immediate intervention required. Consider offering loyalty rewards, 
    contract upgrades, or personalized retention offers.<br/><br/>
    
    • <b>Medium Risk ({medium_risk_count} customers)</b>: Proactive engagement recommended. Send targeted 
    communications, special offers, or schedule check-in calls.<br/><br/>
    
 • <b>Low Risk ({low_risk_count} customers)</b>: Maintain current service quality. Consider engagement
    campaigns to strengthen loyalty and gather feedback.
    """
    
    elements.append(Paragraph(general_rec_text, styles['BodyText']))
    elements.append(Spacer(1, 0.2*inch))
    
    # Detailed Results Table
    elements.append(Paragraph("Detailed Predictions", heading_style))
    
    # Limit to first 50 for PDF (or paginate)
    display_results = results[:50]
    
    table_data = [['#', 'Churn', 'Probability', 'Recommendation']]
    
    for idx, result in enumerate(display_results, 1):
        churn = 'Yes' if result.get('Churn_Prediction') == 1 else 'No'
        prob = f"{result.get('Churn_Probability', 0) * 100:.1f}%"
        rec = result.get('Recommendation', 'N/A')
        # Don't truncate - let it wrap
        table_data.append([str(idx), churn, prob, Paragraph(rec, styles['Normal'])])
    
    results_table = Table(table_data, colWidths=[0.4*inch, 0.7*inch, 1*inch, 4*inch])
    results_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#6366f1')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (2, -1), 'CENTER'),
        ('ALIGN', (3, 0), (3, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
        ('BACKGROUND', (0, 1), (-1, -1), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
    ]))
    
    elements.append(results_table)
    
    if len(results) > 50:
        elements.append(Spacer(1, 0.1*inch))
        elements.append(Paragraph(f"Note: Showing first 50 of {len(results)} customers", styles['Italic']))
    
    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer
