document.addEventListener('DOMContentLoaded', () => {

    let shapChartInstance = null;
    let currentPredictionData = null;
    let currentBatchFile = null;

    // Single Prediction
    const predictForm = document.getElementById('predictForm');
    const loading = document.getElementById('loading');
    const resultCard = document.getElementById('resultCard');

    predictForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        // Show loading, hide results
        loading.style.display = 'block';
        resultCard.style.display = 'none';

        const formData = new FormData(predictForm);
        const data = Object.fromEntries(formData.entries());

        // Convert numeric fields
        data.SeniorCitizen = parseInt(data.SeniorCitizen);
        data.tenure = parseInt(data.tenure);
        data.MonthlyCharges = parseFloat(data.MonthlyCharges);
        data.TotalCharges = parseFloat(data.TotalCharges);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'Prediction failed');
            }

            const result = await response.json();
            currentPredictionData = data; // Store for PDF generation
            displaySingleResult(result);
        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            loading.style.display = 'none';
        }
    });

    function displaySingleResult(result) {
        // Show result card
        loading.style.display = 'none';
        resultCard.style.display = 'block';

        // Churn Badge - Use risk_level from API
        const churnBadge = document.getElementById('churnBadge');
        const riskLevel = result.risk_level || "Unknown";  // Safe, Medium Risk, or High Risk

        churnBadge.textContent = `✓ ${riskLevel.toUpperCase()}`;

        // Apply appropriate styling based on risk level
        churnBadge.className = 'churn-badge';
        if (riskLevel === "High Risk") {
            churnBadge.classList.add('churn-yes');  // Red styling
        } else if (riskLevel === "Medium Risk") {
            churnBadge.style.background = 'linear-gradient(135deg, #f59e0b, #d97706)';  // Orange styling
            churnBadge.style.color = 'white';
            churnBadge.style.boxShadow = '0 8px 20px rgba(245, 158, 11, 0.3)';
        } else {
            churnBadge.classList.add('churn-no');  // Green styling
        }

        // Churn Probability
        document.getElementById('churnProb').textContent = `${(result.churn_probability * 100).toFixed(1)}%`;

        // Recommendation
        document.getElementById('recommendation').textContent = result.recommendation;

        // Enable PDF download button
        document.getElementById('downloadPdfBtn').style.display = 'inline-block';

        // SHAP Chart
        displayShapChart(result.shap_values, result.feature_names);
    }

    function displayShapChart(shapValues, featureNames) {
        // Use provided feature names or fallback to generic names
        if (!featureNames || featureNames.length === 0) {
            featureNames = shapValues.map((_, index) => `Feature ${index}`);
        }

        // Create array of {name, value} and sort by absolute value
        const features = shapValues.map((value, index) => ({
            name: featureNames[index] || `Feature ${index}`,
            value: value
        })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 10);

        const labels = features.map(f => f.name);
        const values = features.map(f => f.value);
        const colors = values.map(v => v > 0 ? 'rgba(239, 68, 68, 0.7)' : 'rgba(16, 185, 129, 0.7)');

        // Destroy previous chart if exists
        if (shapChartInstance) {
            shapChartInstance.destroy();
        }

        const ctx = document.getElementById('shapChart').getContext('2d');
        shapChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'SHAP Value',
                    data: values,
                    backgroundColor: colors,
                    borderColor: values.map(v => v > 0 ? 'rgba(239, 68, 68, 1)' : 'rgba(16, 185, 129, 1)'),
                    borderWidth: 2
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: {
                        display: false
                    },
                    title: {
                        display: true,
                        text: 'Top 10 Features Impact on Churn Prediction',
                        font: {
                            size: 14,
                            weight: 'bold'
                        },
                        color: '#334155'
                    },
                    tooltip: {
                        callbacks: {
                            label: function (context) {
                                const value = context.parsed.x;
                                const impact = value > 0 ? 'Increases' : 'Decreases';
                                return `${impact} churn risk: ${Math.abs(value).toFixed(3)}`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        title: {
                            display: true,
                            text: 'Impact on Churn Prediction',
                            font: {
                                weight: 'bold'
                            }
                        },
                        grid: {
                            color: 'rgba(0, 0, 0, 0.05)'
                        }
                    },
                    y: {
                        grid: {
                            display: false
                        }
                    }
                }
            }
        });
    }

    // Batch Prediction
    const uploadBtn = document.getElementById('uploadBtn');
    uploadBtn.addEventListener('click', async () => {
        const fileInput = document.getElementById('csvFile');
        if (fileInput.files.length === 0) {
            alert('Please select a CSV file');
            return;
        }

        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        uploadBtn.disabled = true;
        uploadBtn.innerHTML = '<i class="fas fa-spinner fa-spin icon"></i>Processing...';

        try {
            const response = await fetch('/predict_batch', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'Batch prediction failed');
            }

            const results = await response.json();
            currentBatchFile = fileInput.files[0]; // Store for PDF generation
            displayBatchResults(results);
        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.innerHTML = '<i class="fas fa-upload icon"></i>Upload & Predict';
        }
    });

    function displayBatchResults(results) {
        document.getElementById('batchResults').style.display = 'block';
        const tbody = document.getElementById('resultsTableBody');
        tbody.innerHTML = '';

        // Limit to first 100 rows for performance
        results.slice(0, 100).forEach((row, index) => {
            const tr = document.createElement('tr');

            // Use Risk_Level from API response
            const riskLevel = row.Risk_Level || "Unknown";
            let riskBadgeClass = 'bg-secondary';
            if (riskLevel === "High Risk") {
                riskBadgeClass = 'bg-danger';
            } else if (riskLevel === "Medium Risk") {
                riskBadgeClass = 'bg-warning';
            } else if (riskLevel === "Safe") {
                riskBadgeClass = 'bg-success';
            }

            const riskBadge = `<span class="badge ${riskBadgeClass}">${riskLevel}</span>`;

            tr.innerHTML = `
                <td><strong>${index + 1}</strong></td>
                <td>${riskBadge}</td>
                <td><strong>${(row.Churn_Probability * 100).toFixed(1)}%</strong></td>
                <td>${row.Recommendation}</td>
            `;
            tbody.appendChild(tr);
        });

        // Scroll to results
        document.getElementById('batchResults').scrollIntoView({ behavior: 'smooth' });

        // Enable PDF download button
        document.getElementById('downloadBatchPdfBtn').style.display = 'inline-block';
    }

    // PDF Download for Single Customer
    document.getElementById('downloadPdfBtn').addEventListener('click', async () => {
        if (!currentPredictionData) {
            alert('No prediction data available');
            return;
        }

        try {
            const response = await fetch('/predict/pdf', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(currentPredictionData)
            });

            if (!response.ok) throw new Error('PDF generation failed');

            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'churn_prediction_report.pdf';
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            document.body.removeChild(a);
        } catch (error) {
            alert('Error generating PDF: ' + error.message);
        }
    });

    // PDF Download for Batch
    document.getElementById('downloadBatchPdfBtn').addEventListener('click', async () => {
        if (!currentBatchFile) {
            alert('No batch data available');
            return;
        }

        try {
            const formData = new FormData();
            formData.append('file', currentBatchFile);

            const response = await fetch('/predict_batch/pdf', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) throw new Error('PDF generation failed');

            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'batch_churn_predictions.pdf';
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            document.body.removeChild(a);
        } catch (error) {
            alert('Error generating PDF: ' + error.message);
        }
    });

});
