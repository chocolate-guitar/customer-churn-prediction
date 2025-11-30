# Dataset

This directory contains the customer churn dataset used for training the model.

## Dataset (Not included in Git - too large)

The dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv` is excluded from the repository due to size.

## Download Dataset

You can download the dataset from:
- **Kaggle**: [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Direct Download**: [IBM Sample Data](https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113)

## Dataset Details

- **File**: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size**: ~1MB
- **Rows**: 7,043 customers
- **Columns**: 21 features

## Usage

After downloading, place the CSV file in this directory:
```
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Then run the training pipeline:
```bash
python src/train_pipeline.py
```
