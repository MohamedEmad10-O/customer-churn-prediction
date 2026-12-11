# 📉 Customer Churn Intelligence

🔗 Live app: https://customer-churn-mohamed-emad.streamlit.app

End-to-end machine learning project that predicts which telco customers are about to leave,
explains why, and suggests retention actions, delivered as an interactive Streamlit dashboard.

## Dashboard
| Tab | What it shows |
|---|---|
| 📊 Overview | KPIs, churn by contract / tenure / payment / services, filters, key insights |
| 🤖 Model Performance | Train vs test metrics, confusion matrix, ROC curve, feature importance |
| 🔮 Predict a Customer | Churn probability gauge, risk level and a retention playbook |
| 📁 Batch Scoring | Upload a CSV, score every customer, download the results |

## Model
Pipeline: `OneHotEncoder` + `StandardScaler` + `XGBClassifier` (`scale_pos_weight=2.8`),
tuned with `GridSearchCV` on **F1**.

| Set | Accuracy | Precision | Recall (churn) | F1 (churn) | ROC-AUC |
|---|---|---|---|---|---|
| Test | 0.76 | 0.53 | 0.81 | 0.64 | 0.85 |

The data is imbalanced (73% stay / 27% churn), so the model is chosen on recall/F1 for churners,
not accuracy. Missing a churner costs more than a false alarm.

**Top drivers:** contract type, tenure, internet service (fiber), total charges, payment method.

## Run locally
```bash
pip install -r requirements.txt
python train.py          # optional: retrains and rewrites churn_model.pkl + model_report.json
streamlit run app.py
```

## Project files
- `Customer Churn.ipynb`: EDA, preprocessing, model selection
- `train.py`: reproducible training script
- `app.py`: Streamlit dashboard
- `churn_model.pkl`, `model_report.json`: trained model and evaluation report

🔗 Live app: https://customer-churn-mohamed-emad.streamlit.app

Dataset: IBM Telco Customer Churn.
