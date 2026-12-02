
# 📊 ChurnIQ — Intelligent Customer Retention Platform

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-red)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-95.93%25-brightgreen)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9883-orange)

## 🚀 Live Demonstration

**Live Application:** https://churniq-ahmed.streamlit.app

**GitHub Repository:** https://github.com/AhmedAmir1127-M2/ChurnIQ

---

## 📌 Project Overview

ChurnIQ is an end-to-end machine learning platform designed to predict telecommunications customer churn, identify high-risk customers, and support data-driven customer retention decisions.

The platform combines predictive analytics, explainable artificial intelligence, interactive dashboards, REST API development, and database management into a single machine learning portfolio project.

## 🎯 Business Problem

Customer churn is a significant challenge for subscription-based businesses. Identifying customers who are likely to leave enables businesses to prioritize retention efforts.

ChurnIQ addresses this problem by:

- Predicting customer churn using machine learning.
- Identifying high-risk customers.
- Explaining individual predictions using SHAP.
- Providing rule-based retention recommendations.
- Supporting individual and bulk customer predictions.
- Maintaining a history of customer risk assessments.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| Analytics Dashboard | Interactive customer statistics and visualizations |
| Churn Prediction | Individual customer risk prediction |
| Bulk Prediction | Upload CSV files for batch scoring |
| Explainable AI | SHAP-based individual prediction explanations |
| Risk Classification | Low, medium and high-risk categories |
| Recommendations | Rule-based customer retention strategies |
| REST API | FastAPI endpoints for external integration |
| Database | SQLite prediction history |
| Automated Testing | Pytest-based API and validation tests |
| Cloud Deployment | Streamlit Community Cloud |

---

## 🧠 Machine Learning Models

Five classification algorithms were trained and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine
5. XGBoost

Random Forest was selected based on cross-validation ROC-AUC performance.

### Machine Learning Workflow

- Data collection
- Data cleaning
- Exploratory data analysis
- Duplicate detection
- Potential data leakage mitigation
- Feature preprocessing
- Stratified train-test splitting
- Five-fold cross-validation
- Model comparison
- Hyperparameter tuning
- Held-out test evaluation
- Explainable AI
- Model serialization
- Application deployment

---

## 📈 Final Model Performance

The selected Random Forest model achieved the following held-out test results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 95.93% |
| Precision | 87.06% |
| Recall | 86.05% |
| F1 Score | 86.55% |
| ROC-AUC | 0.9883 |
| Average Precision | 93.07% |

These results were obtained using the cleaned UCI Iranian Customer Churn dataset.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[UCI Customer Dataset] --> B[Data Cleaning and EDA]
    B --> C[Feature Preprocessing]
    C --> D[Model Training and Comparison]
    D --> E[Hyperparameter Tuning]
    E --> F[Random Forest Model]
    F --> G[Streamlit Dashboard]
    F --> H[FastAPI REST API]
    G --> I[SHAP Explainability]
    G --> J[SQLite Prediction History]
    G --> K[Bulk CSV Predictions]
    G --> L[Retention Recommendations]
```

---

## 🛠️ Technology Stack

### Machine Learning
- Scikit-learn
- Random Forest
- XGBoost
- SHAP
- Joblib

### Programming and Data Analysis
- Python
- Pandas
- NumPy
- Matplotlib
- Plotly

### Application Development
- Streamlit
- FastAPI
- Uvicorn
- SQLite

### Software Engineering
- Pytest
- HTTPX
- Git
- GitHub

### Development and Deployment
- Google Colab
- Visual Studio Code
- Streamlit Community Cloud

---

## 📂 Project Structure

```text
ChurnIQ/
│
├── app.py
├── api.py
├── database.py
├── test_api.py
├── churn_model.pkl
├── feature_names.pkl
├── customer_data.csv
├── model_comparison.csv
├── feature_importance.csv
├── model_metrics.json
├── ChurnIQ_Machine_Learning.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

The project uses the Iranian Customer Churn dataset from the UCI Machine Learning Repository.

- Original records: 3,150
- Cleaned records: 2,822
- Input features: 13
- Target variable: Customer churn
- Problem type: Binary classification

During preprocessing, exact duplicate records and ambiguous identical-feature records were excluded to reduce potential data leakage.

Dataset source:

https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset

---

## 💻 Local Installation

### 1. Clone the repository

```bash
git clone https://github.com/AhmedAmir1127-M2/ChurnIQ.git
cd ChurnIQ
```

### 2. Create a Python 3.12 virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

---

## 🔌 REST API

Start the FastAPI backend:

```bash
python -m uvicorn api:app --reload
```

Interactive API documentation:

http://localhost:8000/docs

### Available API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Application information |
| GET | /health | API health check |
| GET | /metrics | Model performance |
| GET | /sample | Sample customer information |
| POST | /predict | Customer churn prediction |

### Example API Response

```json
{
  "prediction": 1,
  "customer_status": "Likely to churn",
  "churn_score": 0.856,
  "churn_score_percentage": 85.6,
  "risk_level": "High"
}
```

The response above is an illustrative example.

---

## 🔍 Explainable AI

ChurnIQ integrates SHAP to explain how customer features contribute to individual model predictions.

The explanation allows users to identify factors that increase or decrease the predicted churn score.

This improves model interpretability and supports transparent decision-making.

---

## 🗄️ Database Integration

SQLite is used to store individual dashboard prediction records, including:

- Prediction timestamp
- Customer input features
- Churn score
- Predicted customer status
- Risk classification

The prediction history dashboard supports filtering and CSV export.

---

## 🧪 Automated Testing

Run the automated API tests:

```bash
python -m pytest test_api.py -v
```

The test suite covers:

- API health and availability
- Model performance endpoints
- Valid customer predictions
- Missing input features
- Invalid input validation
- Risk classification thresholds
- Prediction consistency

---

## ⚠️ Project Limitations

- The model was evaluated on a single historical telecommunications dataset.
- Real-world generalization has not been independently established.
- Churn scores are not calibrated probabilities.
- Risk thresholds are heuristic business rules.
- Retention recommendations are not experimentally validated.
- SQLite cloud storage should be treated as temporary demonstration storage.
- FastAPI is available for local execution but is not separately hosted.
- This application is a portfolio prototype, not a production enterprise system.

---

## 🔮 Future Improvements

- Docker containerization
- Continuous integration and deployment
- Model drift monitoring
- MLflow experiment tracking
- Probability calibration
- PostgreSQL database integration
- Authentication and authorization
- Independent external model validation
- Production API deployment

---

## 👨‍💻 Author

**Ahmed Amir**

Machine Learning & Artificial Intelligence Portfolio Project

GitHub: https://github.com/AhmedAmir1127-M2

---

⭐ If you find this project interesting, consider starring the repository.
