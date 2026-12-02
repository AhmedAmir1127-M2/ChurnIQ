# ChurnIQ
A telecom customer churn portfolio prototype using a trained Random Forest pipeline and Streamlit. Dataset: [UCI Iranian Churn](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).

## Run locally (Windows)
Extract this ZIP, open CMD in the extracted folder, and run:
```cmd
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Use the same Python and package versions as training when possible. Model pickle files should only be loaded from trusted sources. The model, metrics, and data were supplied by the original Colab export; evaluation was not independently reproduced. Add your original Colab notebook to the repository for reproducibility. Do not use the demo for real customer decisions without independent validation.

## Features
Historical analytics, individual and batch scoring, downloadable predictions, saved evaluation metrics and feature importance, rule-based retention suggestions.

## Limitations
No verified calibration, external validation, live monitoring, or causal retention analysis. No customer IDs to establish independence. SHAP plots and FastAPI are not integrated in this version.
