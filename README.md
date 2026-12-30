# Heart Disease Prediction — Machine Learning Full Pipeline

A reproducible educational ML workflow using the UCI Heart Disease dataset.

## 1. Dataset
Download the UCI Heart Disease dataset (ID 45) from:
https://archive.ics.uci.edu/dataset/45/heart+disease

Put a CSV named `heart_disease.csv` in `data/`. The code also attempts to fetch UCI dataset ID 45 through `ucimlrepo` when the CSV is absent. The common Cleveland version has 303 records and 13 predictors. The target is converted to binary: `0` = no disease, values `1–4` = disease.

If you use a different CSV, ensure it contains a target column named `num`, `target`, or `HeartDisease` (case-insensitive). See `src/data_utils.py` for supported column handling.

## 2. Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Run the workflow
```bash
python src/run_pipeline.py
```
Outputs are written to `results/` and the fitted pipeline to `models/final_model.pkl`.
Open the six notebooks in `notebooks/` for step-by-step analysis.

## 4. Run Streamlit
```bash
streamlit run ui/app.py
```
The app loads `models/final_model.pkl`. Run the pipeline first. The app is an educational risk-estimation demo, not a medical diagnostic tool.

## 5. Ngrok (optional)
Keep Streamlit running on port 8501, then in a second terminal:
```bash
ngrok http 8501
```
Copy the HTTPS forwarding URL from the Ngrok terminal. Do not publish personal health data or API tokens.

## 6. GitHub
```bash
git init
git add .
git commit -m "Complete heart disease ML pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/heart-disease-ml.git
git push -u origin main
```
Do not commit private data, credentials, or large generated artifacts unless permitted by your course rules.

## Methodology notes
- The test set is held out before fitting preprocessing or feature selection.
- Imputation, encoding, scaling, and the classifier are wrapped in a scikit-learn Pipeline to reduce leakage.
- PCA is demonstrated separately on standardized numeric features; it is not automatically forced into the final classifier because PCA can reduce interpretability.
- Chi-square is applied to non-negative transformed features.
- Clustering is exploratory and does not establish clinical subtypes.
- Dataset size is small; scores can vary by split. Report cross-validation and test metrics, not accuracy alone.
