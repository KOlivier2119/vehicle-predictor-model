# Django Machine Learning Lab – Vehicle Analytics

A simple Django web app that demonstrates end-to-end machine learning workflows using a vehicle dataset. It includes:

- **Exploratory Data Analysis** (EDA)
- **Regression** model to predict vehicle selling price
- **Classification** model to predict income category
- **Clustering** model to segment clients into tiers

All models are trained automatically the first time a page is accessed, and results are rendered directly in the browser.

---

## 🧩 Project Structure

- manage.py – Django project entrypoint
- config/ – Django settings, URLs, and WSGI/ASGI configuration
- predictor/ – Main app containing views, templates, and evaluation logic
- model_generators/ – ML training pipelines (regression, classification, clustering)
- dummy-data/vehicles_ml_dataset.csv – Dataset used for training and evaluation
- db.sqlite3 – Default SQLite database (used minimally)

---

## 📦 Requirements

- Python **3.11+** (recommended)
- pip

Install dependencies:

```powershell
pip install -r requirements.txt
```

---

## 🚀 Running the App

From the project root:

1) (Optional) Create and activate a virtual environment:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

2) Run the server:

```powershell
python manage.py runserver
```

3) Open in your browser:

- http://127.0.0.1:8000/

---

## 🧪 Key Pages (What to Test)

### 1) Data Exploration

- URL: / or /data_exploration
- Displays:
  - First rows of the dataset
  - Summary statistics (mean, std, min, max, etc.)

### 2) Regression (Price Prediction)

- URL: /regression_analysis
- Enter values and submit to see:
  - A predicted selling price
  - R² score and prediction comparison table

### 3) Classification (Income Level)

- URL: /classification_analysis
- Enter feature values and submit to see:
  - Predicted income category
  - Model accuracy and comparison results

### 4) Clustering (Client Segmentation)

- URL: /clustering_analysis
- Enter values and submit to see:
  - Predicted client cluster (Economy / Standard / Premium / …)
  - Silhouette score and cluster summary

---

## 🧠 How Models Work

### Training

Models are trained on-demand when a serialized model file is missing. Trained artifacts are stored here:

- Regression: model_generators/regression/regression_model.pkl
- Classification: model_generators/classification/classification_model.pkl
- Clustering: model_generators/clustering/clustering_model.pkl

To retrain from scratch, delete those .pkl files and refresh the corresponding page.

### Clustering CV (Coefficient of Variation)

The clustering  cv metric is computed from silhouette samples as:

```python
cv = np.std(silhouette_samples) / np.mean(silhouette_samples)
```

---

## 🧰 Development Notes

### Running Migrations (Optional)

This project does not rely heavily on the database, but you can run migrations:

```powershell
python manage.py migrate
```

### Common Troubleshooting

- **Blank/500 error on EDA page**: ensure dummy-data/vehicles_ml_dataset.csv exists.
- **Import errors**: run pip install -r requirements.txt in the active venv.
- **Port already in use**:

```powershell
python manage.py runserver 8001
```

---

## ✅ Notes

- The app is intentionally lightweight and designed as an educational lab for ML workflows in Django.
- Model training is deterministic via fixed random seeds (where applicable).

---

Enjoy exploring vehicle analytics! 🚗📊
