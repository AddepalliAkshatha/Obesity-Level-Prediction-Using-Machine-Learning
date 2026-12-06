# Obesity Level Prediction Using Machine Learning

A Flask-based demonstration website for predicting one of seven obesity-level classes using XGBoost, Random Forest, SVM, and a weighted soft-voting ensemble.

## Project contents

- `app.py` — Flask application and prediction endpoint.
- `train_models.py` — trains the three classifiers and saves model pipelines.
- `templates/index.html` — website interface.
- `static/style.css` — website styling.
- `static/script.js` — browser-side form and prediction behavior.
- `requirements.txt` — Python dependencies.

## Dataset required

Download the UCI dataset, then place the CSV file in this folder with this exact name:

`ObesityDataSet_raw_and_data_sinthetic.csv`

The dataset is not included in this repository. Check the dataset's UCI page and license/terms before redistributing it.

## Run locally (Windows)

1. Install Python 3.10 or later.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

4. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

5. Train and save the model files:

   ```powershell
   python train_models.py
   ```

6. Start the website:

   ```powershell
   python app.py
   ```

7. Open `http://127.0.0.1:5000` in your browser.

## Model ensemble

The demo combines predicted class probabilities using these weights:

- XGBoost: 3
- Random Forest: 2
- SVM: 1

## Important research note

This website training script currently uses Height, Weight, and derived BMI as model inputs. Because these measurements are closely related to obesity-level labels, this is a full-feature demonstration and may involve target leakage. Do not present its results as the leakage-aware experiment unless the website code and evaluation have been updated to match that experiment. Report only metrics reproduced from your final, saved evaluation notebook/script and fixed test split.

## Limitations

- The CSV dataset and trained `.pkl` model artifacts are generated locally and are not included in this repository.
- The website requires the model files produced by `train_models.py` before `app.py` can start.
- This is a local demonstration; it is not a medical diagnostic tool or a substitute for professional medical advice.
