import os, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATA_FILE = "ObesityDataSet_raw_and_data_sinthetic.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# Find the uploaded obesity dataset, including filenames with (1)
matches = list(
    BASE_DIR.glob("ObesityDataSet_raw_and_data_sinthetic*.csv")
)

if not matches:
    raise FileNotFoundError(
        "Obesity dataset not found in the project folder!"
    )

DATA_FILE = matches[0]

print("Dataset found:", DATA_FILE.name)

# Load dataset
df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

if df.shape != (2111, 17):
    raise ValueError(
        f"Incorrect dataset shape: {df.shape}"
    )

if df.shape != (2111, 17):
    raise ValueError(f"Unexpected dataset shape: {df.shape}")

if "family_history_with_overweight " in df.columns:
    df.rename(columns={"family_history_with_overweight ": "family_history_with_overweight"}, inplace=True)

required = ["Age","Gender","Height","Weight","CALC","FAVC","FCVC","NCP","SCC","SMOKE",
            "family_history_with_overweight","CH2O","FAF","TUE","CAEC","MTRANS","NObeyesdad"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["BMI"] = df["Weight"] / (df["Height"] ** 2)
FEATURES = ["Age","Gender","Height","Weight","CALC","FAVC","FCVC","NCP","SCC","SMOKE",
            "family_history_with_overweight","CH2O","FAF","TUE","CAEC","MTRANS","BMI"]

X = df[FEATURES]
encoder = LabelEncoder()
y = encoder.fit_transform(df["NObeyesdad"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

cat = X_train.select_dtypes(include=["object","category"]).columns.tolist()
num = X_train.select_dtypes(include=["number"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), num),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)
])

classifiers = {
    "xgboost_pipeline.pkl": XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        objective="multi:softprob", eval_metric="mlogloss",
        random_state=42, n_jobs=-1
    ),
    "random_forest_pipeline.pkl": RandomForestClassifier(
        n_estimators=500, random_state=42, n_jobs=-1
    ),
    "svm_pipeline.pkl": SVC(
        C=10, kernel="rbf", gamma="scale", probability=True, random_state=42
    )
}

for filename, clf in classifiers.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    print("Training:", filename)
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, os.path.join(MODEL_DIR, filename))

joblib.dump(encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
print("All models saved successfully.")
print("Classes:", list(encoder.classes_))
