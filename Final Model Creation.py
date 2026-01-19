import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
import joblib

# Load dataset
df = pd.read_csv("phl_exoplanet_catalog_2019.csv")

# Convert target to binary (0 = not habitable, 1 = habitable/potentially habitable)
df["P_HABITABLE"] = df["P_HABITABLE"].replace({2: 1})
df = df.dropna(subset=["P_HABITABLE"])
y = df["P_HABITABLE"].astype(int)
X = df.drop(columns=["P_HABITABLE"])

# Remove irrelevant categorical columns
irrelevant_categorical = [
    "P_NAME", "S_NAME", "S_CONSTELLATION",
    "DISCOVERY_METHOD", "DISCOVERY_YEAR",
    "P_DISCOVERY_FACILITY"
]
X = X.drop(columns=irrelevant_categorical, errors="ignore")

# Define categorical features
categorical_features = [
    "P_TYPE",      # planet class
    "S_TYPE",      # star spectral type
    "P_HZ_CLASS"   # habitable zone category
]
categorical_features = [c for c in categorical_features if c in X.columns]

# Numeric features
numeric_features = X.select_dtypes(include="number").columns.tolist()

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Feature selection
feature_selector = SelectKBest(score_func=f_classif, k=15)

# Build the pipeline with SVM
svm_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("selector", feature_selector),
    ("model", SVC(
        kernel="rbf",
        C=10,           # best hyperparameter from your earlier grid search
        gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42
    ))
])

# Train the model
svm_pipeline.fit(X, y)

# Save the trained pipeline
joblib.dump(svm_pipeline, "svm_habitability_model.pkl")
print("Trained SVM pipeline saved as 'svm_habitability_model.pkl'.")