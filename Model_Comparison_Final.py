import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

# Load dataset
df = pd.read_csv("phl_exoplanet_catalog_2019.csv")

# Target processing
df["P_HABITABLE"] = df["P_HABITABLE"].replace({2: 1}) # convert to binary
df = df.dropna(subset=["P_HABITABLE"])

y = df["P_HABITABLE"].astype(int)
X = df.drop(columns=["P_HABITABLE"])

print("Class distribution:")
print(y.value_counts())

# Remove irrelevant categorical features
irrelevant_categorical = [
    "P_NAME", "S_NAME", "S_CONSTELLATION",
    "DISCOVERY_METHOD", "DISCOVERY_YEAR",
    "P_DISCOVERY_FACILITY"
]

X = X.drop(columns=irrelevant_categorical, errors="ignore")

# Define feature types
categorical_features = [
    "P_TYPE",      # planet class
    "S_TYPE",      # star spectral type
    "P_HZ_CLASS"   # habitable zone category
]

categorical_features = [c for c in categorical_features if c in X.columns]

numeric_features = X.select_dtypes(include="number").columns.tolist()

# Preprocessing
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
feature_selector = SelectKBest(
    score_func=f_classif,
    k=15
)

# Models and hyperparameters
models = {
    "Logistic_Regression": {
        "model": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ),
        "params": {
            "model__C": [0.01, 0.1, 1, 10]
        }
    },
    "SVM(RBF)": {
        "model": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42
        ),
        "params": {
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", 0.01, 0.1]
        }
    },
    "Random_Forest": {
        "model": RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        ),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20]
        }
    }
}

# Stratified K-Fold CV
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Training & evaluation
results = []

for name, config in models.items():
    print(f"\n=== {name} ===")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("selector", feature_selector),
        ("model", config["model"])
    ])

    grid = GridSearchCV(
        pipeline,
        param_grid=config["params"],
        scoring="f1",
        cv=cv,
        n_jobs=-1
    )

    grid.fit(X, y)

    best_model = grid.best_estimator_

    # Cross-validated predictions
    acc = []
    prec = []
    rec = []
    f1 = []
    auc = []

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]

        acc.append(accuracy_score(y_test, y_pred))
        prec.append(precision_score(y_test, y_pred, zero_division=0))
        rec.append(recall_score(y_test, y_pred, zero_division=0))
        f1.append(f1_score(y_test, y_pred, zero_division=0))
        auc.append(roc_auc_score(y_test, y_proba))

    results.append({
        "Model": name,
        "Accuracy": np.mean(acc),
        "Precision": np.mean(prec),
        "Recall": np.mean(rec),
        "F1 Score": np.mean(f1),
        "ROC AUC": np.mean(auc),
        "Best Hyperparameters": grid.best_params_
    })

# Results table
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="F1 Score", ascending=False)

print("\n=== Final Model Comparison ===")
print(results_df.to_string(index=False))

# Set Model column as index for plotting
plot_df = results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]]

# Plot
ax = plot_df.plot(kind="bar", figsize=(10,6), width=0.75)

plt.title("Comparison of Models on Exoplanet Habitability")
plt.ylabel("Score")
plt.ylim(0, 1.05)  # Slightly above 1 for better visualization

# Make x-axis labels shorter if needed
ax.set_xticklabels([m.split()[0] for m in plot_df.index], rotation=0)

plt.legend(title="Metrics")
plt.tight_layout()
plt.show()