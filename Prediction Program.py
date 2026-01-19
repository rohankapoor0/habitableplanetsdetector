import pandas as pd
import joblib

# Load the trained SVM pipeline
model = joblib.load("svm_habitability_model.pkl")
print("Loaded SVM habitability model.")

# Load user CSV
user_file = input("Enter path to CSV file with planet data: ")
user_df = pd.read_csv(user_file)

# Check for required columns and extract required feature names from the preprocessor
preprocessor = model.named_steps["preprocessor"]
numeric_cols = preprocessor.transformers_[0][2]
categorical_cols = preprocessor.transformers_[1][2]
required_columns = list(numeric_cols) + list(categorical_cols)

missing_cols = [col for col in required_columns if col not in user_df.columns]
if missing_cols:
    print("\nWarning: The following required columns are missing from your CSV and will be treated as all NaN:")
    print(missing_cols)
    # Add them as NaN so the pipeline can still process
    for col in missing_cols:
        user_df[col] = pd.NA

# Make predictions
preds = model.predict(user_df)
proba = model.predict_proba(user_df)

confidences = [proba[i, pred] for i, pred in enumerate(preds)]

# Prepare output
output_df = user_df.copy()
output_df["Predicted_Habitability"] = preds
output_df["Confidence"] = confidences
output_df["Predicted_Habitability"] = output_df["Predicted_Habitability"].map({0: "Not Habitable", 1: "Habitable"})

# Display results
print("\nPredictions with confidence scores:")
print(output_df[["Predicted_Habitability", "Confidence"]])

# Optional CSV export
save_file = input("\nDo you want to save the results to a CSV? (y/n): ").lower()
if save_file == "y":
    output_csv = input("Enter filename to save results (e.g., predictions.csv): ")
    output_df.to_csv(output_csv, index=False)
    print(f"Results saved to {output_csv}")
