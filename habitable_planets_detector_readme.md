# Habitable Planets Detector

This project uses machine learning techniques to analyze exoplanet data and identify planets that may be potentially habitable based on their physical and orbital characteristics.

## Overview
The goal of this project is to build and evaluate classification models that can predict whether an exoplanet is habitable. Multiple machine learning models are trained, compared, and the best-performing model is used for final predictions.

## Project Structure
- **Final Model Creation.py** – Handles data preprocessing, model training, and saving the best-performing model.
- **Model_Comparison_Final.py** – Compares different machine learning models based on evaluation metrics.
- **Prediction Program.py** – Uses the trained model to make habitability predictions for new input data.

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib / Seaborn (for visualization, if applicable)

## How to Run
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install numpy pandas scikit-learn matplotlib seaborn
   ```
3. Run `Model_Comparison_Final.py` to compare models.
4. Run `Final Model Creation.py` to train and save the final model.
5. Use `Prediction Program.py` to predict the habitability of new exoplanet data.

## Output
- Model performance metrics such as accuracy, precision, recall, and F1-score.
- Predictions indicating whether an exoplanet is potentially habitable or not.

## Use Case
This project is intended for educational and research purposes, demonstrating how machine learning can be applied to astrophysical datasets for habitability analysis.

## Author
Rohan

