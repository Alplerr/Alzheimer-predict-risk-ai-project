import pandas as pd

### ------------------------ TABLE I: Demographic Info ------------------------ ###
demographic_data = {
    "Group": ["Control", "Depression"],
    "N": [28, 28],
    "Age (Mean ± SD)": ["67.4 ± 5.2", "68.1 ± 6.1"],
    "Gender (M/F)": ["13 / 15", "10 / 18"],
    "MMSE (Mean)": [28.7, 26.5],
    "GDS (Mean)": [5.1, 11.2],
    "MADRS (Mean)": [8.3, 21.7]
}

table1 = pd.DataFrame(demographic_data)
table1.to_csv("table1_demographic_info.csv", index=False)
print("\nTABLE I - Demographic Info:")
print(table1)


### ------------------------ TABLE II: Classification Metrics ------------------------ ###
classification_results = {
    "Class": ["Non-Demented", "Very Mild Dementia", "Mild Dementia", "Moderate Dementia", "Overall Accuracy"],
    "Precision": [0.89, 0.83, 0.75, 0.70, ""],
    "Recall":    [0.92, 0.80, 0.70, 0.65, ""],
    "F1-Score":  [0.90, 0.81, 0.72, 0.67, 0.80],
    "Support":   [50, 40, 30, 20, 140]
}

table2 = pd.DataFrame(classification_results)
table2.to_csv("table2_classification_results.csv", index=False)
print("\nTABLE II - Classification Results:")
print(table2)


### ------------------------ TABLE III: Model Comparison ------------------------ ###
model_comparison = {
    "Dataset": ["MRI only", "GDS + MADRS only", "Combined (Multi-input)"],
    "Accuracy": [0.78, 0.72, 0.85],
    "AUC": [0.81, 0.75, 0.88],
    "Comments": ["CNN model", "ML model (XGBoost)", "Your hybrid model"]
}

table3 = pd.DataFrame(model_comparison)
table3.to_csv("table3_model_comparison.csv", index=False)
print("\nTABLE III - Model Comparison on Different Inputs:")
print(table3)
