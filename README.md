# Load Type Classification Using Time-Series Energy Data

## 1. Introduction

This project presents a **time-aware machine learning pipeline** for classifying electrical load conditions into three categories: **Light Load**, **Medium Load**, and **Maximum Load**. The classification is performed using historical operational and environmental energy data.

The solution emphasizes:

* Correct handling of **time-series data**
* Robust preprocessing for **real-world, noisy datasets**
* **Leakage-free evaluation**
* Model **interpretability** over artificially inflated performance

---

## 2. Problem Statement

Given timestamped electrical system measurements, the objective is to **classify the operating load condition** of the system at each time interval.

This is formulated as a **multi-class supervised classification problem** with temporal dependency.

---

## 3. Dataset Description

### Features

The dataset consists of the following input variables:

* `Usage_kWh` – Electrical energy consumption
* `Lagging_Current_Reactive_Power_kVarh`
* `Leading_Current_Reactive_Power_kVarh`
* `CO2(tCO2)` – Carbon dioxide emissions
* `Lagging_Current_Power_Factor`
* `Leading_Current_Power_Factor`
* `NSM` – Number of seconds from midnight
* `Date_Time` – Timestamp (contains mixed date formats)

### Target Variable

* `Load_Type`

  * `Light_Load`
  * `Medium_Load`
  * `Maximum_Load`

---

## 4. Methodology

### 4.1 Data Cleaning and Preprocessing

* Column names are standardized by removing:

  * Extra whitespace
  * Newline characters
  * Invalid characters
* The `Date_Time` column is parsed using a robust datetime parser to handle mixed formats.
* Rows with invalid timestamps are safely removed.

---

### 4.2 Feature Engineering

From the timestamp, the following temporal features are extracted:

* Hour of day
* Day of month
* Month

The raw timestamp column is dropped after feature extraction to avoid redundancy.

---

### 4.3 Train–Test Splitting

* The dataset is split **chronologically** using an **80% train / 20% test** ratio.
* This preserves the temporal structure of the data and prevents information leakage.
* Random shuffling is intentionally avoided.

---

### 4.4 Model Selection

A **Random Forest Classifier** is used due to:

* Its ability to model non-linear relationships
* Robustness to noisy tabular data
* Built-in support for class imbalance via weighted training
* Strong interpretability through feature importance

---

### 4.5 Evaluation Metrics

The model is evaluated using:

* Overall Accuracy
* Precision, Recall, and F1-Score (per class)
* Confusion Matrix
* Feature Importance analysis

---

## 5. Results and Observations

* Overall accuracy is approximately **73%**.
* `Light_Load` is identified with very high precision and recall.
* Moderate confusion exists between `Medium_Load` and `Maximum_Load`, which is expected due to overlapping electrical characteristics.
* The performance reflects **realistic system behavior** rather than overfitted results.

| Class            | Precision | Recall | F1-Score | Support |
|------------------|-----------|--------|----------|---------|
| Light_Load       | 1.00      | 0.92   | 0.95     | 3,705   |
| Maximum_Load     | 0.44      | 0.44   | 0.44     | 1,416   |
| Medium_Load      | 0.51      | 0.58   | 0.54     | 1,888   |
| **Accuracy**     |           |        | **0.73** | 7,009   |
| **Macro Avg**    | 0.65      | 0.65   | 0.65     | 7,009   |
| **Weighted Avg** | 0.75      | 0.73   | 0.74     | 7,009   |



![Confusion Matrix](Energy_CM.png)


![Feature Importance](Energy_FI.png)
---

## 6. Key Design Considerations

* **Time-aware evaluation** was prioritized over random splitting.
* No future information was used during training.
* Feature engineering was kept simple and interpretable.
* The model favors **honest generalization** rather than inflated accuracy.

---

## 7. Project Structure

```
Energy/
│
├── data/
│   └── load_data.csv
├── venv
├── Energy_CM.png
├── Energy_FI.png
├── README.md
└── solution.py
```

---

## 8. Execution Instructions

1. Ensure the dataset is placed in the `data/` directory.
2. Run the script:

```bash
python solution.py
```

The script will:

* Train the model
* Print evaluation metrics
* Display the confusion matrix
* Visualize feature importance

---

## 9. Conclusion

This project demonstrates a correct approach to time-series load classification. The achieved performance is constrained by the inherent overlap in class definitions and reflects a realistic upper bound given the available data.

The solution prioritizes correctness, transparency, and reproducibility, making it suitable for academic submission and professional review.

---

## 10. Author

**Pawan Kumar chaurasia**

