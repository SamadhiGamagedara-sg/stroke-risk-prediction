# 🩺 Stroke Risk Prediction and Recommendation System

A machine learning-based web application that estimates stroke risk using patient demographic and health-related information. The system uses **Random Forest**, **SMOTE**, and **classification threshold tuning**, with a **Streamlit** interface for interactive predictions.

## 🎯 Project Objective

The main objective of this project is to develop a machine learning system that can identify patients with a higher predicted risk of stroke based on available health and demographic factors.

The system also provides general recommendations based on the patient's entered risk factors.

## 📊 Dataset

The project uses the **Healthcare Stroke Dataset**, which contains patient information such as:

* Gender
* Age
* Hypertension
* Heart disease
* Marital status
* Work type
* Residence type
* Average glucose level
* BMI
* Smoking status
* Stroke status

## 🔄 Machine Learning Workflow

```text
Dataset
   ↓
Data Exploration
   ↓
Data Cleaning
   ↓
Exploratory Data Analysis
   ↓
Feature Preprocessing
   ↓
Train/Test Split
   ↓
Logistic Regression
   ↓
Random Forest
   ↓
Class Imbalance Handling with SMOTE
   ↓
Threshold Tuning
   ↓
Final Prediction Model
   ↓
Streamlit Web Application
```

## 🤖 Models Used

### Logistic Regression

Used as a baseline classification model.

### Random Forest

Used as the main machine learning model because it can capture nonlinear relationships between patient characteristics and stroke outcomes.

### SMOTE

The dataset contains significantly fewer stroke cases than non-stroke cases. **SMOTE (Synthetic Minority Over-sampling Technique)** was used on the training data to improve the model's ability to identify the minority stroke class.

### Threshold Tuning

Instead of using the default 0.50 classification threshold, different thresholds were evaluated.

The selected threshold was:

**0.20**

This was selected based on the F1-score and the need to improve detection of stroke cases.

## 📈 Model Results

The initial Random Forest model achieved:

* Accuracy: **94.81%**
* Stroke Recall: **0%**
* Stroke F1-score: **0.00**

Although the accuracy was high, the model failed to identify actual stroke cases because of class imbalance.

After applying SMOTE:

* Accuracy: **90.31%**
* Stroke Recall: **12%**
* Stroke F1-score: **0.11**

Threshold tuning further improved stroke detection.

At a threshold of **0.20**:

* Stroke Recall: **46%**
* Stroke F1-score: **0.19**

This demonstrates why accuracy alone is not sufficient for evaluating an imbalanced medical classification problem.

## 🌐 Web Application

The Streamlit application allows users to enter patient information and receive:

* Predicted stroke probability
* Risk assessment
* Identified risk factors
* General health recommendations

Example:

```text
Predicted Stroke Probability: 27.00%

⚠️ HIGHER PREDICTED STROKE RISK
```

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Imbalanced-learn
* Matplotlib
* Seaborn
* Joblib
* Streamlit
* Jupyter Notebook
* Git & GitHub

## 📁 Project Structure

```text
stroke-risk-prediction/
│
├── healthcare-dataset-stroke-data.csv
├── stroke_prediction.ipynb
├── app.py
├── stroke_model.pkl
├── preprocessor.pkl
└── README.md
```

## ▶️ How to Run

Clone the repository:

```bash
git clone https://github.com/SamadhiGamagedara-sg/stroke-risk-prediction.git
```

Move into the project folder:

```bash
cd stroke-risk-prediction
```

Install the required libraries:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib streamlit
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## ⚠️ Disclaimer

This project is developed for **educational and research purposes**. The predictions are machine-learning-based estimates and should not be considered a medical diagnosis or a substitute for professional medical advice.

## 👩‍💻 Author

**Samadhi Gamagedara**

Data Science & Business Analytics Undergraduate
General Sir John Kotelawala Defence University
