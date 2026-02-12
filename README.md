# Heart Disease Detection Using Machine Learning

A machine learning system for predicting heart disease using the UCI Heart Disease dataset. Implements Random Forest with 5-fold cross-validation based hyperparameter tuning, achieving 90.16% test accuracy and 89.66% F1-score.

## Project Overview

- **Dataset:** UCI Heart Disease (303 samples, 13 clinical features)
- **Models:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM
- **Best Model:** Random Forest (tuned with 216 parameter combinations)
- **Performance:** 90.16% accuracy, 89.66% F1-score on test set

## Setup Instructions

### 1. Create Virtual Environment

**Windows:**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Project

**Full ML Pipeline (training, tuning, evaluation):**
```bash
python project.py
```
This will:
- Load and preprocess the UCI Heart Disease dataset
- Train 5 different ML models
- Perform hyperparameter tuning (takes ~10-15 minutes)
- Generate 3 visualization files
- Display comprehensive results

**Launch Web Application:**
```bash
python app.py
```
- First run: Trains and saves model (~10-15 minutes)
- Subsequent runs: Loads cached model (<1 second)
- Access at: http://localhost:7860

## Project Structure

```
trial/
├── project.py                    # Main ML pipeline
├── app.py                        # Gradio web application
├── requirements.txt              # Python dependencies
├── Project_Report.md            # Detailed project report
├── presentation_script.txt       # Full presentation script
├── presentation_script_short.txt # 1-2 minute presentation
├── heart_disease_eda.png         # EDA visualizations (generated)
├── model_evaluation.png          # Model comparison (generated)
├── hyperparameter_tuning.png     # Tuning analysis (generated)
└── heart_disease_model.joblib    # Trained model cache (generated)
```

## Key Features

- **Comprehensive Preprocessing:** Missing value imputation, feature scaling, stratified train-test split
- **5-Fold Cross-Validation:** Robust hyperparameter tuning on 1,080 model fits
- **Healthcare-Focused Metrics:** Prioritizes F1-score to balance precision and recall
- **Interactive Web Interface:** Real-time predictions with probability scores
- **Model Caching:** Instant predictions after initial training

## Results Summary

| Model | Test Accuracy | Test F1-Score |
|-------|---------------|---------------|
| Random Forest (Tuned) | **90.16%** | **89.66%** |
| Logistic Regression | 86.89% | 86.67% |
| Gradient Boosting | 85.25% | 85.25% |
| SVM | 85.25% | 84.75% |
| Decision Tree | 72.13% | 73.02% |

## Requirements

- Python 3.9 or higher
- ~500MB disk space for dependencies
- ~10-15 minutes for initial model training

## Author

Patrick [Your Name]  
ECE 1513: Introduction to Machine Learning  
December 2025
