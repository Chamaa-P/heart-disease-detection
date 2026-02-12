import numpy as np
import pandas as pd
import gradio as gr
from project import HeartDiseaseDetector
import joblib
import os

# Load pre-trained model (fast) or train if doesn't exist
MODEL_FILE = 'heart_disease_model.joblib'

if os.path.exists(MODEL_FILE):
    print("Loading pre-trained model...")
    detector = joblib.load(MODEL_FILE)
    print("Model loaded successfully!")
else:
    print("Training model for first time (this takes ~5-10 minutes for hyperparameter tuning)...")
    print("Subsequent app starts will load from cache in <1 second")
    detector = HeartDiseaseDetector()
    detector.run_full_pipeline()
    # Save model for future runs
    joblib.dump(detector, MODEL_FILE)
    print("Model trained and saved!")

FEATURE_ORDER = detector.feature_names  # Ensure we respect training column order

# Maps for categorical inputs (display label -> numeric code expected by the model)
SEX_MAP = {"Female": 0, "Male": 1}
CP_MAP = {
    "Typical angina (1)": 1,
    "Atypical angina (2)": 2,
    "Non-anginal pain (3)": 3,
    "Asymptomatic (4)": 4,
}
FBS_MAP = {"<= 120 mg/dl (0)": 0, "> 120 mg/dl (1)": 1}
RESTECG_MAP = {
    "Normal (0)": 0,
    "ST-T abnormality (1)": 1,
    "LVH by Estes' criteria (2)": 2,
}
EXANG_MAP = {"No (0)": 0, "Yes (1)": 1}
SLOPE_MAP = {"Upsloping (1)": 1, "Flat (2)": 2, "Downsloping (3)": 3}
CA_MAP = {"0": 0, "1": 1, "2": 2, "3": 3}
THAL_MAP = {"Normal (3)": 3, "Fixed defect (6)": 6, "Reversible defect (7)": 7}


def predict_heart_disease(
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal,
):
    """Build a single-row DataFrame in the exact training column order and predict."""
    values = {
        "age": age,
        "sex": SEX_MAP[sex],
        "cp": CP_MAP[cp],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": FBS_MAP[fbs],
        "restecg": RESTECG_MAP[restecg],
        "thalach": thalach,
        "exang": EXANG_MAP[exang],
        "oldpeak": oldpeak,
        "slope": SLOPE_MAP[slope],
        "ca": CA_MAP[ca],
        "thal": THAL_MAP[thal],
    }

    # Ensure correct column order
    row = pd.DataFrame([[values[col] for col in FEATURE_ORDER]], columns=FEATURE_ORDER)

    preds, probs = detector.predict(row)
    pred = int(preds[0])
    prob = float(probs[:, 1][0]) if probs is not None else None

    label = "Disease" if pred == 1 else "No Disease"
    prob_pct = prob * 100 if prob is not None else None

    explanation = (
        f"Prediction: {label}\n"
        f"Probability of disease: {prob_pct:.1f}%\n\n"
        f"Note: This is not a medical diagnosis. Consult a professional for clinical decisions."
    )

    return label, prob_pct


# Example profiles (not from dataset)
EXAMPLE_1 = {
    "age": 45,
    "sex": "Female",
    "cp": "Atypical angina (2)",
    "trestbps": 120,
    "chol": 200,
    "fbs": "<= 120 mg/dl (0)",
    "restecg": "Normal (0)",
    "thalach": 170,
    "exang": "No (0)",
    "oldpeak": 0.0,
    "slope": "Upsloping (1)",
    "ca": "0",
    "thal": "Normal (3)",
}

EXAMPLE_2 = {
    "age": 62,
    "sex": "Male",
    "cp": "Asymptomatic (4)",
    "trestbps": 152,
    "chol": 290,
    "fbs": "> 120 mg/dl (1)",
    "restecg": "LVH by Estes' criteria (2)",
    "thalach": 115,
    "exang": "Yes (1)",
    "oldpeak": 2.6,
    "slope": "Downsloping (3)",
    "ca": "2",
    "thal": "Reversible defect (7)",
}

EXAMPLE_3 = {
    "age": 55,
    "sex": "Male",
    "cp": "Non-anginal pain (3)",
    "trestbps": 138,
    "chol": 240,
    "fbs": "<= 120 mg/dl (0)",
    "restecg": "ST-T abnormality (1)",
    "thalach": 150,
    "exang": "No (0)",
    "oldpeak": 1.2,
    "slope": "Flat (2)",
    "ca": "1",
    "thal": "Normal (3)",
}


def _as_outputs(ex):
    """Return values in the same order as UI inputs for gradio .click outputs assignment."""
    return (
        ex["age"],
        ex["sex"],
        ex["cp"],
        ex["trestbps"],
        ex["chol"],
        ex["fbs"],
        ex["restecg"],
        ex["thalach"],
        ex["exang"],
        ex["oldpeak"],
        ex["slope"],
        ex["ca"],
        ex["thal"],
    )


# Build the Gradio UI
with gr.Blocks(title="Heart Disease Risk (UCI Cleveland)") as demo:
    gr.Markdown("""
    # Heart Disease Detection (Random Forest)
    Enter patient information to estimate the probability of heart disease (based on UCI Cleveland dataset).
    """)

    with gr.Row():
        with gr.Column():
            age = gr.Slider(20, 90, value=56, step=1, label="Age (years)")
            sex = gr.Dropdown(choices=list(SEX_MAP.keys()), value="Male", label="Sex")
            cp = gr.Dropdown(choices=list(CP_MAP.keys()), value="Asymptomatic (4)", label="Chest Pain Type")
            trestbps = gr.Slider(80, 220, value=130, step=1, label="Resting BP (mm Hg)")
            chol = gr.Slider(100, 600, value=240, step=1, label="Cholesterol (mg/dl)")
            fbs = gr.Dropdown(choices=list(FBS_MAP.keys()), value="<= 120 mg/dl (0)", label="Fasting Blood Sugar")
            restecg = gr.Dropdown(choices=list(RESTECG_MAP.keys()), value="Normal (0)", label="Resting ECG")
        with gr.Column():
            thalach = gr.Slider(60, 220, value=150, step=1, label="Max Heart Rate Achieved")
            exang = gr.Dropdown(choices=list(EXANG_MAP.keys()), value="No (0)", label="Exercise Induced Angina")
            oldpeak = gr.Slider(0.0, 6.5, value=1.0, step=0.1, label="ST Depression (oldpeak)")
            slope = gr.Dropdown(choices=list(SLOPE_MAP.keys()), value="Flat (2)", label="Slope of ST Segment")
            ca = gr.Dropdown(choices=list(CA_MAP.keys()), value="0", label="Major Vessels Colored (0-3)")
            thal = gr.Dropdown(choices=list(THAL_MAP.keys()), value="Normal (3)", label="Thalassemia")

    with gr.Row():
        run_btn = gr.Button("Predict")
        ex1_btn = gr.Button("Load Example 1 (Low risk)")
        ex2_btn = gr.Button("Load Example 2 (High risk)")
        ex3_btn = gr.Button("Load Example 3 (Moderate)")

    with gr.Row():
        result_label = gr.Label(label="Prediction", value="—")
        result_prob = gr.Number(label="Probability of Disease", value=None, precision=4)

    run_btn.click(
        predict_heart_disease,
        inputs=[
            age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
        ],
        outputs=[result_label, result_prob],
    )

    # Prefill example buttons
    ex1_btn.click(
        lambda: _as_outputs(EXAMPLE_1),
        inputs=[],
        outputs=[
            age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
        ],
    )
    ex2_btn.click(
        lambda: _as_outputs(EXAMPLE_2),
        inputs=[],
        outputs=[
            age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
        ],
    )
    ex3_btn.click(
        lambda: _as_outputs(EXAMPLE_3),
        inputs=[],
        outputs=[
            age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
        ],
    )

if __name__ == "__main__":
    demo.launch()
