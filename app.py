from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# --- 1. LOAD THE CLINICAL MODEL ---
# This looks for the file in the same folder as app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'esbl_predictor_model.joblib')


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load model bundle: {e}")
        return None


bundle = load_model()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if not bundle:
        return "Model loading error. Check server logs."

    try:
        # Extract the 10 variables we validated
        form_data = request.form.to_dict()

        # 2. DATA PREPARATION (The "Anti-Crash" Logic)
        patient_record = {}
        for col in bundle['predictors']:
            raw_val = form_data.get(col, "0")  # Default to 0 if missing

            if col in bundle['categorical_cols']:
                # FORCE STRING & REMOVE .0 (Prevents 'Unknown Category' error)
                # If value is '0' or empty, we force it to '1' (the baseline)
                clean_val = str(raw_val).split('.')[0]
                patient_record[col] = "1" if clean_val in ["0", ""] else clean_val
            else:
                # FORCE BINARY/NUMERIC TO FLOAT
                patient_record[col] = float(raw_val)

        # 3. RUN THE PIPELINE
        input_df = pd.DataFrame([patient_record])

        # Transform using the saved ColumnTransformer
        features_transformed = bundle['preprocessor'].transform(input_df)

        # Calculate Probability
        prob = bundle['model'].predict_proba(features_transformed)[0][1]

        # 4. CLINICAL INTERPRETATION
        # We use 0.35 because of our 4.5x weighting (better sensitivity)
        status = "High Clinical Risk" if prob > 0.35 else "Low Clinical Risk"
        prob_display = f"{round(prob * 100, 1)}%"

        return render_template('index.html',
                               prediction=status,
                               probability=prob_display)

    except Exception as e:
        return f"Prediction Error: {str(e)}. Ensure all fields are filled."


if __name__ == '__main__':
    # Use 0.0.0.0 for Render/Docker compatibility
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)