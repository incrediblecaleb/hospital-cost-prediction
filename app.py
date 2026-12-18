from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from fastapi.responses import HTMLResponse

# Load artifacts
model = joblib.load('ridge_best_model.joblib')
feature_columns = joblib.load('feature_columns.joblib')
gender_le = joblib.load('gender_encoder.joblib')
scaler = joblib.load('scaler.joblib')

app = FastAPI(
    title= "Hospital Cost Prediction API - GHS",
    description="Predicts total cost using Ridge (r2: 0.92876)",
    version="1.0"
)

class PatientData(BaseModel):
    age: int
    gender: str  # "Male" / "Female"
    bmi: float
    length_of_stay_days: float
    num_procedures: int
    num_medications: int
    has_chronic_condition: int # 0 or 1
    insurance_type: str # e.g. "NHIS", "Private", "Self-pay", "Corporate"
    admission_type: str # e.g. "Emergency", "Urgent", "Elective"

# @app.get("/")
# def home():
#     return {"status": "running", "expected_features": list(feature_columns)}

# ---- NEW FRONTEND ----
@app.get("/", response_class=HTMLResponse)
def frontend():
    return """
    <html>
    <head><title>Hospital Cost Predictor - GHS</title>
    <style>
    body{font-family:Arial;max-width:600px;margin:40px auto;background:#f4f6f9;padding:20px}
    .card{background:white;padding:25px;border-radius:12px;box-shadow:0 4px 10px rgba(0,0,0,0.1)}
    input,select{width:100%;padding:10px;margin:8px 0 15px 0;border-radius:6px;border:1px solid #ccc}
    button{background:#007bff;color:white;padding:12px;width:100%;border:none;border-radius:6px;font-size:16px;cursor:pointer}
    button:hover{background:#0056b3}
    #result{margin-top:20px;padding:15px;background:#e8f5e9;border-radius:8px;font-size:18px;display:none}
    </style>
    </head>
    <body>
    <div class="card">
    <h2>Hospital Cost Predictor (GHS)</h2>
    <label>Age</label><input id="age" type="number" value="45">
    <label>Gender</label><select id="gender"><option>Female</option><option>Male</option></select>
    <label>BMI</label><input id="bmi" type="number" step="0.1" value="27.5">
    <label>Length of Stay (days)</label><input id="los" type="number" value="5">
    <label>Num Procedures</label><input id="proc" type="number" value="2">
    <label>Num Medications</label><input id="meds" type="number" value="4">
    <label>Has Chronic Condition (0=No, 1=Yes)</label><select id="chronic"><option value="1">1 - Yes</option><option value="0">0 - No</option></select>
    <label>Insurance Type</label><select id="ins"><option>NHIS</option><option>Private</option><option>Self-pay</option><option>Corporate</option></select>
    <label>Admission Type</label><select id="adm"><option>Emergency</option><option>Elective</option><option>Urgent</option></select>
    <button onclick="predict()">Predict Cost</button>
    <div id="result"></div>
    </div>
    <script>
    async function predict(){
      const data = {
        age: parseInt(document.getElementById('age').value),
        gender: document.getElementById('gender').value,
        bmi: parseFloat(document.getElementById('bmi').value),
        length_of_stay_days: parseFloat(document.getElementById('los').value),
        num_procedures: parseInt(document.getElementById('proc').value),
        num_medications: parseInt(document.getElementById('meds').value),
        has_chronic_condition: parseInt(document.getElementById('chronic').value),
        insurance_type: document.getElementById('ins').value,
        admission_type: document.getElementById('adm').value
      };
      const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
      const out = await res.json();
      document.getElementById('result').style.display='block';
      if(out.predicted_total_hospital_cost_ghs){
        document.getElementById('result').innerHTML = '<b>Predicted Cost: GHS ' + out.predicted_total_hospital_cost_ghs.toFixed(2) + '</b>';
      } else {
        document.getElementById('result').innerHTML = 'Error: ' + JSON.stringify(out);
      }
    }
    </script>
    </body></html>
    """

@app.post("/predict")
def predict(data: PatientData):
    raw = data.model_dump()
    df_input = pd.DataFrame([raw])

    #Same LabelEncoder as training
    df_input['gender_enc'] = gender_le.transform(df_input['gender'])
    df_input.drop('gender', axis=1, inplace=True)

    #Same get_dummies with drop_first=True
    df_input = pd.get_dummies(df_input, columns=['insurance_type', 'admission_type'], drop_first=True)

    #CRITICAL for drop_first=True: Reindex to match training columns
    #If input was NHIS, it will create column. If not, it will fill 0.
    df_input = df_input.reindex(columns= list(feature_columns), fill_value=0)

    df_input = scaler.transform(df_input)

    pred = model.predict(df_input)[0]

    return {
        "predicted_total_hospital_cost_ghs": round(float(pred), 2),
        "currency": "GHS"
    }