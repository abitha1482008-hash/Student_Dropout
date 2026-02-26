from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load('student_model.pkl')

@app.route('/')
def home():
    return "Student Engagement & Dropout Prediction API"    
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    attendance = data['attendance']
    marks = data['marks']
    assignments = data['assignments']

    features = np.array([[attendance, marks, assignments]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    result = {
        "dropout_prediction": int(prediction),
        "dropout_probability": float(round(probability, 2)),
        "engagement_score": float(round((attendance + marks + assignments)/3, 2))
    }

    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)