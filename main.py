from flask import Flask , request, render_template
import numpy as np
import pickle as pkl 

# Load the model
model = pkl.load(open('rf_model.pkl', 'rb'))
scaler = pkl.load(open('scaler.pkl', 'rb'))

app = Flask(__name__)


# Prediction function
def make_prediction(rf_classifier, scaler, male, age, currentSmoker, cigsPerDay, BPMeds, prevalentStroke, prevalentHyp, diabetes, totChol, sysBP, diaBP, BMI, heartRate, glucose):

        #Encode categorical variables
        male_encoded = 1 if male.lower() == "male" else 0
        currentSmoker_encoded = 1 if currentSmoker.lower() == "yes" else 0
        BPMeds_encoded = 1 if BPMeds.lower() == "yes" else 0
        prevalentStroke_encoded = 1 if prevalentStroke.lower() == "yes" else 0
        prevalentHyp_encoded = 1 if prevalentHyp.lower() == "yes" else 0 
        diabetes_encoded = 1 if diabetes.lower() == "yes" else 0 

        # prepare feature 2D array 
        feature = np.array([[male_encoded,age,currentSmoker_encoded,cigsPerDay,BPMeds_encoded,prevalentStroke_encoded,prevalentHyp_encoded,diabetes_encoded,totChol,sysBP,diaBP,BMI,heartRate,glucose]])

        # Scaling 
        scaled_features = scaler.transform(feature)

        # predict by model 
        result = rf_classifier.predict(scaled_features)

        return result[0]




@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET','POST'])
def predict():
    

    if request.method == 'POST':

        
    
        gender = request.form['gender']
        age = int(request.form['age'])
        current_smoker = request.form['currentSmoker']
        cigs_per_day = float(request.form['cigsPerDay'])
        bpmeds = request.form['BPMeds']
        prevalent_stroke = request.form['prevalentStroke']
        prevalent_hyp = request.form['prevalentHyp']
        diabetes = request.form['diabetes']
        tot_chol = float(request.form['totChol'])
        sys_bp = float(request.form['sysBP'])
        dia_bp = float(request.form['diaBP'])
        bmi = float(request.form['BMI'])
        heart_rate = float(request.form['heartRate'])
        glucose = float(request.form['glucose'])
    
    
        # Call the prediction function
        result = make_prediction(model, scaler, gender, age, current_smoker, cigs_per_day, bpmeds, prevalent_stroke, prevalent_hyp, diabetes, tot_chol, sys_bp, dia_bp, bmi, heart_rate, glucose)

        message = "The patient has heart disease" if result == 1 else "The patient does not have heart disease"

        # print the result in html page
        return render_template('index.html', prediction_text= message)
    





if __name__ == '__main__':
    app.run(debug=True)