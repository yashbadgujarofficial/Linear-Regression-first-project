import pickle
from flask import Flask,render_template,jsonify,request
import pandas as pd
from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app = application

ridge = pickle.load(open('models/ridge.pk1','rb'))
regression = pickle.load(open('models/regressor.pk1','rb'))
lasso = pickle.load(open('models/lasso.pk1','rb'))
elasticnet = pickle.load(open('models/elasticnet.pk1','rb'))
scaler = pickle.load(open('models/scaler.pk1','rb'))

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/predict',methods=['GET','POST'])
def predict_datapoint():
    form_data = request.form.to_dict() if request.method == 'POST' else {}

    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = request.form.get('Classes')
        Region = request.form.get('Region')
        
        new_data_scaled = scaler.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI,Classes, Region]])
        result = ridge.predict(new_data_scaled)
        formatted_result = float(f"{result[0]:.2f}")
        return render_template('home.html', result=formatted_result, form_data=form_data)
    else:
        return render_template('home.html', form_data=form_data)

if __name__ == "__main__":
    app.run(host='0.0.0.0')
