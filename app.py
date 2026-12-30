from flask import Flask,request,render_template
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata',methods = ['GET','POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template(
            'home.html',
            results=None,
            probability=None,
            form_data=None,
            error=None,
        )
    else:
        form_data = request.form.to_dict()
        data = CustomData(
            age=int(request.form.get('age')),
            daily_screen_time_hours=float(request.form.get('daily_screen_time_hours')),
            social_media_hours=float(request.form.get('social_media_hours')),
            gaming_hours=float(request.form.get('gaming_hours')),
            work_study_hours=float(request.form.get('work_study_hours')),
            sleep_hours=float(request.form.get('sleep_hours')),
            notifications_per_day=int(request.form.get('notifications_per_day')),
            app_opens_per_day=int(request.form.get('app_opens_per_day')),
            weekend_screen_time=float(request.form.get('weekend_screen_time')),
            gender=request.form.get('gender'),
            stress_level=request.form.get('stress_level'),
            academic_work_impact=request.form.get('academic_work_impact'),
        )

        pred_df = data.get_data_as_dataframe()
        predict_pipeline = PredictPipeline()

        prediction_output = predict_pipeline.predict(pred_df)

        probability = None

        # Supports either (preds, probs) tuple or a single prediction array/value
        if isinstance(prediction_output, tuple):
            preds, probs = prediction_output
            results = int(preds[0])
            if probs is not None:
                probability = float(probs[0])
        else:
            results = int(prediction_output[0])
            probability = None

        return render_template(
            'home.html',
            results=results,
            probability=probability,
            form_data=form_data,
        )
if __name__ == "__main__":
    app.run(host= "0.0.0.0",port = 5000,debug=True)