import sys
import pandas as pd
from src.exception import CustomException
from src.utils import load_object
import os
from pathlib import Path

class PredictPipeline:
    def __init__(self):
        pass

    def predict(self,features):
        try:
            project_root = Path(__file__).resolve().parents[2]
            preprocessor_path = project_root / "artifacts" / "preprocessor.pkl"
            model_path = project_root / "artifacts" / "model.pkl"

            preprocessor = load_object(file_path=str(preprocessor_path))
            model = load_object(file_path=str(model_path))

            if preprocessor is None:
                raise FileNotFoundError(f"Preprocessor is None at {preprocessor_path}")
            if model is None:
                raise FileNotFoundError(f"Model is None at {model_path}")

            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            probs = (
                model.predict_proba(data_scaled)[:, 1]
                if hasattr(model, "predict_proba")
                else None
            )

            return preds, probs
        except Exception as e:
            raise CustomException(e, sys)

class CustomData:
    def __init__(
        self,
        age: int,
        daily_screen_time_hours: float,
        social_media_hours: float,
        gaming_hours: float,
        work_study_hours: float,
        sleep_hours: float,
        notifications_per_day: int,
        app_opens_per_day: int,
        weekend_screen_time: float,
        gender: str,
        stress_level: str,
        academic_work_impact: str,   
    ):
        self.age = age
        self.daily_screen_time_hours = daily_screen_time_hours
        self.social_media_hours = social_media_hours
        self.gaming_hours = gaming_hours
        self.work_study_hours = work_study_hours
        self.sleep_hours = sleep_hours
        self.notifications_per_day = notifications_per_day
        self.app_opens_per_day = app_opens_per_day
        self.weekend_screen_time = weekend_screen_time
        self.gender = gender
        self.stress_level = stress_level
        self.academic_work_impact = academic_work_impact

    def get_data_as_dataframe(self):
        try:
            custom_data_input_dict = {
                "age": [self.age],
                "daily_screen_time_hours": [self.daily_screen_time_hours],
                "social_media_hours": [self.social_media_hours],
                "gaming_hours": [self.gaming_hours],
                "work_study_hours": [self.work_study_hours],
                "sleep_hours": [self.sleep_hours],
                "notifications_per_day": [self.notifications_per_day],
                "app_opens_per_day": [self.app_opens_per_day],
                "weekend_screen_time": [self.weekend_screen_time],
                "gender": [self.gender],
                "stress_level": [self.stress_level],
                "academic_work_impact": [self.academic_work_impact],
            }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            raise CustomException(e, sys)