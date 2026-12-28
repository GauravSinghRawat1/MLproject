import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder,OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

import os

@dataclass
class DataTranformationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts',"preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTranformationConfig()
    def get_data_transformer_object(self):

        '''
            This function is responsible for data transformation
        '''
        try:
            num_cols = [
                "age", "daily_screen_time_hours", "social_media_hours",
                "gaming_hours", "work_study_hours", "sleep_hours",
                "notifications_per_day", "app_opens_per_day", "weekend_screen_time"
            ]
            ord_cols = ["stress_level"]
            ohe_cols = ["gender", "academic_work_impact"]
            num_pipe = Pipeline([
                ("imputer",SimpleImputer(strategy="median")),
                ("scaler",StandardScaler())
            ])

            ord_pipe = Pipeline([
                ("imputer",SimpleImputer(strategy = "most_frequent")),
                ("ordinal",OrdinalEncoder(categories=[["Low","Medium","High"]]))
            ])

            ohe_pipe = Pipeline([
                ("imputer",SimpleImputer(strategy = "most_frequent")),
                ("ohe",OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
            ])
            logging.info("Preprocessing of numerical cols done")
            logging.info("Preprocessing of categorical cols done")

            preprocessor = ColumnTransformer([
                ("num",num_pipe,num_cols),
                ("ord",ord_pipe,ord_cols),
                ("ohe",ohe_pipe,ohe_cols)
            ])
            return preprocessor
        
        except Exception as e:
            raise CustomException(e,sys)
    
    def initiate_data_transformation(self,train_path,test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)


            logging.info("Read train and test data completed")
            
            logging.info("Obtaining preprocessing object")

            preprocessor_object = self.get_data_transformer_object()

            target_column_name = 'addicted_label'

            input_feature_train_df = train_df.drop(columns=[target_column_name])
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[target_column_name])
            target_feature_test_df = test_df[target_column_name]
            
            logging.info("Applying preprocessing object on training dataframe and testing dataframe")

            input_feature_train_arr = preprocessor_object.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor_object.transform(input_feature_test_df)

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                input_feature_test_arr, np.array(target_feature_test_df)
            ]

            logging.info("Saved Preprocessing objects")

            save_object(
                file_path = self.data_transformation_config.preprocessor_obj_file_path,
                obj = preprocessor_object

            )

            return(
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )
        
        except Exception as e:
            raise CustomException(e,sys)


