import os
import sys
from dataclasses import dataclass
import numpy as np

from sklearn.ensemble import(
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import evaluate_models

from src.utils import save_object

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join('artifacts','model.pkl')

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            X_train,y_train,X_test,y_test = (
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],
                test_array[:,-1]
            )
            models = {
                "Logistic Regression": LogisticRegression(),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
                "Gradient Boosting": HistGradientBoostingClassifier(random_state=42,early_stopping=True),  # stops once validation AUC plateaus
                # "AdaBoost Classifier": AdaBoostClassifier(random_state=42),
                "XGBClassifier": XGBClassifier(
                    random_state=42,
                    eval_metric="auc",
                    tree_method="hist",
                    n_jobs=2,  # keep low if GridSearchCV uses n_jobs=-1
                ),
            }

            params = {
                "Logistic Regression": {
                    "C": [0.01, 0.1, 1.0, 10.0],
                    "solver": ["lbfgs", "liblinear"],
                    "class_weight": [None, "balanced"],
                    "max_iter": [500],
                },
                "Decision Tree": {
                    "criterion": ["gini", "log_loss"],
                    "max_depth": [4, 8, 14, None],
                    "min_samples_leaf": [1, 5, 20],
                    "class_weight": [None, "balanced"],
                },
                "Gradient Boosting": {
                    "max_iter": [100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [3, 5, None],
                    "min_samples_leaf": [20, 50],
                    "l2_regularization": [0.0, 1.0],
                },
                "XGBClassifier": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [3, 6],
                    "subsample": [0.8],
                    "colsample_bytree": [0.8],
                },
            }  
            model_report,best_models = evaluate_models(X_train = X_train,y_train = y_train,X_test = X_test,y_test = y_test,models= models,params = params)

            best_model_score = max(model_report.values())

            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = best_models[best_model_name]
            logging.info("Best model found on both training and testing data")

            save_object(
                file_path = self.model_trainer_config.trained_model_file_path,
                obj = best_model
            )

            y_test_score = (
                best_model.predict_proba(X_test)[:, 1]
                if hasattr(best_model, "predict_proba")
                else best_model.decision_function(X_test)
            )
            score = roc_auc_score(y_test,y_test_score)

            return score

        except Exception as e:
            raise CustomException(e,sys)
            