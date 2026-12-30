import sys
import os

import numpy as np
import pandas as pd
import dill

from src.exception import CustomException

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok = True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)

import os
import sys
import time

import dill
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV

from src.exception import CustomException


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models, params, n_iter=5):
    try:
        report = {}
        best_models = {}
        total_models = len(models)

        for idx, (model_name, model) in enumerate(models.items(), start=1):
            t0 = time.perf_counter()
            param_distributions = params.get(model_name, {})

            print(
                f"[{idx}/{total_models}] Starting {model_name} (n_iter={n_iter}, cv=3)...",
                flush=True,
            )

            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_distributions,
                n_iter=n_iter,
                cv=3,
                scoring="roc_auc",
                random_state=42,
                n_jobs=1,
                verbose=2,
                error_score="raise",
            )
            search.fit(X_train, y_train)

            best_model = search.best_estimator_
            best_models[model_name] = best_model

            y_test_score = (
                best_model.predict_proba(X_test)[:, 1]
                if hasattr(best_model, "predict_proba")
                else best_model.decision_function(X_test)
            )
            test_auc = roc_auc_score(y_test, y_test_score)
            report[model_name] = test_auc

            print(
                f"[{idx}/{total_models}] Done {model_name} | "
                f"test_auc={test_auc:.4f} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

        return report, best_models

    except Exception as e:
        raise CustomException(e, sys)

def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            dill.load(file_obj)
            
    except Exception as e:
        raise CustomException(e, sys)