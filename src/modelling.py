"""module for creating models"""

import os
import mlflow
from mlflow.models import infer_signature, validate_serving_input
from mlflow.models import convert_input_example_to_serving_input

from dotenv import load_dotenv
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, precision_score, recall_score

load_dotenv(".env")
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Heart Disease Prediction")

scaler = StandardScaler()

data = pd.read_csv(os.environ["FINAL_DATASET_PATH"])
X, y = data.drop('target', axis=1), data['target'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42,
                                                    stratify=y, test_size=0.2)

rf_model = RandomForestClassifier(n_estimators=500, min_samples_split=5)
lr_model = LogisticRegression()
 
with mlflow.start_run():

    # lr_model.fit(X_train, y_train)
    # y_pred = lr_model.predict(X_test)
    # mlflow.log_params(lr_model.get_params())
    
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)
    mlflow.log_params(rf_model.get_params())

    mlflow.log_metric('accuracy', accuracy_score(y_pred=y_pred, y_true=y_test))
    mlflow.log_metric('precision', precision_score(y_pred=y_pred, y_true=y_test))
    mlflow.log_metric('recall', recall_score(y_pred=y_pred, y_true=y_test))

    mlflow.set_tags({'author': 'hrithik', 'dataset': 'heart disease',
                    'model':'RandomForest', 'problem':'classification'})

    signature = infer_signature(model_input=X_train, model_output=y_train)

    model_info = mlflow.sklearn.log_model(sk_model=rf_model, artifact_path='heart-disease-best-model',
                                          signature=signature, input_example=X_train,
                                          registered_model_name='Random Forest Model', 
                                          skops_trusted_types=['sklearn.tree._tree.Tree'])

    model_uri = model_info.model_uri
    validate_serving_input(model_uri=model_uri,
                           serving_input=convert_input_example_to_serving_input(X_train))
