"""module for data preprocessing"""

import os
from dotenv import load_dotenv
import pandas as pd

load_dotenv('.env')

def data_preprocessing(dataset: pd.DataFrame) -> pd.DataFrame:
    """data preprocessing method"""

    cat_features = ['cp', 'restecg', 'slope', 'thal']
    dummies = pd.concat([pd.get_dummies(dataset[col]) for col in cat_features], axis=1)
    print("Created Dummies")
    return dummies

if __name__ == "__main__":

    dataset = pd.read_csv(os.environ['INTERIM_DATASET_PATH'])
    interim = pd.concat([dataset, pd.get_dummies(data_preprocessing(dataset))], axis=1)
    final = interim.drop(['cp', 'asymptomatic', 'restecg', 'showing probable or definite left ventricular hypertrophy',
                          'slope', 'flat', 'thal', 'error'], axis=1)
    print(f"Data preprocessing done.")
    os.makedirs('data/final', exist_ok=True)
    path = os.path.join("data/final", 'heart_final.csv')
    final.to_csv(path, index=False)
    print(f"Data Saved to {path}.")
