"""module for feature engineering"""

import os
from dotenv import load_dotenv
import pandas as pd

load_dotenv('.env')

RAW_DATA_PATH = os.environ['RAW_DATASET_PATH']

#sex
GENDER_MAPPING = {0:'Female', 1:'Male'}

# cp
CHESTPAIN_MAPPING = {0:'typical angina', 1:'atypical angina',
                     2:'non-anginal pain', 3:'asymptomatic'}

# restecg: resting electrocardiographic results
RESTECH_MAPPING = {0: 'normal',
                   1: 'having ST-T wave abnormality',
                   2: 'showing probable or definite left ventricular hypertrophy'}                           

# slope
SLOPE_MAPPING = {0:'upsloping', 1:'flat', 2:'downsloping'}

# thal
THAL_MAPPING = {0:'error', 1:'fixed defect',
                2:'normal', 3:'reversable defect'}


def feature_engineering(dataset: pd.DataFrame) -> pd.DataFrame:
    """feature engineering"""

    features = ['sex', 'cp', 'restecg', 'slope', 'thal']
    mappings = [GENDER_MAPPING, CHESTPAIN_MAPPING, RESTECH_MAPPING, SLOPE_MAPPING, THAL_MAPPING]

    for i in range(5):
        dataset[features[i]] = dataset[features[i]].replace(mappings[i])
        print(f"Mapped {features[i]} with mappings {mappings[i]}\n")

    return dataset

if __name__ == "__main__":

    os.makedirs('data/interim', exist_ok=True)
    dataset = pd.read_csv(RAW_DATA_PATH)
    dataset = feature_engineering(dataset=dataset)
    print(f"Feature Engineering Completed")
    path = os.path.join("data/interim", 'heart_interim.csv')
    dataset.to_csv(path, index=False)
    print(f"Dataset saved to {path}.")
