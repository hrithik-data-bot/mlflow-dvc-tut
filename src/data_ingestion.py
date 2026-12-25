"""this module brings dataset from github"""

import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv('.env')

DATASET_PATH = os.environ['DATASET_PATH']

def ingestion(data_path: str) -> pd.DataFrame:
    """reads data as a DataFrame"""

    data = pd.read_csv(data_path)
    return data

if __name__ == "__main__":

    os.makedirs("data/raw", exist_ok=True)
    data = ingestion(data_path=DATASET_PATH)
    print(f"Downloaded data from {DATASET_PATH}")
    print(f"\n{data.head()}")
    path = os.path.join("data/raw", 'heart_raw.csv')
    data.to_csv(path, index=False)
    print(f"Data saved to {path}")
