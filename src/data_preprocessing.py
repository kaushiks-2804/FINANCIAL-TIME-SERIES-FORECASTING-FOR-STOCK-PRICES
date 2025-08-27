import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    """Load stock data CSV into a DataFrame."""
    df = pd.read_csv(file_path)
    return df

def check_missing_values(df: pd.DataFrame):
    """Return Series with count of missing values per column.""" 
    return df.isnull().sum()

def check_duplicates(df: pd.DataFrame) -> int:
    """Return number of duplicate rows.""" 
    return df.duplicated().sum()

def basic_info(df: pd.DataFrame) -> dict:
    """Return basic info: shape and dtypes.""" 
    return {"shape": df.shape, "dtypes": df.dtypes.astype(str).to_dict()}