import pandas as pd
from typing import Optional

def detect_text_column(df: pd.DataFrame) -> Optional[str]:
    """
    Detects the best candidate text column in a DataFrame based on string heuristics.
    """
    text_candidates = ["text", "message", "review", "comment", "body", "tweet"]
    for col in df.columns:
        if str(col).lower() in text_candidates:
            return col
            
    # Fallback to the first column that contains mostly strings
    for col in df.columns:
        if df[col].dtype == 'object':
            return col
            
    return df.columns[0] if len(df.columns) > 0 else None