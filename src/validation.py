import polars as pl
from loguru import logger

def get_time_split(df: pl.DataFrame, date_threshold="2025-05-01"):
    logger.info(f"Splitting data by threshold: {date_threshold}")
    
    threshold = pl.lit(date_threshold).str.to_datetime()
    
    train = df.filter(pl.col("event_dttm") < threshold)
    valid = df.filter(pl.col("event_dttm") >= threshold)
    
    return train, valid