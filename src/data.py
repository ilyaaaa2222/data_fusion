import polars as pl
from loguru import logger

def get_lazy_frame(path: str) -> pl.LazyFrame:
    logger.info(f"Scanning: {path}")
    return pl.scan_parquet(path)

def optimize_types(lf: pl.LazyFrame) -> pl.LazyFrame:
    logger.info("Optimizing data types...")
    

    schema = lf.collect_schema()
    
    float64_cols = [c for c, t in schema.items() if t == pl.Float64]
    int64_cols = [c for c, t in schema.items() if t == pl.Int64 and "id" not in c.lower()]
    
    return lf.with_columns([
        pl.col(c).cast(pl.Float32) for c in float64_cols
    ] + [
        pl.col(c).cast(pl.Int32) for c in int64_cols
    ])

def save_as_parquet(lf: pl.LazyFrame, path: str):
    logger.info(f"Saving to {path}...")
    lf.sink_parquet(path, compression="zstd")