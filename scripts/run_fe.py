import hydra
import polars as pl
from loguru import logger
from src.data import get_lazy_frame, optimize_types, save_as_parquet
from src.features import build_features_pipeline

def safe_scan(path: str) -> pl.LazyFrame:
    lf = get_lazy_frame(path)
    return lf.with_columns([
        pl.col("session_id").cast(pl.Int64, strict=False),
        pl.col("customer_id").cast(pl.Int64, strict=False),
        pl.col("event_id").cast(pl.Int64, strict=False)
    ])

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg):
    logger.info("Loading Pre-train and Train operations...")

    pre_train_parts =[
        safe_scan(f"{cfg.raw_path}/pretrain_part_1.parquet"),
        safe_scan(f"{cfg.raw_path}/pretrain_part_2.parquet"),
        safe_scan(f"{cfg.raw_path}/pretrain_part_3.parquet"),
    ]
    pre_train_lf = pl.concat(pre_train_parts).with_columns(pl.lit(0).alias("is_train"))

    train_parts =[
        safe_scan(f"{cfg.raw_path}/train_part_1.parquet"),
        safe_scan(f"{cfg.raw_path}/train_part_2.parquet"),
        safe_scan(f"{cfg.raw_path}/train_part_3.parquet"),
    ]
    train_lf = pl.concat(train_parts).with_columns(pl.lit(1).alias("is_train"))

    ops_lf = pl.concat([pre_train_lf, train_lf])

    logger.info("Applying feature engineering (this includes historical context)...")
    ops_lf = build_features_pipeline(ops_lf)

    train_features_lf = ops_lf.filter(pl.col("is_train") == 1).drop("is_train")

    logger.info("Joining targets...")
    target_df = pl.read_parquet(f"{cfg.raw_path}/train_labels.parquet")
    full_lf = train_features_lf.join(target_df.lazy(), on="event_id", how="left")
    
    full_lf = full_lf.with_columns(
        pl.col("target").fill_null(2).cast(pl.Int8)
    )

    logger.info("Optimizing types and saving...")
    full_lf = optimize_types(full_lf)
    
    output_path = f"{cfg.processed_path}/train_full_features.parquet"
    save_as_parquet(full_lf, output_path)
    
    logger.success("Processed train data WITH historical context successfully!")

if __name__ == "__main__":
    main()