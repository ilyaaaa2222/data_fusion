import os
import hydra
import wandb
import polars as pl
import lightgbm as lgb
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    average_precision_score, 
    roc_auc_score, 
    f1_score, 
    precision_score, 
    recall_score, 
    log_loss
)
from src.validation import get_time_split

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg):
    wandb.init(
        project="guardian-df2026",
        config=dict(cfg.model.params),
        name=cfg.model.name
    )

    logger.info("Scanning processed data...")
    lf = pl.scan_parquet(f"{cfg.processed_path}/train_full_features.parquet")

    logger.info("Splitting into Train (<= 2025-04-30) and Valid (>= 2025-05-01)...")
    split_date = pl.lit("2025-05-01").str.to_datetime()
    
    lf_train = lf.filter(pl.col("event_dttm") < split_date)
    lf_valid = lf.filter(pl.col("event_dttm") >= split_date)

    logger.info("Applying smart downsampling to Train set only...")
    fraud = lf_train.filter(pl.col("target") == 1)
    suspicious = lf_train.filter(pl.col("target") == 0)
    normal = lf_train.filter(
        (pl.col("target") == 2) & 
        ((pl.col("event_id").hash(42) % 100) < 10)
    )
    
    df_train = pl.concat([fraud, suspicious, normal]).collect()
    df_valid = lf_valid.collect()
    
    logger.info(f"Train size: {df_train.shape[0]} | Valid size: {df_valid.shape[0]}")

    # === НАЧАЛО НОВОГО БЛОКА ФИЧЕЙ ИЗ КОНФИГА ===
    num_features = list(cfg.features.numeric)
    cat_features = list(cfg.features.categorical)
    all_features = num_features + cat_features

    # ПРОВЕРКА НА ОШИБКИ (Fail-Fast)
    missing_cols = [f for f in all_features if f not in df_train.columns]
    if missing_cols:
        logger.error(f"Missing features in dataset: {missing_cols}")
        raise ValueError(f"Features missing: {missing_cols}. Check src/features.py or configs/features/baseline.yaml!")

    logger.info(f"Using {len(all_features)} explicitly defined features.")
    
    y_train = (df_train["target"] == 1).cast(pl.Int8).to_numpy()
    y_valid = (df_valid["target"] == 1).cast(pl.Int8).to_numpy()
    
    X_train = df_train[all_features].to_pandas()
    X_valid = df_valid[all_features].to_pandas()

    # Переводим категории для LightGBM (astype(str) защищает от смешанных типов внутри Pandas)
    for c in cat_features:
        X_train[c] = X_train[c].astype(str).astype("category")
        X_valid[c] = X_valid[c].astype(str).astype("category")
    # === КОНЕЦ БЛОКА ФИЧЕЙ ===

    # 6. ОБУЧЕНИЕ
    logger.info("Starting LightGBM training...")
    clf = lgb.LGBMClassifier(**cfg.model.params)
    
    clf.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=20)
        ]
    )

    # 7. РАСШИРЕННЫЕ МЕТРИКИ
    probs = clf.predict_proba(X_valid)[:, 1]
    preds = (probs > 0.5).astype(int)

    metrics = {
        "pr_auc": average_precision_score(y_valid, probs),
        "roc_auc": roc_auc_score(y_valid, probs),
        "f1_score": f1_score(y_valid, preds, zero_division=0),
        "precision": precision_score(y_valid, preds, zero_division=0),
        "recall": recall_score(y_valid, preds, zero_division=0),
        "log_loss": log_loss(y_valid, probs)
    }

    logger.info("--- VALIDATION RESULTS ---")
    for name, value in metrics.items():
        logger.info(f"{name.upper()}: {value:.5f}")
        wandb.log({f"val_{name}": value})
    logger.info("--------------------------")
    
    # Feature Importance (используем all_features)
    importance_df = pd.DataFrame({
        'feature': all_features,
        'importance': clf.feature_importances_
    }).sort_values(by='importance', ascending=False).head(15)
    
    logger.info(f"Top 5 features:\n{importance_df.head(5)}")
    wandb.log({"feature_importance": wandb.Table(dataframe=importance_df)})

    os.makedirs(cfg.processed_path, exist_ok=True)
    model_path = f"{cfg.processed_path}/lgbm_baseline.txt"
    clf.booster_.save_model(model_path)
    logger.success(f"Model saved to {model_path}")

    wandb.finish()

if __name__ == "__main__":
    main()