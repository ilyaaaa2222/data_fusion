import hydra
import polars as pl
import lightgbm as lgb
from loguru import logger
from src.data import get_lazy_frame
from src.features import build_features_pipeline

def safe_scan(path: str) -> pl.LazyFrame:
    """Обеспечивает единство типов ID."""
    return pl.scan_parquet(path).with_columns([
        pl.col("session_id").cast(pl.Int64, strict=False),
        pl.col("customer_id").cast(pl.Int64, strict=False),
        pl.col("event_id").cast(pl.Int64, strict=False)
    ])

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg):
    logger.info("Memory-optimized Loading (Streaming mode)...")
    
    # 1. Получаем списки признаков из конфига
    num_features = list(cfg.features.numeric)
    cat_features = list(cfg.features.categorical)
    all_features = num_features + cat_features

    # 2. Собираем ленивые ссылки на ВСЕ файлы
    # Используем подстановку *, чтобы захватить все части
    pre_train = safe_scan(f"{cfg.raw_path}/pretrain_part_*.parquet")
    train = safe_scan(f"{cfg.raw_path}/train_part_*.parquet")
    pre_test = safe_scan(f"{cfg.raw_path}/pretest.parquet")
    test = safe_scan(f"{cfg.raw_path}/test.parquet")
    
    # 3. Склеиваем. 
    # ВАЖНО: Мы НЕ делаем .select() здесь, чтобы не вызвать ошибку отсутствующих колонок.
    # Polars сам поймет, какие колонки нужны, благодаря Lazy API.
    lf_full = pl.concat([
        pre_train.with_columns(pl.lit(0).alias("is_test")),
        train.with_columns(pl.lit(0).alias("is_test")),
        pre_test.with_columns(pl.lit(0).alias("is_test")),
        test.with_columns(pl.lit(1).alias("is_test"))
    ])
    
    # 4. Прогоняем через генерацию признаков
    logger.info("Applying feature engineering pipeline...")
    lf_full = build_features_pipeline(lf_full)
    
    # 5. КРИТИЧЕСКИЙ МОМЕНТ: 
    # Сначала фильтруем, потом выбираем только то, что нужно для модели
    logger.info("Collecting test features with Streaming Engine. Please wait...")
    df_test = (
        lf_full
        .filter(pl.col("is_test") == 1)
        .select(all_features + ["event_id"]) # Теперь 'hour' и прочие уже созданы!
        .collect(engine="streaming")         # Исправленный параметр для новых версий Polars
    )
    
    logger.info(f"Test data ready! Rows: {df_test.shape[0]}")

    # 6. Подготовка данных для LightGBM через Pandas
    X_test = df_test[all_features].to_pandas()
    for c in cat_features:
        X_test[c] = X_test[c].astype(str).astype("category")

    # 7. Загрузка модели и предсказание
    model_path = f"{cfg.processed_path}/lgbm_baseline.txt"
    logger.info(f"Loading model from {model_path}...")
    bst = lgb.Booster(model_file=model_path)
    
    logger.info("Making predictions...")
    preds = bst.predict(X_test)

    # 8. Сохранение сабмита
    submission = pl.DataFrame({
        "event_id": df_test["event_id"],
        "predict": preds
    })
    
    submission.write_csv("submission.csv")
    logger.success(f"Submission saved to submission.csv! Rows: {len(submission)}")

if __name__ == "__main__":
    main()