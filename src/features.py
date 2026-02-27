import polars as pl
    
def add_velocity_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.sort(["customer_id", "event_dttm"])
    return lf.with_columns([
        (pl.col("event_dttm") - pl.col("event_dttm").shift(1).over("customer_id"))
        .dt.total_seconds().fill_null(999999).alias("sec_diff_1"),
        
        (pl.col("event_dttm") - pl.col("event_dttm").shift(3).over("customer_id"))
        .dt.total_seconds().fill_null(999999).alias("sec_diff_3"),
        
        (pl.col("operaton_amt") / (pl.col("operaton_amt").shift(1).over("customer_id") + 1e-6)).alias("amt_ratio_1"),
        
        (pl.col("session_id") == pl.col("session_id").shift(1).over("customer_id"))
        .cast(pl.Int8).fill_null(0).alias("is_same_session")
    ])
    
def preprocess_types(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns([
        pl.col("event_dttm").str.to_datetime().alias("event_dttm"),
        pl.col("operaton_amt").cast(pl.Float32, strict=False).fill_null(0),
        pl.col("battery").cast(pl.Float32, strict=False).fill_null(0),
    ])

def add_device_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns([
        (pl.col("web_rdp_connection").cast(pl.Int8, strict=False).fill_null(0) + 
         pl.col("compromised").cast(pl.Int8, strict=False).fill_null(0) + 
         pl.col("developer_tools").cast(pl.Int8, strict=False).fill_null(0)).alias("danger_flags_count"),
        
        pl.col("phone_voip_call_state").cast(pl.Int8, strict=False).fill_null(0).alias("is_calling"),
        (pl.col("battery") / 10).round(0).alias("battery_bin")
    ])

def add_behavioral_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.sort(["customer_id", "event_dttm"])
    
    # ИСПРАВЛЕНО: Математически идеальный расчет прошлых средних (исключая текущую операцию)
    seq_num = pl.col("event_id").cum_count().over("customer_id") - 1
    past_sum = pl.col("operaton_amt").cum_sum().over("customer_id") - pl.col("operaton_amt")
    
    # Защита от деления на 0 для первой транзакции клиента
    cum_avg_amt_cust = (past_sum / pl.when(seq_num <= 0).then(1).otherwise(seq_num))
    
    return lf.with_columns([
        cum_avg_amt_cust.alias("cum_avg_amt_cust"),
        
        # Мощнейший признак: отношение текущей суммы к историческому среднему
        (pl.col("operaton_amt") / (cum_avg_amt_cust + 1e-6)).alias("amt_to_prev_avg_ratio"),
         
        pl.col("event_id").cum_count().over("customer_id").alias("cum_tx_count_cust"),
        pl.col("event_id").cum_count().over("session_id").alias("cum_session_event_count")
    ])

def add_time_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns([
        pl.col("event_dttm").dt.hour().alias("hour"),
        pl.col("event_dttm").dt.weekday().alias("day_of_week")
    ])

def build_features_pipeline(lf: pl.LazyFrame) -> pl.LazyFrame:
    return (
        lf
        .pipe(preprocess_types) 
        .pipe(add_time_features)
        .pipe(add_device_features)
        .pipe(add_behavioral_features)
        .pipe(add_velocity_features)
        # Убрали pipe(handle_categories), теперь строки остаются строками до самого конца!
    )