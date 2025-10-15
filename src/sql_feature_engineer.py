"""SQL-based feature engineering for F1 lap data"""

import sqlite3
import pandas as pd
from src.config import *

class F1FeatureEngineer:
    def __init__(self, db_path=DATABASE_PATH):
        self.conn = sqlite3.connect(db_path)

        # 🔥 Optional performance boost
        self.conn.execute("PRAGMA temp_store = MEMORY;")
        self.conn.execute("PRAGMA cache_size = -50000;")
        self.conn.execute("PRAGMA synchronous = OFF;")
        self.conn.execute("PRAGMA journal_mode = MEMORY;")

    def load_csv_to_db(self, csv_path):
        """Load CSV into SQLite database"""
        print(f"Loading {csv_path} into database...")
        df = pd.read_csv(csv_path)
        df.to_sql('lap_times', self.conn, if_exists='replace', index=False)
        print(f"Loaded {len(df):,} records")
        return len(df)

    def create_features(self):
        """Engineer features using pure SQL (no Python aggregates)"""
        print("Engineering features with SQL...")

        query = f"""
        WITH driver_stats AS (
            SELECT 
                raceId,
                driverId,
                lap,
                position,
                milliseconds,

                -- Rolling averages (smooth performance)
                AVG(milliseconds) OVER (
                    PARTITION BY raceId, driverId 
                    ORDER BY lap 
                    ROWS BETWEEN {ROLLING_WINDOW_SMALL-1} PRECEDING AND CURRENT ROW
                ) as rolling_avg_3,
                
                AVG(milliseconds) OVER (
                    PARTITION BY raceId, driverId 
                    ORDER BY lap 
                    ROWS BETWEEN {ROLLING_WINDOW_LARGE-1} PRECEDING AND CURRENT ROW
                ) as rolling_avg_5,
                
                -- Lap delta (performance trend)
                milliseconds - LAG(milliseconds, 1) OVER (
                    PARTITION BY raceId, driverId ORDER BY lap
                ) as lap_delta,
                
                -- Position change between laps
                position - LAG(position, 1) OVER (
                    PARTITION BY raceId, driverId ORDER BY lap
                ) as position_change,
                
                -- Average lap time up to now
                AVG(milliseconds) OVER (
                    PARTITION BY raceId, driverId 
                    ORDER BY lap
                ) as cumulative_avg,
                
                -- Race completion progress (0 → 1)
                CAST(lap AS FLOAT) / MAX(lap) OVER (PARTITION BY raceId) as race_progress,
                
                -- Consistency (rolling std dev of last N laps)
                CASE
                    WHEN lap >= {ROLLING_WINDOW_LARGE} THEN
                        sqrt(
                            AVG(milliseconds * milliseconds) OVER (
                                PARTITION BY raceId, driverId
                                ORDER BY lap
                                ROWS BETWEEN {ROLLING_WINDOW_LARGE - 1} PRECEDING AND CURRENT ROW
                            )
                            - 
                            (AVG(milliseconds) OVER (
                                PARTITION BY raceId, driverId
                                ORDER BY lap
                                ROWS BETWEEN {ROLLING_WINDOW_LARGE - 1} PRECEDING AND CURRENT ROW
                            )) *
                            (AVG(milliseconds) OVER (
                                PARTITION BY raceId, driverId
                                ORDER BY lap
                                ROWS BETWEEN {ROLLING_WINDOW_LARGE - 1} PRECEDING AND CURRENT ROW
                            ))
                        )
                    ELSE NULL
                END as consistency_std
            FROM lap_times
        ),
        
        race_context AS (
            SELECT 
                raceId,
                lap,
                AVG(milliseconds) as field_avg_pace,
                MIN(milliseconds) as fastest_lap
            FROM lap_times
            GROUP BY raceId, lap
        ),
        
        final_positions AS (
            SELECT 
                raceId,
                driverId,
                position as final_position
            FROM lap_times
            WHERE (raceId, driverId, lap) IN (
                SELECT raceId, driverId, MAX(lap)
                FROM lap_times
                GROUP BY raceId, driverId
            )
        )
        
        SELECT 
            ds.*,
            rc.field_avg_pace,
            rc.fastest_lap,
            
            -- Relative performance vs field
            ds.milliseconds - rc.field_avg_pace as pace_vs_field,
            ds.rolling_avg_3 - rc.field_avg_pace as rolling_pace_vs_field,
            
            -- Gap to race leader
            ds.milliseconds - rc.fastest_lap as gap_to_fastest,
            
            fp.final_position
            
        FROM driver_stats ds
        JOIN race_context rc ON ds.raceId = rc.raceId AND ds.lap = rc.lap
        JOIN final_positions fp ON ds.raceId = fp.raceId AND ds.driverId = fp.driverId
        WHERE ds.lap >= {PREDICTION_LAP_THRESHOLD}
        """
        
        df = pd.read_sql_query(query, self.conn)
        print(f"Engineered {len(df):,} feature rows")
        return df

    def close(self):
        self.conn.close()
