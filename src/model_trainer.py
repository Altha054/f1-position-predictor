"""ML model training and evaluation for F1 Top-10 prediction"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, classification_report, confusion_matrix
)
import pickle
from src.config import *
from xgboost import XGBClassifier 
import os


class PositionPredictor:
    def __init__(self):
        self.model = None
        self.feature_columns = None

    def prepare_data(self, df):
        """Prepare features and target for Top-10 classification"""
        df = df.dropna()

        # Binary target: 1 = Top 10 finisher, 0 = others
        df["is_top10"] = (df["final_position"] <= 10).astype(int)

        feature_cols = [
            "lap", "position", "milliseconds",
            "rolling_avg_3", "rolling_avg_5",
            "lap_delta", "position_change",
            "cumulative_avg", "race_progress",
            "consistency_std", "field_avg_pace",
            "pace_vs_field", "rolling_pace_vs_field",
            "gap_to_fastest"
        ]

        X = df[feature_cols]
        y = df["is_top10"]

        self.feature_columns = feature_cols

        return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    def train_random_forest(self, X_train, y_train):
        print("\nTraining Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=15,
            min_samples_split=50,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)

    def train_gradient_boosting(self, X_train, y_train):
        """Train XGBoost model (faster, more scalable)"""
        print("\nTraining XGBoost Gradient Boosting...")

        self.model = XGBClassifier(
            n_estimators=300,          # number of boosted trees
            max_depth=7,               # tree depth (controls complexity)
            learning_rate=0.1,         # step size shrinkage
            subsample=0.8,             # use 80% of rows per tree
            colsample_bytree=0.8,      # use 80% of features per tree
            random_state=RANDOM_STATE,
            n_jobs=-1,                 # use all CPU cores
            tree_method="hist",        # much faster than 'auto'
            eval_metric="logloss",     # cleaner training output
            use_label_encoder=False
        )

        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test, save_csv=False):
        """Evaluate model, print metrics, and optionally save results to CSV."""
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba)
        }

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Not Top 10", "Top 10"]))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # 🔥 Optional CSV saving
        if save_csv:
            os.makedirs("outputs", exist_ok=True)

            # Save metrics
            pd.DataFrame([metrics]).to_csv("outputs/model_results.csv", index=False)
            print("✅ Metrics saved to outputs/model_results.csv")

            # Save predictions
            preds_df = X_test.copy()
            preds_df["actual"] = y_test
            preds_df["predicted"] = y_pred
            preds_df["probability_top10"] = y_proba
            preds_df.to_csv("outputs/predictions.csv", index=False)
            print("✅ Predictions saved to outputs/predictions.csv")

        return metrics

    def get_feature_importance(self):
        if hasattr(self.model, "feature_importances_"):
            return (
                pd.DataFrame({
                    "feature": self.feature_columns,
                    "importance": self.model.feature_importances_
                })
                .sort_values("importance", ascending=False)
            )
        return None

    def save_model(self, path=OUTPUT_MODEL):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "features": self.feature_columns}, f)
            print(f"\nModel saved to {path}")

    def load_model(self, path=OUTPUT_MODEL):
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.model = data["model"]
            self.feature_columns = data["features"]
