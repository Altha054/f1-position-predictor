# main.py

from src.sql_feature_engineer import F1FeatureEngineer
from src.model_trainer import PositionPredictor
from src.config import *
import pandas as pd
import os

def main():
    print("=" * 60)
    print("🏎️  F1 TOP-10 FINISHER PREDICTOR")
    print("=" * 60)
    
    # Step 1: Feature Engineering with SQL
    engineer = F1FeatureEngineer()
    engineer.load_csv_to_db(INPUT_CSV)
    features_df = engineer.create_features()
    engineer.close()
    
    print(f"\nFeature columns: {features_df.columns.tolist()}")
    print(f"Dataset shape: {features_df.shape}")
    
    # Step 2: Train/Test Split & Model Training
    predictor = PositionPredictor()
    X_train, X_test, y_train, y_test = predictor.prepare_data(features_df)
    
    print(f"\nTraining set: {len(X_train):,} samples")
    print(f"Test set: {len(X_test):,} samples")
    
    # Create output directory
    os.makedirs("outputs", exist_ok=True)
    
    # ------------------------------------------------------
    # MODEL 1: RANDOM FOREST
    # ------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODEL 1: RANDOM FOREST")
    print("=" * 60)
    predictor.train_random_forest(X_train, y_train)
    rf_metrics = predictor.evaluate(X_test, y_test, save_csv=False)

    # Save Random Forest results
    pd.DataFrame([rf_metrics]).to_csv("outputs/rf_results.csv", index=False)
    rf_preds = X_test.copy()
    rf_preds["actual"] = y_test
    rf_preds["predicted"] = predictor.model.predict(X_test)
    rf_preds["probability_top10"] = predictor.model.predict_proba(X_test)[:, 1]
    rf_preds.to_csv("outputs/rf_predictions.csv", index=False)

    print(f"\n✅ Random Forest metrics saved to outputs/rf_results.csv")
    print(f"✅ Random Forest predictions saved to outputs/rf_predictions.csv")

    print(f"\nRandom Forest Metrics:")
    for k, v in rf_metrics.items():
        print(f"  {k.capitalize()}: {v:.3f}")
    
    # ------------------------------------------------------
    # MODEL 2: GRADIENT BOOSTING (XGBoost)
    # ------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODEL 2: GRADIENT BOOSTING (XGBoost)")
    print("=" * 60)
    predictor.train_gradient_boosting(X_train, y_train)
    gb_metrics = predictor.evaluate(X_test, y_test, save_csv=False)

    # Save Gradient Boosting results
    pd.DataFrame([gb_metrics]).to_csv("outputs/gb_results.csv", index=False)
    gb_preds = X_test.copy()
    gb_preds["actual"] = y_test
    gb_preds["predicted"] = predictor.model.predict(X_test)
    gb_preds["probability_top10"] = predictor.model.predict_proba(X_test)[:, 1]
    gb_preds.to_csv("outputs/gb_predictions.csv", index=False)

    print(f"\n✅ Gradient Boosting metrics saved to outputs/gb_results.csv")
    print(f"✅ Gradient Boosting predictions saved to outputs/gb_predictions.csv")

    print(f"\nGradient Boosting Metrics:")
    for k, v in gb_metrics.items():
        print(f"  {k.capitalize()}: {v:.3f}")
    
    # ------------------------------------------------------
    # FEATURE IMPORTANCE
    # ------------------------------------------------------
    print("\n" + "=" * 60)
    print("TOP 10 MOST IMPORTANT FEATURES")
    print("=" * 60)
    importance = predictor.get_feature_importance()
    if importance is not None:
        print(importance.head(10).to_string(index=False))
        importance.to_csv("outputs/feature_importance.csv", index=False)
        print("✅ Feature importance saved to outputs/feature_importance.csv")
    else:
        print("Feature importance not available for this model.")
    
    # ------------------------------------------------------
    # SAVE MODEL (optional)
    # ------------------------------------------------------
    predictor.save_model()
    
    print("\n" + "=" * 60)
    print("✅ COMPLETE — MODEL TRAINED, EVALUATED, AND RESULTS SAVED")
    print("=" * 60)

if __name__ == "__main__":
    main()
