import os
import polars as pl
import numpy as np
from catboost import CatBoostRegressor
import warnings

warnings.filterwarnings('ignore')
import kaggle_evaluation.mitsui_inference_server

NUM_TARGET_COLUMNS = 424


class ModelManager:
    def __init__(self):
        self.models = {}
        self.feature_cols = []
        self.trained = False

    def create_features(self, df: pl.DataFrame, lag_dfs=None) -> pl.DataFrame:
        features_df = df.clone()

        key_instruments = [col for col in df.columns if any(x in col for x in ["Gold", "Oil", "USD", "EUR"])]
        for col in key_instruments:
            if col in features_df.columns:
                features_df = features_df.with_columns([
                    pl.col(col).rolling_mean(5).alias(f"{col}_roll_mean"),
                    pl.col(col).rolling_std(5).alias(f"{col}_roll_std")
                ])

        if lag_dfs:
            for i, lag_df in enumerate(lag_dfs, 1):
                if lag_df is not None and len(lag_df) > 0:
                    lag_cols = [f"lag{i}_{col}" for col in lag_df.columns]
                    lag_df_renamed = lag_df.rename({old: new for old, new in zip(lag_df.columns, lag_cols)})
                    features_df = pl.concat([features_df, lag_df_renamed], how="horizontal")

        return features_df.fill_null(strategy="forward").fill_null(strategy="backward").fill_null(0)

    def train_models_once(self, test_sample: pl.DataFrame):
        if self.trained:
            return

        try:
            train_pl = pl.read_csv('/kaggle/input/mitsui-commodity-prediction-challenge/train.csv')
            train_labels_pl = pl.read_csv('/kaggle/input/mitsui-commodity-prediction-challenge/train_labels.csv')

            train_pl = train_pl.fill_null(strategy='forward').fill_null(strategy='backward').fill_null(0)

            skip_cols = {"date_id"}
            self.feature_cols = [col for col in train_pl.columns if col not in skip_cols]
            target_cols = [col for col in train_labels_pl.columns if col.startswith("target_")]

            X_train_enhanced = self.create_features(train_pl)

            catboost_params = {
                "iterations": 500,
                "learning_rate": 0.05,
                "depth": 6,
                "l2_leaf_reg": 4,
                "verbose": True,
                "random_seed": 52
            }

            # Add row index for proper joining
            X_train_with_idx = X_train_enhanced.with_row_count("idx")
            train_labels_with_idx = train_labels_pl.with_row_count("idx")

            for target_col in target_cols:
                # Join on row index and filter non-null targets
                joined_df = X_train_with_idx.join(
                    train_labels_with_idx.select(["idx", target_col]),
                    on="idx",
                    how="inner"
                ).filter(pl.col(target_col).is_not_null())

                if len(joined_df) == 0:
                    continue

                # Prepare features and target
                X_valid = joined_df.drop(["idx", target_col]).to_pandas()
                y_valid = joined_df.select(target_col).to_pandas().iloc[:, 0]

                model = CatBoostRegressor(**catboost_params)
                model.fit(X_valid, y_valid)
                self.models[target_col] = model

            self.trained = True

        except Exception as e:
            print(f"Training failed: {e}")
            self.feature_cols = list(test_sample.columns)
            self.trained = True

    def predict_single(self, test: pl.DataFrame, lag_dfs=None) -> pl.DataFrame:
        if not self.trained:
            self.train_models_once(test)

        test_enhanced = self.create_features(test, lag_dfs)
        X_test_pd = test_enhanced.to_pandas()

        predictions_dict = {}
        for i in range(NUM_TARGET_COLUMNS):
            target_col = f"target_{i}"
            if target_col in self.models:
                try:
                    pred = self.models[target_col].predict(X_test_pd)[0]
                except:
                    pred = 0.0
            else:
                pred = 0.0
            predictions_dict[target_col] = [pred]

        return pl.DataFrame(predictions_dict)


# Global model manager instance
model_manager = ModelManager()


def predict(
        test: pl.DataFrame,
        label_lags_1_batch: pl.DataFrame,
        label_lags_2_batch: pl.DataFrame,
        label_lags_3_batch: pl.DataFrame,
        label_lags_4_batch: pl.DataFrame,
) -> pl.DataFrame:
    # Pass lag features to model
    lag_dfs = [label_lags_1_batch, label_lags_2_batch, label_lags_3_batch, label_lags_4_batch]
    predictions = model_manager.predict_single(test, lag_dfs)

    assert isinstance(predictions, pl.DataFrame)
    assert len(predictions) == 1
    assert len(predictions.columns) == NUM_TARGET_COLUMNS

    return predictions


# Inference server setup
inference_server = kaggle_evaluation.mitsui_inference_server.MitsuiInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/mitsui-commodity-prediction-challenge/',))