import warnings
warnings.filterwarnings("ignore")

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR


DATA_PATH = "f1_strategy_dataset_v4.csv"
OUTPUT_DIR = "cv_model_outputs"

# Fixed mapping from dataset
DRIVER_COL_NAME = "Driver"   # column A
LAP_COL_IDX = 1              # column B -> LapNumber
POS_COL_IDX = 5              # column F -> Position
PIT_FLAG_COL_IDX = 12        # column M -> PitNextLap

POSITION_DROP_THRESHOLD = 3
RANDOM_STATE = 42
MAX_OBJECT_CARDINALITY = 40
TOP_FEATURES_TO_SAVE = 20
N_SPLITS = 5

# features user should NOT have to enter manually
MANUAL_EXCLUDE_FEATURES = {"Driver", "Position", "PitStop", "Position_Change"}


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def round_laps(preds):
    rounded = np.rint(preds).astype(int)
    rounded[rounded < 1] = 1
    return rounded


def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)


def infer_columns(df):
    cols = list(df.columns)

    lap_col = cols[LAP_COL_IDX]
    pos_col = cols[POS_COL_IDX]
    pit_flag_col = cols[PIT_FLAG_COL_IDX]

    driver_col = DRIVER_COL_NAME if DRIVER_COL_NAME in cols else None
    race_col = next((c for c in ["race_name", "Race", "Race_Name", "name", "grand_prix", "racename"] if c in cols), None)
    year_col = next((c for c in ["year", "Year", "season", "Season"] if c in cols), None)
    points_col = next((c for c in ["points", "Points"] if c in cols), None)

    return lap_col, pos_col, pit_flag_col, race_col, year_col, driver_col, points_col


def add_numeric_conversion(df, columns):
    for c in columns:
        if c is not None and c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def build_rule_enhanced_labels(df, lap_col, pos_col, pit_flag_col, driver_col, race_col, year_col):
    work = df.copy()

    if driver_col is None:
        raise ValueError("Driver column was not found. Check DRIVER_COL_NAME.")

    group_cols = [driver_col]
    if year_col is not None:
        group_cols.append(year_col)
    if race_col is not None:
        group_cols.append(race_col)

    work = add_numeric_conversion(work, [lap_col, pos_col, pit_flag_col, year_col])
    work = work.sort_values(group_cols + [lap_col]).reset_index(drop=True)

    work["rule_enhanced_optimal"] = 0
    work["future_position_drop"] = np.nan

    total_groups = work.groupby(group_cols, dropna=False).ngroups
    print(f"Total driver-race groups to process: {total_groups}")

    group_counter = 0
    for _, grp in work.groupby(group_cols, dropna=False):
        group_counter += 1
        if group_counter % 200 == 0:
            print(f"Processed {group_counter}/{total_groups} groups")

        grp = grp.sort_values(lap_col).copy()
        pit_rows = grp[grp[pit_flag_col].fillna(0).eq(1)]

        for idx in pit_rows.index:
            current_pos = work.at[idx, pos_col]
            if pd.isna(current_pos):
                continue

            later = grp.loc[grp.index > idx].copy()
            if later.empty:
                continue

            next_pit_rows = later[later[pit_flag_col].fillna(0).eq(1)]

            if not next_pit_rows.empty:
                next_pit_idx = next_pit_rows.index[0]
                horizon = grp.loc[(grp.index > idx) & (grp.index < next_pit_idx)].copy()
            else:
                horizon = later.copy()

            if horizon.empty:
                continue

            future_positions = pd.to_numeric(horizon[pos_col], errors="coerce").dropna()
            if future_positions.empty:
                continue

            worst_future_pos = future_positions.max()
            drop_value = worst_future_pos - current_pos
            work.at[idx, "future_position_drop"] = drop_value

            if drop_value >= POSITION_DROP_THRESHOLD:
                work.at[idx, "rule_enhanced_optimal"] = 1

    labelled = work.loc[work["rule_enhanced_optimal"] == 1].copy()
    labelled["target_optimal_pit_lap"] = pd.to_numeric(labelled[lap_col], errors="coerce")
    labelled = labelled[labelled["target_optimal_pit_lap"].notna()].copy()

    return work, labelled


def remove_leakage_columns(X, protected_cols):
    leakage_terms = [
        "optimal_pit",
        "target_pit",
        "next_pit_lap",
        "pit_lap",
        "future_position_drop",
        "rule_enhanced_optimal",
        "actual_optimal",
        "predicted_optimal",
    ]

    for c in list(X.columns):
        lc = str(c).lower()
        if c in protected_cols:
            continue
        if any(term in lc for term in leakage_terms):
            X.drop(columns=[c], inplace=True)

    return X


def prepare_features(labelled_df, pit_flag_col, lap_col, keep_cols=None):
    if keep_cols is None:
        keep_cols = []

    drop_cols = {
        "target_optimal_pit_lap",
        "rule_enhanced_optimal",
        pit_flag_col,
        lap_col,
    }

    X = labelled_df.drop(columns=[c for c in drop_cols if c in labelled_df.columns], errors="ignore").copy()
    y = labelled_df["target_optimal_pit_lap"].astype(float)

    for c in list(X.columns):
        if X[c].isna().all():
            X.drop(columns=[c], inplace=True)

    X = remove_leakage_columns(X, protected_cols=set(keep_cols))

    for c in X.select_dtypes(include=["object"]).columns.tolist():
        if X[c].nunique(dropna=True) > MAX_OBJECT_CARDINALITY:
            X.drop(columns=[c], inplace=True)

    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat_cols,
        ),
    ])

    return X, y, preprocessor


def build_model_pipelines(preprocessor):
    return {
        "Linear Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]),
        "Random Forest Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=250,
                max_depth=18,
                min_samples_split=4,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Support Vector Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", SVR(kernel="rbf", C=10, epsilon=0.1)),
        ]),
    }


def cross_validate_models(X, y, pipelines):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    metrics = []
    fitted_models = {}
    preds_store = {}

    for name, pipe in pipelines.items():
        print(f"Cross-validating model: {name}")

        cv_pred_raw = cross_val_predict(pipe, X, y, cv=kf, n_jobs=1)
        cv_pred_int = round_laps(cv_pred_raw)

        metrics.append({
            "model": name,
            "MAE": float(mean_absolute_error(y, cv_pred_int)),
            "RMSE": rmse(y, cv_pred_int),
            "R2": float(r2_score(y, cv_pred_int)),
        })

        pipe.fit(X, y)
        fitted_models[name] = pipe
        preds_store[name] = {
            "y_true": y.copy(),
            "y_pred_raw": cv_pred_raw.copy(),
            "y_pred_int": cv_pred_int.copy()
        }

        print(f"Finished cross-validation: {name}")

    metrics_df = pd.DataFrame(metrics).sort_values("RMSE").reset_index(drop=True)
    return metrics_df, fitted_models, preds_store


def select_last_20_races_from_abu_dhabi_2025(df, race_col, year_col):
    if race_col is None or year_col is None:
        return df.copy(), pd.DataFrame()

    races = (
        df[[year_col, race_col]]
        .drop_duplicates()
        .sort_values([year_col, race_col], ascending=[False, False])
        .reset_index(drop=True)
    )

    names = races[race_col].astype(str).str.lower()
    start_mask = (
        races[year_col].astype(str).eq("2025")
        & names.str.contains("abu", na=False)
        & names.str.contains("dhabi", na=False)
    )

    start_idx = int(np.where(start_mask)[0][0]) if start_mask.any() else 0
    selected = races.iloc[start_idx:start_idx + 20].copy()

    filtered = df.merge(selected, on=[year_col, race_col], how="inner")
    return filtered, selected


def top_3_racers(window_df, driver_col, pos_col, points_col):
    if driver_col is None:
        return pd.DataFrame(), []

    grp = window_df.groupby(driver_col).agg(
        labelled_samples=(driver_col, "count"),
        avg_position=(pos_col, "mean"),
        mean_optimal_pit_lap=("target_optimal_pit_lap", "mean"),
    )

    if points_col is not None and points_col in window_df.columns:
        grp["points_sum"] = (
            pd.to_numeric(window_df[points_col], errors="coerce")
            .groupby(window_df[driver_col])
            .sum()
        )
        top3 = (
            grp.reset_index()
            .sort_values(["points_sum", "avg_position"], ascending=[False, True])
            .head(3)
        )
    else:
        top3 = (
            grp.reset_index()
            .sort_values(["avg_position", "labelled_samples"], ascending=[True, False])
            .head(3)
        )

    return top3, top3[driver_col].tolist()


def evaluate_top3(window_df, top3_names, driver_col, pos_col, X_columns, fitted_models):
    if driver_col is None or not top3_names:
        return pd.DataFrame()

    eval_df = window_df[window_df[driver_col].isin(top3_names)].copy()
    eval_df = eval_df[eval_df["target_optimal_pit_lap"].notna()].copy()
    FX = eval_df.reindex(columns=X_columns)

    rows = []

    for model_name, model in fitted_models.items():
        preds = model.predict(FX)
        preds_int = round_laps(preds)

        temp = eval_df.copy()
        temp["predicted_optimal_pit_lap"] = preds_int

        for racer in top3_names:
            sub = temp[temp[driver_col] == racer].copy()
            if len(sub) == 0:
                continue

            rows.append({
                "model": model_name,
                "driver": racer,
                "samples": int(len(sub)),
                "mean_actual_optimal_pit_lap": float(sub["target_optimal_pit_lap"].mean()),
                "mean_predicted_optimal_pit_lap": float(sub["predicted_optimal_pit_lap"].mean()),
                "mean_position": float(pd.to_numeric(sub[pos_col], errors="coerce").mean()),
                "MAE": float(mean_absolute_error(sub["target_optimal_pit_lap"], sub["predicted_optimal_pit_lap"])),
                "RMSE": rmse(sub["target_optimal_pit_lap"], sub["predicted_optimal_pit_lap"]),
                "R2": float(r2_score(sub["target_optimal_pit_lap"], sub["predicted_optimal_pit_lap"])) if len(sub) > 1 else np.nan,
            })

    return pd.DataFrame(rows)


def save_feature_importance_random_forest(fitted_models, X, y, out_csv):
    if "Random Forest Regression" not in fitted_models:
        return None

    rf_pipe = fitted_models["Random Forest Regression"]

    result = permutation_importance(
        rf_pipe,
        X,
        y,
        n_repeats=5,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).head(TOP_FEATURES_TO_SAVE)

    importance_df.to_csv(out_csv, index=False)
    return importance_df


def save_actual_vs_predicted_plots(preds_store, out_dir):
    for model_name, values in preds_store.items():
        y_true = np.array(values["y_true"])
        y_pred = np.array(values["y_pred_int"])

        plt.figure(figsize=(7, 6))
        plt.scatter(y_true, y_pred, alpha=0.65)
        mn = min(y_true.min(), y_pred.min())
        mx = max(y_true.max(), y_pred.max())
        plt.plot([mn, mx], [mn, mx], linestyle="--")
        plt.xlabel("Actual optimal pit lap")
        plt.ylabel("Predicted optimal pit lap")
        plt.title(f"Cross-Validated Actual vs Predicted - {model_name}")
        plt.tight_layout()

        fname = model_name.lower().replace(" ", "_") + "_cv_actual_vs_predicted.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=180)
        plt.close()


def save_residual_plots(preds_store, out_dir):
    for model_name, values in preds_store.items():
        y_true = np.array(values["y_true"])
        y_pred = np.array(values["y_pred_int"])
        residuals = y_true - y_pred

        plt.figure(figsize=(7, 6))
        plt.scatter(y_pred, residuals, alpha=0.65)
        plt.axhline(0, linestyle="--")
        plt.xlabel("Predicted optimal pit lap")
        plt.ylabel("Residual (actual - predicted)")
        plt.title(f"Cross-Validated Residual Plot - {model_name}")
        plt.tight_layout()

        fname = model_name.lower().replace(" ", "_") + "_cv_residuals.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=180)
        plt.close()


def save_error_histograms(preds_store, out_dir):
    for model_name, values in preds_store.items():
        y_true = np.array(values["y_true"])
        y_pred = np.array(values["y_pred_int"])
        errors = y_true - y_pred

        plt.figure(figsize=(7, 6))
        plt.hist(errors, bins=20, edgecolor="black")
        plt.xlabel("Prediction error (actual - predicted)")
        plt.ylabel("Frequency")
        plt.title(f"Cross-Validated Error Distribution - {model_name}")
        plt.tight_layout()

        fname = model_name.lower().replace(" ", "_") + "_cv_error_histogram.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=180)
        plt.close()


def save_summary_text(path, column_mapping, labelled_count, feature_count, metrics_df, top3_df, top3_eval_df):
    lines = []
    lines.append("Cross-validated rule-enhanced optimal pit stop regression")
    lines.append("")
    lines.append("Column mapping used:")
    for k, v in column_mapping.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append(f"Rule-enhanced labelled rows: {labelled_count}")
    lines.append(f"Features used for training: {feature_count}")
    lines.append("")
    lines.append("Cross-validation metrics:")
    lines.append(metrics_df.to_csv(index=False))
    lines.append("Top 3 racers:")
    lines.append(top3_df.to_csv(index=False))
    lines.append("Top 3 racer-wise evaluation:")
    lines.append(top3_eval_df.to_csv(index=False))

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_best_model(fitted_models, metrics_df, feature_columns, out_dir):
    best_model_name = metrics_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]

    joblib.dump(best_model, os.path.join(out_dir, "best_pitstop_model_cv.joblib"))

    metadata = {
        "best_model_name": best_model_name,
        "feature_columns": list(feature_columns),
        "manual_excluded_features": sorted(list(MANUAL_EXCLUDE_FEATURES)),
    }

    with open(os.path.join(out_dir, "model_metadata_cv.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return best_model_name


def manual_prediction_interface(best_model, feature_columns):
    print("\n=== Manual Pit Stop Prediction Interface ===")
    print("Enter values only for the features below.")
    print("Driver, Position, PitStop, and Position_Change are intentionally excluded.")
    print("If you do not know a value, press Enter and it will be treated as missing.\n")

    allowed_features = [c for c in feature_columns if c not in MANUAL_EXCLUDE_FEATURES]

    user_input = {}
    for col in feature_columns:
        if col in allowed_features:
            val = input(f"{col}: ").strip()
            if val == "":
                user_input[col] = np.nan
            else:
                try:
                    user_input[col] = float(val)
                except ValueError:
                    user_input[col] = val
        else:
            user_input[col] = np.nan

    input_df = pd.DataFrame([user_input], columns=feature_columns)
    pred = best_model.predict(input_df)[0]
    pred_int = int(max(1, round(pred)))

    print(f"\nRecommended ideal pit stop lap: {pred_int}")
    return pred_int


def main():
    print("Step 1: Reading dataset")
    safe_mkdir(OUTPUT_DIR)
    df = pd.read_csv(DATA_PATH)

    lap_col, pos_col, pit_flag_col, race_col, year_col, driver_col, points_col = infer_columns(df)

    print("Detected columns:")
    print("Driver:", driver_col)
    print("Lap:", lap_col)
    print("Position:", pos_col)
    print("Pit Flag:", pit_flag_col)
    print("Race:", race_col)
    print("Year:", year_col)
    print("Points:", points_col)
    print()

    print("Step 2: Numeric conversion")
    df = add_numeric_conversion(df, [lap_col, pos_col, pit_flag_col, year_col, points_col])

    print("Step 3: Building rule-enhanced labels")
    full_df, labelled_df = build_rule_enhanced_labels(
        df=df,
        lap_col=lap_col,
        pos_col=pos_col,
        pit_flag_col=pit_flag_col,
        driver_col=driver_col,
        race_col=race_col,
        year_col=year_col,
    )

    print("Labelled rows:", len(labelled_df))

    if labelled_df.empty:
        raise ValueError(
            "No rule-enhanced optimal pit rows were created. "
            "Try lowering POSITION_DROP_THRESHOLD to 2."
        )

    print("Step 4: Preparing features")
    keep_cols = [driver_col, race_col, year_col, pos_col, points_col]
    X, y, preprocessor = prepare_features(labelled_df, pit_flag_col, lap_col, keep_cols=keep_cols)

    print("Feature matrix shape:", X.shape)
    print("Training features:", list(X.columns))

    print("Step 5: K-fold cross-validation")
    pipelines = build_model_pipelines(preprocessor)
    metrics_df, fitted_models, preds_store = cross_validate_models(X, y, pipelines)

    print("Step 6: Selecting 20-race window")
    window_df, selected_races = select_last_20_races_from_abu_dhabi_2025(labelled_df, race_col, year_col)

    print("Step 7: Top 3 racers")
    top3_df, top3_names = top_3_racers(window_df, driver_col, pos_col, points_col)
    print("Top 3 racers:", top3_names)

    print("Step 8: Evaluating top 3")
    top3_eval_df = evaluate_top3(window_df, top3_names, driver_col, pos_col, X.columns, fitted_models)

    print("Step 9: Saving outputs")
    labelled_df.to_csv(os.path.join(OUTPUT_DIR, "labelled_optimal_pit_rows_cv.csv"), index=False)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "model_metrics_cv.csv"), index=False)
    top3_df.to_csv(os.path.join(OUTPUT_DIR, "top3_racers_window_cv.csv"), index=False)
    top3_eval_df.to_csv(os.path.join(OUTPUT_DIR, "top3_racers_model_eval_cv.csv"), index=False)
    selected_races.to_csv(os.path.join(OUTPUT_DIR, "selected_20_races_cv.csv"), index=False)

    importance_df = save_feature_importance_random_forest(
        fitted_models,
        X,
        y,
        os.path.join(OUTPUT_DIR, "random_forest_feature_importance_cv.csv"),
    )

    save_actual_vs_predicted_plots(preds_store, OUTPUT_DIR)
    save_residual_plots(preds_store, OUTPUT_DIR)
    save_error_histograms(preds_store, OUTPUT_DIR)

    save_summary_text(
        os.path.join(OUTPUT_DIR, "summary_cv.txt"),
        {
            "Driver column (A)": driver_col,
            "Lap column (B)": lap_col,
            "Position column (F)": pos_col,
            "Pit flag column (M)": pit_flag_col,
            "Race column": race_col,
            "Year column": year_col,
            "Points column": points_col,
        },
        labelled_count=len(labelled_df),
        feature_count=X.shape[1],
        metrics_df=metrics_df,
        top3_df=top3_df,
        top3_eval_df=top3_eval_df,
    )

    best_model_name = save_best_model(fitted_models, metrics_df, X.columns, OUTPUT_DIR)

    print("\nCross-validated training completed.")
    print("\nBest model:")
    print(metrics_df.iloc[0])

    print("\nTop 3 racers:")
    print(top3_df)

    if importance_df is not None:
        print("\nTop Random Forest features:")
        print(importance_df.head(10))

    print(f"\nSaved best model: {best_model_name}")
    print(f"Model artifacts saved in: {OUTPUT_DIR}")

    run_manual = input("\nDo you want to manually enter race data for a pit-stop prediction? (y/n): ").strip().lower()
    if run_manual == "y":
        best_model = fitted_models[best_model_name]
        manual_prediction_interface(best_model, X.columns)


if __name__ == "__main__":
    main()
