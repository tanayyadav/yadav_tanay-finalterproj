"""
CS634 Final Project - Binary Classification with Random Forest, SVM, and LSTM
Dataset: Breast Cancer (binary classification, external CSV)
Name: Tanay Yadav
UCID: ty233

Goal: My project aims to implement a variety of machine learning classification algorithms, 
along with a deep learning model, to predict whether a tumor is malignant or benign based on 
diagnostic measurements in the breast cancer dataset.

The models used are:
- Random Forest (RF)  
- Support Vector Machine (SVM)  
- Long Short-Term Memory (LSTM) neural network

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    brier_score_loss,
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, InputLayer
from tensorflow.keras.optimizers import Adam

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)

np.random.seed(42)
tf.random.set_seed(42)


# -------------------------#
# Metric helper functions
# -------------------------#
def confusion_counts(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    P = tp + fn
    N = tn + fp
    return tp, tn, fp, fn, P, N


def rate_metrics(tp, tn, fp, fn, P, N):
    eps = 1e-10
    tpr = tp / (P + eps)
    tnr = tn / (N + eps)
    fpr = fp / (N + eps)
    fnr = fn / (P + eps)
    return tpr, tnr, fpr, fnr


def accuracy_family(tp, tn, fp, fn, P, N):
    eps = 1e-10
    accuracy = (tp + tn) / (P + N + eps)
    balanced_accuracy = 0.5 * ((tp / (P + eps)) + (tn / (N + eps)))
    precision = tp / (tp + fp + eps)
    recall = tp / (P + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    error_rate = 1 - accuracy
    return accuracy, balanced_accuracy, precision, recall, f1, error_rate


def skill_scores(tp, tn, fp, fn, P, N):
    eps = 1e-10
    tpr = tp / (P + eps)
    tnr = tn / (N + eps)
    tss = tpr + tnr - 1

    numerator = 2 * (tp * tn - fp * fn)
    denominator = (P * (fn + tn) + N * (tp + fp) + eps)
    hss = numerator / (denominator + eps)
    return tss, hss


def prob_metrics(y_true, y_proba):
    bs = brier_score_loss(y_true, y_proba)

    base_rate = np.mean(y_true)
    ref_probs = np.full_like(y_true, fill_value=base_rate, dtype=float)
    bs_ref = brier_score_loss(y_true, ref_probs)

    bss = 1 - (bs / (bs_ref + 1e-10))

    auc = roc_auc_score(y_true, y_proba)
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)

    return bs, bss, auc, fpr, tpr


def compute_all_metrics(y_true, y_pred, y_proba):
    tp, tn, fp, fn, P, N = confusion_counts(y_true, y_pred)
    tpr, tnr, fpr, fnr = rate_metrics(tp, tn, fp, fn, P, N)
    acc, bal_acc, prec, rec, f1, err = accuracy_family(tp, tn, fp, fn, P, N)
    tss, hss = skill_scores(tp, tn, fp, fn, P, N)
    bs, bss, auc, roc_fpr, roc_tpr = prob_metrics(y_true, y_proba)

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "P": P,
        "N": N,
        "TPR": tpr,
        "TNR": tnr,
        "FPR": fpr,
        "FNR": fnr,
        "Accuracy": acc,
        "BalancedAccuracy": bal_acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ErrorRate": err,
        "TSS": tss,
        "HSS": hss,
        "BS": bs,
        "BSS": bss,
        "AUC": auc,
        "ROC_FPR": roc_fpr,
        "ROC_TPR": roc_tpr,
    }


# ---------------#
# Model helpers
# ---------------#
def make_lstm_model(timesteps, features_per_step=1):
    model = Sequential()
    model.add(InputLayer(shape=(timesteps, features_per_step)))
    model.add(LSTM(32))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        loss="binary_crossentropy",
        optimizer=Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )
    return model


def reshape_tabular_to_sequence(X_df):
    arr = X_df.values
    return arr.reshape((arr.shape[0], arr.shape[1], 1))


def train_eval_lstm(X_train, y_train, X_test, y_test, epochs=15, batch_size=32):
    X_train_seq = reshape_tabular_to_sequence(X_train)
    X_test_seq = reshape_tabular_to_sequence(X_test)

    timesteps = X_train_seq.shape[1]
    model = make_lstm_model(timesteps, 1)

    model.fit(
        X_train_seq,
        y_train,
        validation_data=(X_test_seq, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    y_proba = model.predict(X_test_seq).ravel()
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = compute_all_metrics(y_test, y_pred, y_proba)
    return metrics, model


# ---------------------#
# ROC plotting helpers
# ---------------------#
def plot_all_folds_roc_per_model(rf_df, svm_df, lstm_df):

    models = {
        "Random Forest": rf_df,
        "SVM": svm_df,
        "LSTM": lstm_df,
    }

    for model_name, df_model in models.items():
        plt.figure(figsize=(7, 5))

        mean_fpr = np.linspace(0.0, 1.0, 100)
        tprs = []
        aucs = []

        folds = sorted(df_model["Fold"].unique())
        for fold in folds:
            row = df_model[df_model["Fold"] == fold].iloc[0]
            fpr = row["ROC_FPR"]
            tpr = row["ROC_TPR"]
            auc = row["AUC"]
            aucs.append(auc)

            
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)

            
            plt.plot(fpr, tpr, alpha=0.3, linewidth=1, label=f"Fold {fold}")

        
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = np.mean(aucs)

        plt.plot(
            mean_fpr,
            mean_tpr,
            linewidth=2.0,
            label=f"Mean ROC (AUC={mean_auc:.3f})",
        )

        
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Baseline")

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{model_name} - ROC Curves for All Folds")
        plt.grid(True)
        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
        plt.tight_layout()

        filename = f"roc_{model_name.lower().replace(' ', '_')}_all_folds.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved all-fold ROC plot for {model_name}: {filename}")


# ------------#
#    Main
# ------------#
def main():
    print(" CS634 Final Project Script (Breast Cancer): ")
    print(" Loading Dataset from CSV: ")

    csv_filename = "breast_cancer.csv"
    target_col = "target"

    df = pd.read_csv(csv_filename)

    print(f"Loaded '{csv_filename}'. Columns found:")
    print(list(df.columns))

    if target_col not in df.columns:
        raise ValueError(f"ERROR: Target column '{target_col}' not found in CSV.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    print("\nDataset loaded.")
    print("Shape of X:", X.shape)
    print("Shape of y:", y.shape)
    print("\nClass distribution:")
    print(y.value_counts())

    print("\nChecking for missing values in features:")
    print(X.isna().sum())

    imputer = SimpleImputer(strategy="mean")
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=X.columns)
    print("Missing values imputed using 'mean' strategy.")

    scaler = StandardScaler()
    X_scaled_array = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled_array, columns=X.columns)
    print("\nFeatures scaled.\n")

    # --------------------#
    # Hyperparameter tuning
    # --------------------#
    print(" Hyperparameter Tuning with GridSearchCV ")


    rf_base = RandomForestClassifier(random_state=42, class_weight="balanced")
    rf_param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 4],
    }
    rf_grid = GridSearchCV(rf_base, rf_param_grid, cv=5, n_jobs=-1)
    rf_grid.fit(X_scaled, y)
    best_rf_params = rf_grid.best_params_
    print("Best RF params:", best_rf_params)

    
    svm_base = SVC(probability=True, random_state=42)
    svm_param_grid = {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
    }
    svm_grid = GridSearchCV(svm_base, svm_param_grid, cv=5, n_jobs=-1)
    svm_grid.fit(X_scaled, y)
    best_svm_params = svm_grid.best_params_
    print("Best SVM params:", best_svm_params)

    print("\nHyperparameter tuning complete.\n")

    # ------------------------------#
    # Stratified K-Fold CV (10 folds)
    # ------------------------------#
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    results_rf = []
    results_svm = []
    results_lstm = []

    fold = 1
    EPOCHS_LSTM = 15
    BATCH_SIZE_LSTM = 32

    print("Starting Stratified 10-Fold Cross-Validation:\n")

    for train_idx, test_idx in skf.split(X_scaled, y):
        print(f"Processing fold {fold}...")

        X_train, X_test = X_scaled.iloc[train_idx], X_scaled.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Random Forest
        rf_model = RandomForestClassifier(
            **best_rf_params, random_state=42, class_weight="balanced"
        )
        rf_model.fit(X_train, y_train)
        y_pred_rf = rf_model.predict(X_test)
        y_proba_rf = rf_model.predict_proba(X_test)[:, 1]
        rf_metrics = compute_all_metrics(y_test, y_pred_rf, y_proba_rf)
        rf_metrics["Fold"] = fold
        results_rf.append(rf_metrics)

        # SVM
        svm_model = SVC(
            **best_svm_params, probability=True, random_state=42
        )
        svm_model.fit(X_train, y_train)
        y_pred_svm = svm_model.predict(X_test)
        y_proba_svm = svm_model.predict_proba(X_test)[:, 1]
        svm_metrics = compute_all_metrics(y_test, y_pred_svm, y_proba_svm)
        svm_metrics["Fold"] = fold
        results_svm.append(svm_metrics)

        # LSTM
        lstm_metrics, _ = train_eval_lstm(
            X_train, y_train, X_test, y_test,
            epochs=EPOCHS_LSTM,
            batch_size=BATCH_SIZE_LSTM,
        )
        lstm_metrics["Fold"] = fold
        results_lstm.append(lstm_metrics)

        print(f"Fold {fold} done.\n")
        fold += 1

    print("Cross-validation complete.\n")

    rf_df = pd.DataFrame(results_rf)
    svm_df = pd.DataFrame(results_svm)
    lstm_df = pd.DataFrame(results_lstm)

    array_cols = ["ROC_FPR", "ROC_TPR"]

    rf_avg = rf_df.drop(columns=array_cols).mean(numeric_only=True)
    svm_avg = svm_df.drop(columns=array_cols).mean(numeric_only=True)
    lstm_avg = lstm_df.drop(columns=array_cols).mean(numeric_only=True)

    
    print("\n Random Forest - Per-Fold Metrics (All 10 Folds) ")
    print(rf_df.drop(columns=array_cols).to_string(index=False))

    print("\n SVM - Per-Fold Metrics (All 10 Folds) ")
    print(svm_df.drop(columns=array_cols).to_string(index=False))

    print("\n LSTM - Per-Fold Metrics (All 10 Folds) ")
    print(lstm_df.drop(columns=array_cols).to_string(index=False))

    
    print("\n AVERAGE METRICS SUMMARY ")
    avg_df = pd.DataFrame(
        [
            ["Random Forest"] + list(rf_avg.values),
            ["SVM"] + list(svm_avg.values),
            ["LSTM"] + list(lstm_avg.values),
        ],
        columns=["Model"] + list(rf_avg.index),
    )
    print(avg_df.to_string(index=False))

    # ROC plots 
    #plot_roc_fold1(knn_df, rf_df, svm_df, lstm_df)
    #plot_individual_rocs(knn_df, rf_df, svm_df, lstm_df)
    plot_all_folds_roc_per_model(rf_df, svm_df, lstm_df)

    print("\n Metrics are printed above, and ROC plots are saved as PNGs.")


if __name__ == "__main__":
    main()
