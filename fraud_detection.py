# ============================================================
# IEEE-CIS FRAUD DETECTION - PRODUCTION GRADE ENSEMBLE
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import gc
import os
import random
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc
)

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIG
# ============================================================

SEED = 42
TARGET = "isFraud"
N_SPLITS = 5

DATA_PATH = "./"

random.seed(SEED)
np.random.seed(SEED)

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ============================================================
# MEMORY OPTIMIZATION
# ============================================================

def reduce_mem_usage(df):

    start_mem = df.memory_usage().sum() / 1024**2

    for col in df.columns:

        col_type = df[col].dtype

        # Skip object/string/category columns
        if (
            pd.api.types.is_object_dtype(col_type)
            or pd.api.types.is_string_dtype(col_type)
            or pd.api.types.is_categorical_dtype(col_type)
        ):
            continue

        try:

            c_min = df[col].min()
            c_max = df[col].max()

            # Integer columns
            if pd.api.types.is_integer_dtype(col_type):

                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)

                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)

                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)

                else:
                    df[col] = df[col].astype(np.int64)

            # Float columns
            elif pd.api.types.is_float_dtype(col_type):

                df[col] = df[col].astype(np.float32)

        except Exception as e:

            print(f"Could not process column {col}: {e}")

    end_mem = df.memory_usage().sum() / 1024**2

    print(f"Memory reduced from {start_mem:.2f} MB to {end_mem:.2f} MB")

    return df

# ============================================================
# LOAD DATA
# ============================================================

print("Loading datasets...")

train_trans = pd.read_csv(DATA_PATH + "train_transaction.csv")
train_id = pd.read_csv(DATA_PATH + "train_identity.csv")

test_trans = pd.read_csv(DATA_PATH + "test_transaction.csv")
test_id = pd.read_csv(DATA_PATH + "test_identity.csv")

sample_sub = pd.read_csv(DATA_PATH + "sample_submission.csv")

# ============================================================
# MERGE
# ============================================================

print("Merging datasets...")

train = train_trans.merge(
    train_id,
    on="TransactionID",
    how="left"
)

test = test_trans.merge(
    test_id,
    on="TransactionID",
    how="left"
)

del train_trans, train_id
del test_trans, test_id

gc.collect()

# ============================================================
# MEMORY REDUCTION
# ============================================================

train = reduce_mem_usage(train)
test = reduce_mem_usage(test)

# ============================================================
# FEATURE ENGINEERING
# ============================================================

print("Feature engineering...")

# Time Features
train["TransactionDT_days"] = train["TransactionDT"] / (3600 * 24)
test["TransactionDT_days"] = test["TransactionDT"] / (3600 * 24)

# Amount Features
train["TransactionAmt_log"] = np.log1p(train["TransactionAmt"])
test["TransactionAmt_log"] = np.log1p(test["TransactionAmt"])

# Missing Values Count
train["null_count"] = train.isnull().sum(axis=1)
test["null_count"] = test.isnull().sum(axis=1)

# Email Features
for col in ["P_emaildomain", "R_emaildomain"]:

    train[col] = train[col].astype(str)
    test[col] = test[col].astype(str)

    train[col + "_suffix"] = train[col].str.split(".").str[-1]
    test[col + "_suffix"] = test[col].str.split(".").str[-1]

# ============================================================
# LABEL ENCODING
# ============================================================

print("Encoding categorical variables...")

combined = pd.concat([train, test], axis=0)

categorical_cols = combined.select_dtypes(include=["object"]).columns

for col in categorical_cols:

    le = LabelEncoder()

    combined[col] = combined[col].astype(str)

    le.fit(combined[col])

    combined[col] = le.transform(combined[col])

train = combined.iloc[:len(train)]
test = combined.iloc[len(train):]

del combined
gc.collect()

# ============================================================
# FEATURES
# ============================================================

features = [
    col for col in train.columns
    if col not in [TARGET]
]

X = train[features]
y = train[TARGET]

X_test = test[features]

print(f"Training shape: {X.shape}")
print(f"Test shape: {X_test.shape}")

# ============================================================
# CROSS VALIDATION
# ============================================================

folds = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

# ============================================================
# MODEL PARAMETERS
# ============================================================

LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.02,
    "num_leaves": 256,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbosity": -1,
    "seed": SEED,
    "n_estimators": 3000
}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "learning_rate": 0.03,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": SEED,
    "n_estimators": 3000
}

CAT_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "learning_rate": 0.03,
    "depth": 8,
    "iterations": 3000,
    "verbose": 200,
    "random_seed": SEED
}

# ============================================================
# STORAGE
# ============================================================

oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
oof_cat = np.zeros(len(X))

pred_lgb = np.zeros(len(X_test))
pred_xgb = np.zeros(len(X_test))
pred_cat = np.zeros(len(X_test))

# ============================================================
# TRAINING
# ============================================================

for fold, (train_idx, valid_idx) in enumerate(folds.split(X, y)):

    print("\n")
    print("=" * 60)
    print(f"FOLD {fold+1}")
    print("=" * 60)

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_valid = X.iloc[valid_idx]
    y_valid = y.iloc[valid_idx]

    # ========================================================
    # LIGHTGBM
    # ========================================================

    print("\nTraining LightGBM...")

    lgb_model = lgb.LGBMClassifier(**LGB_PARAMS)

    lgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        callbacks=[lgb.early_stopping(200)]
    )

    oof_lgb[valid_idx] = lgb_model.predict_proba(X_valid)[:, 1]

    pred_lgb += (
        lgb_model.predict_proba(X_test)[:, 1]
        / N_SPLITS
    )

    # ========================================================
    # XGBOOST
    # ========================================================

    print("\nTraining XGBoost...")

    xgb_model = xgb.XGBClassifier(**XGB_PARAMS)

    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=200
    )

    oof_xgb[valid_idx] = xgb_model.predict_proba(X_valid)[:, 1]

    pred_xgb += (
        xgb_model.predict_proba(X_test)[:, 1]
        / N_SPLITS
    )

    # ========================================================
    # CATBOOST
    # ========================================================

    print("\nTraining CatBoost...")

    cat_model = CatBoostClassifier(**CAT_PARAMS)

    cat_model.fit(
        X_train,
        y_train,
        eval_set=(X_valid, y_valid)
    )

    oof_cat[valid_idx] = cat_model.predict_proba(X_valid)[:, 1]

    pred_cat += (
        cat_model.predict_proba(X_test)[:, 1]
        / N_SPLITS
    )

    # ========================================================
    # SAVE MODELS
    # ========================================================

    joblib.dump(
        lgb_model,
        f"models/lgb_fold_{fold}.pkl"
    )

    joblib.dump(
        xgb_model,
        f"models/xgb_fold_{fold}.pkl"
    )

    joblib.dump(
        cat_model,
        f"models/cat_fold_{fold}.pkl"
    )

    gc.collect()

# ============================================================
# ENSEMBLE
# ============================================================

print("\nCreating ensemble predictions...")

oof_ensemble = (
    0.4 * oof_lgb +
    0.3 * oof_xgb +
    0.3 * oof_cat
)

test_ensemble = (
    0.4 * pred_lgb +
    0.3 * pred_xgb +
    0.3 * pred_cat
)

# ============================================================
# METRICS
# ============================================================

print("\nEvaluating...")

auc_score = roc_auc_score(y, oof_ensemble)

binary_preds = (oof_ensemble > 0.5).astype(int)

precision = precision_score(y, binary_preds)
recall = recall_score(y, binary_preds)
f1 = f1_score(y, binary_preds)

print("\n")
print("=" * 60)
print("FINAL METRICS")
print("=" * 60)

print(f"AUC-ROC : {auc_score:.5f}")
print(f"Precision: {precision:.5f}")
print(f"Recall   : {recall:.5f}")
print(f"F1 Score : {f1:.5f}")

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y, binary_preds)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("plots/confusion_matrix.png")

plt.show()

# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(y, oof_ensemble)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")

plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig("plots/roc_curve.png")

plt.show()

# ============================================================
# PRECISION RECALL CURVE
# ============================================================

precision_vals, recall_vals, _ = precision_recall_curve(
    y,
    oof_ensemble
)

plt.figure(figsize=(8, 6))

plt.plot(recall_vals, precision_vals)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision Recall Curve")

plt.savefig("plots/pr_curve.png")

plt.show()

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance_df = pd.DataFrame()

importance_df["feature"] = X.columns
importance_df["importance"] = lgb_model.feature_importances_

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
).head(30)

plt.figure(figsize=(12, 10))

sns.barplot(
    x="importance",
    y="feature",
    data=importance_df
)

plt.title("Top 30 Important Features")

plt.savefig("plots/feature_importance.png")

plt.show()

# ============================================================
# SAVE SUBMISSION
# ============================================================

sample_sub["isFraud"] = test_ensemble

sample_sub.to_csv(
    "submission.csv",
    index=False
)

print("\nSubmission file saved!")

# ============================================================
# SAVE ENSEMBLE PREDICTIONS
# ============================================================

np.save("oof_predictions.npy", oof_ensemble)

print("OOF predictions saved!")

print("\nDONE!")