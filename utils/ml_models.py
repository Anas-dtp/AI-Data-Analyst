"""Machine learning pipeline utilities for InsightIQ.

Provides functions to detect task type, build preprocessing pipelines,
train and evaluate multiple models, and save trained models.
"""
import inspect
from typing import List, Tuple, Dict, Any
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)
import joblib

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


def _get_onehot_encoder_kwargs() -> Dict[str, Any]:
    signature = inspect.signature(OneHotEncoder.__init__)
    params = signature.parameters
    if "sparse_output" in params:
        return {"handle_unknown": "ignore", "sparse_output": False}
    if "sparse" in params:
        return {"handle_unknown": "ignore", "sparse": False}
    return {"handle_unknown": "ignore"}


def detect_task_type(df: pd.DataFrame, target: str) -> str:
    s = df[target]
    if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 10:
        return "regression"
    else:
        return "classification"


def build_preprocessor(df: pd.DataFrame, features: List[str] = None) -> ColumnTransformer:
    X = df.drop(columns=[c for c in df.columns if c not in (features or df.columns.tolist())]) if features else df.drop(columns=[])
    numeric_features = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = df.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("onehot", OneHotEncoder(**_get_onehot_encoder_kwargs()))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ], remainder="drop", sparse_threshold=0
    )
    return preprocessor


def _model_registry(task: str) -> Dict[str, Any]:
    if task == "regression":
        regs = {
            "LinearRegression": LinearRegression(),
            "DecisionTree": DecisionTreeRegressor(random_state=42),
            "RandomForest": RandomForestRegressor(random_state=42),
            "GradientBoosting": GradientBoostingRegressor(random_state=42),
            "SVR": SVR(),
            "KNN": KNeighborsRegressor(),
        }
        if HAS_XGBOOST:
            regs["XGBoost"] = XGBRegressor(random_state=42, verbosity=0)
        return regs
    else:
        clfs = {
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "DecisionTree": DecisionTreeClassifier(random_state=42),
            "RandomForest": RandomForestClassifier(random_state=42),
            "GradientBoosting": GradientBoostingClassifier(random_state=42),
            "SVC": SVC(probability=True),
            "KNN": KNeighborsClassifier(),
            "GaussianNB": GaussianNB(),
        }
        if HAS_XGBOOST:
            clfs["XGBoost"] = XGBClassifier(random_state=42, use_label_encoder=False, verbosity=0)
        return clfs


def train_and_evaluate(df: pd.DataFrame, target: str, task: str = None, features: List[str] = None, models: List[str] = None, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    if task is None:
        task = detect_task_type(df, target)

    X = df.drop(columns=[target]) if features is None else df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    preprocessor = build_preprocessor(df, features=features)

    registry = _model_registry(task)
    selected = models or list(registry.keys())

    results = {}
    best_score = -np.inf
    best_model = None
    for name in selected:
        if name not in registry:
            continue
        estimator = registry[name]
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator)])
        try:
            pipeline.fit(X_train, y_train)
        except Exception as e:
            results[name] = {"error": str(e)}
            continue

        y_pred = pipeline.predict(X_test)
        entry = {"model": pipeline}
        if task == "regression":
            mse = mean_squared_error(y_test, y_pred)
            rmse = float(np.sqrt(mse))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            entry.update({"mse": mse, "rmse": rmse, "mae": mae, "r2": r2})
            score = r2
        else:
            y_pred_proba = None
            try:
                y_pred_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None
            except Exception:
                y_pred_proba = None
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average="binary" if y.nunique() == 2 else "weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="binary" if y.nunique() == 2 else "weighted", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="binary" if y.nunique() == 2 else "weighted", zero_division=0)
            cm = confusion_matrix(y_test, y_pred).tolist()
            entry.update({"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm})
            if y_pred_proba is not None and y.nunique() == 2:
                try:
                    auc = roc_auc_score(y_test, y_pred_proba)
                    entry["roc_auc"] = float(auc)
                except Exception:
                    entry["roc_auc"] = None
            score = entry.get("f1", acc)

        # cross-validation
        try:
            cv_scores = cross_val_score(pipeline, X, y, cv=3, scoring="r2" if task == "regression" else "f1_macro")
            entry["cv_mean"] = float(np.mean(cv_scores))
            entry["cv_std"] = float(np.std(cv_scores))
        except Exception:
            entry["cv_mean"] = None
            entry["cv_std"] = None

        results[name] = entry
        if score is not None and score > best_score:
            best_score = score
            best_model = name

    return {"task": task, "target": target, "results": results, "best_model": best_model}


def save_model(pipeline: Pipeline, path: str) -> None:
    joblib.dump(pipeline, path)
