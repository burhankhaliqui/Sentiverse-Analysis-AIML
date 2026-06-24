from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.svm import LinearSVC


NUMERIC_FEATURES = [
    "word_count",
    "avg_word_length",
    "lexical_diversity",
    "negation_count",
    "intensifier_count",
    "complaint_keyword_count",
    "appreciation_keyword_count",
    "uncertainty_indicator_count",
    "sarcasm_indicator_count",
    "punctuation_intensity",
    "repeated_character_score",
    "anger_intensity",
    "sadness_intensity",
    "joy_intensity",
    "emotion_intensity",
    "frustration_score",
    "urdu_token_count",
    "urdu_token_ratio",
    "code_switch_ratio",
    "matched_urdu_positive_count",
    "matched_urdu_negative_count",
    "urdu_sentiment_score",
    "roman_positive_count",
    "roman_negative_count",
    "sentiment_polarity_score",
    "confidence_signal_strength",
    "uncertainty_score",
]


class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str], non_negative: bool = False):
        self.columns = columns
        self.non_negative = non_negative

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        available = [col for col in self.columns if col in X.columns]
        values = X[available].fillna(0).astype(float).to_numpy()
        if self.non_negative:
            values = values - values.min(axis=0, keepdims=True)
        return sparse.csr_matrix(values)


def _text_column(X):
    return X["normalized_text"].fillna("").astype(str)


def hybrid_preprocessor(max_features: int = 50000, non_negative_numeric: bool = False) -> FeatureUnion:
    return FeatureUnion(
        [
            ("tfidf", Pipeline([("selector", FunctionTransformer(_text_column, validate=False)), ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True))])),
            ("features", Pipeline([("selector", FeatureSelector(NUMERIC_FEATURES, non_negative=non_negative_numeric)), ("scaler", MaxAbsScaler())])),
        ]
    )


def make_hybrid_pipeline(estimator, max_features: int = 50000, non_negative_numeric: bool = False) -> Pipeline:
    return Pipeline([("hybrid", hybrid_preprocessor(max_features=max_features, non_negative_numeric=non_negative_numeric)), ("clf", estimator)])


def _slice_for_model(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if not max_rows or len(df) <= max_rows:
        return df
    per_class = max(1, max_rows // df["sentiment"].nunique())
    indices = []
    for _, group in df.groupby("sentiment"):
        indices.extend(group.sample(n=min(len(group), per_class), random_state=42).index.tolist())
    return df.loc[indices].sample(frac=1, random_state=42)


def evaluate_predictions(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=sorted(pd.Series(y_true).unique())).tolist(),
        "labels": sorted(pd.Series(y_true).unique()),
        "report": classification_report(y_true, y_pred, zero_division=0),
    }


def subgroup_accuracy(df: pd.DataFrame, preds: np.ndarray) -> dict:
    out = {}
    checks = {
        "urdu_only_accuracy": df["script"].eq("urdu"),
        "roman_only_accuracy": df["language"].astype(str).str.contains("roman_urdu", case=False, na=False) & ~df["code_switch_flag"].astype(bool),
        "code_switched_accuracy": df["code_switch_flag"].astype(bool),
    }
    for name, mask in checks.items():
        if mask.sum() == 0:
            out[name] = None
        else:
            out[name] = float(accuracy_score(df.loc[mask, "sentiment"], preds[mask.to_numpy()]))
    return out


def train_hybrid_models(train_df: pd.DataFrame, test_df: pd.DataFrame, model_dir: Path) -> dict:
    model_dir.mkdir(parents=True, exist_ok=True)
    train_df = train_df[train_df["sentiment"].isin(["positive", "negative", "neutral"])].dropna(subset=["normalized_text"])
    test_df = test_df[test_df["sentiment"].isin(["positive", "negative", "neutral"])].dropna(subset=["normalized_text"]).reset_index(drop=True)
    specs = {
        "logistic_regression_hybrid": (make_hybrid_pipeline(LogisticRegression(max_iter=1400, class_weight="balanced", C=2.0), 70000), 120000),
        "linear_svm_hybrid": (make_hybrid_pipeline(LinearSVC(class_weight="balanced", C=0.8), 70000), 120000),
        "naive_bayes_hybrid": (make_hybrid_pipeline(MultinomialNB(alpha=0.35), 60000, non_negative_numeric=True), 120000),
        "random_forest_hybrid": (make_hybrid_pipeline(RandomForestClassifier(n_estimators=80, max_depth=34, random_state=42, n_jobs=-1, class_weight="balanced_subsample"), 9000), 25000),
    }
    metrics = {}
    fitted_for_vote = []
    for name, (pipe, max_rows) in specs.items():
        fit_df = _slice_for_model(train_df, max_rows)
        pipe.fit(fit_df, fit_df["sentiment"])
        preds = pipe.predict(test_df)
        metrics[name] = evaluate_predictions(test_df["sentiment"], preds)
        metrics[name].update(subgroup_accuracy(test_df, preds))
        joblib.dump(pipe, model_dir / f"{name}.joblib")
        if name in {"logistic_regression_hybrid", "naive_bayes_hybrid"}:
            fitted_for_vote.append((name.replace("_hybrid", ""), clone(pipe)))

    voting_train = _slice_for_model(train_df, 90000)
    voting = VotingClassifier(
        estimators=[
            ("lr", make_hybrid_pipeline(LogisticRegression(max_iter=1200, class_weight="balanced", C=2.0), 60000)),
            ("nb", make_hybrid_pipeline(MultinomialNB(alpha=0.35), 50000, non_negative_numeric=True)),
            ("rf", make_hybrid_pipeline(RandomForestClassifier(n_estimators=60, max_depth=30, random_state=42, n_jobs=-1, class_weight="balanced_subsample"), 7000)),
        ],
        voting="hard",
    )
    voting.fit(voting_train, voting_train["sentiment"])
    preds = voting.predict(test_df)
    metrics["ensemble_voting_hybrid"] = evaluate_predictions(test_df["sentiment"], preds)
    metrics["ensemble_voting_hybrid"].update(subgroup_accuracy(test_df, preds))
    joblib.dump(voting, model_dir / "ensemble_voting_hybrid.joblib")

    gradient_train = _slice_for_model(train_df, 40000)
    gradient = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.07, random_state=42)
    gradient.fit(gradient_train[NUMERIC_FEATURES].fillna(0), gradient_train["sentiment"])
    preds = gradient.predict(test_df[NUMERIC_FEATURES].fillna(0))
    metrics["gradient_boosting_engineered_features"] = evaluate_predictions(test_df["sentiment"], preds)
    metrics["gradient_boosting_engineered_features"].update(subgroup_accuracy(test_df, preds))
    joblib.dump(gradient, model_dir / "gradient_boosting_engineered_features.joblib")
    return metrics


def train_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame, model_dir: Path, label_col: str = "sentiment") -> dict:
    return train_hybrid_models(train_df, test_df, model_dir)
