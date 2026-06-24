from __future__ import annotations

import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

from .baseline_models import NUMERIC_FEATURES


class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str], non_negative: bool = False):
        self.columns = columns
        self.non_negative = non_negative

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        available = [col for col in self.columns if col in X.columns]
        values = X[available].fillna(0).astype(float).to_numpy()
        if self.non_negative and values.size:
            values = values - values.min(axis=0, keepdims=True)
        return sparse.csr_matrix(values)


def text_column(X: pd.DataFrame):
    return X["normalized_text"].fillna("").astype(str)


def word_char_numeric(max_word: int = 100000, max_char: int = 140000, non_negative_numeric: bool = False) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                Pipeline(
                    [
                        ("selector", FunctionTransformer(text_column, validate=False)),
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_word, sublinear_tf=True)),
                    ]
                ),
            ),
            (
                "char",
                Pipeline(
                    [
                        ("selector", FunctionTransformer(text_column, validate=False)),
                        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=max_char, sublinear_tf=True)),
                    ]
                ),
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("selector", FeatureSelector(NUMERIC_FEATURES, non_negative=non_negative_numeric)),
                        ("scaler", MaxAbsScaler()),
                    ]
                ),
            ),
        ]
    )


def text_only(max_word: int = 100000, max_char: int = 140000) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                Pipeline(
                    [
                        ("selector", FunctionTransformer(text_column, validate=False)),
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_word, sublinear_tf=True)),
                    ]
                ),
            ),
            (
                "char",
                Pipeline(
                    [
                        ("selector", FunctionTransformer(text_column, validate=False)),
                        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=max_char, sublinear_tf=True)),
                    ]
                ),
            ),
        ]
    )


def make_sota_pipeline(estimator, max_word: int = 100000, max_char: int = 140000, non_negative_numeric: bool = False) -> Pipeline:
    return Pipeline([("features", word_char_numeric(max_word, max_char, non_negative_numeric)), ("clf", estimator)])


def make_sota_text_pipeline(estimator, max_word: int = 100000, max_char: int = 140000) -> Pipeline:
    return Pipeline([("features", text_only(max_word, max_char)), ("clf", estimator)])
