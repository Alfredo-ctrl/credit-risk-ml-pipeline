"""Tests del pipeline de riesgo crediticio (src/pipeline.py).

Los datos son sinteticos pero con la misma estructura del German Credit
que usa el pipeline: 7 columnas numericas, 13 categoricas y un target
binario "default" (0 = al corriente, 1 = impago). Asi los tests corren
sin bajar nada ni depender de internet.

El unico test que toca el dataset real es test_load_real_dataset, y si
no hay conexion se salta solo en vez de fallar.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from pipeline import build_preprocessor, load_and_prepare_data, DATASET_URL

# mismas columnas que el German Credit: 7 numericas + 13 categoricas
NUM_COLS = [
    "duration", "credit_amount", "installment_rate",
    "present_residence", "age", "num_credits", "num_dependents",
]
CAT_COLS = [
    "checking_status", "credit_history", "purpose", "savings_status",
    "employment", "personal_status", "other_debtors", "property_magnitude",
    "other_payment_plans", "housing", "job", "telephone", "foreign_worker",
]


@pytest.fixture(scope="module")
def synthetic_data():
    rng = np.random.default_rng(42)
    n = 300
    data = {}
    for col in NUM_COLS:
        data[col] = rng.integers(1, 5000, size=n).astype("int64")
    for col in CAT_COLS:
        data[col] = rng.choice(["A", "B", "C"], size=n).astype(object)
    X = pd.DataFrame(data)
    y = pd.Series((rng.random(n) < 0.30).astype("int64"), name="default")
    return X, y


@pytest.fixture(scope="module")
def split_data(synthetic_data):
    X, y = synthetic_data
    return train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)


# los 4 modelos tal cual estan en run_benchmark
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "SVM (RBF Kernel)": SVC(probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}


def test_load_real_dataset():
    """El dataset real carga con 1000 filas, 20 features y target binario."""
    try:
        X, y = load_and_prepare_data(DATASET_URL)
    except Exception as exc:
        pytest.skip(f"sin conexion al dataset: {exc}")
    assert X.shape == (1000, 20)
    assert set(y.unique()) == {0, 1}
    assert y.mean() == pytest.approx(0.30, abs=0.01)


def test_load_and_prepare_maps_target_values(tmp_path):
    """El target 1/2 del CSV crudo se normaliza a 0/1."""
    df = pd.DataFrame({
        "duration": [6, 12, 24],
        "purpose": ["car", "radio", "car"],
        "default": [1, 2, 2],
    })
    path = tmp_path / "mini_credit.csv"
    df.to_csv(path, index=False)
    X, y = load_and_prepare_data(str(path))
    assert list(y) == [0, 1, 1]
    assert "default" not in X.columns


def test_preprocessor_fits_only_on_train(synthetic_data, split_data):
    """Fit solo en train: la media del train queda en 0 y el test con
    una categoria nueva no rompe nada (handle_unknown=ignore)."""
    X, _ = synthetic_data
    X_train, X_test, _, _ = split_data
    prep = build_preprocessor(X)
    X_train_t = prep.fit_transform(X_train)

    n_num = len(NUM_COLS)
    assert np.allclose(X_train_t[:, :n_num].mean(axis=0), 0, atol=1e-8)
    assert np.allclose(X_train_t[:, :n_num].std(axis=0), 1, atol=1e-8)

    # categoria que el train nunca vio
    X_test_unseen = X_test.copy()
    X_test_unseen.iloc[0, X_test_unseen.columns.get_loc("purpose")] = "nunca_visto"
    X_test_t = prep.transform(X_test_unseen)
    assert X_test_t.shape[1] == X_train_t.shape[1]
    assert not np.isnan(X_test_t).any()


def test_preprocessor_output_shape(synthetic_data):
    """El ancho transformado es numericas + one-hot de cada categoria."""
    X, _ = synthetic_data
    prep = build_preprocessor(X)
    Xt = prep.fit_transform(X)
    expected = len(NUM_COLS) + sum(X[c].nunique() for c in CAT_COLS)
    assert Xt.shape == (len(X), expected)
    assert not np.isnan(Xt).any()


@pytest.mark.parametrize("name,clf", list(MODELS.items()))
def test_models_train_and_predict(name, clf, synthetic_data, split_data):
    """Los 4 modelos entrenan dentro del Pipeline y predicen 0/1."""
    X, _ = synthetic_data
    X_train, X_test, y_train, y_test = split_data
    pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]
    assert preds.shape == (len(y_test),)
    assert set(np.unique(preds)) <= {0, 1}
    assert ((probs >= 0) & (probs <= 1)).all()
    assert accuracy_score(y_test, preds) > 0.5  # mejor que adivinar


@pytest.mark.parametrize("name,clf", list(MODELS.items()))
def test_model_metrics_are_in_range(name, clf, synthetic_data, split_data):
    """Todas las metricas caen en [0, 1]."""
    X, _ = synthetic_data
    X_train, X_test, y_train, y_test = split_data
    pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]
    for score in (
        accuracy_score(y_test, preds),
        precision_score(y_test, preds, zero_division=0),
        recall_score(y_test, preds, zero_division=0),
        f1_score(y_test, preds, zero_division=0),
        roc_auc_score(y_test, probs),
    ):
        assert 0.0 <= score <= 1.0


def test_stratified_cv_keeps_class_ratio(synthetic_data):
    """El CV estratificado conserva la proporcion de impagos en cada fold."""
    X, y = synthetic_data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    for _, test_idx in cv.split(X, y):
        assert y.iloc[test_idx].mean() == pytest.approx(y.mean(), abs=0.05)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    assert len(scores) == 5
    assert ((scores >= 0) & (scores <= 1)).all()


def test_pca_and_kmeans_on_processed_data(synthetic_data):
    """PCA a 2 componentes y K-Means con 3 clusters corren sobre los
    datos ya procesados."""
    X, _ = synthetic_data
    X_prep = build_preprocessor(X).fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_prep)
    assert X_pca.shape == (len(X), 2)
    assert 0 < pca.explained_variance_ratio_.sum() <= 1
    clusters = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_prep)
    assert set(np.unique(clusters)) == {0, 1, 2}
    assert len(clusters) == len(X)


def test_gridsearch_tunes_logistic_regression(synthetic_data, split_data):
    """GridSearchCV con CV estratificado encuentra un C y un score valido."""
    X, _ = synthetic_data
    X_train, _, y_train, _ = split_data
    grid = GridSearchCV(
        Pipeline([
            ("prep", build_preprocessor(X)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        param_grid={"clf__C": [0.1, 1.0], "clf__penalty": ["l2"]},
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring="roc_auc",
    )
    grid.fit(X_train, y_train)
    assert grid.best_params_["clf__C"] in (0.1, 1.0)
    assert 0.0 <= grid.best_score_ <= 1.0
