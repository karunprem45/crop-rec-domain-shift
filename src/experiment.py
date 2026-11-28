"""Nested model fitting: tune hyperparameters inside the training fold only."""
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold

from .models import make_model

MACRO_F1 = make_scorer(f1_score, average="macro", zero_division=0)


def fit_tuned(name, X, y, groups=None, pca=False, seed=0, n_jobs=-1):
    """Grid-search on (X, y) with an inner CV, then refit the best setting on all of it.

    Inner CV is grouped (GroupKFold) when groups are given so tuning is as
    honest as the outer protocol. Returns (fitted model, best params).
    """
    if name == "majority":  # always predicts the most frequent training class
        return DummyClassifier(strategy="prior").fit(X, y), {}
    if name == "stratified":  # random guesses drawn from the training class prior
        return DummyClassifier(strategy="stratified", random_state=seed).fit(X, y), {}
    model, grid = make_model(name, pca=pca, seed=seed)
    search_model = clone(model)
    if name == "svm":  # Platt scaling only for the final fit; search on hard predictions
        search_model.set_params(clf__probability=False)
    if groups is not None and len(np.unique(groups)) >= 3:
        cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    else:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    gs = GridSearchCV(search_model, grid, scoring=MACRO_F1, cv=cv, n_jobs=n_jobs,
                      refit=False, error_score=0.0)
    gs.fit(X, y)
    model.set_params(**gs.best_params_)
    model.fit(X, y)
    return model, gs.best_params_
