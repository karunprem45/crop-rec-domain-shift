"""Model definitions. Multinomial logistic regression is implemented from scratch."""
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight


class SoftmaxRegression(BaseEstimator, ClassifierMixin):
    """Multinomial logistic regression written in NumPy.

    Minimises the class-weighted average cross-entropy
        L(W, b) = -(1/sum w_i) * sum_i w_i * log softmax(x_i W + b)[y_i] + (1/(2 C n)) ||W||^2
    with L-BFGS using the analytic gradient
        dL/dW = X^T (P - Y) / sum w  (rows weighted by w_i) + W / (C n).
    The bias is not regularised. `class_weight='balanced'` reweights rare classes.
    """

    def __init__(self, C=1.0, class_weight="balanced", max_iter=500, tol=1e-6):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def _softmax(Z):
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)

    def _loss_grad(self, theta, X, Y, w):
        n, d = X.shape
        k = Y.shape[1]
        W = theta[: d * k].reshape(d, k)
        b = theta[d * k:]
        P = self._softmax(X @ W + b)
        sw = w.sum()
        loss = -(w * np.log(np.clip((P * Y).sum(1), 1e-300, None))).sum() / sw
        loss += (W ** 2).sum() / (2 * self.C * n)
        G = (P - Y) * w[:, None] / sw
        gW = X.T @ G + W / (self.C * n)
        gb = G.sum(0)
        return loss, np.concatenate([gW.ravel(), gb])

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)
        Y = np.eye(k)[yi]
        if self.class_weight == "balanced":
            cw = compute_class_weight("balanced", classes=np.arange(k), y=yi)
            w = cw[yi]
        else:
            w = np.ones(n)
        theta0 = np.zeros(d * k + k)
        res = minimize(self._loss_grad, theta0, args=(X, Y, w), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter, "gtol": self.tol})
        self.coef_ = res.x[: d * k].reshape(d, k)
        self.intercept_ = res.x[d * k:]
        self.n_iter_ = res.nit
        self.converged_ = res.success
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        return self._softmax(self.decision_function(X))

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(1)]


def make_model(name, pca=False, seed=0):
    """Return (pipeline, hyperparameter grid). Grid keys use the 'clf__' prefix."""
    if name == "logreg":
        clf, grid = SoftmaxRegression(), {"clf__C": [0.01, 0.1, 1, 10]}
    elif name == "svm":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
        grid = {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01]}
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     n_jobs=1, random_state=seed)  # parallelism is in the grid search
        grid = {"clf__max_depth": [None, 15], "clf__min_samples_leaf": [1, 5]}
    elif name == "gda":  # Gaussian class-conditionals with full covariances (QDA)
        clf = QuadraticDiscriminantAnalysis()
        grid = {"clf__reg_param": [0.01, 0.1, 0.5]}
    elif name == "knn":
        clf = KNeighborsClassifier()
        grid = {"clf__n_neighbors": [5, 15, 31], "clf__weights": ["distance"]}
    else:
        raise ValueError(name)
    steps = [("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)))
    steps.append(("clf", clf))
    return Pipeline(steps), grid


BASELINES = {"majority", "stratified"}
MODEL_LABELS = {"majority": "Majority baseline", "stratified": "Stratified random baseline", "logreg": "Logistic regression (NumPy)",
                "svm": "SVM (RBF)", "rf": "Random forest", "gda": "GDA (QDA)", "knn": "k-NN"}
