"""Small initial estimators; every learned transformation stays inside Pipeline."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_models(cfg):
    seed = cfg["random_state"]
    estimators = {
        "dummy": DummyClassifier(strategy="most_frequent", random_state=seed),
        "logistic_regression": LogisticRegression(random_state=seed, **cfg["logistic_regression"]),
        "random_forest": RandomForestClassifier(random_state=seed, **cfg["random_forest"]),
    }
    models = {}
    for name, estimator in estimators.items():
        # Entirely missing fitting columns are dropped, including inside each CV fold.
        # Imputed values exist only in model space; source measurements remain null.
        steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=False))]
        if name == "logistic_regression":
            steps.append(("scaler", StandardScaler()))
        models[name] = Pipeline(steps + [("classifier", estimator)])
    return models
