"""Select one SVM using development folds, then score the held-out partition."""
import numpy as np
import optuna
from sklearn.datasets import load_wine
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def partition(y):
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)


def model(params):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", **params))


def select(X, y):
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "C": trial.suggest_float("C", 0.01, 100, log=True),
            "gamma": trial.suggest_float("gamma", 0.001, 1, log=True),
        }
        return float(cross_val_score(model(params), X, y, cv=folds,
                                     scoring="f1_macro", error_score="raise").mean())

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.RandomSampler(seed=42))
    study.optimize(objective, n_trials=10, n_jobs=1)
    return study


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = load_wine(return_X_y=True)
    dev, test = partition(y)
    study = select(X[dev], y[dev])
    for t in study.trials:
        print(t.number, round(t.value, 4))
    best = study.best_trial
    print("Selected", best.number, best.params)
    fitted = model(best.params).fit(X[dev], y[dev])
    pred = fitted.predict(X[test])
    print("Held-out macro F1", round(f1_score(y[test], pred, average="macro"), 4))
    print("Mistakes", np.count_nonzero(pred != y[test]), "of", len(test))
