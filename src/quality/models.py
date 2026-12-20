"""Feature-based quality estimators (gradient boosting) with participant-grouped out-of-fold scoring."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, brier_score_loss
from src.quality.features import FEATURE_NAMES
from src.utils.metrics import expected_calibration_error

MOTION_COLS = [i for i, n in enumerate(FEATURE_NAMES) if n in ("motion_log_power", "acc_mean_mag", "acc_spec_overlap", "acc_hr_band_frac", "ppg_acc_coh")]
PPG_COLS = [i for i in range(len(FEATURE_NAMES)) if i not in MOTION_COLS]


def site_design(F, s, cols, site_onehot=False):
    X = F[:, s, :][:, cols]; return X


def fit_gbm(X, y, kind, params, seed=0):
    kw = dict(max_iter=params["max_iter"], learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
              l2_regularization=params["l2_regularization"], random_state=seed, early_stopping=False)
    m = HistGradientBoostingClassifier(**kw) if kind == "clf" else HistGradientBoostingRegressor(**kw)
    return m.fit(X, y)


def predict_q(model, X, kind):
    return model.predict_proba(X)[:, 1] if kind == "clf" else model.predict(X)


def oof_scores(F, y, pid, cols, params, inner_folds, seed=0, kind="clf"):
    """Participant-grouped out-of-fold quality scores for TRAINING windows, so the downstream fusion model sees
    quality estimates with test-like (not in-sample) reliability. F:(N,S,f) y:(N,S) pid:(N,)"""
    us = np.unique(pid); rng = np.random.RandomState(seed); rng.shuffle(us); groups = [us[i::inner_folds] for i in range(inner_folds)]
    out = np.zeros(y.shape, np.float32)
    for g in groups:
        te = np.isin(pid, g)
        for s in range(F.shape[1]):
            m = fit_gbm(F[~te][:, s][:, cols], y[~te][:, s], kind, params, seed); out[te, s] = predict_q(m, F[te][:, s][:, cols], kind)
    return out


def best_f1_threshold(prob, y):
    ts = np.linspace(0.05, 0.95, 91); f = [precision_recall_fscore_support(y, prob >= t, average="binary", zero_division=0)[2] for t in ts]
    return float(ts[int(np.argmax(f))])


def clf_metrics(prob, y, thr):
    p, r, f1, _ = precision_recall_fscore_support(y, prob >= thr, average="binary", zero_division=0)
    ok = len(np.unique(y)) == 2
    return dict(precision=float(p), recall=float(r), f1=float(f1), auroc=float(roc_auc_score(y, prob)) if ok else float("nan"),
                auprc=float(average_precision_score(y, prob)) if ok else float("nan"), brier=float(brier_score_loss(y, prob)),
                ece=expected_calibration_error(prob, y), prevalence=float(np.mean(y)), thr=float(thr), n=int(len(y)))
