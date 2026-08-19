"""Model factory."""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


def make_model(cfg):
    """Build a model from a config dict."""
    mtype = cfg.get("type", "linear_svc")
    if mtype == "linear_svc":
        return LinearSVC(
            C=cfg.get("C", 1.0),
            class_weight=cfg.get("class_weight", None),
            max_iter=cfg.get("max_iter", 2000),
        )
    if mtype == "logreg_ovr":
        # liblinear is inherently one-vs-rest for multiclass, so this keeps the
        # ovr behavior the config name implies (the old multi_class="ovr" arg was
        # removed in sklearn 1.7).
        return LogisticRegression(
            C=cfg.get("C", 1.0),
            class_weight=cfg.get("class_weight", None),
            solver="liblinear",
            max_iter=cfg.get("max_iter", 1000),
        )
    raise ValueError("unknown model type: %s" % mtype)
