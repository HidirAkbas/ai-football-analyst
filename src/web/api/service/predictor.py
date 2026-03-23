from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import joblib

@dataclass
class PredictionResult:
    pred: str
    probs: Dict[str, float]
    model_name: str
    classes: List[str]
    draw_threshold: Optional[float] = None

class Predictor:
    """
    Loads models/best_model.pkl created by your training pipeline.
    That file is a dict bundle:
      {
        "model": sklearn_model,
        "feature_cols": [...],
        "model_name": "...",
        "draw_threshold": optional,
        ...
      }
    """
    def __init__(self, bundle_path: str = "models/best_model.pkl"):
        self.bundle_path = bundle_path
        bundle = joblib.load(bundle_path)

        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ValueError(
                f"{bundle_path} is not a valid model bundle. Expected a dict with key 'model'."
            )

        self.model = bundle["model"]
        self.feature_cols = list(bundle.get("feature_cols", []))
        self.model_name = bundle.get("model_name", "best_model")
        self.draw_threshold = bundle.get("draw_threshold", None)

        # sklearn classifiers usually provide class order here
        self.classes = list(getattr(self.model, "classes_", ["A", "D", "H"]))

    def expected_n_features(self) -> int:
        n = getattr(self.model, "n_features_in_", None)
        if n is not None:
            return int(n)
        if self.feature_cols:
            return len(self.feature_cols)
        return -1

    def predict_from_features(self, X_row: Any) -> PredictionResult:
        proba = self.model.predict_proba(X_row)[0]
        probs = {str(c): float(p) for c, p in zip(self.classes, proba)}

        pred = max(probs, key=probs.get)

        # optional draw rule if you trained one
        if self.draw_threshold is not None and "D" in probs:
            if probs["D"] >= float(self.draw_threshold):
                pred = "D"

        return PredictionResult(
            pred=pred,
            probs=probs,
            model_name=self.model_name,
            classes=self.classes,
            draw_threshold=self.draw_threshold,
        )