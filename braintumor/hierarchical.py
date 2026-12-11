"""Two-stage hierarchical classifier (Fig. 3).

Stage 1 (primary)   : pituitary  vs.  non-pituitary  (glioma + meningioma)
Stage 2 (secondary) : glioma     vs.  meningioma     (only for non-pituitary)
"""

from typing import Optional

import numpy as np

from . import CLASS_NAMES, GLIOMA, MENINGIOMA, PITUITARY
from .dataset import PRIMARY, SECONDARY, as_model_input
from .models import load_classifier
from .preprocessing import EdgePipeline


class HierarchicalClassifier:
    def __init__(self, primary, secondary, pipeline: Optional[EdgePipeline] = None):
        self.primary = primary
        self.secondary = secondary
        self.pipeline = pipeline or EdgePipeline()
        self._pit = PRIMARY.class_names.index("pituitary")
        self._gli = SECONDARY.class_names.index("glioma")
        self._men = SECONDARY.class_names.index("meningioma")

    @classmethod
    def from_files(cls, primary_path: str, secondary_path: str, **kwargs):
        return cls(load_classifier(primary_path), load_classifier(secondary_path), **kwargs)

    # ------------------------------------------------------------------ #
    def predict_proba(self, edges: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Class probabilities ``(N, 3)`` ordered as ``CLASS_NAMES``.

        P(pituitary) = p1(pit)
        P(glioma)    = p1(non-pit) * p2(glioma)
        P(meningioma)= p1(non-pit) * p2(meningioma)
        """
        x = as_model_input(edges)
        p1 = self.primary.predict(x, batch_size=batch_size, verbose=0)
        p2 = self.secondary.predict(x, batch_size=batch_size, verbose=0)
        p_pit = p1[:, self._pit]
        out = np.zeros((len(x), len(CLASS_NAMES)), dtype=np.float32)
        out[:, PITUITARY] = p_pit
        out[:, GLIOMA] = (1.0 - p_pit) * p2[:, self._gli]
        out[:, MENINGIOMA] = (1.0 - p_pit) * p2[:, self._men]
        return out

    def predict(self, edges: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Cascade decision: images routed to stage 2 only if stage 1 says non-pituitary."""
        x = as_model_input(edges)
        p1 = self.primary.predict(x, batch_size=batch_size, verbose=0)
        pred = np.full(len(x), PITUITARY, dtype=int)
        routed = np.where(p1.argmax(1) != self._pit)[0]
        if len(routed):
            p2 = self.secondary.predict(x[routed], batch_size=batch_size, verbose=0)
            pred[routed] = np.where(p2.argmax(1) == self._gli, GLIOMA, MENINGIOMA)
        return pred

    def predict_images(self, images, batch_size: int = 32):
        """Raw MRI slices -> (labels, probabilities); runs the edge pipeline first."""
        edges = np.stack([self.pipeline(img) for img in images])
        return self.predict(edges, batch_size), self.predict_proba(edges, batch_size)
