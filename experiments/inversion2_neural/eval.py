from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score

def grouping_ari(pred: np.ndarray, true: np.ndarray) -> float:

    return float(adjusted_mutual_info_score(np.asarray(true), np.asarray(pred)))
