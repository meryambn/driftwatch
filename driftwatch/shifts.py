"""Datasets and controlled distribution shifts.

Two source datasets that need no download: scikit-learn's handwritten digits
(8x8 images, 10 classes) and a synthetic tabular task in which only some
features are informative. Shift families:

* covariate shift that *hurts*: noise, blur, translation, occlusion (digits);
  scaling of informative features (tabular)
* covariate shift that is *harmless*: changes to pixels/features the model
  does not rely on (digit image corners; non-informative tabular features)
* label (prior) shift: class proportions drawn from a Dirichlet distribution
* concept drift: P(y|x) changes (labels of some classes are swapped), which
  no label-free method can detect by construction
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve
from scipy.ndimage import shift as nd_shift
from sklearn.datasets import load_digits, make_classification


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    informative: np.ndarray  # boolean mask of decision-relevant features
    image_shape: tuple[int, int] | None = None


def digits() -> Dataset:
    d = load_digits()
    X = d.data.astype(float) / 16.0
    # pixels with almost no variance in the data (image border) are not informative
    informative = X.std(0) > 0.05
    return Dataset("digits", X, d.target, informative, (8, 8))


def tabular(n: int = 20000, seed: int = 0) -> Dataset:
    X, y = make_classification(n_samples=n, n_features=20, n_informative=6, n_redundant=0, n_repeated=0,
                               n_classes=4, n_clusters_per_class=2, class_sep=1.2, flip_y=0.02, shuffle=False,
                               random_state=seed)
    informative = np.zeros(20, dtype=bool)
    informative[:6] = True  # make_classification puts informative features first when shuffle=False
    return Dataset("tabular", X, y, informative)


# ----------------------------------------------------------------- shifts
SHIFTS = ("none", "noise", "blur", "translate", "occlude", "scale-informative", "harmless", "label", "concept")


def apply_shift(ds: Dataset, X: np.ndarray, y: np.ndarray, kind: str, severity: int, rng: np.random.Generator,
                window: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw a target window of size ``window`` from (X, y) and shift it. Severity 0..5."""
    s = severity / 5.0
    if kind == "label":
        k = len(np.unique(y))
        conc = 1.0 / max(s, 1e-3) ** 2  # high severity = very unbalanced proportions
        props = rng.dirichlet(np.full(k, conc)) if severity > 0 else np.full(k, 1 / k)
        cls = rng.choice(k, size=window, p=props)
        idx = np.array([rng.choice(np.flatnonzero(y == c)) for c in cls])
        return X[idx].copy(), y[idx].copy()
    idx = rng.choice(len(X), size=window, replace=True)
    Xs, ys = X[idx].copy(), y[idx].copy()
    if severity == 0 or kind == "none":
        return Xs, ys
    img = ds.image_shape
    if kind == "noise":
        Xs = Xs + rng.normal(0, 0.6 * s, Xs.shape)
    elif kind == "blur" and img:
        k = np.ones((3, 3)) / 9.0
        ims = Xs.reshape(-1, *img)
        blurred = np.stack([convolve(im, k, mode="constant") for im in ims])
        Xs = ((1 - s) * ims + s * blurred).reshape(len(Xs), -1)
    elif kind == "translate" and img:
        ims = Xs.reshape(-1, *img)
        n_moved = int(round(s * len(ims)))
        for i in range(n_moved):
            dy, dx = rng.choice([-1, 0, 1], size=2)
            ims[i] = nd_shift(ims[i], (dy, dx), order=0, mode="constant")
        Xs = ims.reshape(len(Xs), -1)
    elif kind == "occlude" and img:
        ims = Xs.reshape(-1, *img)
        size = 1 + int(round(3 * s))
        for i in range(len(ims)):
            y0, x0 = rng.integers(0, img[0] - size + 1), rng.integers(0, img[1] - size + 1)
            ims[i, y0:y0 + size, x0:x0 + size] = 0.0
        Xs = ims.reshape(len(Xs), -1)
    elif kind == "scale-informative":
        m = ds.informative
        Xs[:, m] = Xs[:, m] * (1 + 1.5 * s) + rng.normal(0, 0.3 * s, (len(Xs), m.sum()))
    elif kind == "harmless":
        m = ~ds.informative
        Xs[:, m] = Xs[:, m] + rng.normal(1.0 * s, 0.3 * s, (len(Xs), m.sum()))
    elif kind == "concept":
        classes = np.unique(y)
        n_swap = max(1, int(round(s * len(classes) / 2)))
        perm = rng.permutation(classes)
        mapping = {c: c for c in classes}
        for a, b in zip(perm[: n_swap], perm[n_swap: 2 * n_swap]):
            mapping[a], mapping[b] = b, a
        ys = np.array([mapping[v] for v in ys])
    else:
        raise ValueError(f"shift {kind!r} not available for dataset {ds.name}")
    return Xs, ys


def shifts_for(ds: Dataset) -> list[str]:
    if ds.image_shape:
        return ["noise", "blur", "translate", "occlude", "harmless", "label", "concept"]
    return ["noise", "scale-informative", "harmless", "label", "concept"]
