"""Dataset layer: a city-independent dataset interface and the PeMS08 loader built on it.

`CityDataset` holds a (T, N) matrix of traffic flow at a fixed sampling interval plus everything the
federated engine needs: chronological split points, time-of-day / day-of-week features, optional road
graph, optional coordinates, sensor ids and a missing-reading mask. Any city's data, once converted
by `fedflow.adapter`, goes through exactly the same engine as PeMS08.

`PeMS` is the original benchmark loader, now a thin subclass with the original constants
(5-minute steps, 288/day, Friday start, 43/7/12-day split). Its numerical behaviour is unchanged.

PeMS08: Caltrans Performance Measurement System, San Bernardino district, 170 loop-detector
sensors, 1 Jul - 31 Aug 2016, 5-minute aggregates of flow / occupancy / speed.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from .models import LAGS, HORIZONS

STEPS_PER_DAY = 288
FIRST_WEEKDAY = 4          # 1 July 2016 was a Friday (Mon = 0)
TRAIN_DAYS, VAL_DAYS = 43, 7   # remaining 12 days are the test period


class CityDataset:
    """City-independent dataset. flow: (T, N). NaN marks readings that are missing (never imputed
    silently): any window that touches a NaN is excluded from training and evaluation."""

    def __init__(self, flow, *, interval_min: int = 5, first_weekday: int = 0,
                 t_train=None, t_val=None, sensor_ids=None, dist=None, coords=None, speed=None, meta=None):
        self.flow = np.asarray(flow, dtype=np.float64)
        self.speed = speed
        self.T, self.N = self.flow.shape
        if 1440 % interval_min:
            raise ValueError("sampling interval must divide 24 hours")
        self.interval_min = int(interval_min)
        self.steps_per_day = 1440 // self.interval_min
        self.first_weekday = int(first_weekday)
        self.t_train = int(t_train if t_train is not None else self.T * 0.7)
        self.t_val = int(t_val if t_val is not None else self.T * 0.85)
        if not (0 < self.t_train < self.t_val < self.T):
            raise ValueError("split points must satisfy 0 < t_train < t_val < T")
        self.sensor_ids = list(sensor_ids) if sensor_ids is not None else list(range(self.N))
        self.dist = dist
        self.coords = coords
        self.meta = meta or {}
        bad = np.isnan(self.flow)
        self._bad_cs = None
        if bad.any():
            self._bad_cs = np.concatenate([np.zeros((1, self.N), dtype=np.int64), np.cumsum(bad, axis=0)], axis=0)

    @property
    def n_features(self) -> int:
        """Channels a real sensor would upload as raw data (PeMS: flow, occupancy, speed)."""
        return 3 if self.meta.get("pems") else (2 if self.speed is not None else 1)

    # ---------------------------------------------------------------- graph and zones
    def adjacency(self) -> np.ndarray:
        if self.dist is None:
            raise ValueError("no road graph for this dataset")
        A = np.zeros((self.N, self.N))
        sigma = self.dist["cost"].std()
        for f, t, c in self.dist[["from", "to", "cost"]].itertuples(index=False):
            w = np.exp(-(c / sigma) ** 2)
            A[int(f), int(t)] = A[int(t), int(f)] = max(w, 1e-3)
        return A

    def zones(self, k: int = 8, seed: int = 7) -> np.ndarray:
        """Spectral clustering of the road graph; sensors with no edge are assigned to the zone
        whose average training-period profile they correlate with best."""
        if self.dist is None:
            return self.profile_zones(k, seed)
        from sklearn.cluster import SpectralClustering
        A = self.adjacency()
        connected = A.sum(1) > 0
        sub = A[np.ix_(connected, connected)] + 1e-6
        lab = SpectralClustering(k, affinity="precomputed", random_state=seed, assign_labels="discretize").fit_predict(sub)
        labels = -np.ones(self.N, dtype=int)
        labels[connected] = lab
        prof = self.flow[: self.t_train]
        centers = np.stack([prof[:, labels == z].mean(1) for z in range(k)], 1)
        for i in np.where(~connected)[0]:
            c = [np.corrcoef(prof[:, i], centers[:, z])[0, 1] for z in range(k)]
            labels[i] = int(np.nanargmax(c))
        # relabel zones by size (largest = 0) for stable display
        order = np.argsort(-np.bincount(labels, minlength=k))
        remap = {old: new for new, old in enumerate(order)}
        return np.array([remap[l] for l in labels])

    def profile_zones(self, k: int, seed: int = 7) -> np.ndarray:
        """Zones for datasets without a road graph: k-means on each sensor's average daily profile
        (shape of demand), plus coordinates when they exist."""
        from sklearn.cluster import KMeans
        tr = self.flow[: self.t_train]
        tod = np.arange(self.t_train) % self.steps_per_day
        prof = np.stack([np.nanmean(tr[tod == s], axis=0) for s in range(self.steps_per_day)], 0).T
        prof = np.nan_to_num(prof, nan=float(np.nanmean(prof)))
        X = (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-9)
        if self.coords is not None and np.isfinite(self.coords).all():
            c = (self.coords - self.coords.mean(0)) / (self.coords.std(0) + 1e-9)
            X = np.concatenate([X, 3.0 * c], axis=1)
        k = max(1, min(k, self.N))
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(X)
        order = np.argsort(-np.bincount(lab, minlength=k))
        remap = {old: new for new, old in enumerate(order)}
        return np.array([remap[l] for l in lab])

    def layout(self, seed: int = 3) -> np.ndarray:
        """2-D positions: real coordinates when available; else classical MDS on road-network
        shortest-path distances (no GPS in PeMS08); else a ring."""
        if self.coords is not None and np.isfinite(self.coords).all():
            X = self.coords.astype(float).copy()
            X -= X.min(0); X /= np.maximum(X.max(0), 1e-12)
            return X
        if self.dist is None:
            a = np.linspace(0, 2 * np.pi, self.N, endpoint=False)
            return np.stack([0.5 + 0.45 * np.cos(a), 0.5 + 0.45 * np.sin(a)], 1)
        rows, cols, vals = [], [], []
        for f, t, c in self.dist[["from", "to", "cost"]].itertuples(index=False):
            rows += [int(f), int(t)]; cols += [int(t), int(f)]; vals += [c, c]
        G = csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))
        D = shortest_path(G, directed=False)
        finite = D[np.isfinite(D)]
        D[~np.isfinite(D)] = finite.max() * 1.2
        n = self.N
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ (D ** 2) @ J
        w, v = np.linalg.eigh(B)
        idx = np.argsort(w)[::-1][:2]
        X = v[:, idx] * np.sqrt(np.maximum(w[idx], 1e-9))
        X += np.random.default_rng(seed).normal(scale=finite.max() * 0.01, size=X.shape)
        X -= X.min(0); X /= X.max(0)
        return X

    # ---------------------------------------------------------------- time features
    def time_feats(self, t_idx: np.ndarray):
        """t_idx = index of the LAST lag step."""
        tod = (t_idx % self.steps_per_day) / self.steps_per_day
        dow = (self.first_weekday + t_idx // self.steps_per_day) % 7
        weekend = (dow >= 5).astype(np.float64)
        return tod, weekend

    def windows(self, sensors: np.ndarray, t0: int, t1: int, stride: int = 1):
        """All (sensor, t) windows whose lags start at >= t0 and whose farthest target is < t1.
        Returns sensor ids, t (first target index) arrays. Windows touching a missing reading are dropped."""
        H = max(HORIZONS)
        ts = np.arange(t0 + LAGS, t1 - H + 1, stride)
        S, Tt = np.meshgrid(sensors, ts, indexing="ij")
        S, Tt = S.ravel(), Tt.ravel()
        if self._bad_cs is not None and len(S):
            n_bad = self._bad_cs[Tt + H, S] - self._bad_cs[Tt - LAGS, S]       # readings t-LAGS .. t+H-1
            keep = n_bad == 0
            S, Tt = S[keep], Tt[keep]
        return S, Tt

    def batch(self, s, t, mu: float, sd: float):
        """lags (B,12), targets (B,4) normalised; tod & weekend of the last lag."""
        lag_idx = t[:, None] + np.arange(-LAGS, 0)[None, :]
        lags = (self.flow[lag_idx, s[:, None]] - mu) / sd
        tgt_idx = t[:, None] + (np.array(HORIZONS) - 1)[None, :]
        y = (self.flow[tgt_idx, s[:, None]] - mu) / sd
        tod, we = self.time_feats(t - 1)
        return lags, y, tod, we


class PeMS(CityDataset):
    """PeMS08 benchmark loader (backward compatible with the original class)."""

    def __init__(self, npz_path: str, dist_path: str):
        raw = np.load(npz_path)["data"]
        flow = raw[..., 0].astype(np.float64)
        speed = raw[..., 2].astype(np.float64)
        super().__init__(flow, interval_min=5, first_weekday=FIRST_WEEKDAY,
                         t_train=TRAIN_DAYS * STEPS_PER_DAY, t_val=(TRAIN_DAYS + VAL_DAYS) * STEPS_PER_DAY,
                         speed=speed, dist=pd.read_csv(dist_path), meta={"pems": True, "name": "PeMS08"})
