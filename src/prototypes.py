"""Prototype bank: positives from high-mag, background from low-mag.

One model for various features: cluster high-mag prototypes.
Each cluster = a discovered feature type. Detection returns
cluster id, so you get type for free without labels.
"""
import numpy as np
from sklearn.cluster import KMeans


def build_prototype_bank(pos_prototypes, n_clusters=8, seed=0):
    """pos_prototypes: [N, D] L2-normalized pooled DINO features.
    Returns dict with cluster centers, labels, and all prototypes.
    """
    n = len(pos_prototypes)
    k = min(n_clusters, max(1, n // 5)) if n > 10 else 1
    if k == 1:
        centers = pos_prototypes.mean(axis=0, keepdims=True)
        centers = centers / (np.linalg.norm(centers, axis=-1, keepdims=True) + 1e-8)
        labels = np.zeros(n, dtype=int)
    else:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(pos_prototypes)
        centers = km.cluster_centers_.astype(np.float32)
        centers = centers / (np.linalg.norm(centers, axis=-1, keepdims=True) + 1e-8)
    return {"centers": centers, "labels": labels, "prototypes": pos_prototypes, "n_clusters": k}


def sample_background_patches(feat_map, positive_px_list, n_samples=512,
                              min_distance_px=100, patch_size=14, seed=0):
    """Sample background patch features far from any positive.

    feat_map: [Ph, Pw, D], positive_px_list: [(x, y) in original pixels]
    Returns [n_samples, D]
    """
    rng = np.random.default_rng(seed)
    ph, pw, d = feat_map.shape
    # convert positives to patch coords
    pos_patch = [(y // patch_size, x // patch_size) for x, y in positive_px_list]
    samples = []
    tries = 0
    while len(samples) < n_samples and tries < n_samples * 20:
        tries += 1
        py = rng.integers(0, ph); px = rng.integers(0, pw)
        if any(abs(py - qy) * patch_size < min_distance_px and
               abs(px - qx) * patch_size < min_distance_px
               for qy, qx in pos_patch):
            continue
        samples.append(feat_map[py, px])
    if not samples:
        # fallback: random
        idx = rng.integers(0, ph * pw, size=min(n_samples, ph * pw))
        flat = feat_map.reshape(-1, d)
        samples = [flat[i] for i in idx]
    return np.stack(samples).astype(np.float32)


def cosine_sim_map(feat_map, prototypes):
    """feat_map [Ph, Pw, D], prototypes [K, D] -> sim [Ph, Pw, K]"""
    # feat_map and prototypes are L2-normalized, so dot = cosine
    return np.einsum("hwd,kd->hwk", feat_map, prototypes)


def score_map(feat_map, pos_centers, bg_prototypes):
    """score = max sim to any positive cluster - max sim to background.
    Returns score [Ph, Pw], best_cluster [Ph, Pw]
    """
    pos_sim = cosine_sim_map(feat_map, pos_centers)  # [H, W, K]
    best_pos = pos_sim.max(axis=-1)
    best_cluster = pos_sim.argmax(axis=-1)
    if bg_prototypes is not None and len(bg_prototypes) > 0:
        bg_sim = cosine_sim_map(feat_map, bg_prototypes)
        best_bg = bg_sim.max(axis=-1)
    else:
        best_bg = 0.0
    return (best_pos - best_bg).astype(np.float32), best_cluster.astype(int)


def build_faiss_index(prototypes):
    """For 10k+ prototypes, FAISS is faster than brute force.
    Returns index or None if faiss not available.
    """
    try:
        import faiss
        d = prototypes.shape[1]
        index = faiss.IndexFlatIP(d)  # inner product = cosine if normalized
        index.add(prototypes.astype(np.float32))
        return index
    except Exception as e:
        print(f"[prototypes] faiss unavailable, using brute force: {e}")
        return None
