import json
import numpy as np
import pandas as pd
import os
from statsmodels.stats.multitest import multipletests

densities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
path = r'C:\Users\oliver.frank\Desktop\PyProjects\beRNNmodels\__topologicalMarker_pValue_lists'
art_path   = os.path.join(path, "topologicalMarker_dict_beRNN_compare_multi_beRNN_01_highDim_256_hp_8_{d}.json")
brain_path = os.path.join(path, "topologicalMarker_dict_brain_{d}.json")

markers = ["avg_clustering", "mod_value_sparse", "participation_coefficient"]
subjects = ["beRNN_01", "beRNN_02", "beRNN_03", "beRNN_04", "beRNN_05"]

n_perm = 10_000
rng = np.random.default_rng(0)

def load_features(art, brain):
    # Feature matrices (n_models, 3) for artificial and brain models, plus subject and month labels.
    Xa, Xb, labels, months = [], [], [], []
    for s in subjects:
        a = np.stack([np.asarray(art[s][m], dtype=float) for m in markers], axis=1)
        cols = []
        for m in markers:
            b = np.asarray(brain[s][m], dtype=float)
            if m == "avg_clustering":
                b = b[::2]                                   # fix for duplicated clustering values
            cols.append(b)
        b = np.stack(cols, axis=1)
        if len(a) != len(b):
            raise ValueError(f"{s}: {len(a)} artificial vs {len(b)} brain models - align months explicitly.")
        Xa.append(a); Xb.append(b)
        labels += [s] * len(a)
        months += list(range(len(a)))                        # month = position in list
    return np.vstack(Xa), np.vstack(Xb), np.array(labels), np.array(months)

def cross_type_test(Xa, Xb, labels, months, n_perm, rng):
    # z-score each marker over all models (artificial + brain)
    pooled = np.vstack([Xa, Xb])
    mu, sd = pooled.mean(0), pooled.std(0)
    Za, Zb = (Xa - mu) / sd, (Xb - mu) / sd

    # D[i, j] = Euclidean distance between artificial model i and brain model j
    D = np.linalg.norm(Za[:, None, :] - Zb[None, :, :], axis=2)
    same_month = months[:, None] == months[None, :]

    def stat(lab_art):
        same_subj = lab_art[:, None] == labels[None, :]      # brain labels stay fixed
        return D[~same_subj & same_month].mean() - D[same_subj & same_month].mean()

    obs = stat(labels)

    month_idx = [np.where(months == m)[0] for m in np.unique(months)]
    def permute(lab):
        new = lab.copy()
        for idx in month_idx:
            new[idx] = lab[rng.permutation(idx)]             # shuffle artificial subject labels within month
        return new

    null = np.array([stat(permute(labels)) for _ in range(n_perm)])
    p = (np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)     # one-sided: same-subject pairs closer
    return obs, (obs - null.mean()) / null.std(), p


rows_combined, rows_single = [], []
for d in densities:
    with open(art_path.format(d=d)) as f:   art = json.load(f)
    with open(brain_path.format(d=d)) as f: brain = json.load(f)

    Xa, Xb, labels, months = load_features(art, brain)

    # --- all three markers combined ---
    obs, eff, p = cross_type_test(Xa, Xb, labels, months, n_perm, rng)
    rows_combined.append(dict(density=d, n_models=len(labels),
                              between_minus_within=obs, effect_size=eff, p_raw=p))

    # --- each marker individually ---
    for k, marker in enumerate(markers):
        obs, eff, p = cross_type_test(Xa[:, [k]], Xb[:, [k]], labels, months, n_perm, rng)
        rows_single.append(dict(density=d, marker=marker, n_models=len(labels),
                                between_minus_within=obs, effect_size=eff, p_raw=p))

# ---------------- Combined markers: 10 tests ----------------
res_combined = pd.DataFrame(rows_combined)
res_combined["p_holm"] = multipletests(res_combined["p_raw"], method="holm")[1]
res_combined["p_fdr"]  = multipletests(res_combined["p_raw"], method="fdr_bh")[1]
print("\n=== Combined (3 markers as one vector) ===")
print(res_combined.round(4).to_string(index=False))

# ---------------- Single markers: 30 tests ----------------
res_single = pd.DataFrame(rows_single)
res_single["p_holm"] = multipletests(res_single["p_raw"], method="holm")[1]
res_single["p_fdr"]  = multipletests(res_single["p_raw"], method="fdr_bh")[1]
print("\n=== Individual markers ===")
print(res_single.round(4).to_string(index=False))


