#!/usr/bin/env python3
"""
LAB v8: Breast cancer  -  mammogram -> RL segmentation -> features -> ANN classification

Same pipeline as v7:
    1) preprocessing + patches   2) RL agent = segmentation   3) feature extraction   4) ANN classification

What changed (and why):
  * RL agent starts from the Otsu threshold of each patch (warm start) and is trained longer.
  * Features: the ground-truth lesion size leak is removed (only the ROI box size is kept, as a detector would give it);
    margin / roughness / LBP features added.
  * "deep" stage: a pretrained ResNet is FINE-TUNED (patient-grouped 5-fold, augmentation, flip-TTA) on the patch + the
    segmented region. Its out-of-fold score is a visual feature given to the ANN (stacking, no leakage).
  * ANN: ensemble of MLPs (1 hidden layer, sigmoid), hidden neurons + alpha chosen by grouped CV on TRAIN only,
    decision threshold chosen on TRAIN out-of-fold predictions. The test set is used once.
  * Optional --meta: radiologist descriptors (mass shape, mass margins, density) from the CBIS-DDSM csv.
    These are NOT image-derived: always say so in the report.

Run the stages in this order:
    python lab.py wdbc                                           # reproduce the article (tabular data)
    python lab.py build --root /path/to/cbis-ddsm --max_n 2000   # 128x128 patches + labels
    python lab.py train_rl --steps 300000                        # RL agent (PPO) learns to segment
    python lab.py segment                                        # segment all patches (RL vs Otsu), Dice
    python lab.py show                                           # figure with examples (for the report)
    python lab.py features                                       # handcrafted features -> CSV
    python lab.py deep --arch resnet18 --epochs 20               # fine-tuned CNN (out-of-fold scores)
    python lab.py classify --source rl --features both [--meta]  # ANN (source: rl|otsu|gt ; features: hand|deep|both)

Label convention: 1 = malignant, 0 = benign. Train/test split is BY PATIENT (done in `build`).
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

warnings.filterwarnings("ignore")
SEED = 42
PATCH = 64   # size seen by the RL agent
HI = 128     # size of the stored patches (features / CNN)
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


# =============================================================================
# ANN + evaluation (used for WDBC and for your own features)
# =============================================================================
class SeedEnsembleMLP(ClassifierMixin, BaseEstimator):
    """The article's network (1 hidden layer, sigmoid, 2 classes) averaged over several random initialisations."""

    def __init__(self, n_hidden=12, alpha=5e-2, n_seeds=5):
        self.n_hidden, self.alpha, self.n_seeds = n_hidden, alpha, n_seeds

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        self.classes_ = np.array([0, 1])
        self.models_ = [
            MLPClassifier(hidden_layer_sizes=(self.n_hidden,), activation="logistic", solver="adam",
                          max_iter=1000, alpha=self.alpha, random_state=SEED + k).fit(X, y)
            for k in range(self.n_seeds)]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_ann(n_hidden, alpha=5e-2, n_seeds=5):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), SeedEnsembleMLP(n_hidden, alpha, n_seeds))


def bootstrap_ci(y, proba, thr, n_boot=1000):
    """95% confidence intervals on the test set (important when the test set is small)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED)
    y, proba = np.asarray(y), np.asarray(proba)
    pred = (proba >= thr).astype(int)
    accs, aucs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        accs.append((y[i] == pred[i]).mean())
        if len(set(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], proba[i]))
    return {"acc_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]}


def metrics(y, proba, thr=0.5):
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
    y, proba = np.asarray(y), np.asarray(proba)
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / max(tp + fn, 1),   # most important in cancer detection (few false negatives)
        "specificity": tn / max(tn + fp, 1),
        "f1": f1_score(y, pred),
        "auc": roc_auc_score(y, proba),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def youden_threshold(y, proba):
    """Threshold maximising sensitivity + specificity - 1 (computed on TRAIN out-of-fold predictions only)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, proba)
    t = thr[np.argmax(tpr - fpr)]
    return float(np.clip(t, 0.25, 0.75))   # only a small shift around 0.5: robust to score-distribution changes


def evaluate_models(Xtr, ytr, gtr, Xte, yte, tag, extra=None):
    """extra: optional {name: test_probabilities} of models computed elsewhere (e.g. the CNN)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    # --- 1) choose the number of hidden neurons (10..20) and the L2 penalty with CV on TRAIN only
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED) if gtr is None else GroupKFold(5)
    sweep = {}
    for n in range(10, 21):
        for al in (1e-2, 1e-1):
            s = cross_val_score(make_ann(n, al, 3), Xtr, ytr, cv=cv, groups=gtr, scoring="roc_auc", n_jobs=-1)
            sweep[f"{n}|{al}"] = float(s.mean())
        print(f"  hidden neurons = {n:2d}   CV AUC (alpha 0.01 / 0.1) = "
              f"{sweep[f'{n}|0.01']:.4f} / {sweep[f'{n}|0.1']:.4f}")
    best_key = max(sweep, key=sweep.get)
    best, best_alpha = int(best_key.split("|")[0]), float(best_key.split("|")[1])
    print(f"\n>>> best: {best} hidden neurons, alpha = {best_alpha}   (CV AUC = {sweep[best_key]:.4f})")

    # --- 2) decision threshold from TRAIN out-of-fold predictions (never from the test set)
    oof = cross_val_predict(make_ann(best, best_alpha, 3), Xtr, ytr, cv=cv, groups=gtr,
                            method="predict_proba", n_jobs=-1)[:, 1]
    thr = youden_threshold(ytr, oof)
    print(f">>> decision threshold (train OOF): {thr:.3f}")

    # --- 3) final ANN evaluated once on the untouched TEST set
    ann = make_ann(best, best_alpha, 7).fit(Xtr, ytr)
    p_ann = ann.predict_proba(Xte)[:, 1]
    name_ann = f"ANN ({best} neurons)"
    results = {name_ann: metrics(yte, p_ann, thr)}
    probs = {"ANN": p_ann}

    # --- 4) baselines for comparison (threshold 0.5)
    baselines = {
        "SVM (rbf)": make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=SEED)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Random Forest": make_pipeline(StandardScaler(), RandomForestClassifier(300, class_weight="balanced",
                                                                                 random_state=SEED)),
    }
    for name, m in baselines.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        results[name] = metrics(yte, p)
        probs[name] = p
    for name, p in (extra or {}).items():
        results[name] = metrics(yte, p)
        probs[name] = np.asarray(p)

    table = pd.DataFrame(results).T
    print("\nTEST RESULTS (n_test = %d)\n" % len(yte), table.round(3).to_string())
    ci = bootstrap_ci(yte, p_ann, thr)
    print("ANN 95%% CI  accuracy %.3f-%.3f | AUC %.3f-%.3f" % (*ci["acc_ci95"], *ci["auc_ci95"]))
    json.dump(ci, open(OUT / f"ci_{tag}.json", "w"), indent=2)
    table.to_csv(OUT / f"results_{tag}.csv")
    json.dump(sweep, open(OUT / f"sweep_{tag}.json", "w"), indent=2)
    np.savez(OUT / f"probs_{tag}.npz", y=np.asarray(yte), thr=thr, **probs)

    plt.figure(figsize=(6, 3.5))
    for al, c in ((1e-2, "C0"), (1e-1, "C1")):
        plt.plot(range(10, 21), [sweep[f"{n}|{al}"] for n in range(10, 21)], "o-", c=c, label=f"alpha={al}")
    plt.xlabel("hidden neurons")
    plt.ylabel("CV AUC")
    plt.title(f"Neuron sweep ({tag})")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(OUT / f"sweep_{tag}.png", dpi=150)
    return {"ann": ann, "thr": thr}


# =============================================================================
# Stage 0: reproduce the article on WDBC
# =============================================================================
def run_wdbc(a):
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y  # sklearn: 0 = malignant -> we want 1 = malignant
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    evaluate_models(Xtr, ytr, None, Xte, yte, tag="wdbc")


# =============================================================================
# Stage 1: build the dataset from CBIS-DDSM (Kaggle JPEG version)
#   Expected layout:  <root>/csv/*.csv   and   <root>/jpeg/<SeriesUID>/*.jpg
# =============================================================================
def _uid(path_str):
    # "Mass-Training_P_00001_LEFT_CC/<studyUID>/<seriesUID>/000000.dcm"  ->  seriesUID
    return str(path_str).strip().split("/")[2]


def _find_mask(root, row, full_size):
    """The ROI-mask folder often contains BOTH the cropped image and the mask (in random order).
    The mask is the one with the same size as the full mammogram."""
    from PIL import Image
    cands = []
    for col in ("ROI mask file path", "cropped image file path"):
        cands += list((root / "jpeg" / _uid(row[col])).glob("*.jpg"))
    best, best_area = None, 0
    for p in cands:
        with Image.open(p) as im:
            if im.size == full_size:
                return p
            if im.size[0] * im.size[1] > best_area:
                best, best_area = p, im.size[0] * im.size[1]
    return best if best_area > 0.5 * full_size[0] * full_size[1] else None


def _resolve_root(root):
    """Accept the folder that contains csv/ and jpeg/, or any parent folder of it."""
    root = Path(root)
    if (root / "csv").is_dir() and (root / "jpeg").is_dir():
        return root
    for p in root.rglob("jpeg"):
        if p.is_dir() and (p.parent / "csv").is_dir():
            return p.parent
    raise SystemExit(f"Could not find csv/ and jpeg/ under {root}")


def preprocess(img, clahe=False):
    """Preprocessing: noise reduction (median filter) + optional contrast enhancement (CLAHE)."""
    from scipy import ndimage as ndi
    img = ndi.median_filter(img, size=3)
    if clahe:
        from skimage import exposure
        img = (exposure.equalize_adapthist(img, clip_limit=0.02) * 255).astype(np.uint8)
    return img


def _col(r, *names):
    """First non-empty csv column among `names` (the Kaggle csv files do not always use the same names)."""
    for n in names:
        if n in r.index and pd.notna(r[n]):
            return str(r[n]).strip().upper()
    return ""


def build_dataset(a):
    from PIL import Image
    from sklearn.model_selection import GroupShuffleSplit

    root = _resolve_root(a.root)
    print("dataset root:", root)
    df = pd.concat([pd.read_csv(root / "csv" / f) for f in a.csvs.split(",")], ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    P, M, Y, G, S, SH, MA, DE = [], [], [], [], [], [], [], []
    for _, r in df.iterrows():
        if len(P) >= a.max_n:
            break
        try:
            full_files = sorted((root / "jpeg" / _uid(r["image file path"])).glob("*.jpg"))
            if not full_files:
                continue
            full = Image.open(full_files[0]).convert("L")
            mp = _find_mask(root, r, full.size)
            if mp is None:
                continue
            mask = Image.open(mp).convert("L")
            if mask.size != full.size:
                mask = mask.resize(full.size, Image.NEAREST)
            m = np.array(mask) > 127
            ys, xs = np.where(m)
            if len(ys) < 50:
                continue
            # square crop around the lesion box with a margin (context around the tumor)
            cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
            half = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.7) + 8
            y0, y1 = max(cy - half, 0), min(cy + half, m.shape[0])
            x0, x1 = max(cx - half, 0), min(cx + half, m.shape[1])
            img = np.array(full.crop((x0, y0, x1, y1)).resize((HI, HI), Image.BILINEAR), np.float32)
            msk = Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((HI, HI), Image.NEAREST)
            lo, hi = np.percentile(img, (1, 99))                     # robust per-patch normalisation
            if hi - lo < 1:
                continue
            img = (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            img = preprocess(img, clahe=a.clahe)
            P.append(img)
            M.append((np.array(msk) > 127).astype(np.uint8))
            Y.append(int(str(r["pathology"]).upper().startswith("MALIGNANT")))
            G.append(str(r["patient_id"]))
            S.append(max(x1 - x0, y1 - y0) / max(full.size))          # ROI box size relative to the mammogram
            SH.append(_col(r, "mass shape"))
            MA.append(_col(r, "mass margins"))
            DE.append(_col(r, "breast_density", "breast density"))
            if len(P) % 50 == 0:
                print(f"  {len(P)} patches built")
        except Exception as e:  # keep going if a single case is broken
            print("  skipped one case:", e)

    P, M, Y, G = np.array(P), np.array(M), np.array(Y), np.array(G)
    split = np.zeros(len(P), dtype=int)  # 0 = train, 1 = test  (BY PATIENT)
    _, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(P, Y, G))
    split[te] = 1
    np.savez_compressed(OUT / "dataset.npz", patches=P, masks=M, labels=Y, groups=G, split=split,
                        scale=np.array(S, dtype=np.float32),
                        shape=np.array(SH, dtype="U60"), margins=np.array(MA, dtype="U60"),
                        density=np.array(DE, dtype="U10"))
    print(f"Saved {len(P)} patches | malignant = {Y.mean():.2%} | train = {(split == 0).sum()}, test = {(split == 1).sum()}")


# =============================================================================
# Stage 2: RL environment  (the "agent / environment / objective" drawing of your notebook)
#   state  : [patch, current mask, current threshold]
#   actions: threshold up/down, dilate, erode, clean (largest component + fill holes), stop
#   reward : improvement of the Dice score vs the ground-truth mask (only used for training)
#   NEW    : the episode starts from the Otsu threshold of the patch (warm start), not from 128
# =============================================================================
def need(name, previous_stage):
    """Stop with a clear message when a previous stage has not been run."""
    p = OUT / name
    if not p.exists():
        raise SystemExit(f"\nMISSING {p}. Run the stage '{previous_stage}' first and check that it finished without errors.")
    return p


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return 2.0 * (a & b).sum() / (a.sum() + b.sum() + 1e-8)


def to64(a, binary=False):
    """128x128 -> 64x64 by 2x2 averaging (the RL agent works on 64x64)."""
    n = len(a)
    r = a.reshape(n, PATCH, 2, PATCH, 2).astype(np.float32).mean(axis=(2, 4))
    return (r >= 0.5).astype(np.uint8) if binary else r.astype(np.uint8)


def up2(m):
    return np.repeat(np.repeat(m, 2, axis=1), 2, axis=2)


def clean_mask(m):
    """Largest connected component with holes filled (empty masks are returned unchanged)."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return ndi.binary_fill_holes(lab == (np.argmax(sizes) + 1))


def get_env_class():
    import gymnasium as gym
    from gymnasium import spaces
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu

    class SegEnv(gym.Env):
        def __init__(self, patches, masks=None, max_steps=12):
            super().__init__()
            self.P, self.M, self.max_steps = patches, masks, max_steps
            self.otsu = [int(np.clip(threshold_otsu(p), 5, 250)) for p in patches]
            self.observation_space = spaces.Box(0, 255, (PATCH, PATCH, 3), dtype=np.uint8)
            self.action_space = spaces.Discrete(6)  # 0 thr+, 1 thr-, 2 dilate, 3 erode, 4 clean, 5 stop

        def _score(self):
            return dice(self.mask, self.M[self.i]) if self.M is not None else 0.0

        def _obs(self):
            return np.stack([self.img, self.mask.astype(np.uint8) * 255,
                             np.full_like(self.img, self.thr)], axis=-1)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.i = (options or {}).get("index", int(self.np_random.integers(len(self.P))))
            self.img, self.thr, self.t = self.P[self.i], self.otsu[self.i], 0
            self.mask = self.img > self.thr
            self.prev = self._score()
            return self._obs(), {}

        def step(self, action):
            self.t += 1
            if action == 0 or action == 1:
                self.thr = int(np.clip(self.thr + (8 if action == 0 else -8), 5, 250))
                self.mask = self.img > self.thr
            elif action == 2:
                self.mask = ndi.binary_dilation(self.mask)
            elif action == 3:
                self.mask = ndi.binary_erosion(self.mask)
            elif action == 4:
                self.mask = clean_mask(self.mask)
            terminated = action == 5
            new = self._score()
            reward = 0.0 if terminated else (new - self.prev) - 0.005   # small step cost
            self.prev = new
            return self._obs(), float(reward), terminated, self.t >= self.max_steps, {}

    return SegEnv


def train_rl(a):
    d = np.load(need("dataset.npz", "build"))
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    tr = d["split"] == 0                      # the agent only ever sees TRAIN patients
    SegEnv = get_env_class()
    P, M = to64(d["patches"][tr]), to64(d["masks"][tr], binary=True)
    env = DummyVecEnv([lambda: SegEnv(P, M) for _ in range(8)])
    model = PPO("CnnPolicy", env, n_steps=256, batch_size=256, learning_rate=3e-4,
                gamma=0.95, ent_coef=0.01, seed=SEED, verbose=1)
    model.learn(total_timesteps=a.steps)
    model.save(str(OUT / "ppo_seg"))
    print("Saved outputs/ppo_seg.zip")


# =============================================================================
# Stage 3: segment every patch (RL agent vs Otsu baseline) and compare Dice on the test set
# =============================================================================
def segment(a):
    from skimage.filters import threshold_otsu
    from stable_baselines3 import PPO
    d = np.load(need("dataset.npz", "build"))
    P, M, split = d["patches"], d["masks"], d["split"]
    need("ppo_seg.zip", "train_rl")
    model = PPO.load(str(OUT / "ppo_seg"))
    P64 = to64(P)
    env = get_env_class()(P64, None)          # no ground truth is used at inference

    rl = np.zeros((len(P), PATCH, PATCH), dtype=np.uint8)
    for i in range(len(P)):
        obs, _ = env.reset(options={"index": i})
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(int(act))
            done = term or trunc
        m = clean_mask(env.mask)              # final clean-up: one connected region, no holes
        rl[i] = m if m.any() else (P64[i] > env.otsu[i])
    rl = up2(rl)                              # back to 128x128
    otsu = np.array([p > threshold_otsu(p) for p in P]).astype(np.uint8)
    np.savez_compressed(OUT / "segmentations.npz", rl=rl.astype(np.uint8), otsu=otsu)

    te = split == 1
    out = {}
    for name, seg in (("RL agent", rl), ("Otsu", otsu)):
        ds = [dice(seg[i], M[i]) for i in np.where(te)[0]]
        out[name] = {"dice_mean": float(np.mean(ds)), "dice_std": float(np.std(ds)), "n_test": int(te.sum())}
        print(f"Test Dice  {name:9s}: {np.mean(ds):.3f} +- {np.std(ds):.3f}   (n = {te.sum()})")
    json.dump(out, open(OUT / "dice.json", "w"), indent=2)


def show(a):
    """Figure for the report: patch | true mask | Otsu | RL agent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(need("dataset.npz", "build"))
    seg = np.load(need("segmentations.npz", "segment"))
    idx = np.where(d["split"] == 1)[0]
    idx = np.random.default_rng(SEED).choice(idx, min(a.n, len(idx)), replace=False)
    fig, ax = plt.subplots(len(idx), 4, figsize=(8, 2 * len(idx)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(idx):
        panels = [("patch", d["patches"][i]), ("true mask", d["masks"][i]),
                  ("Otsu", seg["otsu"][i]), ("RL agent", seg["rl"][i])]
        for c, (title, im) in enumerate(panels):
            ax[r, c].imshow(im, cmap="gray")
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(title, fontsize=9)
        ax[r, 0].text(-4, HI // 2, "malignant" if d["labels"][i] else "benign", rotation=90,
                      va="center", ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "examples.png", dpi=150)
    print("Saved outputs/examples.png")


# =============================================================================
# Stage 4: feature extraction ("code" step): shape + margin + intensity + texture, WDBC-like features
# =============================================================================
def _iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def _fractal_dim(mask):
    from scipy import ndimage as ndi
    b = mask & ~ndi.binary_erosion(mask)
    sizes, counts = [1, 2, 4, 8, 16, 32], []
    for s in sizes:
        h, w = (b.shape[0] // s) * s, (b.shape[1] // s) * s
        counts.append(max(int(b[:h, :w].reshape(h // s, s, w // s, s).any(axis=(1, 3)).sum()), 1))
    return -np.polyfit(np.log(sizes), np.log(counts), 1)[0]


def extract_features(img, mask, roi_size=1.0):
    from scipy import ndimage as ndi
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    from skimage.filters import sobel
    from skimage.measure import find_contours, label, regionprops
    lab = label(mask)
    if lab.max() == 0:
        return None
    pr = max(regionprops(lab), key=lambda r: r.area)
    if pr.area < 15 or pr.perimeter == 0:
        return None
    reg = lab == pr.label
    im = img.astype(np.float32) / 255
    inside = im[reg]
    ring = ndi.binary_dilation(reg, iterations=8) & ~reg
    sh = pr.image
    border = reg & ~ndi.binary_erosion(reg)
    f = {
        "radius": pr.equivalent_diameter / 2,
        "perimeter": pr.perimeter,
        "area": pr.area,
        "roi_size": roi_size,                                  # size of the lesion BOX relative to the mammogram
        "compactness": pr.perimeter ** 2 / pr.area - 1.0,     # same definition as the article
        "concavity": 1.0 - pr.solidity,
        "eccentricity": pr.eccentricity,
        "extent": pr.extent,
        "symmetry": 0.5 * (_iou(sh, sh[:, ::-1]) + _iou(sh, sh[::-1, :])),
        "fractal_dim": _fractal_dim(reg),
        "mean_int": inside.mean(),
        "std_int": inside.std(),                              # "texture" in WDBC
        "max_int": inside.max(),
        "edge_contrast": inside.mean() - (im[ring].mean() if ring.any() else 0.0),
    }
    # margin descriptors: irregular / spiculated masses have a rough, sharp-gradient border
    cs = find_contours(reg.astype(float), 0.5)
    if cs:
        c = max(cs, key=len)
        dist = np.hypot(c[:, 0] - pr.centroid[0], c[:, 1] - pr.centroid[1])
        f["boundary_roughness"] = dist.std() / max(dist.mean(), 1e-6)
    else:
        f["boundary_roughness"] = 0.0
    f["edge_gradient"] = float(sobel(im)[border].mean()) if border.any() else 0.0
    f["ring_std"] = float(im[ring].std()) if ring.any() else 0.0
    # LBP micro-texture histogram inside the lesion (10 uniform patterns)
    lbp = local_binary_pattern((im * 255).astype(np.uint8), 8, 1, "uniform")[reg]
    h = np.bincount(lbp.astype(int), minlength=10)[:10] / max(len(lbp), 1)
    for k in range(10):
        f[f"lbp_{k}"] = float(h[k])
    # GLCM texture inside the bounding box (pixels outside the mask are set to the region mean)
    r0, c0, r1, c1 = pr.bbox
    crop = im[r0:r1, c0:c1].copy()
    crop[~sh] = inside.mean()
    q = (np.clip(crop, 0, 1) * 31).astype(np.uint8)
    g = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        f["glcm_" + p] = float(graycoprops(g, p).mean())
    return f


def features(a):
    d = np.load(need("dataset.npz", "build"))
    P, M, Y, G, S = d["patches"], d["masks"], d["labels"], d["groups"], d["split"]
    W = d["scale"]
    seg = np.load(need("segmentations.npz", "segment"))
    sources = {"gt": M, "otsu": seg["otsu"], "rl": seg["rl"]}
    for name, masks in sources.items():
        rows = []
        for i in range(len(P)):
            f = extract_features(P[i], masks[i].astype(bool), float(W[i]))
            if f is not None:
                rows.append({**f, "idx": i, "label": int(Y[i]), "group": G[i], "split": int(S[i])})
        pd.DataFrame(rows).to_csv(OUT / f"features_{name}.csv", index=False)
        print(f"features_{name}.csv: {len(rows)} rows / {len(P)}")


# =============================================================================
# Stage 4b: "visual" features = score of a FINE-TUNED pretrained CNN (ResNet)
#   Input (3 channels): patch | patch with the segmented region emphasised | segmentation mask
#   -> the segmentation decides what the CNN looks at.
#   Patient-grouped 5-fold on the TRAIN patients: each train lesion gets an OUT-OF-FOLD score (no leakage), each test
#   lesion gets the average score of the 5 models (+ flip test-time augmentation). Fixed number of epochs (no early
#   stopping on a validation fold) so that out-of-fold scores are not optimistic.
# =============================================================================
def cnn_input(P, masks):
    from scipy import ndimage as ndi
    X = np.zeros((len(P), 3, HI, HI), np.uint8)
    for i, (p, m) in enumerate(zip(P, masks)):
        m = m.astype(bool)
        roi = ndi.binary_dilation(m, iterations=6) if m.any() else np.ones_like(m)
        X[i, 0] = p
        X[i, 1] = (p * (0.35 + 0.65 * roi)).astype(np.uint8)
        X[i, 2] = m * 255
    return X


def _make_net(arch, pretrained=True):
    import torch.nn as nn
    import torchvision
    net = getattr(torchvision.models, arch)(weights="DEFAULT" if pretrained else None)
    net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, 2))
    return net


def _train_cnn(Xa, ya, Xv, yv, a, dev, seed):
    import math

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = _make_net(a.arch, not a.no_pretrained).to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    use_amp = dev == "cuda"
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    def prep(x):
        x = F.interpolate(x, size=a.res, mode="bilinear", align_corners=False)
        return (x - mean) / std

    def augment(x):
        B = x.shape[0]
        ang = (torch.rand(B, device=dev) - 0.5) * 2 * math.radians(20)
        sc = 1 + (torch.rand(B, device=dev) - 0.5) * 2 * 0.10
        t = (torch.rand(B, 2, device=dev) - 0.5) * 2 * 0.08
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False),
                          padding_mode="reflection", align_corners=False)
        for dim in (3, 2):
            f = (torch.rand(B, device=dev) < 0.5).view(-1, 1, 1, 1)
            x = torch.where(f, x.flip(dim), x)
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.4
        b = (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.2
        return (x * c + b).clamp(0, 1)

    @torch.no_grad()
    def predict(X):
        net.eval()
        out = []
        for k in range(0, len(X), 64):
            x = torch.from_numpy(X[k:k + 64]).float().div(255).to(dev)
            views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                p = torch.stack([torch.softmax(net(prep(v)).float(), 1)[:, 1] for v in views]).mean(0)
            out.append(p.cpu().numpy())
        return np.concatenate(out)

    n, bs = len(Xa), a.batch
    for ep in range(a.epochs):
        net.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for k in range(0, n - bs + 1, bs):
            idx = perm[k:k + bs]
            x = augment(torch.from_numpy(Xa[idx]).float().div(255).to(dev))
            y = torch.from_numpy(ya[idx]).long().to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(net(prep(x)).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == a.epochs - 1:
            print(f"    epoch {ep + 1:2d}/{a.epochs}  loss {tot / max(n // bs, 1):.3f}  "
                  f"val AUC {roc_auc_score(yv, predict(Xv)):.3f}")
    return predict, net


def deep(a):
    import torch
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    d = np.load(need("dataset.npz", "build"))
    P, Y, G, split = d["patches"], d["labels"], d["groups"], d["split"]
    seg = np.load(need("segmentations.npz", "segment"))
    sources = {"gt": d["masks"], "otsu": seg["otsu"], "rl": seg["rl"]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    tr, te = np.where(split == 0)[0], np.where(split == 1)[0]
    folds = list(GroupKFold(5).split(tr, Y[tr], G[tr]))
    for name in a.sources.split(","):
        print(f"\n=== source: {name} ===")
        X = cnn_input(P, sources[name])
        oof, test_p = np.zeros(len(tr)), np.zeros(len(te))
        for k, (ia, iv) in enumerate(folds):
            print(f"  fold {k + 1}/5")
            predict, net = _train_cnn(X[tr[ia]], Y[tr[ia]], X[tr[iv]], Y[tr[iv]], a, dev, SEED + k)
            if name == "rl":                                   # weights needed by the website (deployment)
                torch.save(net.state_dict(), OUT / f"cnn_rl_fold{k}.pt")
            oof[iv] = predict(X[tr[iv]])
            test_p += predict(X[te]) / len(folds)
        json.dump({"arch": a.arch, "res": a.res, "clahe": False}, open(OUT / "deploy_cfg.json", "w"))
        np.savez(OUT / f"cnn_{name}.npz", idx_train=tr, oof=oof, idx_test=te, test_prob=test_p)
        acc = ((test_p >= 0.5) == Y[te]).mean()
        print(f"  {name}: train OOF AUC {roc_auc_score(Y[tr], oof):.3f} | "
              f"TEST AUC {roc_auc_score(Y[te], test_p):.3f}  acc {acc:.3f}")


# =============================================================================
# Stage 5: ANN classification on the extracted features
# =============================================================================
def meta_matrix(d, idx):
    """Radiologist descriptors (BI-RADS words) -> one-hot. NOT image-derived: disclose it in the report."""
    cols = []
    for key in ("shape", "margins"):
        allv = [set(s.split("-")) - {""} for s in d[key]]
        vocab = sorted(set().union(*allv))
        cols.append(np.array([[t in allv[i] for t in vocab] for i in idx], dtype=np.float32))
    dens = np.array([float(d["density"][i]) if str(d["density"][i]).replace(".", "").isdigit() else 0.0
                     for i in idx], dtype=np.float32)[:, None]
    return np.hstack(cols + [dens])


def classify(a):
    df = pd.read_csv(need(f"features_{a.source}.csv", "features")).replace([np.inf, -np.inf], np.nan).fillna(0)
    hand = [c for c in df.columns if c not in ("label", "group", "split", "idx")]
    d = np.load(need("dataset.npz", "build"))
    blocks, extra = [], {}
    tr, te = (df.split == 0).values, (df.split == 1).values
    if a.features in ("hand", "both"):
        blocks.append(df[hand].values)
    if a.features in ("deep", "both"):
        c = np.load(need(f"cnn_{a.source}.npz", "deep"))
        score = np.zeros(len(d["labels"]))
        score[c["idx_train"]], score[c["idx_test"]] = c["oof"], c["test_prob"]
        p = np.clip(score[df.idx.values], 1e-4, 1 - 1e-4)
        blocks.append(np.log(p / (1 - p))[:, None])                  # CNN score as a logit feature
        extra["CNN alone (5-fold ens.)"] = p[te]
    if a.meta:
        blocks.append(meta_matrix(d, df.idx.values))
    X = np.hstack(blocks)
    tag = f"{a.source}_{a.features}" + ("_meta" if a.meta else "")
    print(f"source = {a.source} | features = {a.features}{' + meta' if a.meta else ''} | "
          f"n_features = {X.shape[1]} | train {tr.sum()} | test {te.sum()}")
    res = evaluate_models(X[tr], df.label.values[tr], df.group.values[tr], X[te], df.label.values[te], tag=tag,
                          extra=extra)
    if a.features == "both" and not a.meta:      # the model the website will use (image only)
        import joblib
        joblib.dump({"model": res["ann"], "thr": res["thr"], "hand_cols": hand,
                     "roi_median": float(df["roi_size"].median())}, OUT / f"ann_{tag}.joblib")
        print(f"Saved outputs/ann_{tag}.joblib (deployment model)")


# =============================================================================
# Deployment: inference on ONE new image (used by api.py)  image -> segmentation -> features -> CNN -> ANN
# =============================================================================
def load_nets(cfg, paths, dev="cpu"):
    import torch
    nets = []
    for p in paths:
        net = _make_net(cfg["arch"], pretrained=False)
        net.load_state_dict(torch.load(p, map_location=dev))
        nets.append(net.to(dev).eval())
    return nets


def cnn_scores(nets, X, dev, res):
    """Mean malignancy probability of the fold models, with the same flip TTA as in training."""
    import torch
    import torch.nn.functional as F
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for k in range(0, len(X), 32):
            x = torch.from_numpy(X[k:k + 32]).float().div(255).to(dev)
            ps = []
            for net in nets:
                for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3)):
                    v = (F.interpolate(v, size=res, mode="bilinear", align_corners=False) - mean) / std
                    ps.append(torch.softmax(net(v).float(), 1)[:, 1])
            out.append(torch.stack(ps).mean(0).cpu().numpy())
    return np.concatenate(out)


def predict_one(gray, ppo, nets, bundle, cfg, dev="cpu"):
    """gray: 2-D uint8 array = a crop of the lesion (box around the mass, some surrounding tissue included)."""
    from PIL import Image
    im = np.array(Image.fromarray(gray).resize((HI, HI), Image.BILINEAR), np.float32)
    lo, hi = np.percentile(im, (1, 99))
    if hi - lo < 1:
        raise ValueError("image is flat / empty")
    img = (np.clip((im - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    img = preprocess(img, clahe=cfg.get("clahe", False))
    # 1) RL segmentation (no ground truth)
    P64 = to64(img[None])
    env = get_env_class()(P64, None)
    obs, _ = env.reset(options={"index": 0})
    done = False
    while not done:
        act, _ = ppo.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(int(act))
        done = term or trunc
    m = clean_mask(env.mask)
    if not m.any():
        m = P64[0] > env.otsu[0]
    mask = up2(m[None].astype(np.uint8))[0]
    # 2) handcrafted features (same order as in training)
    f = extract_features(img, mask.astype(bool), bundle["roi_median"])
    if f is None:
        raise ValueError("segmentation failed: no lesion found in this image")
    x_hand = [f[c] for c in bundle["hand_cols"]]
    # 3) CNN score (mean of the 5 fold models)
    p_cnn = float(np.clip(cnn_scores(nets, cnn_input(img[None], mask[None]), dev, cfg["res"])[0], 1e-4, 1 - 1e-4))
    # 4) ANN on [handcrafted features, CNN logit]
    x = np.nan_to_num(np.array([x_hand + [np.log(p_cnn / (1 - p_cnn))]], dtype=float), posinf=0, neginf=0)
    proba = float(bundle["model"].predict_proba(x)[0, 1])
    return {"probability": proba, "label": int(proba >= bundle["thr"]), "threshold": float(bundle["thr"]),
            "cnn_score": p_cnn, "mask": mask, "image": img}


# =============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("wdbc").set_defaults(fn=run_wdbc)
    b = sp.add_parser("build")
    b.add_argument("--root", required=True, help="folder of the Kaggle CBIS-DDSM dataset (contains csv/ and jpeg/)")
    b.add_argument("--csvs", default="mass_case_description_train_set.csv,mass_case_description_test_set.csv")
    b.add_argument("--max_n", type=int, default=2000, help="max number of lesions (use 200 for a quick test)")
    b.add_argument("--clahe", action="store_true", help="also apply CLAHE contrast enhancement")
    b.set_defaults(fn=build_dataset)
    t = sp.add_parser("train_rl")
    t.add_argument("--steps", type=int, default=300000)
    t.set_defaults(fn=train_rl)
    sp.add_parser("segment").set_defaults(fn=segment)
    sh = sp.add_parser("show")
    sh.add_argument("--n", type=int, default=6)
    sh.set_defaults(fn=show)
    sp.add_parser("features").set_defaults(fn=features)
    dp = sp.add_parser("deep")
    dp.add_argument("--arch", default="resnet18", help="resnet18 | resnet34 | resnet50")
    dp.add_argument("--epochs", type=int, default=20)
    dp.add_argument("--lr", type=float, default=2e-4)
    dp.add_argument("--batch", type=int, default=32)
    dp.add_argument("--res", type=int, default=224, help="input resolution of the CNN")
    dp.add_argument("--sources", default="gt,otsu,rl", help="comma list among gt,otsu,rl")
    dp.add_argument("--no_pretrained", action="store_true", help="(debug only) random weights")
    dp.set_defaults(fn=deep)
    c = sp.add_parser("classify")
    c.add_argument("--source", choices=["rl", "otsu", "gt"], default="rl")
    c.add_argument("--features", choices=["hand", "deep", "both"], default="both")
    c.add_argument("--meta", action="store_true", help="add radiologist descriptors (shape, margins, density)")
    c.set_defaults(fn=classify)
    args = ap.parse_args()
    args.fn(args)
