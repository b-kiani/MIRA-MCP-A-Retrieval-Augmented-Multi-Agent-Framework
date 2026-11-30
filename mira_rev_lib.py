"""MIRA-MCP revision experiments: data discovery, splits, caching, training, segmentation, Grad-CAM.
Written by the revision notebook; importable so DataLoader workers also run on Windows."""
import os, re, json, math, time, random, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd

NIH_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
              "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
KVASIR_GROUPS = {"kvasir_landmarks": "anatomical-landmarks", "kvasir_pathological": "pathological-findings",
                 "kvasir_quality": "quality-of-mucosal-views", "kvasir_therapeutic": "therapeutic-interventions"}
IMG_EXT = {".png", ".jpg", ".jpeg"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _hidden(name):
    return name.startswith("._") or name.startswith(".")


# ----------------------------------------------------------------------------- discovery
def scan_roots(data_root, max_depth=7, skip=()):
    """One walk over DATA_ROOT collecting markers for every dataset."""
    data_root = Path(data_root); skip = {str(Path(x).resolve()).lower() for x in skip}
    found = {"nih_csv": [], "mura_dirs": [], "kvasir_dirs": [], "brats_seg": [], "lits_seg": [], "lits_vol": []}
    base_depth = len(data_root.parts)
    for dirpath, dirnames, filenames in os.walk(data_root):
        p = Path(dirpath)
        depth = len(p.parts) - base_depth
        dirnames[:] = [d for d in dirnames if not _hidden(d) and str((p / d).resolve()).lower() not in skip]
        if depth >= max_depth:
            dirnames[:] = []
        names = set(dirnames)
        if "train" in names and "valid" in names:
            try:
                if any(d.startswith("XR_") for d in os.listdir(p / "train")):
                    found["mura_dirs"].append(p)
            except OSError:
                pass
        if p.name == "labeled-images":
            found["kvasir_dirs"].append(p)
        for f in filenames:
            if _hidden(f):
                continue
            fl = f.lower()
            if fl.startswith("data_entry_2017") and fl.endswith(".csv"):
                found["nih_csv"].append(p / f)
            elif fl.endswith(".nii") or fl.endswith(".nii.gz"):
                if re.search(r"[_-]seg\.nii(\.gz)?$", fl):
                    found["brats_seg"].append(p / f)
                elif re.match(r"segmentation-\d+\.nii(\.gz)?$", fl):
                    found["lits_seg"].append(p / f)
                elif re.match(r"volume-\d+\.nii(\.gz)?$", fl):
                    found["lits_vol"].append(p / f)
    return found


def pick_nih_csv(candidates):
    cands = [Path(c) for c in candidates]
    good = [c for c in cands if any((c.parent / d).is_dir() for d in os.listdir(c.parent) if d.lower().startswith("images"))]
    return (good or cands or [None])[0]


def discover_nih(csv_path):
    csv_path = Path(csv_path)
    meta = pd.read_csv(csv_path)
    files = {}
    for dirpath, _, filenames in os.walk(csv_path.parent):
        for f in filenames:
            if f.lower().endswith(".png") and not _hidden(f):
                files[f] = os.path.join(dirpath, f)
    meta = meta.rename(columns={"Image Index": "image_id", "Finding Labels": "finding_labels", "Patient ID": "patient_id"})
    meta["path"] = meta["image_id"].map(files)
    missing = int(meta["path"].isna().sum())
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    meta["patient_id"] = meta["image_id"].str.slice(0, 8)
    for lab in NIH_LABELS:
        meta[lab] = meta["finding_labels"].apply(lambda s: int(lab in str(s).split("|")))
    meta["label"] = np.where(meta["finding_labels"].astype(str) == "No Finding", "No Finding", "Finding")
    return meta[["image_id", "path", "patient_id", "finding_labels", "label"] + NIH_LABELS], missing


def discover_mura(mura_dir):
    rows = []
    mura_dir = Path(mura_dir)
    for split in ["train", "valid"]:
        for dirpath, _, filenames in os.walk(mura_dir / split):
            for f in filenames:
                if _hidden(f) or Path(f).suffix.lower() not in IMG_EXT:
                    continue
                parts = Path(dirpath).parts
                try:
                    i = parts.index(split)
                    body, patient, study = parts[i + 1], parts[i + 2], parts[i + 3]
                except (ValueError, IndexError):
                    continue
                rows.append({"path": os.path.join(dirpath, f), "official_split": split,
                             "body_part": body.replace("XR_", "").lower(), "patient_id": patient,
                             "study_id": f"{body}/{patient}/{study}",
                             "label": "abnormal" if study.endswith("positive") else "normal"})
    df = pd.DataFrame(rows)
    df["image_id"] = df["path"].apply(lambda p: hashlib.md5(str(p).encode()).hexdigest()[:16])
    return df


def discover_kvasir(kv_dir):
    out = {}
    kv_dir = Path(kv_dir)
    for task, group in KVASIR_GROUPS.items():
        rows = []
        for dirpath, dirnames, filenames in os.walk(kv_dir):
            if Path(dirpath).name != group:
                continue
            for cls in sorted(dirnames):
                if _hidden(cls):
                    continue
                for g, _, fs in os.walk(Path(dirpath) / cls):
                    for f in fs:
                        if not _hidden(f) and Path(f).suffix.lower() in IMG_EXT:
                            rows.append({"path": os.path.join(g, f), "label": cls})
        df = pd.DataFrame(rows)
        if len(df):
            df["image_id"] = df["path"].apply(lambda p: hashlib.md5(str(p).encode()).hexdigest()[:16])
        out[task] = df
    return out


BRATS_MODS = {"2021": ["_flair", "_t1", "_t1ce", "_t2"], "2023": ["-t2f", "-t1n", "-t1c", "-t2w"]}


def discover_brats(seg_files):
    cases = []
    for s in sorted(set(map(str, seg_files))):
        s = Path(s)
        name = s.name
        stem = re.sub(r"[_-]seg\.nii(\.gz)?$", "", name, flags=re.I)
        ext = ".nii.gz" if name.lower().endswith(".gz") else ".nii"
        for scheme, mods in BRATS_MODS.items():
            files = [s.parent / f"{stem}{m}{ext}" for m in mods]
            if all(f.exists() for f in files):
                cases.append({"case_id": stem, "seg": str(s), "modalities": [str(f) for f in files], "scheme": scheme})
                break
    return pd.DataFrame(cases)


def discover_lits(seg_files, vol_files):
    vols = {re.search(r"volume-(\d+)", Path(v).name).group(1): str(v) for v in vol_files}
    rows = []
    for s in sorted(set(map(str, seg_files))):
        n = re.search(r"segmentation-(\d+)", Path(s).name).group(1)
        if n in vols:
            rows.append({"case_id": f"lits_{int(n):03d}", "seg": s, "volume": vols[n]})
    return pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True) if rows else pd.DataFrame()


# ----------------------------------------------------------------------------- splits
def group_split(df, group_col, test_size, seed):
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a, b = next(gss.split(df, groups=df[group_col]))
    return df.iloc[a].copy(), df.iloc[b].copy()


def split_nih(df, seed):
    trainval, test = group_split(df, "patient_id", 0.15, seed)
    train, val = group_split(trainval, "patient_id", 0.1765, seed)
    df = df.copy(); df["split"] = "train"
    df.loc[val.index, "split"] = "val"; df.loc[test.index, "split"] = "test"
    return df


def split_mura(df, seed):
    df = df.copy(); df["split"] = "test"
    tr = df[df.official_split == "train"]
    train, val = group_split(tr, "patient_id", 0.15, seed)
    df.loc[train.index, "split"] = "train"; df.loc[val.index, "split"] = "val"
    return df


def split_stratified(df, seed):
    from sklearn.model_selection import train_test_split
    df = df.copy()
    trainval, test = train_test_split(df, test_size=0.15, random_state=seed, stratify=df["label"])
    vc = trainval["label"].value_counts()
    strat = trainval["label"] if vc.min() >= 2 else None
    train, val = train_test_split(trainval, test_size=0.1765, random_state=seed, stratify=strat)
    df["split"] = "train"; df.loc[val.index, "split"] = "val"; df.loc[test.index, "split"] = "test"
    return df


def split_cases(df, seed, val=0.15, test=0.15):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = max(1, int(round(test * len(df)))); n_val = max(1, int(round(val * len(df))))
    df = df.copy(); df["split"] = "train"
    df.iloc[idx[:n_test], df.columns.get_loc("split")] = "test"
    df.iloc[idx[n_test:n_test + n_val], df.columns.get_loc("split")] = "val"
    return df


def patient_overlap(df, group_col="patient_id"):
    s = {k: set(v[group_col]) for k, v in df.groupby("split")}
    return {f"{a}-{b}": len(s.get(a, set()) & s.get(b, set())) for a, b in [("train", "test"), ("train", "val"), ("val", "test")]}


# ----------------------------------------------------------------------------- image cache
def cache_one(args):
    src, dst, size = args
    from PIL import Image
    try:
        with Image.open(src) as im:
            w, h = im.size
            g = im.convert("L")
            small = g.resize((size, size))
            std = float(np.asarray(small, dtype=np.float32).std())
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                im.convert("RGB").resize((size, size), Image.BILINEAR).save(dst, quality=95)
        return (w, h, std, 1)
    except Exception:
        return (0, 0, 0.0, 0)


def build_cache(df, cache_dir, size=256, workers=4, tag="data"):
    """Resize every image once to size x size JPEG; record original size and grey-level SD for the Quality Agent."""
    cache_dir = Path(cache_dir); stats_file = cache_dir / f"{tag}_cache_index.csv"
    if stats_file.exists():
        idx = pd.read_csv(stats_file)
        if len(idx) == len(df) and set(idx["path"]) == set(df["path"]):
            return df.drop(columns=[c for c in ["cache_path", "orig_w", "orig_h", "gray_std", "readable"] if c in df.columns]).merge(idx, on="path", how="left")
    dsts = [str(cache_dir / tag / (hashlib.md5(str(p).encode()).hexdigest() + ".jpg")) for p in df["path"]]
    jobs = list(zip(df["path"].astype(str), dsts, [size] * len(df)))
    t0 = time.time()
    if workers and workers > 0:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(cache_one, jobs, chunksize=64))
    else:
        res = [cache_one(j) for j in jobs]
    idx = pd.DataFrame({"path": df["path"].astype(str).values, "cache_path": dsts,
                        "orig_w": [r[0] for r in res], "orig_h": [r[1] for r in res],
                        "gray_std": [r[2] for r in res], "readable": [r[3] for r in res]})
    idx.to_csv(stats_file, index=False)
    log(f"cached {tag}: {len(idx)} images, {int((idx.readable == 0).sum())} unreadable, {time.time() - t0:.0f}s")
    return df.drop(columns=[c for c in ["cache_path", "orig_w", "orig_h", "gray_std", "readable"] if c in df.columns]).merge(idx, on="path", how="left")


# ----------------------------------------------------------------------------- classification
def get_transforms(img_size, train):
    from torchvision import transforms as T
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return T.Compose([T.Resize((img_size, img_size)), T.RandomHorizontalFlip(0.5), T.RandomRotation(7), T.ToTensor(), norm])
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), norm])


try:
    from torch.utils.data import Dataset as _TorchDataset
except Exception:  # torch missing: discovery still works
    _TorchDataset = object


class ImageDS(_TorchDataset):
    def __init__(self, paths, targets, transform):
        self.paths = list(paths); self.targets = np.asarray(targets); self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        t = self.targets[i]
        y = torch.tensor(t, dtype=torch.float32) if t.ndim else torch.tensor(int(t), dtype=torch.long)
        return x, y


def build_model(name, n_out, pretrained=True):
    import torch.nn as nn
    from torchvision import models as M
    if name == "resnet18":
        m = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None); m.fc = nn.Linear(m.fc.in_features, n_out)
    elif name == "resnet50":
        m = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None); m.fc = nn.Linear(m.fc.in_features, n_out)
    elif name == "densenet121":
        m = M.densenet121(weights=M.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None); m.classifier = nn.Linear(m.classifier.in_features, n_out)
    elif name == "densenet169":
        m = M.densenet169(weights=M.DenseNet169_Weights.IMAGENET1K_V1 if pretrained else None); m.classifier = nn.Linear(m.classifier.in_features, n_out)
    elif name == "efficientnet_b0":
        m = M.efficientnet_b0(weights=M.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_out)
    else:
        raise ValueError(name)
    return m


def _amp(device):
    import torch
    use = device.startswith("cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use)
    ctx = lambda: torch.autocast(device_type="cuda" if use else "cpu", dtype=torch.float16, enabled=use)
    return scaler, ctx


def selection_metric(mode, y, logits):
    from sklearn.metrics import roc_auc_score, accuracy_score
    try:
        if mode == "multi":
            p = 1 / (1 + np.exp(-logits)); aucs = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
            return float(np.mean(aucs))
        p = _softmax(logits)
        if p.shape[1] == 2:
            return float(roc_auc_score(y, p[:, 1]))
        present = np.unique(y)
        if len(present) == p.shape[1]:
            return float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
        return float(accuracy_score(y, p.argmax(1)))
    except Exception:
        return float("nan")


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)


def predict_logits(model, loader, device, amp_ctx):
    import torch
    model.eval(); out, ys = [], []
    non_blocking = getattr(loader, "pin_memory", True)
    with torch.no_grad():
        for x, y in loader:
            with amp_ctx():
                z = model(x.to(device, non_blocking=non_blocking))
            out.append(z.float().cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(out), np.concatenate(ys)


def make_loader(ds, batch, shuffle, workers, device):
    from torch import version
    from torch.utils.data import DataLoader
    windows_hip = os.name == "nt" and version.hip is not None
    pin_memory = device.startswith("cuda") and not windows_hip
    kw = dict(batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=pin_memory)
    if workers > 0:
        kw["persistent_workers"] = True
    return DataLoader(ds, **kw)


def train_classifier(run_name, mode, classes, splits, cfg, out_dir, meta_cols=()):
    """mode: 'single' (binary or multi-class, softmax) or 'multi' (multi-label, sigmoid).
    splits: dict split -> DataFrame with columns cache_path (or path) and targets.
    Saves checkpoint, history and val/test predictions (logits + probabilities)."""
    import torch, torch.nn as nn
    out_dir = Path(out_dir); (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "histories").mkdir(exist_ok=True); (out_dir / "checkpoints").mkdir(exist_ok=True)
    pred_test = out_dir / "predictions" / f"{run_name}__test.csv"
    info_file = out_dir / "histories" / f"{run_name}__info.json"
    if cfg.get("resume", True) and pred_test.exists() and info_file.exists():
        log(f"[skip] {run_name} already finished"); return json.load(open(info_file))
    seed_everything(cfg["seed"])
    device = cfg["device"]; backbone = run_name.split("__")[1]

    def targets(df):
        if mode == "multi":
            return df[classes].values.astype(np.float32)
        return df["label"].map({c: i for i, c in enumerate(classes)}).values.astype(np.int64)

    col = "cache_path" if "cache_path" in splits["train"].columns else "path"
    tr_t, ev_t = get_transforms(cfg["img_size"], True), get_transforms(cfg["img_size"], False)
    dl = {s: make_loader(ImageDS(d[col], targets(d), tr_t if s == "train" else ev_t), cfg["batch"], s == "train", cfg["workers"], device)
          for s, d in splits.items()}
    model = build_model(backbone, len(classes), cfg["pretrained"]).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    crit = nn.BCEWithLogitsLoss() if mode == "multi" else nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    scaler, amp_ctx = _amp(device)
    best, best_ep, wait, hist, t0 = -1.0, 0, 0, [], time.time()
    ckpt = out_dir / "checkpoints" / f"{run_name}.pt"
    non_blocking = dl["train"].pin_memory
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train(); losses = []; te = time.time()
        for bi, (x, y) in enumerate(dl["train"]):
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)
            with amp_ctx():
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            losses.append(float(loss.detach()))
            if cfg.get("max_batches") and bi + 1 >= cfg["max_batches"]:
                break
        zv, yv = predict_logits(model, dl["val"], device, amp_ctx)
        vloss = float(crit(torch.tensor(zv), torch.tensor(yv)).item())
        vm = selection_metric(mode, yv, zv)
        sched.step(vm if not np.isnan(vm) else -vloss)
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_loss": vloss, "val_metric": vm,
                     "lr": opt.param_groups[0]["lr"], "epoch_s": round(time.time() - te, 1)})
        log(f"{run_name} ep{ep} train_loss={np.mean(losses):.4f} val_loss={vloss:.4f} val_metric={vm:.4f}")
        score = vm if not np.isnan(vm) else -vloss
        if score > best + 1e-4:
            best, best_ep, wait = score, ep, 0; torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= cfg["patience"]:
                log(f"{run_name}: early stop at epoch {ep}"); break
    pd.DataFrame(hist).to_csv(out_dir / "histories" / f"{run_name}__history.csv", index=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    for s in ["val", "test"]:
        z, y = predict_logits(model, dl[s], device, amp_ctx)
        d = splits[s].reset_index(drop=True)
        keep = ["image_id", "path"] + [c for c in meta_cols if c in d.columns]
        o = d[keep].copy()
        if mode == "multi":
            p = 1 / (1 + np.exp(-z))
            for j, c in enumerate(classes):
                o[f"true_{c}"] = d[c].values; o[f"logit_{c}"] = z[:, j]; o[f"prob_{c}"] = p[:, j]
        else:
            p = _softmax(z); o["y_true"] = d["label"].values; o["y_pred"] = [classes[k] for k in p.argmax(1)]
            for j, c in enumerate(classes):
                o[f"logit_{c}"] = z[:, j]; o[f"prob_{c}"] = p[:, j]
        o.to_csv(out_dir / "predictions" / f"{run_name}__{s}.csv", index=False)
    info = {"run": run_name, "mode": mode, "classes": classes, "n_params": n_params, "epochs_run": len(hist),
            "best_epoch": best_ep, "best_val_metric": best, "train_time_s": round(time.time() - t0, 1),
            "n": {s: int(len(d)) for s, d in splits.items()}, "lr": cfg["lr"], "wd": cfg["wd"], "batch": cfg["batch"],
            "max_epochs": cfg["max_epochs"], "patience": cfg["patience"], "pretrained": cfg["pretrained"], "img_size": cfg["img_size"]}
    json.dump(info, open(info_file, "w"), indent=1)
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return info


# ----------------------------------------------------------------------------- segmentation
def _load_nii(path):
    import nibabel as nib
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj), img.header.get_zooms()[:3]


def load_brats(row):
    vols = []
    for f in row["modalities"]:
        v, sp = _load_nii(f); v = v.astype(np.float32)
        m = v > 0
        v = (v - v[m].mean()) / (v[m].std() + 1e-6) if m.any() else v
        vols.append(np.where(m, v, 0).astype(np.float32))
    seg, _ = _load_nii(row["seg"])
    if row.get("scheme") == "2023":   # BraTS 2023/2024 naming: 1 NETC, 2 SNFH, 3 ET, 4 resection cavity (2024) -> WT = {1,2,3}
        wt = np.isin(seg, [1, 2, 3])
    else:                             # BraTS 2021 naming: 1 NCR, 2 ED, 4 ET -> WT = labels > 0
        wt = seg > 0
    return np.stack(vols, 0), wt.astype(np.uint8), tuple(float(s) for s in sp)


def load_lits(row, size=256):
    import cv2
    v, sp = _load_nii(row["volume"]); s, _ = _load_nii(row["seg"])
    v = np.clip(v.astype(np.float32), -200, 250); v = (v + 200) / 450.0
    H, W, D = v.shape
    vv = np.stack([cv2.resize(v[:, :, k], (size, size), interpolation=cv2.INTER_AREA) for k in range(D)], -1)
    ss = np.stack([cv2.resize((s[:, :, k] > 0).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) for k in range(D)], -1)
    sp = (float(sp[0]) * H / size, float(sp[1]) * W / size, float(sp[2]))
    return vv[None].astype(np.float32), ss.astype(np.uint8), sp


def choose_slices(seg, img, n_fg, n_bg, rng):
    fg = np.where(seg.reshape(-1, seg.shape[-1]).sum(0) > 0)[0]
    content = np.where(np.abs(img).reshape(-1, img.shape[-1]).std(0) > 1e-6)[0]
    bg = np.setdiff1d(content, fg)
    if len(fg) > n_fg:
        fg = fg[np.linspace(0, len(fg) - 1, n_fg).round().astype(int)]
    bg = rng.choice(bg, size=min(n_bg, len(bg)), replace=False) if len(bg) else bg
    return np.sort(fg), np.sort(bg)


def build_slice_store(cases, loader, out_prefix, n_fg, n_bg, seed):
    """Single pass: each volume is loaded once, its selected slices are written to temporary per-case files,
    which are then concatenated into on-disk memmaps X (N,C,H,W) float16 and Y (N,H,W) uint8."""
    rng = np.random.default_rng(seed); tmp = Path(f"{out_prefix}_tmp"); tmp.mkdir(parents=True, exist_ok=True)
    parts, n_fg_tot = [], 0
    for i, (_, r) in enumerate(cases.iterrows()):
        img, seg, _ = loader(r)
        fg, bg = choose_slices(seg, img, n_fg, n_bg, rng); sl = np.concatenate([fg, bg]).astype(int)
        if len(sl) == 0:
            continue
        xs = np.moveaxis(img[:, :, :, sl], -1, 0).astype(np.float16); ys = np.moveaxis(seg[:, :, sl], -1, 0).astype(np.uint8)
        np.save(tmp / f"x{i}.npy", xs); np.save(tmp / f"y{i}.npy", ys); parts.append(i); n_fg_tot += len(fg)
        del img, seg
    xs0 = np.load(tmp / f"x{parts[0]}.npy", mmap_mode="r")
    N = sum(len(np.load(tmp / f"y{i}.npy", mmap_mode="r")) for i in parts)
    X = np.lib.format.open_memmap(f"{out_prefix}_X.npy", mode="w+", dtype=np.float16, shape=(N,) + xs0.shape[1:])
    Y = np.lib.format.open_memmap(f"{out_prefix}_Y.npy", mode="w+", dtype=np.uint8, shape=(N,) + xs0.shape[2:])
    k = 0
    for i in parts:
        xs = np.load(tmp / f"x{i}.npy"); ys = np.load(tmp / f"y{i}.npy")
        X[k:k + len(ys)] = xs; Y[k:k + len(ys)] = ys; k += len(ys)
    X.flush(); Y.flush(); del X, Y, xs0
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return {"n_slices": int(N), "n_fg_slices": int(n_fg_tot), "n_cases": int(len(parts))}


class SliceDS(_TorchDataset):
    def __init__(self, prefix, augment):
        self.X = np.load(f"{prefix}_X.npy", mmap_mode="r"); self.Y = np.load(f"{prefix}_Y.npy", mmap_mode="r"); self.aug = augment

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, i):
        import torch
        x = np.array(self.X[i], dtype=np.float32); y = np.array(self.Y[i], dtype=np.float32)
        if self.aug and np.random.rand() < 0.5:
            x = x[:, :, ::-1].copy(); y = y[:, ::-1].copy()
        return torch.from_numpy(x), torch.from_numpy(y[None])


def unet(in_ch, base=32):
    import torch, torch.nn as nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                             nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class UNet2D(nn.Module):
        """4-level 2D U-Net: channels base, 2b, 4b, 8b, bottleneck 16b; transposed-conv upsampling; 1 output logit."""
        def __init__(self):
            super().__init__()
            ch = [base, base * 2, base * 4, base * 8, base * 16]
            self.enc = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
            self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(4))])
            self.head = nn.Conv2d(ch[0], 1, 1); self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x if i == 0 else self.pool(x)); skips.append(x)
            x = skips.pop()
            for up, dec in zip(self.up, self.dec):
                x = up(x); s = skips.pop()
                if x.shape[-2:] != s.shape[-2:]:
                    x = torch.nn.functional.interpolate(x, size=s.shape[-2:])
                x = dec(torch.cat([x, s], 1))
            return self.head(x)
    return UNet2D()


def seg_loss(logits, y):
    import torch
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits); inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    return 0.5 * bce + 0.5 * dice


def train_unet(name, in_ch, prefix_train, prefix_val, cfg, out_dir):
    import torch
    out_dir = Path(out_dir); (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True); (out_dir / "histories").mkdir(exist_ok=True)
    ckpt = out_dir / "checkpoints" / f"{name}.pt"; info_file = out_dir / "histories" / f"{name}__info.json"
    seed_everything(cfg["seed"]); device = cfg["device"]
    model = unet(in_ch, cfg["seg_base"]).to(device)
    if cfg.get("resume", True) and ckpt.exists() and info_file.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device)); log(f"[skip] {name} already trained")
        return model, json.load(open(info_file))
    dtr = make_loader(SliceDS(prefix_train, True), cfg["seg_batch"], True, cfg["workers"], device)
    dva = make_loader(SliceDS(prefix_val, False), cfg["seg_batch"], False, cfg["workers"], device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["seg_lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler, amp_ctx = _amp(device); best, best_ep, wait, hist, t0 = -1, 0, 0, [], time.time()
    for ep in range(1, cfg["seg_max_epochs"] + 1):
        model.train(); losses = []
        for bi, (x, y) in enumerate(dtr):
            x, y = x.to(device), y.to(device)
            with amp_ctx():
                loss = seg_loss(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); losses.append(float(loss.detach()))
            if cfg.get("max_batches") and bi + 1 >= cfg["max_batches"]:
                break
        model.eval(); inter = den = 0.0
        with torch.no_grad():
            for x, y in dva:
                with amp_ctx():
                    p = (torch.sigmoid(model(x.to(device))) > 0.5).float()
                y = y.to(device); inter += float((p * y).sum()); den += float(p.sum() + y.sum())
        vd = 2 * inter / den if den > 0 else 0.0
        sched.step(vd); hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_dice_pooled": vd, "lr": opt.param_groups[0]["lr"]})
        log(f"{name} ep{ep} loss={np.mean(losses):.4f} val_dice={vd:.4f}")
        if vd > best + 1e-4:
            best, best_ep, wait = vd, ep, 0; torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= cfg["seg_patience"]:
                break
    pd.DataFrame(hist).to_csv(out_dir / "histories" / f"{name}__history.csv", index=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    info = {"run": name, "in_ch": in_ch, "n_params": int(sum(p.numel() for p in model.parameters())), "epochs_run": len(hist),
            "best_epoch": best_ep, "best_val_dice_pooled": best, "train_time_s": round(time.time() - t0, 1),
            "lr": cfg["seg_lr"], "batch": cfg["seg_batch"], "base_channels": cfg["seg_base"]}
    json.dump(info, open(info_file, "w"), indent=1)
    return model, info


def predict_volume(model, img, device, batch=16):
    import torch
    model.eval(); C, H, W, D = img.shape; out = np.zeros((H, W, D), np.float32)
    with torch.no_grad():
        for s in range(0, D, batch):
            x = torch.from_numpy(np.ascontiguousarray(np.moveaxis(img[:, :, :, s:s + batch], -1, 0))).float().to(device)
            out[:, :, s:s + batch] = np.moveaxis(torch.sigmoid(model(x)).float().cpu().numpy()[:, 0], 0, -1)
    return out


def hd95(pred, gt, spacing):
    from scipy import ndimage as ndi
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    def surf(m):
        return m & ~ndi.binary_erosion(m)
    sp, sg = surf(pred.astype(bool)), surf(gt.astype(bool))
    dg = ndi.distance_transform_edt(~sg, sampling=spacing); dp = ndi.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dg[sp], dp[sg]])
    return float(np.percentile(d, 95))


def case_metrics(prob, gt, spacing, thr=0.5, compute_hd=True):
    pred = prob >= thr; g = gt.astype(bool)
    inter = float((pred & g).sum()); ps, gs = float(pred.sum()), float(g.sum())
    both_empty = ps == 0 and gs == 0
    dice = 1.0 if both_empty else 2 * inter / (ps + gs)
    iou = 1.0 if both_empty else inter / (ps + gs - inter)
    fg_sl = np.where(g.reshape(-1, g.shape[-1]).any(0))[0]; bg_sl = np.where(~g.reshape(-1, g.shape[-1]).any(0))[0]
    sl_d = []
    for s in fg_sl:
        a, b = pred[:, :, s], g[:, :, s]; sl_d.append(2 * (a & b).sum() / (a.sum() + b.sum()))
    fp_slices = int(sum(pred[:, :, s].any() for s in bg_sl))
    U = prob >= 0.05
    conf = float(np.maximum(prob[U], 1 - prob[U]).mean()) if U.any() else 1.0
    return {"dice_3d": dice, "iou_3d": iou, "hd95_mm": hd95(pred, g, spacing) if compute_hd else float("nan"),
            "gt_voxels": int(gs), "pred_voxels": int(ps), "n_fg_slices": int(len(fg_sl)), "n_bg_slices": int(len(bg_sl)),
            "mean_slice_dice_fg": float(np.mean(sl_d)) if sl_d else float("nan"),
            "bg_slices_with_fp": fp_slices, "confidence": conf}


def save_overlay(img2d, gt2d, pr2d, title, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=200)
    ax.imshow(img2d.T, cmap="gray", origin="lower")
    if gt2d.any():
        ax.contour(gt2d.T.astype(float), levels=[0.5], colors=["#1baf7a"], linewidths=1.2, origin="lower")
    if pr2d.any():
        ax.contour(pr2d.T.astype(float), levels=[0.5], colors=["#eb6834"], linewidths=1.2, origin="lower")
    ax.set_title(title, fontsize=7); ax.axis("off"); fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- Grad-CAM
def gradcam(model, x, target_layer, cls):
    import torch
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval(); model.zero_grad(); out = model(x); out[0, cls].backward()
    a, g = acts["a"][0], grads["g"][0]; w = g.mean((1, 2)); cam = torch.relu((w[:, None, None] * a).sum(0))
    cam = cam / (cam.max() + 1e-8); h1.remove(); h2.remove()
    return cam.detach().cpu().numpy(), torch.softmax(out, 1)[0].detach().cpu().numpy()


def env_info():
    import platform, sys
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ["torch", "torchvision", "numpy", "pandas", "sklearn", "scipy", "nibabel", "cv2", "PIL"]:
        try:
            m = __import__(mod); info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda; info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info
