from __future__ import annotations

import copy, gc, json, math, multiprocessing as mp, random, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_CSV_PATHS = {
    "x8": SCRIPT_DIR / "../datasets/horizontal/classify/v5/metadata/v5_x8.csv",
}
DATASET_ORDER = ["x8"]
SPLIT_BASE_DATASET = "x1"
DATASET_ROOT = SCRIPT_DIR.parent
OUTPUT_ROOT = SCRIPT_DIR / "../models/horizontal/classify/v5_dataset_comparison_bs64"
PRETRAINED_YOLO_MODEL = "yolo11n-cls.pt"
IMAGE_COLUMN, LABEL_COLUMN, GROUP_COLUMN = "panel_image", "final_label", "source_image"
FEATURE_COLUMNS = ["center_x", "center_y"]
LABELS = ["normal", "cluster_disconnection", "hotspot"]
LABEL_TO_ID = {v: i for i, v in enumerate(LABELS)}
ID_TO_LABEL = {i: v for v, i in LABEL_TO_ID.items()}
NORMAL_LABEL = "normal"
ANOMALY_LABELS = {"cluster_disconnection", "hotspot"}
EVALUATION_EPOCHS = [5, 10, 25, 50, 100, 200, 300]
MAX_EPOCHS = max(EVALUATION_EPOCHS)
PARTIAL_LAST_N_LIST = [3, 4]
SKIP_COMPLETED_RUNS = True
RESUME_INTERRUPTED_RUNS = True
RESUME_SAVE_INTERVAL = 5
NORMAL_TO_ANOMALY_RATIO = 4
IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS = 224, 64, 8
VALIDATION_RATIO, RANDOM_SEED = 0.20, 42
HEAD_LEARNING_RATE, CNN_LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-5, 1e-4
SCHEDULER_PATIENCE, SCHEDULER_FACTOR, MIN_LEARNING_RATE = 5, 0.5, 1e-7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
NON_BLOCKING = torch.cuda.is_available()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# main()で設定する共有データ
DATASET_SPLITS = {}
SCALER_INFO = {}
TOTAL_YOLO_BLOCKS = 0


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_path(value):
    p = Path(str(value)); return str((p if p.is_absolute() else DATASET_ROOT / p).resolve())


def load_dataset(path):
    if not path.is_file(): raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    missing = {IMAGE_COLUMN, LABEL_COLUMN, GROUP_COLUMN, *FEATURE_COLUMNS} - set(df.columns)
    if missing: raise KeyError(f"{path}: missing={sorted(missing)}")
    for c in [IMAGE_COLUMN, LABEL_COLUMN, GROUP_COLUMN]:
        df[c] = df[c].where(df[c].notna(), "").astype(str).str.strip()
    df = df[df[LABEL_COLUMN].isin(LABELS) & df[GROUP_COLUMN].ne("") & df[IMAGE_COLUMN].ne("")].copy()
    df["_resolved_image"] = df[IMAGE_COLUMN].map(resolve_path)
    exists = df["_resolved_image"].map(lambda x: Path(x).is_file())
    if (~exists).any(): print(f"[WARNING] {path.name}: image missing={(~exists).sum():,}")
    df = df[exists].copy()
    for c in FEATURE_COLUMNS: df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df[FEATURE_COLUMNS].isna().any(axis=1)
    if bad.any(): print(f"[WARNING] {path.name}: feature missing={bad.sum():,}")
    return df[~bad].reset_index(drop=True)


def group_split(df):
    ratio = df[LABEL_COLUMN].value_counts(normalize=True).reindex(LABELS, fill_value=0)
    best = None
    for trial in range(500):
        s = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_RATIO, random_state=RANDOM_SEED + trial)
        ti, vi = next(s.split(df, groups=df[GROUP_COLUMN])); tr, va = df.iloc[ti], df.iloc[vi]
        tc = tr[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0)
        vc = va[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0)
        score = int(tc.eq(0).sum() + vc.eq(0).sum()) * 1000 + float(abs(vc / len(va) - ratio).sum())
        if best is None or score < best[0]: best = score, ti, vi
    return df.iloc[best[1]].copy().reset_index(drop=True), df.iloc[best[2]].copy().reset_index(drop=True)


normalize = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
plain_transform = transforms.Compose([transforms.ToTensor(), normalize])
train_transform = transforms.Compose([transforms.ColorJitter(brightness=.05, contrast=.05), transforms.ToTensor(), normalize])


class PanelDataset(Dataset):
    def __init__(self, df, transform): self.df, self.transform = df.reset_index(drop=True).copy(), transform
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]; p = Path(r["_resolved_image"]); im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None: raise RuntimeError(p)
        h, w = im.shape[:2]; inter = cv2.INTER_AREA if max(h, w) > IMAGE_SIZE else cv2.INTER_LINEAR
        im = Image.fromarray(cv2.cvtColor(cv2.resize(im, (IMAGE_SIZE, IMAGE_SIZE), interpolation=inter), cv2.COLOR_BGR2RGB))
        return self.transform(im), torch.tensor(r[FEATURE_COLUMNS].to_numpy(np.float32)), torch.tensor(LABEL_TO_ID[r[LABEL_COLUMN]]), str(p)


class RatioSampler(Sampler[int]):
    def __init__(self, labels):
        labels = np.asarray(labels); self.normal = np.flatnonzero(labels == NORMAL_LABEL); self.anomaly = np.flatnonzero(np.isin(labels, list(ANOMALY_LABELS))); self.epoch = 0
        self.n_normal = len(self.anomaly) * NORMAL_TO_ANOMALY_RATIO
        if not len(self.normal) or not len(self.anomaly): raise ValueError("normal/anomaly missing")
    def set_epoch(self, e): self.epoch = e
    def __len__(self): return len(self.anomaly) + self.n_normal
    def __iter__(self):
        rng = np.random.default_rng(RANDOM_SEED + self.epoch)
        normal = rng.choice(self.normal, self.n_normal, replace=self.n_normal > len(self.normal))
        idx = np.concatenate([self.anomaly, normal]); rng.shuffle(idx); return iter(idx.tolist())


def find_last_linear(m):
    xs = [(n, x) for n, x in m.named_modules() if isinstance(x, nn.Linear)]
    if not xs: raise RuntimeError("Linear missing")
    return xs[-1]


class YOLOFeatureExtractor(nn.Module):
    def __init__(self, last_n):
        super().__init__(); self.image_model = YOLO(PRETRAINED_YOLO_MODEL).model
        _, self.target_linear = find_last_linear(self.image_model); self.feature_dim = self.target_linear.in_features; self.captured = None
        self.target_linear.register_forward_pre_hook(self._hook)
        for p in self.image_model.parameters(): p.requires_grad = False
        blocks = list(self.image_model.model); self.total_blocks = len(blocks)
        if not 1 <= last_n <= len(blocks): raise ValueError(last_n)
        self.trainable_blocks = blocks[-last_n:]
        for b in self.trainable_blocks:
            for p in b.parameters(): p.requires_grad = True
        for p in self.target_linear.parameters(): p.requires_grad = False
    def _hook(self, _m, inputs):
        x = inputs[0]; self.captured = torch.flatten(x, 1) if x.ndim > 2 else x
    def train(self, mode=True):
        super().train(mode); self.image_model.eval()
        if mode:
            for b in self.trainable_blocks: b.train()
            self.target_linear.eval()
        return self
    def forward(self, x):
        self.captured = None; self.image_model(x)
        if self.captured is None: raise RuntimeError("hook failed")
        return self.captured


class FusionHead(nn.Module):
    def __init__(self, image_dim):
        super().__init__(); self.meta = nn.Sequential(nn.Linear(3, 32), nn.LayerNorm(32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 32), nn.ReLU()); self.cls = nn.Sequential(nn.Linear(image_dim + 32, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 3))
    def forward(self, x, m): return self.cls(torch.cat([x, self.meta(m)], 1))


class FullModel(nn.Module):
    def __init__(self, e, h): super().__init__(); self.e, self.h = e, h
    def forward(self, x, m): return self.h(self.e(x), m)


def metrics(y, p): return {"macro_f1": f1_score(y, p, average="macro", zero_division=0), "balanced_accuracy": balanced_accuracy_score(y, p)}


def condition(last_n): return f"last{last_n}"
def run_name(dataset, last_n): return f"{dataset}_{condition(last_n)}_maxepochs{MAX_EPOCHS}_ratio1to{NORMAL_TO_ANOMALY_RATIO}"


def existing_result(dataset, last_n, budget, out):
    candidates = [out / f"epochs{budget}/metrics.json", OUTPUT_ROOT / dataset / f"{dataset}_partial_last{last_n}_epochs{budget}_ratio1to{NORMAL_TO_ANOMALY_RATIO}/metrics.json"]
    for p in candidates:
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8")); d.setdefault("dataset_name", dataset); d.setdefault("cnn_condition", condition(last_n)); d.setdefault("requested_epochs", budget); return d


def run_experiment(dataset, last_n):
    train_df, val_df = DATASET_SPLITS[dataset]["train"], DATASET_SPLITS[dataset]["val"]
    name = run_name(dataset, last_n); out = OUTPUT_ROOT / dataset / name; out.mkdir(parents=True, exist_ok=True)
    results = {e: existing_result(dataset, last_n, e, out) for e in EVALUATION_EPOCHS}; results = {k: v for k, v in results.items() if v}
    if SKIP_COMPLETED_RUNS and len(results) == len(EVALUATION_EPOCHS): print("SKIP ALL:", name); return [results[e] for e in EVALUATION_EPOCHS]
    seed_everything(RANDOM_SEED); sampler = RatioSampler(train_df[LABEL_COLUMN].to_numpy())
    extractor = YOLOFeatureExtractor(last_n).to(DEVICE); head = FusionHead(extractor.feature_dim).to(DEVICE); model = FullModel(extractor, head).to(DEVICE)
    optimizer = torch.optim.AdamW([{"params": [p for p in extractor.parameters() if p.requires_grad], "lr": CNN_LEARNING_RATE}, {"params": head.parameters(), "lr": HEAD_LEARNING_RATE}], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE, min_lr=MIN_LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    options = {"num_workers": NUM_WORKERS, "pin_memory": torch.cuda.is_available()}
    if NUM_WORKERS > 0: options.update({"persistent_workers": True, "prefetch_factor": 2})
    train_loader = DataLoader(PanelDataset(train_df, train_transform), batch_size=BATCH_SIZE, sampler=sampler, **options)
    val_loader = DataLoader(PanelDataset(val_df, plain_transform), batch_size=BATCH_SIZE, shuffle=False, **options)
    criterion = nn.CrossEntropyLoss()

    @torch.inference_mode()
    def evaluate():
        model.eval(); loss_sum = 0.; yt, yp, probs = [], [], []
        for x, m, y, _ in val_loader:
            x, m, y = x.to(DEVICE, non_blocking=NON_BLOCKING), m.to(DEVICE, non_blocking=NON_BLOCKING), y.to(DEVICE, non_blocking=NON_BLOCKING)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP): z = model(x, m); loss = criterion(z, y)
            loss_sum += loss.item() * len(y); yt += y.cpu().tolist(); yp += z.argmax(1).cpu().tolist(); probs += torch.softmax(z, 1).float().cpu().tolist()
        q = metrics(yt, yp); q["loss"] = loss_sum / len(yt); return q, np.array(yt), np.array(yp), np.array(probs)

    history, best_score, best_state, best_epoch, start_epoch, elapsed_before = [], -math.inf, None, None, 0, 0.
    resume = out / "resume_latest.pt"
    if RESUME_INTERRUPTED_RUNS and resume.is_file():
        c = torch.load(resume, map_location=DEVICE, weights_only=False)
        compatible = c.get("batch_size") == BATCH_SIZE and c.get("num_workers") == NUM_WORKERS and c.get("max_epochs") == MAX_EPOCHS
        if compatible:
            model.load_state_dict(c["model"]); optimizer.load_state_dict(c["optimizer"]); scheduler.load_state_dict(c["scheduler"]); scaler.load_state_dict(c["amp"])
            history, best_score, best_state, best_epoch, start_epoch, elapsed_before = c["history"], c["best_score"], c["best_state"], c["best_epoch"], c["epoch"], c.get("elapsed", 0.)
            print(f"RESUME: {name} epoch {start_epoch}")
        else: print("IGNORE incompatible resume:", resume)
    started = time.time()

    def save_resume(epoch):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "amp": scaler.state_dict(), "history": history, "best_score": best_score, "best_state": best_state, "best_epoch": best_epoch, "epoch": epoch, "elapsed": elapsed_before + time.time() - started, "batch_size": BATCH_SIZE, "num_workers": NUM_WORKERS, "max_epochs": MAX_EPOCHS}, resume)

    def save_budget(budget):
        d = out / f"epochs{budget}"; d.mkdir(parents=True, exist_ok=True); current = copy.deepcopy(model.state_dict()); model.load_state_dict(best_state)
        q, yt, yp, pr = evaluate(); report = classification_report(yt, yp, labels=range(3), target_names=LABELS, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(d / "classification_report.csv", encoding="utf-8-sig")
        pred = val_df.copy(); pred["validation_true_label"] = [ID_TO_LABEL[int(v)] for v in yt]; pred["validation_predicted_label"] = [ID_TO_LABEL[int(v)] for v in yp]
        for i, label in ID_TO_LABEL.items(): pred[f"validation_prob_{label}"] = pr[:, i]
        pred.drop(columns=["_resolved_image"], errors="ignore").to_csv(d / "validation_predictions.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(history).to_csv(d / "history.csv", index=False, encoding="utf-8-sig")
        torch.save({"model_state_dict": best_state, "best_epoch": best_epoch, "best_val_macro_f1": best_score, "scaler": SCALER_INFO}, d / "best.pt")
        pc = {f"{label}_{key.replace('-score','')}": report[label][key] for label in LABELS for key in ["precision", "recall", "f1-score"]}
        summary = {"dataset_name": dataset, "cnn_condition": condition(last_n), "requested_epochs": budget, "trained_epochs": budget, "best_epoch": best_epoch, "best_val_macro_f1": best_score, "final_val_macro_f1": q["macro_f1"], "final_val_balanced_accuracy": q["balanced_accuracy"], "final_val_loss": q["loss"], "samples_per_epoch": len(sampler), "steps_per_epoch": math.ceil(len(sampler) / BATCH_SIZE), "total_optimizer_steps": math.ceil(len(sampler) / BATCH_SIZE) * budget, "elapsed_minutes": (elapsed_before + time.time() - started) / 60, "run_name": name, **pc}
        (d / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"); model.load_state_dict(current); return summary

    for epoch in range(start_epoch, MAX_EPOCHS):
        epoch_started = time.time(); sampler.set_epoch(epoch); model.train(); loss_sum = 0.; yt, yp = [], []
        for bi, (x, m, y, _) in enumerate(train_loader, 1):
            if bi == 1 or bi % 50 == 0 or bi == len(train_loader): print(f"  {name}: batch {bi}/{len(train_loader)}", flush=True)
            x, m, y = x.to(DEVICE, non_blocking=NON_BLOCKING), m.to(DEVICE, non_blocking=NON_BLOCKING), y.to(DEVICE, non_blocking=NON_BLOCKING); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP): z = model(x, m); loss = criterion(z, y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); loss_sum += loss.item() * len(y); yt += y.cpu().tolist(); yp += z.argmax(1).detach().cpu().tolist()
        tm = metrics(yt, yp); vm, _, _, _ = evaluate(); scheduler.step(vm["macro_f1"]); current_epoch = epoch + 1; seconds = time.time() - epoch_started
        history.append({"epoch": current_epoch, "train_loss": loss_sum / len(yt), "train_macro_f1": tm["macro_f1"], "val_loss": vm["loss"], "val_macro_f1": vm["macro_f1"], "val_balanced_accuracy": vm["balanced_accuracy"], "epoch_seconds": seconds})
        print(f"{name} {current_epoch:03d}/{MAX_EPOCHS} F1={vm['macro_f1']:.4f} BA={vm['balanced_accuracy']:.4f} time={seconds:.1f}s", flush=True)
        if vm["macro_f1"] > best_score + 1e-6: best_score, best_epoch, best_state = vm["macro_f1"], current_epoch, copy.deepcopy(model.state_dict())
        if current_epoch % RESUME_SAVE_INTERVAL == 0: save_resume(current_epoch)
        if current_epoch in EVALUATION_EPOCHS:
            if not (SKIP_COMPLETED_RUNS and current_epoch in results): results[current_epoch] = save_budget(current_epoch)
            save_resume(current_epoch)
    if all(e in results for e in EVALUATION_EPOCHS): resume.unlink(missing_ok=True)
    del model, extractor, head, train_loader, val_loader; gc.collect(); torch.cuda.empty_cache()
    return [results[e] for e in EVALUATION_EPOCHS]


def main():
    global DATASET_SPLITS, SCALER_INFO, TOTAL_YOLO_BLOCKS
    print("PyTorch:", torch.__version__, "DEVICE:", DEVICE, "AMP:", USE_AMP, "workers:", NUM_WORKERS, "batch:", BATCH_SIZE)
    if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
    seed_everything(RANDOM_SEED)
    frames = {name: load_dataset(path) for name, path in DATASET_CSV_PATHS.items()}
    for name, df in frames.items(): print(name, len(df), df[LABEL_COLUMN].value_counts().to_dict())
    base_train, shared_val = group_split(frames[SPLIT_BASE_DATASET]); train_groups = set(base_train[GROUP_COLUMN]); val_groups = set(shared_val[GROUP_COLUMN]); assert train_groups.isdisjoint(val_groups)
    scaler = StandardScaler().fit(base_train[FEATURE_COLUMNS].to_numpy(np.float32)); SCALER_INFO = {"feature_columns": FEATURE_COLUMNS, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    for name, df in frames.items():
        tr = df[df[GROUP_COLUMN].isin(train_groups)].copy().reset_index(drop=True); va = shared_val.copy().reset_index(drop=True)
        tr.loc[:, FEATURE_COLUMNS] = scaler.transform(tr[FEATURE_COLUMNS].to_numpy(np.float32)); va.loc[:, FEATURE_COLUMNS] = scaler.transform(va[FEATURE_COLUMNS].to_numpy(np.float32)); DATASET_SPLITS[name] = {"train": tr, "val": va}
    probe = YOLOFeatureExtractor(1); TOTAL_YOLO_BLOCKS = probe.total_blocks; del probe
    specs = [(d, n) for d in DATASET_ORDER for n in PARTIAL_LAST_N_LIST]; results = []
    print("training runs:", len(specs), flush=True)
    for i, (dataset, last_n) in enumerate(specs, 1):
        print(f"\n{'='*80}\nRUN {i}/{len(specs)} dataset={dataset} last{last_n}\n{'='*80}", flush=True)
        results.extend(run_experiment(dataset, last_n))
        summary = pd.DataFrame(results).drop_duplicates(["dataset_name", "cnn_condition", "requested_epochs"], keep="last")
        summary.to_csv(OUTPUT_ROOT / "comparison_summary_in_progress.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(results).drop_duplicates(["dataset_name", "cnn_condition", "requested_epochs"], keep="last").to_csv(OUTPUT_ROOT / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    print("ALL COMPLETE", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
