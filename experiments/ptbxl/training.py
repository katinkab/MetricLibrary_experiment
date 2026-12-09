"""Training based on benchmark in Strodthoff et al. 2021"""
from __future__ import annotations
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from data_loader import DIAGNOSTIC_SUPERCLASSES
from model import ResNet1D

WINDOW_SIZE = 1250  
TTA_STRIDE = 625    

class PTBXLTorchDataset(Dataset):

    def __init__(self, signals: np.ndarray, labels: np.ndarray, mean: torch.Tensor, std: torch.Tensor, seed: int = 0):
        self.signals = torch.from_numpy(signals).float()  
        self.labels = torch.from_numpy(labels).float()  
        self.mean = mean  
        self.std = std
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sig = self.signals[idx] 
        max_start = sig.shape[0] - WINDOW_SIZE
        start = int(self.rng.integers(0, max_start + 1))
        window = sig[start:start + WINDOW_SIZE].permute(1, 0) 
        window = (window - self.mean.squeeze(0)) / self.std.squeeze(0)
        return window, self.labels[idx]

def compute_normalization_stats(signals: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(signals).float().permute(0, 2, 1)  
    mean = x.mean(dim=(0, 2), keepdim=True)
    std = x.std(dim=(0, 2), keepdim=True) + 1e-8
    return mean, std

def evaluate_with_tta(model, test_split, mean, std, device, batch_size: int = 128, subgroups: dict | None = None) -> dict:
    model.eval()
    signals = torch.from_numpy(test_split.signals).float()  
    labels = test_split.labels 
    n, total_len, _ = signals.shape
    n_classes = labels.shape[1]

    starts = list(range(0, total_len - WINDOW_SIZE + 1, TTA_STRIDE))
    if not starts or starts[-1] != total_len - WINDOW_SIZE:
        starts.append(total_len - WINDOW_SIZE)

    max_probs = np.full((n, n_classes), -np.inf, dtype=np.float64)
    mean_cpu, std_cpu = mean.cpu(), std.cpu()

    with torch.no_grad():
        for start in starts:
            window = signals[:, start:start + WINDOW_SIZE, :].permute(0, 2, 1)  
            window = (window - mean_cpu) / std_cpu
            for i in range(0, n, batch_size):
                batch = window[i:i + batch_size].to(device)
                logits = model(batch)
                probs = torch.sigmoid(logits).cpu().numpy()
                max_probs[i:i + batch_size] = np.maximum(max_probs[i:i + batch_size], probs)

    result = score_predictions(labels, max_probs)
    if subgroups:
        result["subgroups"] = {
            name: {**score_predictions(labels[mask], max_probs[mask]), "n": int(mask.sum())}
            for name, mask in subgroups.items()
        }
    return result


def score_predictions(labels: np.ndarray, probs: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score

    per_class_auc = {}
    for c, name in enumerate(DIAGNOSTIC_SUPERCLASSES):
        if len(np.unique(labels[:, c])) < 2:
            per_class_auc[name] = float("nan") 
            continue
        per_class_auc[name] = float(roc_auc_score(labels[:, c], probs[:, c]))

    valid_aucs = [v for v in per_class_auc.values() if v == v]  # drop NaN
    macro_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")

    preds_binary = (probs > 0.5).astype(np.float32)
    exact_match_acc = float((preds_binary == labels).all(axis=1).mean()) if len(labels) else float("nan")

    return {"macro_auc": macro_auc, "per_class_auc": per_class_auc, "exact_match_accuracy": exact_match_acc}


def train_and_eval(train_split, test_split, epochs, device, seed, subgroups: dict | None = None):
    torch.manual_seed(seed)
    mean, std = compute_normalization_stats(train_split.signals)
    train_ds = PTBXLTorchDataset(train_split.signals, train_split.labels, mean, std, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)  

    model = ResNet1D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)  
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=epochs, steps_per_epoch=len(train_loader)
    )
    criterion = nn.BCEWithLogitsLoss()  

    model.train()
    for epoch in range(epochs):
        t_epoch = time.time()
        running_loss, correct_labels, total_labels = 0.0, 0, 0
        for signals, labels in train_loader:
            signals, labels = signals.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(signals)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()  
            running_loss += loss.item() * signals.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct_labels += (preds == labels).sum().item()
            total_labels += labels.numel()
        epoch_msg = (
            f"    epoch {epoch + 1}/{epochs} done ({time.time() - t_epoch:.1f}s) "
            f"train_loss={running_loss / len(train_ds):.4f} "
            f"train_per_label_acc={correct_labels / total_labels:.4f}"
        )
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            eval_now = evaluate_with_tta(model, test_split, mean, std, device)
            epoch_msg += f" | test_macro_auc={eval_now['macro_auc']:.4f}"
            model.train() 
        print(epoch_msg, flush=True)

    return evaluate_with_tta(model, test_split, mean, std, device, subgroups=subgroups)
