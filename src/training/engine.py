"""Generic training engine: AMP, early stopping on validation MAE, resumable checkpoints, JSON logs."""
from __future__ import annotations
import json, time, os
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device(pref="auto"):
    if pref == "auto": pref = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(pref)


def env_info():
    d = dict(torch=torch.__version__, cuda=torch.cuda.is_available(), numpy=np.__version__)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0); d.update(gpu=p.name, vram_gb=round(p.total_memory / 1e9, 2))
    return d


@torch.no_grad()
def predict(model, forward_fn, tensors, bs=2048, device="cuda"):
    """forward_fn(model, batch_dict_on_device) -> tensor (B,) or (B,k). Returns numpy array."""
    model.eval(); n = len(next(iter(tensors.values()))); outs = []
    for i in range(0, n, bs):
        b = {k: v[i:i + bs].to(device, non_blocking=True).float() for k, v in tensors.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            o = forward_fn(model, b)
        outs.append(o.float().cpu().numpy() if torch.is_tensor(o) else o)
    return np.concatenate(outs)


def fit(model, forward_fn, loss_fn, train, val, y_train, y_val, out_dir, epochs=20, patience=5, lr=5e-4, bs=128,
        wd=0.0, device=None, seed=0, resume=True, log=print, extra_val_metric=None, val_fn=None):
    """train/val: dict name->CPU tensor (same first dim). y_*: float tensors. loss_fn(out, y, batch)->scalar.
    Selection criterion: validation MAE of the first output column (bpm) on held-out VALIDATION PARTICIPANTS.
    Writes: last.pt (resume), best.pt, history.json."""
    device = device or get_device(); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed); model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    hist, start, best, bad = [], 0, float("inf"), 0
    if resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        hist, start, best, bad = ck["hist"], ck["epoch"] + 1, ck["best"], ck["bad"]; log(f"resumed at epoch {start}")
    n = len(y_train); g = torch.Generator().manual_seed(seed)
    # keep data on the GPU when it fits (<3 GB): removes host->device copies, 3-5x faster for these small models
    if device.type == "cuda" and sum(v.numel() * v.element_size() for v in train.values()) < 3e9:
        train = {k: v.to(device) for k, v in train.items()}; y_train = y_train.to(device)
    t_start = time.time()
    for ep in range(start, epochs):
        if bad >= patience: break
        model.train(); perm = torch.randperm(n, generator=g); tot, nb = 0.0, 0; t0 = time.time()
        for i in range(0, n - bs + 1, bs):
            ix = perm[i:i + bs].to(y_train.device)
            b = {k: v[ix].to(device, non_blocking=True).float() for k, v in train.items()}; y = y_train[ix].to(device).float()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                o = forward_fn(model, b)
            loss = loss_fn(o.float() if torch.is_tensor(o) else o, y, b)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); tot += loss.item(); nb += 1
        pv = predict(model, val_fn or forward_fn, val, device=device); pv = pv if pv.ndim == 1 else pv[:, 0]
        vmae = float(np.mean(np.abs(pv - y_val.numpy()))); rec = dict(epoch=ep, train_loss=tot / max(nb, 1), val_mae=vmae,
                                                                     sec=time.time() - t0)
        hist.append(rec); log(json.dumps(rec))
        if vmae < best: best, bad = vmae, 0; torch.save(model.state_dict(), out / "best.pt")
        else: bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), hist=hist, epoch=ep,
                        best=best, bad=bad), out / "last.pt")
        json.dump(hist, open(out / "history.json", "w"), indent=1)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    info = dict(best_val_mae=best, epochs_run=len(hist), train_seconds=sum(h["sec"] for h in hist),
                peak_gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0), env=env_info())
    json.dump(info, open(out / "train_info.json", "w"), indent=1)
    return model, hist, info
