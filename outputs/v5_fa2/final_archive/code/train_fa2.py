# -*- coding: utf-8 -*-
"""
scripts/v5/train_fa2.py

V5_FA2_LNRF_seed42 正式训练入口（单变量架构对照：A′ → A′ + LNRF）。

与 A′ 唯一差别：LogMel 之后、input_proj 之前插入 LNRF（58 参数）。
其余全部与 scripts/v5/train_raw_pipeline.py 一致：原始 OGG 解码、固定头部 5 秒、SpecAugment、
Focal(0.25,2)、AdamW(5e-4, 1e-4)、Cosine T_max=30、bs32、30ep、seed42、按 val Macro-F1(182) 选模。

附加：
  * 共同随机数（CRN）对齐 —— 构造后把 CPU RNG 恢复为 A′ 构造后的状态
  * 每 epoch LNRF 诊断（beta / ‖WV‖_F / ‖βR‖‖X‖ 分位 / local,out 权重范数）
  * step0/step1 梯度探针（fork_rng + 深拷贝，不扰动训练随机流）
  * NaN/Inf 立即停止并保留现场

用法：
  python scripts\\v5\\train_fa2.py --dry-run
  python scripts\\v5\\train_fa2.py
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from mambabird.trainer.base_trainer import FocalLoss
from mambabird.v5.trainer_auc import V5TrainerAUC

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

SPECAUG = {"enabled": True, "time_masks": 2, "time_width": 20,
           "freq_masks": 2, "freq_width": 16, "fill": "mean"}
EXP_NAME = "V5_FA2_LNRF_seed42"
FA2 = {"channels": 8, "kernel": 5, "beta_init": 1.0, "norm": "fixed", "pad_mode": "replicate"}


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_list(names) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def wv_frobenius(model) -> float:
    """‖WV‖_F（按真实通道映射计算）。

    LNRF 在 mel 位置 m 产生 Σ_c v_c φ_c(m)，input_proj 再映射到 128 维特征：
        feature_f = Σ_m W[f,m] · Σ_c v_c φ_c(m)
    故 "φ → feature" 线性算子的张量为 T[f,c,m] = W[f,m]·v_c，‖T‖_F = ‖W‖_F · ‖v‖_2。
    （不能写成 W @ v —— 维度与语义都不对。）
    """
    W = model.backbone.input_proj.weight.detach().float()   # (feature=128, mel=128)
    v = model.lnrf.out.weight.detach().float().view(-1)     # (C,)
    return float(W.norm() * v.norm())


class FA2Trainer(V5TrainerAUC):
    """只追加诊断；训练主循环完全沿用父类（与 A′ 语义一致）。"""

    def __init__(self, *args, probe_waves=None, diag_path: Path = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_waves = probe_waves
        self.diag_path = diag_path
        self.diag = []

    def _lnrf_diagnostics(self, epoch: int) -> dict:
        ln = getattr(self.model, "lnrf", None)
        if ln is None or self.probe_waves is None:
            return {}
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            feats = self.model.frontend(self.probe_waves.to(self.device))
            br = ln.branch_output(feats)
            ratio = br.flatten(1).norm(dim=1) / (feats.flatten(1).norm(dim=1) + 1e-12)
        self.model.train(was_training)
        r = ratio.detach().cpu().numpy()
        return {"epoch": epoch,
                "beta": float(ln.beta.detach()),
                "wv_frobenius": wv_frobenius(self.model),
                "branch_ratio_mean": float(np.mean(r)),
                "branch_ratio_median": float(np.median(r)),
                "branch_ratio_p95": float(np.percentile(r, 95)),
                "local_weight_norm": float(ln.local.weight.detach().norm()),
                "local_bias_norm": float(ln.local.bias.detach().norm()),
                "out_weight_norm": float(ln.out.weight.detach().norm()),
                "out_bias": float(ln.out.bias.detach())}

    def train_one_epoch(self, epoch: int):
        out = super().train_one_epoch(epoch)
        if not np.isfinite(out.get("train_loss", 0.0)):
            self._emergency(epoch, "train_loss 非有限")
        d = self._lnrf_diagnostics(epoch)
        if d:
            self.diag.append(d)
            with open(self.diag_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.diag[0].keys()))
                w.writeheader(); w.writerows(self.diag)
        return out

    def evaluate(self, loader, collect: bool = False):
        r = super().evaluate(loader, collect=collect)
        if not np.isfinite(r.get("loss", 0.0)):
            self._emergency(int(getattr(self, "best_epoch", -1)), "val_loss 非有限")
        return r

    def _emergency(self, epoch: int, why: str) -> None:
        p = self.exp_dir / f"EMERGENCY_epoch{epoch}.json"
        p.write_text(json.dumps({"reason": why, "epoch": epoch}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        try:
            self.save_checkpoint(f"emergency_epoch{epoch}.pt", epoch, {"note": why})
        except Exception:
            pass
        raise SystemExit(f"[STOP] {why} @ epoch {epoch}；现场已保存到 {p}")


def grad_probe(model, xb, yb, device, lr, wd, log) -> dict:
    """在 fork_rng 内用深拷贝跑 2 步，记录梯度与参数变化；不扰动训练随机流。"""
    names = ["lnrf.out.weight", "lnrf.out.bias", "lnrf.beta", "lnrf.local.weight", "lnrf.local.bias"]
    rec = {"loss": "Focal(alpha=0.25,gamma=2)", "lr": lr, "weight_decay": wd, "steps": []}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1234)
        mc = copy.deepcopy(model).to(device).train()
        opt = torch.optim.AdamW(mc.parameters(), lr=lr, weight_decay=wd)
        crit = FocalLoss(alpha=0.25, gamma=2.0)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            loss = crit(mc(xb, None), yb)
            loss.backward()
            pm = dict(mc.named_parameters())
            g = {n: (float(pm[n].grad.norm()) if pm[n].grad is not None else None) for n in names}
            before = {n: pm[n].detach().clone() for n in names}
            opt.step()
            d = {n: float((pm[n].detach() - before[n]).norm()) for n in names}
            wd_pred = {n: lr * wd * float(before[n].norm()) for n in names}
            rec["steps"].append({"step": step, "loss": float(loss), "grad_norm": g,
                                 "delta_norm": d, "wd_only_pred": wd_pred})
            log("  [grad probe] step%d loss=%.4f " % (step, float(loss)) +
                " ".join("%s: g=%.3e Δ=%.2e wd_only=%.2e" % (n.split(".")[-1], g[n], d[n], wd_pred[n])
                         for n in names))
        del mc, opt, crit
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v5/base_182.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-root", default="outputs/v5_fa2/runs")
    a = ap.parse_args()

    from mambabird.trainer.reproducibility import save_git_commit_hash, set_seed
    from mambabird.utils.config_parser import load_yaml_config, save_yaml_config
    from mambabird.data.datasets.birdclef_dataset import split_metadata
    from mambabird.data.preprocessing.label_parser import build_label_mapping
    from mambabird.v5.freq_nonlinear import M0LNRFModel, TRAIN_LOGMEL_MEAN, TRAIN_LOGMEL_STD
    from mambabird.v5.loading import load_audio_backbone
    from mambabird.v5.models import count_params
    from mambabird.v5.random_crop import HeadCropAudioDataset, make_worker_init
    from mambabird.v5.specaugment import SpecAugModel

    cfg = load_yaml_config(a.config)
    cfg["model"]["type"] = "m0"
    cfg["model"]["topo_control"] = "none"
    cfg["model"]["fa2"] = dict(FA2)
    cfg["specaugment"] = dict(SPECAUG)
    cfg["train"]["epochs"] = int(a.epochs)
    cfg["data"]["dataloader"]["num_workers"] = int(a.workers)
    cfg["experiment"]["seed"] = int(a.seed)
    cfg["experiment"]["name"] = EXP_NAME
    seed = int(cfg["experiment"]["seed"])

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(a.out_root) / f"{EXP_NAME}_m0lnrf_s{seed}_{ts}"
    if exp_dir.exists():
        raise SystemExit(f"目录已存在: {exp_dir}")
    if not a.dry_run:
        exp_dir.mkdir(parents=True, exist_ok=False)
        save_yaml_config(cfg, exp_dir / "config_snapshot.yaml")
        save_git_commit_hash(exp_dir / "git_commit.txt")
    print("%s实验目录: %s" % ("[DRY-RUN] " if a.dry_run else "", exp_dir), flush=True)
    print("LNRF 配置: %s | μ=%.4f σ=%.4f" % (FA2, TRAIN_LOGMEL_MEAN, TRAIN_LOGMEL_STD), flush=True)

    # ---------- 数据 ----------
    df = pd.read_csv(cfg["data"]["metadata_csv"])
    tr, va, te = split_metadata(df, 0.8, 0.1, 0.1, 42)
    l2i, i2l = build_label_mapping(cfg["data"]["metadata_csv"], "primary_label")
    fc, lc = cfg["data"]["filename_column"], cfg["data"]["label_column"]
    audio_root = Path(cfg["data"]["metadata_csv"]).resolve().parent / "train_audio"
    N = int(cfg["data"]["sample_rate"] * cfg["data"]["clip_duration"])
    sr = int(cfg["data"]["sample_rate"])
    bs, nw = int(cfg["data"]["dataloader"]["batch_size"]), int(a.workers)
    names_tr = tr[fc].astype(str).tolist(); names_va = va[fc].astype(str).tolist()
    split_rec = {"n_train": len(names_tr), "n_val": len(names_va),
                 "sha256_train": sha256_list(names_tr), "sha256_val": sha256_list(names_va),
                 "intersection": len(set(names_tr) & set(names_va)),
                 "pipeline": "raw_decode", "train_crop": "head", "val_crop": "head"}
    assert split_rec["intersection"] == 0 and len(names_tr) == 19567 and len(names_va) == 2445
    print("[划分] train %d / val %d | 原始解码 | 固定头部" % (len(names_tr), len(names_va)), flush=True)

    # ---------- 模型 + CRN 对齐 ----------
    set_seed(seed, deterministic=True)
    _probe_model = SpecAugModel(copy.deepcopy(cfg), 182)      # 完全复刻 A′ 的构造
    S_aprime = torch.get_rng_state().clone()                  # A′ 构造后的 CPU RNG 状态
    del _probe_model

    set_seed(seed, deterministic=True)                        # 回到同一起点构造 FA-2
    tr_ds = HeadCropAudioDataset(tr, audio_root, fc, lc, l2i, N, sr, seed)
    va_ds = HeadCropAudioDataset(va, audio_root, fc, lc, l2i, N, sr, seed)
    g = torch.Generator(); g.manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True,
                              pin_memory=True, persistent_workers=nw > 0,
                              worker_init_fn=make_worker_init(seed), generator=g)
    val_loader = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=nw,
                            pin_memory=True, persistent_workers=nw > 0,
                            worker_init_fn=make_worker_init(seed + 1))
    model = M0LNRFModel(cfg, num_classes=182)
    ck_path = Path(cfg["model"]["init"]["checkpoint"])
    rep = load_audio_backbone(model, cfg["model"]["init"]["checkpoint"], load_head=False)
    assert rep["n_loaded"] == 48 and not rep["unexpected"] and not rep["missing"]
    torch.set_rng_state(S_aprime)                             # ← CRN 对齐

    rng_rec = {"cpu_after_align_sha_min": int(torch.get_rng_state()[0]),
               "cpu_after_align_head": torch.get_rng_state()[:8].tolist(),
               "cuda_states": len(torch.cuda.get_rng_state_all()),
               "dataloader_generator_seed": seed,
               "note": "构造后恢复为 A′ 构造后的 CPU 状态；此后不再调用 manual_seed"}
    print("[CRN] 已把 CPU RNG 对齐到 A′ 构造后的状态：%s" % rng_rec["cpu_after_align_head"], flush=True)

    n_par = count_params(model)["total"]
    fa_par = sum(p.numel() for p in model.lnrf.parameters())
    print("参数量: %d（LNRF %d）= 507,190 + %d" % (n_par, fa_par, fa_par), flush=True)
    assert n_par == 507248 and fa_par == 58
    print("标准化 buffer（persistent）: %s" % {n: float(b) for n, b in model.lnrf.named_buffers()}, flush=True)

    if a.dry_run:
        model = model.cuda().train()
        crit = FocalLoss(alpha=0.25, gamma=2.0)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        wb, yb = next(iter(train_loader)); wb, yb = wb.cuda(), yb.cuda()
        opt.zero_grad(set_to_none=True)
        loss = crit(model(wb, None), yb); loss.backward()
        gn = {n: float(p.grad.norm()) for n, p in model.named_parameters() if p.grad is not None}
        opt.step()
        nog = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        print("[DRY-RUN] loss=%.4f 无梯度参数=%s out.g=%.3e local.g=%.3e" %
              (float(loss), nog or "无", gn.get("lnrf.out.weight", 0), gn.get("lnrf.local.weight", 0)), flush=True)
        model.eval()
        with torch.no_grad():
            lg = model(wb[:4], None)
        print("[DRY-RUN] eval logits %s finite=%s ‖WV‖_F=%.4f" %
              (tuple(lg.shape), bool(torch.isfinite(lg).all()), wv_frobenius(model)), flush=True)
        print("[DRY-RUN] 未训练、未写实验目录；检查通过 ✓", flush=True)
        return

    # ---------- 固定探针 batch（验证集前 64 条，无增强）----------
    probe_w = torch.stack([va_ds[i][0] for i in range(64)])
    probe_y = torch.tensor([l2i[str(x)] for x in va[lc].head(64).tolist()])
    (exp_dir / "rng_state.json").write_text(json.dumps(rng_rec, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 梯度探针（fork_rng，不影响训练流）----------
    gp = grad_probe(model, probe_w.cuda(), probe_y.cuda(), "cuda", 5e-4, 1e-4, print)
    (exp_dir / "grad_probe.json").write_text(json.dumps(gp, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 训练 ----------
    trainer = FA2Trainer(model, train_loader, val_loader, cfg, exp_dir,
                         [i2l[i] for i in range(len(i2l))],
                         probe_waves=probe_w, diag_path=exp_dir / "lnrf_diagnostics.csv")
    trainer.fit()
    trainer.load_best()

    hist = pd.read_csv(exp_dir / "history.csv")
    bi = int(hist["val_f1_macro"].idxmax()); br = hist.loc[bi]
    dpath = exp_dir / "lnrf_diagnostics.csv"
    diag = pd.read_csv(dpath) if dpath.exists() else pd.DataFrame()
    best_diag = {}
    if len(diag) > int(trainer.best_epoch):
        best_diag = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                     for k, v in diag.iloc[int(trainer.best_epoch)].to_dict().items()}
    summary = {"arch": "m0+lnrf", "exp_name": EXP_NAME, "fa2": FA2,
               "logmel_stats": {"mean": TRAIN_LOGMEL_MEAN, "std": TRAIN_LOGMEL_STD,
                                "source": "outputs/v5_fa2_audit/train_logmel_stats_full.json"},
               "pipeline": "raw_decode", "train_crop": "head", "val_crop": "head",
               "epochs": int(a.epochs), "seed": seed, "exp_dir": str(exp_dir),
               "params": n_par, "lnrf_params": fa_par, "split": split_rec,
               "init_checkpoint_sha256": sha256_file(ck_path), "specaugment": cfg["specaugment"],
               "rng_alignment": rng_rec,
               "best_epoch": int(trainer.best_epoch), "best_val_f1_182": float(trainer.best_metric),
               "train_seconds": float(trainer.train_seconds),
               "epoch_seconds_median": float(hist["seconds"].median()),
               "gpu_peak_mem_MB": float(trainer.peak_mem_mb),
               "best_row": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                            for k, v in br.items()},
               "best_ckpt_sha256": sha256_file(exp_dir / "checkpoints/best.pt"),
               "last_ckpt_sha256": sha256_file(exp_dir / "checkpoints/last.pt"),
               "lnrf_diag_at_best": best_diag, "not_evaluated_test": True}
    (exp_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    print("\n完成：best epoch=%d F1(182)=%.4f 用时 %.1f min" %
          (trainer.best_epoch, trainer.best_metric, trainer.train_seconds / 60), flush=True)
    print("best.pt sha256 = %s" % summary["best_ckpt_sha256"], flush=True)


if __name__ == "__main__":
    main()

