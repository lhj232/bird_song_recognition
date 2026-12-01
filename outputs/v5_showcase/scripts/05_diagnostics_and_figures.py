# -*- coding: utf-8 -*-
"""第四/五阶段：差异诊断 + 全部可视化（波形 / LogMel / Top-5 / 统计图）+ Excel 汇总。"""
import json, sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torchaudio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(r"D:\Projects\MambaBird"); os.chdir(ROOT)
SHOW = ROOT / "outputs/v5_showcase"
SR, N_FFT, HOP, WIN, N_MELS = 32000, 1024, 320, 1024, 128

# 人工复核确认的目标鸣声区间（秒）；仅填写在频谱上确认为目标鸣声的区间
CONFIRMED = {
    "S01": [(4.6, 6.0), (17.0, 22.0), (25.0, 30.0)],
    "S02": [(7.5, 8.5), (23.0, 24.0), (31.0, 33.0), (95.0, 97.0)],
    "S03": [(0.2, 0.7), (1.1, 1.6), (2.0, 2.5), (3.8, 4.2), (4.7, 5.2), (5.6, 6.1), (7.5, 8.2)],
    "S04": [(0.5, 1.2), (5.0, 6.0)],
    "S05": [(0.0, 17.5)],
    "S06": [(0.0, 20.9)],
    "S07": [(1.5, 1.8), (7.9, 8.3), (9.4, 9.8), (12.4, 12.8), (22.0, 22.5), (25.0, 25.5), (27.0, 27.5)],
    "S08": [(5.0, 15.0)],
    "S09": [(0.6, 1.5), (8.0, 10.5)],
    "S10": [(2.0, 3.5), (9.0, 11.0), (16.0, 18.0), (20.0, 22.0), (26.0, 28.0), (34.0, 35.0)],
    "S11": [(16.0, 20.0)],
    "S12": [(12.5, 13.5)],
}


def load_audio(fn):
    w, sr = torchaudio.load(str(ROOT / "data_raw/birdclef2024/train_audio" / fn))
    if w.shape[0] > 1:
        w = w.mean(0, keepdim=True)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    return w[0].numpy()


def logmel(y):
    w = torch.from_numpy(y).float().unsqueeze(0)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=HOP,
                                               win_length=WIN, n_mels=N_MELS, f_min=0, f_max=16000)(w)
    db = torchaudio.transforms.AmplitudeToDB()(mel)[0].numpy()
    return db - db.max()          # 相对自身峰值的 dB，统一色标 -80..0


def main():
    data = json.loads((SHOW / "prediction_comparison/prediction_comparison.json").read_text(encoding="utf-8"))
    res = data["results"]
    pw = pd.read_csv(SHOW / "prediction_comparison/per_window.csv")
    for d in ("waveform", "logmel", "top5_charts", "summary", "selected_audio"):
        (SHOW / d).mkdir(parents=True, exist_ok=True)

    # ---------- 诊断：置信度/真实类概率/逐窗差异 ----------
    diag = []
    for r in res:
        sid, true = r["id"], r["true_label"]
        w = pw[pw.id == sid]
        m0_hit = int((w.M0_top1 == true).sum()); fa_hit = int((w.FA2_top1 == true).sum())
        diag.append({
            "id": sid, "group": r["group"], "true": true,
            "m0_top1": r["M0_top1"], "fa2_top1": r["FA2_top1"],
            "m0_correct": r["M0_correct"], "fa2_correct": r["FA2_correct"], "agree": r["agree"],
            "m0_conf": r["M0_top1_conf"], "fa2_conf": r["FA2_top1_conf"],
            "d_conf": r["FA2_top1_conf"] - r["M0_top1_conf"],
            "m0_true_prob": r["M0_true_prob"], "fa2_true_prob": r["FA2_true_prob"],
            "d_true_prob": r["FA2_true_prob"] - r["M0_true_prob"],
            "m0_true_rank": r["M0_true_rank"], "fa2_true_rank": r["FA2_true_rank"],
            "m0_margin": r["M0_margin"], "fa2_margin": r["FA2_margin"],
            "d_margin": r["FA2_margin"] - r["M0_margin"],
            "n_windows": r["n_windows"],
            "windows_m0_correct": m0_hit, "windows_fa2_correct": fa_hit,
            "windows_differ": int((w.M0_top1 != w.FA2_top1).sum()),
        })
    dg = pd.DataFrame(diag)
    dg.to_csv(SHOW / "summary/diagnostics.csv", index=False, encoding="utf-8-sig")
    print(dg[["id", "group", "true", "m0_top1", "fa2_top1", "d_conf", "d_true_prob",
              "windows_differ"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    # ---------- 单条图 ----------
    for r in res:
        sid, fn = r["id"], r["filename"]
        y = load_audio(fn); dur = len(y) / SR
        db = logmel(y)
        t = np.arange(len(y)) / SR
        label_line = (f"{sid} [{r['group']}] {Path(fn).name} | true={r['true_label']} | {dur:.1f}s | "
                      f"M0={r['M0_top1']}({r['M0_top1_conf']:.3f})"
                      f"{'OK' if r['M0_correct'] else 'X'} | "
                      f"FA2={r['FA2_top1']}({r['FA2_top1_conf']:.3f})"
                      f"{'OK' if r['FA2_correct'] else 'X'}")

        # 1) 波形
        fig, ax = plt.subplots(figsize=(14, 2.6))
        ax.plot(t, y, lw=0.35, color="#2b6cb0")
        for (a, b) in CONFIRMED.get(sid, []):
            ax.add_patch(Rectangle((a, -1.02), b - a, 2.04, color="#e53e3e", alpha=0.13, lw=0))
        ax.set_xlim(0, dur); ax.set_ylim(-1.02, 1.02)
        ax.set_xlabel("time (s)"); ax.set_ylabel("amplitude")
        ax.set_title(label_line + "  | red = visually confirmed target call", fontsize=9)
        ax.grid(alpha=0.25)
        fig.tight_layout(); fig.savefig(SHOW / f"waveform/{sid}_waveform.png", dpi=120); plt.close(fig)

        # 2) LogMel
        fig, ax = plt.subplots(figsize=(14, 3.4))
        im = ax.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0,
                       extent=[0, dur, 0, N_MELS])
        for (a, b) in CONFIRMED.get(sid, []):
            ax.add_patch(Rectangle((a, 0), b - a, N_MELS, fill=False, ec="#39ff14", lw=1.2, ls="--"))
        ax.set_xlim(0, dur); ax.set_ylim(0, N_MELS)
        ax.set_xlabel("time (s)"); ax.set_ylabel("mel bin (0-127)")
        ax.set_title(f"{sid} [{r['group']}] LogMel 128 mels | sr=32000 n_fft=1024 hop=320 win=1024 | "
                     f"color: relative dB (unified -80..0)", fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="dB (rel. peak)")
        fig.tight_layout(); fig.savefig(SHOW / f"logmel/{sid}_logmel.png", dpi=120); plt.close(fig)

        # 3) Top-5 对比
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.2), sharex=False)
        for ax, tag, color in ((axes[0], "M0", "#4C72B0"), (axes[1], "FA2", "#55A868")):
            top = r[f"{tag}_top5"]
            labels = [x["label"] for x in top][::-1]
            confs = [x["conf"] for x in top][::-1]
            cols = ["#e53e3e" if l == r["true_label"] else color for l in labels]
            ax.barh(labels, confs, color=cols)
            ax.set_xlim(0, 1); ax.set_xlabel("probability")
            ax.set_title(f"{tag} Top-5  (red = true label)", fontsize=9)
            for i, v in enumerate(confs):
                ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
        fig.suptitle(f"{sid} [{r['group']}] true={r['true_label']} | {Path(fn).name}", fontsize=10)
        fig.tight_layout(); fig.savefig(SHOW / f"top5_charts/{sid}_top5.png", dpi=120); plt.close(fig)

    # ---------- 统计图 ----------
    m0_ok = int(dg.m0_correct.sum()); fa_ok = int(dg.fa2_correct.sum())
    both_ok = int((dg.m0_correct & dg.fa2_correct).sum())
    both_bad = int((~dg.m0_correct & ~dg.fa2_correct).sum())
    b_case = int((~dg.m0_correct & dg.fa2_correct).sum())
    c_case = int((dg.m0_correct & ~dg.fa2_correct).sum())
    agree = int(dg.agree.sum())

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    axes[0].bar(["M0", "FA2"], [m0_ok, fa_ok], color=["#4C72B0", "#55A868"])
    axes[0].set_ylim(0, 13.5); axes[0].set_ylabel("correct / 12")
    axes[0].set_title("Top-1 correct count (12 selected clips)")
    for i, v in enumerate([m0_ok, fa_ok]):
        axes[0].text(i, v + 0.15, str(v), ha="center", fontsize=11)
    axes[1].bar(["一致", "不一致"], [agree, 12 - agree], color=["#805AD5", "#DD6B20"])
    axes[1].set_ylim(0, 13.5); axes[1].set_title("Top-1 prediction agreement")
    for i, v in enumerate([agree, 12 - agree]):
        axes[1].text(i, v + 0.15, str(v), ha="center", fontsize=11)
    axes[2].bar(["A\nboth OK", "B\nM0 X / FA2 OK", "C\nM0 OK / FA2 X", "D\nboth X"],
                [both_ok, b_case, c_case, both_bad],
                color=["#38A169", "#3182CE", "#DD6B20", "#E53E3E"])
    axes[2].set_ylim(0, 13.5); axes[2].set_title("Case type distribution")
    for i, v in enumerate([both_ok, b_case, c_case, both_bad]):
        axes[2].text(i, v + 0.15, str(v), ha="center", fontsize=11)
    fig.suptitle("M0 vs FA2 on 12 hand-selected validation clips "
                 "（注意：经过筛选，不能代表验证集整体准确率）", fontsize=10)
    fig.tight_layout(); fig.savefig(SHOW / "summary/summary_counts.png", dpi=130); plt.close(fig)

    # 分组识别情况
    g = dg.groupby("group").agg(m0=("m0_correct", "sum"), fa2=("fa2_correct", "sum"),
                                n=("id", "count")).reset_index()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(g)); wd = 0.36
    ax.bar(x - wd / 2, g.m0, wd, label="M0", color="#4C72B0")
    ax.bar(x + wd / 2, g.fa2, wd, label="FA2", color="#55A868")
    ax.set_xticks(x); ax.set_xticklabels([f"{r.group}\n(n={r.n})" for _, r in g.iterrows()])
    ax.set_ylim(0, 2.4); ax.set_ylabel("correct count"); ax.legend(fontsize=8)
    ax.set_title("Correct count by group (max 2 per group)")
    fig.tight_layout(); fig.savefig(SHOW / "summary/summary_by_group.png", dpi=130); plt.close(fig)

    # 置信度 / 真实类概率变化
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.6))
    order = np.argsort(-dg.d_true_prob.values)
    d2 = dg.iloc[order]
    axes[0].barh(d2.id + " (" + d2.group + ")", d2.d_conf, color=np.where(d2.d_conf >= 0, "#38A169", "#E53E3E"))
    axes[0].axvline(0, color="k", lw=0.8); axes[0].set_xlabel("FA2 − M0 (top-1 confidence)")
    axes[0].set_title("Top-1 confidence change per clip")
    axes[1].barh(d2.id + " (" + d2.group + ")", d2.d_true_prob,
                 color=np.where(d2.d_true_prob >= 0, "#38A169", "#E53E3E"))
    axes[1].axvline(0, color="k", lw=0.8); axes[1].set_xlabel("FA2 − M0 (probability of TRUE class)")
    axes[1].set_title("True-class probability change per clip")
    fig.tight_layout(); fig.savefig(SHOW / "summary/summary_confidence_delta.png", dpi=130); plt.close(fig)

    # ---------- summary_statistics.json ----------
    summary = {
        "n_clips": len(dg),
        "case_types": {"A_both_correct": both_ok, "B_FA2_correct_M0_wrong": b_case,
                       "C_M0_correct_FA2_wrong": c_case, "D_both_wrong": both_bad},
        "correct_counts": {"M0": m0_ok, "FA2": fa_ok},
        "top1_agreement": agree,
        "by_group": g.to_dict(orient="records"),
        "mean_d_conf": float(dg.d_conf.mean()),
        "mean_d_true_prob": float(dg.d_true_prob.mean()),
        "n_fa2_higher_conf": int((dg.d_conf > 0).sum()),
        "n_fa2_higher_true_prob": int((dg.d_true_prob > 0).sum()),
        "windows_total": int(dg.n_windows.sum()),
        "windows_differ_total": int(dg.windows_differ.sum()),
        "timing_ms": {"M0_total": float(dg.n_windows.sum() and res and sum(r["M0_infer_ms"] for r in res)),
                      "FA2_total": float(sum(r["FA2_infer_ms"] for r in res))},
        "disclaimer": ("12 条为人工筛选的代表性案例，其正确率不代表验证集整体（2445 条）表现；"
                       "验证集整体指标见 outputs/v5_fa2/。"),
    }
    (SHOW / "summary/summary_statistics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  case types: {summary['case_types']}")
    print(f"  M0 {m0_ok}/12 | FA2 {fa_ok}/12 | 一致 {agree}/12 | 逐窗不同 {summary['windows_differ_total']}/{summary['windows_total']}")

    # ---------- Excel ----------
    try:
        engine = "xlsxwriter" if __import__("importlib.util", fromlist=["x"]).find_spec("xlsxwriter") else "openpyxl"
        xls = SHOW / "summary/showcase_summary.xlsx"
        with pd.ExcelWriter(xls, engine=engine) as xw:
            pd.read_csv(SHOW / "prediction_comparison/prediction_comparison.csv").to_excel(
                xw, sheet_name="12条对比总表", index=False)
            dg.to_excel(xw, sheet_name="差异诊断", index=False)
            pd.read_csv(SHOW / "selected_audio/selected_audio.csv").to_excel(
                xw, sheet_name="入选理由", index=False)
            pd.read_csv(SHOW / "prediction_comparison/per_window.csv").to_excel(
                xw, sheet_name="逐窗预测", index=False)
            pd.DataFrame([{"指标": k, "值": json.dumps(v, ensure_ascii=False)}
                          for k, v in summary.items()]).to_excel(xw, sheet_name="汇总统计", index=False)
        print(f"  Excel: {xls.name}")
    except Exception as e:
        print(f"  Excel 生成失败（不影响其他产物）: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

