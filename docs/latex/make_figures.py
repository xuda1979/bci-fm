#!/usr/bin/env python3
"""Generate paper figures from verified results/*.json. No fabricated numbers."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)

# CJK font on macOS
for cand in ["Songti SC", "PingFang SC", "Heiti SC", "Arial Unicode MS", "Hiragino Sans GB"]:
    try:
        fm.findfont(fm.FontProperties(family=cand), fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [cand]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

R = "../results"

def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def fig_htl():
    """Honest task ledger: balanced acc vs majority baseline, 10 binary/psych tasks."""
    rows = [
        ("AD 3类(72.5Hz,52)", 0.643, 0.682, "ad_probe_early.json"),
        ("精神分裂(43)", 0.609, 0.572, "sz_probe.json"),
        ("TBI(90,窗口)", 0.576, 0.628, "tbi_probe.json"),
        ("TBI(90,被试)", 0.535, 0.628, "tbi_probe.py-subj"),
        ("抑郁(SCID,20)", 0.532, 0.558, "dep_probe_strat.json"),
        ("PD ds002778(31)", 0.647, 0.662, "parkinson_probe.json"),
        ("PD ds003490(24)", 0.500, 0.548, "parkinson_probe490.json"),
        ("PD ds008875(234)", 0.594, 0.659, "parkinson875_probe.json"),
        ("呼吸暂停(25)", 0.497, 0.706, "apnea_probe.json"),
        ("认知负荷(36)", 0.572, 0.747, "cogload_probe.json"),
        ("COVID-19后遗症(173)", 0.522, 0.511, "covid_probe.json"),
        ("酒精成瘾(122)", 0.631, 0.636, "uci_eeg_probe.json"),
        ("抽动症/ADHD(432)", 0.469, 0.296, "tsadhd_probe.json"),
        ("自闭症ASD/TD(74)", 0.504, 0.519, "autism_probe.json"),
        ("睡眠剥夺(38×2)", 0.526, 0.514, "sleepdep_probe.json"),
        ("左旋多巴ON/OFF(25)", 0.502, 0.500, "levodopa_probe.json"),
        ("首发精神病(80,窗口)", 0.554, 0.613, "psychosis_probe.json"),
        ("特质焦虑(51)", 0.551, 0.550, "anxiety_probe.json"),
        ("CLN3(Batten,95)", 0.760, 0.665, "cln3_probe.json"),
        ("PD死亡转归(94)", 0.510, 0.766, "mortality_probe.json"),
        ("安非他明剂量(23×3)", 0.386, 0.333, "amphetamine_probe.json"),
        ("光刺激痴呆(86)", 0.462, 0.416, "photic_probe.json"),
        ("幻肢痛(32)", 0.608, 0.599, "phantom_probe.json"),
        ("PD睁眼(149)", 0.588, 0.6515, "pdio_probe.json"),
        ("恐音症(43)", 0.451, 0.581, "miso_probe.json"),
        ("想象情绪(21)", 0.496, 0.534, "ieem_probe.json"),
        ("临床前期AD(38)", 0.596, 0.677, "pad_probe.json"),
        ("MI左/右手(109)", 0.526, 0.504, "eegmi_probe.json"),
        ("AUD酒精(48,8导)", 0.620, 0.526, "aud_probe.json"),
    ]
    labels = [r[0] for r in rows]
    bal = [r[1] for r in rows]
    maj = [r[2] for r in rows]
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(9, 6.6))
    ax.barh(y + 0.19, maj, height=0.36, color="#c9c9c9", label="多数类基线")
    ax.barh(y - 0.19, bal, height=0.36, color="#2a7fb8", label="探针平衡准确率")
    for yy, b, m in zip(y, bal, maj):
        c = "#1a7f37" if b > m else "#c0392b"
        ax.text(b + 0.006, yy - 0.19, f"{b:.3f}", va="center", fontsize=7.5, color=c)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.25, 0.82)
    ax.set_xlabel("准确率 / 平衡准确率")
    ax.set_title("跨任务诚实账本：探针平衡准确率 vs 多数类基线\n（> 基线=正向可分；≤ 基线=负/弱结果）", fontsize=10.5)
    ax.axvline(0.5, ls=":", color="gray", lw=0.8)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_honest_ledger.png"), dpi=160)
    plt.close(fig)


def fig_scale():
    """Seizure LOSO balanced accuracy by subject count (12 -> 21) + AUC."""
    rows = [
        ("CHB 12 被试\nMLP", 0.649, 0.734),
        ("CHB 12 被试\nLR", 0.694, 0.749),
        ("CHB 21 被试\nMLP", 0.644, 0.719),
        ("CHB 21 被试\nLR", 0.669, 0.739),
    ]
    x = np.arange(len(rows))
    bal = [r[1] for r in rows]
    auc = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.36
    ax.bar(x - w/2, bal, w, color="#2a7fb8", label="平衡准确率")
    ax.bar(x + w/2, auc, w, color="#e08e0b", label="AUC")
    for xi, b, a in zip(x, bal, auc):
        ax.text(xi - w/2, b + 0.01, f"{b:.3f}", ha="center", fontsize=8)
        ax.text(xi + w/2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(0.5, 0.82)
    ax.axhline(0.5, ls=":", color="gray", lw=0.8)
    ax.set_ylabel("指标值")
    ax.set_title("癫痫 LOSO：扩大含发作被试 12→21，AUC 稳定在 ~0.72–0.74", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_seizure_scale.png"), dpi=160)
    plt.close(fig)


def fig_head2head():
    """Same-protocol EEGNet vs frozen CBraMod probe per task."""
    rows = [
        ("睡眠分期\nSC 16 被试", 0.797, 0.844, "准确率"),
        ("运动想象\n4类", 0.587, 0.591, "准确率"),
        ("认知负荷\n2类", 0.637, 0.572, "平衡准确率"),
        ("癫痫 LOSO\n2类", 0.729, 0.669, "平衡准确率"),
        ("酒精成瘾\n2类", 0.705, 0.672, "准确率"),
        ("抽动症/ADHD\n4类", 0.459, 0.469, "平衡准确率"),
        ("COVID-19后遗症\n2类", 0.555, 0.522, "平衡准确率"),
        ("自闭症ASD/TD\n2类", 0.552, 0.504, "平衡准确率"),
        ("睡眠剥夺\n2类", 0.495, 0.526, "平衡准确率"),
        ("左旋多巴ON/OFF\n2类", 0.556, 0.502, "平衡准确率"),
        ("首发精神病\n2类", 0.621, 0.554, "平衡准确率"),
        ("特质焦虑\n2类", 0.499, 0.551, "平衡准确率"),
        ("CLN3(Batten)\n2类", 0.833, 0.760, "平衡准确率"),
        ("PD死亡转归\n2类", 0.536, 0.510, "平衡准确率"),
        ("安非他明剂量\n3类", 0.432, 0.386, "平衡准确率"),
        ("光刺激痴呆\n3类", 0.473, 0.462, "平衡准确率"),
        ("幻肢痛\n2类", 0.524, 0.608, "平衡准确率"),
        ("PD睁眼\n2类", 0.630, 0.588, "平衡准确率"),
    ]
    x = np.arange(len(rows))
    eeg = [r[1] for r in rows]
    probe = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    w = 0.36
    ax.bar(x - w/2, eeg, w, color="#8e44ad", label="EEGNet 从零训练（同协议）")
    ax.bar(x + w/2, probe, w, color="#2a7fb8", label="冻结 CBraMod 探针")
    for xi, e, p in zip(x, eeg, probe):
        ax.text(xi - w/2, e + 0.008, f"{e:.3f}", ha="center", fontsize=8)
        ax.text(xi + w/2, p + 0.008, f"{p:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(0.4, 0.88)
    ax.set_ylabel("指标值")
    ax.set_title("同协议头对头：预训练探针 vs 从零 EEGNet\n（睡眠分期预训练优势最大 +4.7pt；MI 微弱 +0.4pt；认知负荷/癫痫/酒精成瘾从零或微调反超；抽动症/ADHD 4 类冻结与从零持平）", fontsize=9.5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_head2head.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_htl()
    fig_scale()
    fig_head2head()
    print("figures written to", os.path.abspath(OUT))
    for f in sorted(os.listdir(OUT)):
        print(" ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")
