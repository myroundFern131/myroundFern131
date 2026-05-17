"""
校准曲线 (Calibration Curve) 与 临床决策曲线 (Decision Curve Analysis, DCA)

适用于临床预测模型评估：
- Calibration Curve: 评估预测概率与实际发生率的一致性
- Decision Curve Analysis: 评估模型在不同阈值下的净获益(Net Benefit)

依赖: numpy, pandas, matplotlib, scikit-learn, scipy
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from scipy.stats import chi2


# =========================================================
# 1. 校准曲线 (Calibration Curve)
# =========================================================
def plot_calibration_curve(
    y_true,
    y_prob_dict,
    n_bins: int = 10,
    strategy: str = "quantile",
    smooth: bool = True,
    title: str = "Calibration Curve",
    ax=None,
):
    """
    绘制校准曲线（支持多个模型同图对比）

    参数
    ----
    y_true : array-like, 真实标签 (0/1)
    y_prob_dict : dict[str, array-like], {模型名: 预测概率}
    n_bins : int, 分箱数（仅用于离散点）
    strategy : 'uniform' | 'quantile'
    smooth : bool, 是否绘制 LOESS/Isotonic 平滑曲线
    title : str
    ax : matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    # 理想参考线
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal (perfectly calibrated)")

    colors = plt.cm.tab10.colors
    for i, (name, y_prob) in enumerate(y_prob_dict.items()):
        y_prob = np.asarray(y_prob)
        y_true_arr = np.asarray(y_true)

        # 分箱后的离散点
        frac_pos, mean_pred = calibration_curve(
            y_true_arr, y_prob, n_bins=n_bins, strategy=strategy
        )
        ax.plot(
            mean_pred, frac_pos, "o", color=colors[i % 10], label=f"{name} (binned)"
        )

        # 平滑曲线 (Isotonic 回归 - 类似 R 中 rms 包的 calibrate)
        if smooth:
            iso = IsotonicRegression(out_of_bounds="clip")
            order = np.argsort(y_prob)
            iso.fit(y_prob[order], y_true_arr[order])
            xs = np.linspace(y_prob.min(), y_prob.max(), 200)
            ax.plot(xs, iso.predict(xs), "-", color=colors[i % 10], lw=2,
                    label=f"{name} (smoothed)")

        # 计算 Brier score 和 Hosmer-Lemeshow
        brier = np.mean((y_prob - y_true_arr) ** 2)
        hl_stat, hl_p = hosmer_lemeshow_test(y_true_arr, y_prob, n_bins=n_bins)
        print(f"[{name}] Brier={brier:.4f}  H-L chi2={hl_stat:.3f}  p={hl_p:.3f}")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed proportion")
    ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    ax.grid(alpha=0.3)
    return ax


def hosmer_lemeshow_test(y_true, y_prob, n_bins: int = 10):
    """Hosmer-Lemeshow 拟合优度检验"""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    grouped = df.groupby("bin", observed=True).agg(
        obs=("y", "sum"), exp=("p", "sum"), n=("y", "size")
    )
    # chi2 = sum((O - E)^2 / (E*(1 - E/n)))
    grouped["E_neg"] = grouped["n"] - grouped["exp"]
    grouped["O_neg"] = grouped["n"] - grouped["obs"]
    chi2_stat = (
        ((grouped["obs"] - grouped["exp"]) ** 2 / grouped["exp"]).sum()
        + ((grouped["O_neg"] - grouped["E_neg"]) ** 2 / grouped["E_neg"]).sum()
    )
    dof = max(len(grouped) - 2, 1)
    p_value = 1 - chi2.cdf(chi2_stat, dof)
    return chi2_stat, p_value


# =========================================================
# 2. 临床决策曲线 (Decision Curve Analysis)
# =========================================================
def decision_curve(y_true, y_prob, thresholds=None):
    """
    计算单个模型在不同阈值下的净获益 (Net Benefit)

    Net Benefit = TP/N - FP/N * (pt / (1 - pt))
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    nb = []
    for pt in thresholds:
        pred_pos = y_prob >= pt
        tp = np.sum(pred_pos & (y_true == 1))
        fp = np.sum(pred_pos & (y_true == 0))
        if pt >= 1:
            nb.append(0)
        else:
            nb.append(tp / n - fp / n * (pt / (1 - pt)))
    return np.array(thresholds), np.array(nb)


def plot_decision_curve(
    y_true,
    y_prob_dict,
    thresholds=None,
    title: str = "Decision Curve Analysis",
    ax=None,
    show_treat_none: bool = True,
    show_treat_all: bool = True,
):
    """
    绘制 DCA 曲线（支持多模型 + Treat all + Treat none 参考线）
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    y_true = np.asarray(y_true)
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    prevalence = y_true.mean()

    # Treat all: 所有人都干预
    if show_treat_all:
        nb_all = prevalence - (1 - prevalence) * (thresholds / (1 - thresholds))
        ax.plot(thresholds, nb_all, color="grey", lw=1.2, label="Treat all")

    # Treat none: 不干预任何人
    if show_treat_none:
        ax.plot(thresholds, np.zeros_like(thresholds), "k-", lw=1.2, label="Treat none")

    colors = plt.cm.tab10.colors
    for i, (name, y_prob) in enumerate(y_prob_dict.items()):
        thr, nb = decision_curve(y_true, y_prob, thresholds)
        ax.plot(thr, nb, color=colors[i % 10], lw=2, label=name)

    # 设置纵轴下限稍微低于 0，避免 Treat all 曲线被裁掉
    ymin = -0.05
    ymax = max(0.1, prevalence * 1.1)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=0.3)
    return ax


# =========================================================
# 3. 演示：使用模拟数据
# =========================================================
def demo():
    rng = np.random.default_rng(42)
    n = 1000

    # 构造一个二分类数据集
    X = rng.normal(size=(n, 4))
    logits = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2] + 0.2 * X[:, 3]
    p_true = 1 / (1 + np.exp(-logits))
    y = rng.binomial(1, p_true)

    # 训练两个对比模型
    m1 = LogisticRegression().fit(X, y)
    m2 = LogisticRegression(C=0.1).fit(X[:, :2], y)  # 只用两个变量做"简化模型"

    p1 = m1.predict_proba(X)[:, 1]
    p2 = m2.predict_proba(X)[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    plot_calibration_curve(
        y_true=y,
        y_prob_dict={"Full model": p1, "Reduced model": p2},
        n_bins=10,
        ax=axes[0],
    )

    plot_decision_curve(
        y_true=y,
        y_prob_dict={"Full model": p1, "Reduced model": p2},
        ax=axes[1],
    )

    plt.tight_layout()
    out_path = "calibration_dca_demo.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n图像已保存到: {out_path}")
    return fig


if __name__ == "__main__":
    demo()
