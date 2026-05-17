# 校准曲线 & 临床决策曲线 使用说明

本仓库提供 Python 和 R 两个版本的实现，用于评估临床预测模型。

## 文件

| 文件 | 说明 |
|------|------|
| `calibration_dca.py` | Python 实现（含演示） |
| `calibration_dca.R`  | R 实现（基于 `rms` + `rmda`） |

---

## Python 版本

### 安装依赖

```bash
pip install numpy pandas matplotlib scikit-learn scipy
```

### 运行演示

```bash
python calibration_dca.py
```

会生成 `calibration_dca_demo.png`，左图为校准曲线，右图为决策曲线。

### 用于你自己的数据

```python
from calibration_dca import plot_calibration_curve, plot_decision_curve
import matplotlib.pyplot as plt

# y_true: 真实标签 (0/1) 数组
# y_prob_model_a / y_prob_model_b: 你模型输出的预测概率
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

plot_calibration_curve(
    y_true=y_true,
    y_prob_dict={"Model A": y_prob_model_a, "Model B": y_prob_model_b},
    n_bins=10,
    ax=axes[0],
)

plot_decision_curve(
    y_true=y_true,
    y_prob_dict={"Model A": y_prob_model_a, "Model B": y_prob_model_b},
    ax=axes[1],
)

plt.savefig("result.png", dpi=300, bbox_inches="tight")
```

### 输出指标

控制台还会打印：
- **Brier score**：越小越好（0 = 完美）
- **Hosmer-Lemeshow chi²/p 值**：p > 0.05 通常认为校准良好

---

## R 版本

### 安装依赖

```r
install.packages(c("rms", "rmda", "pROC", "ggplot2", "dplyr"))
```

### 运行

```bash
Rscript calibration_dca.R
```

会生成两个 PNG：`calibration_curve.png`、`decision_curve.png`。

R 版本使用了医学统计领域常用的：
- `rms::calibrate()`：自带 bootstrap 内部验证的偏差校正
- `rmda::decision_curve()` + `plot_decision_curve()`：标准 DCA 实现

---

## 概念速览

### 校准曲线
- 横轴：模型预测的概率
- 纵轴：实际发生的比例
- 越贴近 y = x 对角线越好
- 在对角线上方 → 模型低估风险；下方 → 模型高估风险

### 决策曲线 (DCA)
- 横轴：阈值概率 pt
- 纵轴：净获益 Net Benefit = TP/N − FP/N · (pt / (1 − pt))
- 参考线：
  - **Treat all**：所有人都干预
  - **Treat none**：不干预（净获益 = 0）
- 在某阈值下，模型曲线高于上述两条参考线 → 该阈值范围内使用模型有临床价值
