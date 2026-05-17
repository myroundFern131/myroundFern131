# =====================================================================
# 校准曲线 (Calibration Curve) 与 临床决策曲线 (DCA) - R 实现
# 适用于临床预测模型评估，常用于 Logistic 回归 / Cox 回归
#
# 依赖包:
#   install.packages(c("rms", "rmda", "pROC", "ggplot2", "dplyr"))
#   # DCA 也可使用 dcurves 包: install.packages("dcurves")
# =====================================================================

suppressPackageStartupMessages({
  library(rms)        # 校准曲线 calibrate()
  library(rmda)       # 决策曲线 decision_curve()
  library(pROC)
  library(ggplot2)
  library(dplyr)
})

# ---------------------------------------------------------------------
# 1. 模拟数据（实际使用时换成你自己的 data.frame）
# ---------------------------------------------------------------------
set.seed(42)
n <- 1000
dat <- data.frame(
  x1 = rnorm(n),
  x2 = rnorm(n),
  x3 = rnorm(n),
  x4 = rnorm(n)
)
logit <- 0.8 * dat$x1 - 0.6 * dat$x2 + 0.4 * dat$x3 + 0.2 * dat$x4
dat$y <- rbinom(n, 1, plogis(logit))

# ---------------------------------------------------------------------
# 2. 拟合模型 (使用 rms::lrm 以便后续用 calibrate)
# ---------------------------------------------------------------------
dd <- datadist(dat); options(datadist = "dd")

fit_full    <- lrm(y ~ x1 + x2 + x3 + x4, data = dat, x = TRUE, y = TRUE)
fit_reduced <- lrm(y ~ x1 + x2,           data = dat, x = TRUE, y = TRUE)

# 预测概率
dat$p_full    <- predict(fit_full,    type = "fitted")
dat$p_reduced <- predict(fit_reduced, type = "fitted")

# ---------------------------------------------------------------------
# 3. 校准曲线 (Calibration Curve)
#    使用 rms::calibrate, B=200 次 bootstrap 内部验证
# ---------------------------------------------------------------------
cal_full    <- calibrate(fit_full,    method = "boot", B = 200)
cal_reduced <- calibrate(fit_reduced, method = "boot", B = 200)

png("calibration_curve.png", width = 1800, height = 1500, res = 300)
plot(cal_full,
     xlab = "Predicted probability",
     ylab = "Observed proportion",
     main = "Calibration Curve",
     col  = "#1f77b4", lwd = 2, subtitles = FALSE)
lines(cal_reduced[, "predy"], cal_reduced[, "calibrated.corrected"],
      col = "#ff7f0e", lwd = 2)
abline(0, 1, lty = 2, col = "grey40")
legend("bottomright",
       legend = c("Full model", "Reduced model", "Ideal"),
       col    = c("#1f77b4", "#ff7f0e", "grey40"),
       lty    = c(1, 1, 2), lwd = 2, bty = "n")
dev.off()

# Hosmer-Lemeshow 检验（可选）
hl_test <- function(y, p, g = 10) {
  br  <- quantile(p, probs = seq(0, 1, length.out = g + 1))
  br[1] <- br[1] - 1e-8
  bin <- cut(p, breaks = br, include.lowest = TRUE)
  obs <- tapply(y, bin, sum)
  exp <- tapply(p, bin, sum)
  n_b <- tapply(y, bin, length)
  chi <- sum((obs - exp)^2 / exp) + sum(((n_b - obs) - (n_b - exp))^2 / (n_b - exp))
  pval <- 1 - pchisq(chi, df = g - 2)
  list(chi2 = chi, df = g - 2, p = pval)
}
cat("H-L (Full):    "); print(hl_test(dat$y, dat$p_full))
cat("H-L (Reduced): "); print(hl_test(dat$y, dat$p_reduced))

# ---------------------------------------------------------------------
# 4. 临床决策曲线 (Decision Curve Analysis)
#    使用 rmda 包
# ---------------------------------------------------------------------
dca_full <- decision_curve(
  y ~ x1 + x2 + x3 + x4,
  data = dat,
  family = binomial(link = "logit"),
  thresholds = seq(0, 1, by = 0.01),
  bootstraps = 50,
  study.design = "cohort"
)

dca_reduced <- decision_curve(
  y ~ x1 + x2,
  data = dat,
  family = binomial(link = "logit"),
  thresholds = seq(0, 1, by = 0.01),
  bootstraps = 50,
  study.design = "cohort"
)

png("decision_curve.png", width = 1800, height = 1500, res = 300)
plot_decision_curve(
  list(`Full model` = dca_full, `Reduced model` = dca_reduced),
  curve.names = c("Full model", "Reduced model"),
  cost.benefit.axis = FALSE,
  confidence.intervals = "none",
  standardize = FALSE,
  col = c("#1f77b4", "#ff7f0e"),
  lwd = 2
)
dev.off()

cat("\n图像已保存: calibration_curve.png, decision_curve.png\n")
