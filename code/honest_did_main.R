# P2 B-1：S1 主设定的 HonestDiD 敏感性（Rambachan-Roth）
# 输入：_hd_main_coefs.csv / _hd_main_sigma.csv（已复制到 ASCII 临时路径）
# 输出：res_p2_honestdid_main.csv，报告 M = 0 / 0.5 / 1 的稳健 CI（目标参数 k=+4）
suppressPackageStartupMessages({
  library(HonestDiD)
  library(data.table)
})
TMP <- "C:/Users/Administrator/AppData/Local/Temp/p2_r_input"
coefs <- fread(file.path(TMP, "_hd_main_coefs.csv"))
sig <- fread(file.path(TMP, "_hd_main_sigma.csv"))
first_name <- gsub("\ufeff", "", names(sig)[1])
if (first_name == "" || first_name == "V1") sig <- sig[, -1]

betahat <- coefs$betahat
sigma <- as.matrix(sig)
numPre <- sum(coefs$k < 0)    # k=-5..-2，共 4 个
numPost <- sum(coefs$k >= 0)  # k=0..+4，共 5 个
stopifnot(nrow(sigma) == ncol(sigma), nrow(sigma) == numPre + numPost)
cat("前期数:", numPre, " 后期数:", numPost, "\n")

# l_vec：选择最后一个后期（k=+4）作为目标参数，对应 HonestDiD 默认单期推断
l_vec <- matrix(0, nrow = numPost, ncol = 1)
l_vec[numPost, 1] <- 1

res_list <- list()
for (Mbar in c(0, 0.5, 1)) {
  s <- try(createSensitivityResults_relativeMagnitudes(
    betahat = betahat,
    sigma = sigma,
    numPrePeriods = numPre,
    numPostPeriods = numPost,
    bound = "deviation from parallel trends",
    method = "C-LF",
    Mbarvec = Mbar,
    l_vec = l_vec,
    alpha = 0.05,
    gridPoints = 500
  ), silent = TRUE)
  if (!inherits(s, "try-error")) {
    lb <- as.numeric(s$lb)[1]
    ub <- as.numeric(s$ub)[1]
    cat("Mbar =", Mbar, " t4 robust CI = [", round(lb, 2), ",", round(ub, 2), "]\n")
    res_list[[length(res_list) + 1]] <- data.table(
      Mbar = Mbar, k = 4, ci_low = lb, ci_high = ub,
      method = "relative magnitudes", bound = "deviation from parallel trends",
      breaks_zero = (lb <= 0 && ub >= 0))
  } else {
    cat("Mbar =", Mbar, "failed:", as.character(s), "\n")
  }
}
if (length(res_list)) {
  fwrite(rbindlist(res_list), file.path(TMP, "res_p2_honestdid_main.csv"))
}
cat("完成\n")
