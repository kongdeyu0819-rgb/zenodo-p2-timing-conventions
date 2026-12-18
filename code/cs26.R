# Re-identification check: Callaway–Sant'Anna on all 26 adopting countries
# 2026-12-04, main-conversation led re-identification
suppressPackageStartupMessages({library(did)})
set.seed(20261204)

d <- read.csv("reident_2026-12-04/panel26.csv")
d$id <- as.integer(factor(d$id))
cat("rows", nrow(d), "units", length(unique(d$id)), "\n")
cat("cohorts:", paste(sort(unique(d$g[d$g>0])), collapse=","), "| never-treated:", sum(!duplicated(d$id) & d$g==0), "\n")

run <- function(cg, label) {
  cat("\n================ ", label, " ================\n")
  set.seed(20261204)
  res <- att_gt(yname="y", tname="year", gname="g", idname="id",
                data=d, control_group=cg, panel=FALSE,
                bstrap=TRUE, biters=999, clustervars="id", cband=FALSE)
  dy <- aggte(res, type="dynamic", na.rm=TRUE, bstrap=TRUE, biters=999)
  cat("--- dynamic ATT by event time ---\n")
  print(data.frame(k=dy$egt, att=round(dy$att,2), se=round(dy$se,2),
                   lo=round(dy$att-1.96*dy$se,2), hi=round(dy$att+1.96*dy$se,2)))
  cat("overall ATT:", round(dy$overall.att,2), " se:", round(dy$overall.se,2), "\n")
  sm <- aggte(res, type="simple", na.rm=TRUE)
  cat("simple ATT:", round(sm$overall.att,2), " se:", round(sm$overall.se,2), "\n")
  # pretest on k=-5..-2
  pre <- which(dy$egt >= -5 & dy$egt <= -2)
  if (length(pre)>0) {
    cat("leads k=-5..-2:", paste(round(dy$att[pre],2), collapse=", "), "\n")
    cat("se:", paste(round(dy$se[pre],2), collapse=", "), "\n")
  }
  write.csv(data.frame(pool=label, k=dy$egt, att=dy$att, se=dy$se),
            paste0("reident_2026-12-04/cs26_", label, "_dynamic.csv"), row.names=FALSE)
  invisible(dy)
}

a <- run("notyettreated", "notyettreated")
b <- run("nevertreated",  "nevertreated")
