# Fit the same risk and degree features used in the second linear model.
suppressPackageStartupMessages(library(mgcv))
out <- "build/rules"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
rows <- list()
for (network in c("oregon_as", "rocketfuel_as1221", "us_power")) {
  for (load in c("uniform", "pareto")) {
    d <- read.csv(gzfile(sprintf("results/rules/nodes/%s_%s.csv.gz", network, load)))
    for (seed in as.integer(sub("^seed", "", grep("^seed", names(d), value=TRUE)))) {
      d$y <- d[[paste0("seed", seed)]]
      r2 <- function(m) 1 - sum(residuals(m)^2) / sum((d$y - mean(d$y))^2)
      linear <- lm(y ~ risk + degree, data=d)
      add <- gam(y ~ s(risk, k=10) + s(degree, k=10), data=d, method="REML")
      joint <- gam(y ~ te(risk, degree, k=c(8,8)), data=d, method="REML")
      rows[[length(rows)+1]] <- data.frame(network=network, load=load, seed=seed,
          linear=r2(linear), additive=r2(add), joint=r2(joint))
    }
  }
}
scores <- do.call(rbind, rows)
write.csv(scores, file.path(out, "nonlinear_seeds.csv"), row.names=FALSE)
means <- aggregate(cbind(linear,additive,joint) ~ network + load, scores, mean)
reference <- read.csv(file.path(out, "fits.csv"))
check <- merge(means, reference, by=c("network","load"))
stopifnot(nrow(check)==6, max(abs(check$linear-check$degree)) < 1e-8)
write.csv(means, file.path(out, "nonlinear.csv"), row.names=FALSE)
print(means)
lines <- c("\\begin{tabular}{@{}lrrrrrr@{}}\\toprule",
           "&\\multicolumn{3}{c}{Uniform loads}&\\multicolumn{3}{c}{Pareto loads}\\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
           "Network & Linear & Additive & Joint & Linear & Additive & Joint\\\\\\midrule")
labels <- c(us_power="US grid", oregon_as="Oregon AS", rocketfuel_as1221="AS1221")
for (n in names(labels)) {
  z <- means[means$network == n,]
  values <- t(as.matrix(z[match(c("uniform","pareto"), z$load),c("linear","additive","joint")]))
  lines <- c(lines, paste0(paste(c(labels[n],sprintf("%.3f",values)),collapse=" & "), " \\\\"))
}
writeLines(c(lines,"\\bottomrule\\end{tabular}"), file.path(out,"nonlinear.tex"))
