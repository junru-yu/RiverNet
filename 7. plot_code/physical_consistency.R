#!/usr/bin/env Rscript
# Purpose: Plot water-balance consistency at river junctions.
# Usage: Rscript fig_consistency.R "path/to/physics_check_results"
# Run physics_check_analysis.py first and pass the directory with basin_summary.csv and group_summary.csv.

args <- commandArgs(trailingOnly = TRUE)

cand <- c(
  if (length(args) >= 1) args[1] else NA_character_,
  "/data2/share/elpt_2026_001263/YJR/eu_monthly/lev03_loo_output/run_L12/physics_check_v2",
  "G:/eu_monthly/code/physics_check_v2"
)
cand <- cand[!is.na(cand)]
hit  <- cand[file.exists(file.path(cand, "basin_summary.csv"))]
if (length(hit) == 0) {
  stop("basin_summary.csv not found. ",
       "Run physics_check_analysis.py first, ",
       "then pass the result directory as the first argument.", call. = FALSE)
}
dir_in <- hit[1]

basin <- read.csv(file.path(dir_in, "basin_summary.csv"), stringsAsFactors = FALSE)
grp   <- read.csv(file.path(dir_in, "group_summary.csv"), stringsAsFactors = FALSE)

primary <- "#2f6b5f"   
accent  <- "#b5651d"   
fill    <- "#cfe3dc"   
grey    <- "#9a9a9a"

b <- basin[!is.na(basin$beta_agg) & basin$n_junction > 0, ]
b <- b[b$beta_agg >= 0.75, ]                     
b$cls <- cut(b$n_junction, breaks = c(0, 100, 500, Inf),
             labels = c("s", "m", "l"), right = TRUE)

med_of <- function(kind, key) {
  v <- grp$rp_med[grp$group_kind == kind & grp$group == key]
  v <- v[is.finite(v)]
  if (length(v) == 0) NA_real_ else median(v)
}
y_sea <- sapply(c("MAM", "JJA", "SON", "DJF"),
                function(k) med_of("season", k))
y_pct <- sapply(c("P<=1", "P<=5", "P>=95", "P>=99"),
                function(k) med_of("flow_tail", k))
ref   <- median(basin$rp_med, na.rm = TRUE)

dev_type <- if (capabilities("cairo")) "cairo" else getOption("bitmapType")
png(file.path(dir_in, "fig_consistency.png"),
    width = 17, height = 7.8, units = "in", res = 600,
    pointsize = 24, type = dev_type, family = "serif")
layout(matrix(1:2, nrow = 1), widths = c(1, 1.75))
par(family = "serif", las = 1, mgp = c(3.4, 0.8, 0), tcl = -0.35)

par(mar = c(5.2, 6.0, 3.2, 1.2))

boxplot(beta_agg ~ cls, data = b,
        axes = FALSE, frame = FALSE, outline = FALSE,
        boxwex = 0.46, ylim = c(0.80, 1.09),
        col = fill, border = primary,
        pars = list(boxlwd = 1.8, whisklwd = 1.8, whisklty = 1,
                    whiskcol = primary, staplecol = primary, staplewex = 0.6,
                    medcol = accent, medlwd = 3.5))

set.seed(1)
points(jitter(as.integer(b$cls), amount = 0.06), b$beta_agg,
       pch = 19, cex = 0.5, col = adjustcolor(primary, alpha.f = 0.4))

abline(h = 1, lty = 3, lwd = 2, col = grey)
axis(2, cex.axis = 0.95)
axis(1, at = 1:3, tick = FALSE, line = 0.2, cex.axis = 0.9,
     labels = c(expression("" <= 100), "101-500", expression("" > 500)))
mtext("Number of junctions", side = 1, line = 2.5, cex = 0.95)
mtext(expression("Volume closure ratio " * beta), side = 2, line = 4.0, cex = 0.95)
title(main = "(a) Volume closure by network size", adj = 0, cex.main = 1.05)

par(mar = c(5.2, 4.6, 3.2, 1.2))

x_sea <- c(0, 1.3, 2.6, 3.9)     
x_pct <- c(5.0, 5.9, 6.8, 7.7)   

plot(0, 0, type = "n", xlim = c(-0.75, 8.45), ylim = c(0, 0.5),
     axes = FALSE, xlab = "", ylab = "")
abline(v = mean(c(x_sea[4], x_pct[1])), lty = 3, lwd = 2, col = "grey90")
abline(h = ref, lty = 3, lwd = 2, col = grey)

lines(x_sea, y_sea, col = primary, lwd = 3)
points(x_sea, y_sea, pch = 21, bg = "white", col = primary, cex = 1.2, lwd = 2.2)
lines(x_pct, y_pct, col = accent, lwd = 3, lty = 2)
points(x_pct, y_pct, pch = 22, bg = "white", col = accent, cex = 1.2, lwd = 2.2)

text(x_sea, y_sea, sprintf("%.3f", y_sea), pos = 3, offset = 1.2,
     cex = 0.75, col = primary)
text(x_pct, y_pct, sprintf("%.3f", y_pct), pos = 3, offset = 1.2,
     cex = 0.75, col = accent)

axis(2, cex.axis = 0.95)
axis(1, at = c(x_sea, x_pct), tick = FALSE, line = 0.2, cex.axis = 0.9,
     labels = c("Spring", "Summer", "Autumn", "Winter",
                expression("" <= 1), expression("" <= 5),
                expression("" >= 95), expression("" >= 99)))
mtext("Season", side = 1, at = mean(x_sea), line = 2.5, cex = 0.95)
mtext("Flow percentile", side = 1, at = mean(x_pct), line = 2.5, cex = 0.95)
mtext(expression("Median |" * tilde(R) * "|"), side = 2, line = 3.4, cex = 0.95)
title(main = "(b) Closure by season and by flow percentile", adj = 0, cex.main = 1.05)

legend(-0.7, 0.5, xjust = 0, yjust = 1,
       legend = c("By season", "By flow percentile", "Overall median"),
       col = c(primary, accent, grey), lty = c(1, 2, 3), lwd = c(3, 3, 2),
       pch = c(21, 22, NA), pt.bg = "white", pt.cex = 1.2, pt.lwd = 2.2,
       seg.len = 1.2, bty = "n", cex = 0.85, x.intersp = 1.2)

invisible(dev.off())

cat("wrote", file.path(dir_in, "fig_consistency.png"), "\n\n")
cat(sprintf("beta_agg   median %.3f  (n = %d)\n", median(b$beta_agg), nrow(b)))
cat("season     ", paste(sprintf("%s %.3f", c("Spring", "Summer", "Autumn", "Winter"),
                                 y_sea), collapse = "  "), "\n")
cat("percentile ", paste(sprintf("%s %.3f", c("<=1", "<=5", ">=95", ">=99"),
                                 y_pct), collapse = "  "), "\n")
cat(sprintf("overall median |R|  %.3f\n", ref))
