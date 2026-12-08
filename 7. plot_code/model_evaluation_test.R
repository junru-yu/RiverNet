#!/usr/bin/env Rscript
# Purpose: Compare RiverNet and its ablations on the shared test set.
# Set csv_in to the shared test-set ablation results.

suppressPackageStartupMessages(library(ggplot2))

csv_in  <- "E:/dr/riverNet/Q_pred_all_final/csv/ablation/test_ablation.csv"
png_out <- "E:/dr/riverNet/Q_pred_all_final/plot/ablation/test_ablation_dumbbell.png"

plot_title <- "Shared Model Test Set"

font_fam   <- "Times New Roman"
show_iqr   <- TRUE      
show_delta <- TRUE      
metric_in_legend <- TRUE   

model_labels <- NULL

LGD_TOP <- 4.16         
LGD_BOT <- 3.86         
Y_TOP   <- 4.45         
Y_BOT   <- 0.40         

lines <- readLines(csv_in, warn = FALSE, encoding = "UTF-8")
lines <- lines[nzchar(trimws(lines))]
if (length(lines) < 3L) stop("file has no data rows: ", csv_in)

hdr_model  <- trimws(strsplit(lines[1], ",", fixed = TRUE)[[1]])
hdr_metric <- trimws(strsplit(lines[2], ",", fixed = TRUE)[[1]])
if (length(hdr_model) != length(hdr_metric)) {
  stop("row 1 and row 2 have different numbers of columns")
}

dat <- read.csv(text = paste(lines[-(1:2)], collapse = "\n"),
                header = FALSE, stringsAsFactors = FALSE, strip.white = TRUE)
if (ncol(dat) != length(hdr_metric)) {
  stop(sprintf("expected %d columns, found %d", length(hdr_metric), ncol(dat)))
}
dat[] <- lapply(dat, function(x) suppressWarnings(as.numeric(x)))

complete <- rowSums(is.finite(as.matrix(dat))) == ncol(dat)
if (!all(complete)) {
  message(sprintf("dropping %d incomplete row(s); %d basins kept",
                  sum(!complete), sum(complete)))
}
dat <- dat[complete, , drop = FALSE]
if (nrow(dat) == 0) stop("no complete rows left in ", csv_in)

long <- data.frame(
  model  = rep(hdr_model,  each = nrow(dat)),
  metric = rep(hdr_metric, each = nrow(dat)),
  value  = unlist(dat, use.names = FALSE),
  stringsAsFactors = FALSE
)

model_levels  <- unique(hdr_model)
metric_levels <- unique(hdr_metric)

if (!is.null(model_labels)) {
  if (length(model_labels) != length(model_levels)) {
    stop(sprintf("model_labels must have length %d", length(model_levels)))
  }
  long$model <- model_labels[match(long$model, model_levels)]
  model_levels <- model_labels
}

long <- long[is.finite(long$value), , drop = FALSE]
long$model  <- factor(long$model,  levels = model_levels)
long$metric <- factor(long$metric, levels = intersect(metric_levels, unique(long$metric)))

grp <- split(long, list(long$model, long$metric), drop = TRUE)

summ <- do.call(rbind, lapply(grp, function(d) data.frame(
  model  = as.character(d$model[1]),
  metric = as.character(d$metric[1]),
  n      = nrow(d),
  med    = median(d$value),
  q1     = as.numeric(quantile(d$value, 0.25)),
  q3     = as.numeric(quantile(d$value, 0.75)),
  stringsAsFactors = FALSE)))

baseline <- model_levels[1]
ref <- summ[summ$model == baseline, c("metric", "med")]
names(ref) <- c("metric", "ref_med")

dum <- merge(summ[summ$model != baseline, , drop = FALSE], ref, by = "metric")
if (nrow(dum) == 0) stop("no ablation model found besides ", baseline)

dum$model  <- factor(dum$model,  levels = rev(model_levels[-1]))   
dum$metric <- factor(dum$metric, levels = levels(long$metric))
dum$delta  <- dum$med - dum$ref_med
dum$row_y  <- as.numeric(dum$model)

pal <- c("#7570B3", "#D95F02", "#1B9E77", "#3C5488", "#F39B7F", "#8491B4")
metric_cols <- setNames(rep(pal, length.out = length(metric_levels)), metric_levels)
dum$col <- unname(metric_cols[as.character(dum$metric)])

facet_rng <- do.call(rbind, lapply(levels(dum$metric), function(mm) {
  d  <- dum[dum$metric == mm, , drop = FALSE]
  xr <- range(c(d$q1, d$q3, d$med, d$ref_med))
  w  <- diff(xr)
  if (!is.finite(w) || w <= 0) w <- 1
  data.frame(metric = mm,
             xmin   = xr[1],
             xmax   = xr[2],
             w      = w,
             ref    = d$ref_med[1],
             stringsAsFactors = FALSE)
}))
facet_rng$metric <- factor(facet_rng$metric, levels = levels(dum$metric))

p <- ggplot(dum, aes(y = model)) +
  geom_vline(data = ref, aes(xintercept = ref_med),
             linetype = "dashed", colour = "grey45", linewidth = 0.5,
             inherit.aes = FALSE)

if (show_iqr) {
  p <- p + geom_errorbar(aes(xmin = q1, xmax = q3),
                         orientation = "y", width = 0.16,
                         colour = dum$col, alpha = 0.45, linewidth = 0.7)
}

p <- p +
  geom_segment(aes(x = ref_med, xend = med, yend = model),
               colour = "grey50", linewidth = 2.4, lineend = "round", alpha = 0.6) +
  geom_point(aes(x = ref_med), shape = 21, size = 4.4, stroke = 1.1,
             fill = "white", colour = "grey25") +
  geom_point(aes(x = med), colour = dum$col, size = 5.4) +
  geom_text(aes(x = med, label = sprintf("%.3f", med)),
            vjust = -1.4, size = 5.4, fontface = "bold",
            family = font_fam, colour = "grey10")

if (show_delta) {
  p <- p + geom_text(aes(x = (ref_med + med) / 2, label = sprintf("%+.3f", delta)),
                     vjust = 2.1, size = 4.2,
                     family = font_fam, colour = "grey40")
}

leg <- do.call(rbind, lapply(levels(dum$metric), function(mm) {
  f   <- facet_rng[facet_rng$metric == mm, , drop = FALSE]
  x_l <- f$xmin + 0.06 * f$w
  data.frame(metric  = factor(mm, levels = levels(dum$metric)),
             x_l     = x_l,
             x_swend = x_l + 0.08 * f$w,
             x_txt   = x_l + 0.12 * f$w,
             x_hi    = x_l + 0.74 * f$w,
             w       = f$w,
             ref     = f$ref,
             stringsAsFactors = FALSE)
}))

leg_bg    <- data.frame(metric = leg$metric,
                        xmin = leg$x_l - 0.02 * leg$w, xmax = leg$x_hi,
                        ymin = if (metric_in_legend) LGD_BOT - 0.15 else LGD_TOP - 0.16,
                        ymax = LGD_TOP + 0.15)
leg_line  <- data.frame(metric = leg$metric, x = leg$x_l, xend = leg$x_swend,
                        y = LGD_TOP)
leg_refpt <- data.frame(metric = leg$metric, x = (leg$x_l + leg$x_swend) / 2,
                        y = LGD_TOP)
leg_ablpt <- data.frame(metric = leg$metric,
                        x = (leg$x_l + leg$x_swend) / 2,   
                        y = LGD_BOT)
leg_txt   <- data.frame(metric = leg$metric, x = leg$x_txt, y = LGD_TOP,
                        label = sprintf("RiverNet Median %.3f", leg$ref))
if (metric_in_legend) {
  leg_txt <- rbind(leg_txt,
                   data.frame(metric = leg$metric, x = leg$x_txt, y = LGD_BOT,
                              label = paste("Median", as.character(leg$metric))))
}

p <- p +
  geom_rect(data = leg_bg,
            aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
            fill = "white", colour = NA, inherit.aes = FALSE) +
  geom_segment(data = leg_line, aes(x = x, xend = xend, y = y, yend = y),
               linetype = "dashed", colour = "grey45", linewidth = 0.7,
               inherit.aes = FALSE) +
  geom_point(data = leg_refpt, aes(x = x, y = y), shape = 21, size = 3.4,
             stroke = 1.0, fill = "white", colour = "grey25", inherit.aes = FALSE) +
  geom_text(data = leg_txt, aes(x = x, y = y, label = label),
            hjust = 0, vjust = 0.5, family = font_fam, size = 4.5,
            colour = "grey15", inherit.aes = FALSE)

if (metric_in_legend) {
  p <- p + geom_point(data = leg_ablpt, aes(x = x, y = y), shape = 19, size = 4.0,
                      colour = unname(metric_cols[as.character(leg_ablpt$metric)]),
                      inherit.aes = FALSE)
}

p <- p +
  facet_wrap(~ metric, nrow = 1, scales = "free_x") +
  coord_cartesian(ylim = c(Y_BOT, Y_TOP), expand = FALSE) +
  labs(x = NULL, y = NULL,
       title = plot_title) +
  theme_bw(base_size = 16, base_family = font_fam) +
  theme(text               = element_text(family = font_fam),
        panel.grid.major.y = element_blank(),
        panel.grid.minor   = element_blank(),
        plot.title         = element_text(face = "bold", hjust = 0.5, size = 20),
        axis.title.x       = element_text(size = 16),
        axis.text          = element_text(colour = "grey10", size = 15),
        strip.background   = element_rect(fill = "grey94", colour = "grey60"),
        strip.text         = element_text(face = "bold", size = 17, colour = "grey10"),
        panel.spacing.x    = unit(1.1, "lines"))

dir.create(dirname(png_out), recursive = TRUE, showWarnings = FALSE)

save_png <- function(plot, file, width = 11.5, height = 6.0) {
  if (requireNamespace("ragg", quietly = TRUE)) {
    ok <- tryCatch({
      ragg::agg_png(file, width = width, height = height, units = "in",
                    res = 300, background = "white")
      print(plot)
      grDevices::dev.off()
      TRUE
    }, error = function(e) {
      try(grDevices::dev.off(), silent = TRUE)
      FALSE
    })
    if (ok) return(invisible(TRUE))
  }
  grDevices::png(file, width = width, height = height, units = "in", res = 300,
                 type = "cairo", bg = "white", family = font_fam)
  print(plot)
  grDevices::dev.off()
  invisible(TRUE)
}

save_png(p, png_out)
message("saved: ", png_out)

print(dum[order(dum$metric, dum$model),
          c("model", "metric", "n", "med", "ref_med", "delta")],
      row.names = FALSE)
