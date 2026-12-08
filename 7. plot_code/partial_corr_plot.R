# Purpose: Plot basin-level partial correlations for discharge, including control-set sensitivity and agreement with observations.
# Set PARQUET to pred_add_all.parquet and choose OUT_DIR.

suppressPackageStartupMessages({
  library(arrow)      
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(patchwork)
})

PARQUET <- "E:/dr/riverNet/Q_pred_all_final/csv/pred_add_all.parquet"
OUT_DIR <- "E:/dr/riverNet/Q_pred_all_final/plot"

VARS    <- c("tp", "pev", "t2m", "sd", "sm", "lai")
CLIM    <- c("tp", "pev", "t2m", "sd")   
TARGETS <- c("Q_pred", "Q_obs")
MIN_N   <- 30        
LOG_Q   <- FALSE     

SIZE_A  <- c(7.2, 3.15)
SIZE_B  <- c(7.2, 5.2)
SIZE_AB <- c(7.2, 7.9)
DPI     <- 600

C_NOCTRL <- "#7F9BB3"   
C_CLIM   <- "#1F6F6B"   
C_FULL   <- "#B4472E"   
C_SAME   <- "#22716D"   
C_FLIP   <- "#AF4B34"   

LABEL <- c(tp = "TP", pev = "PET", t2m = "T2M", sd = "SD", sm = "SM", lai = "LAI")

if (.Platform$OS.type == "windows") {
  try(grDevices::windowsFonts(TNR = grDevices::windowsFont("Times New Roman")),
      silent = TRUE)
  FONT <- "TNR"
} else {
  FONT <- "serif"
}

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

aggregate_basin_month <- function(ds, only_obs = FALSE) {
  x <- ds
  if (only_obs) x <- dplyr::filter(x, !is.na(Q_obs))

  x %>%
    dplyr::select(basin, date, Q_pred, Q_obs, tp, pev, t2m, sd, sm, lai) %>%
    dplyr::group_by(basin, date) %>%
    dplyr::summarise(
      Q_pred = mean(Q_pred, na.rm = TRUE),
      Q_obs  = mean(Q_obs,  na.rm = TRUE),
      tp     = mean(tp,     na.rm = TRUE),
      pev    = mean(pev,    na.rm = TRUE),
      t2m    = mean(t2m,    na.rm = TRUE),
      sd     = mean(sd,     na.rm = TRUE),
      sm     = mean(sm,     na.rm = TRUE),
      lai    = mean(lai,    na.rm = TRUE),
      .groups = "drop"
    ) %>%
    dplyr::collect() %>%
    as.data.frame()
}

pcorr <- function(R, i, j, ctrl) {
  idx <- c(i, j, ctrl)
  P <- tryCatch(solve(R[idx, idx]), error = function(e) MASS::ginv(R[idx, idx]))
  r <- -P[1, 2] / sqrt(max(P[1, 1] * P[2, 2], 1e-30))
  max(min(r, 1), -1)
}

basin_stats <- function(bm) {
  out <- list(); k <- 0L
  for (tg in TARGETS) {
    for (b in sort(unique(bm$basin))) {
      d <- bm[bm$basin == b, c(tg, VARS), drop = FALSE]
      d <- d[stats::complete.cases(d), , drop = FALSE]
      if (nrow(d) < MIN_N) next
      if (LOG_Q) d[[tg]] <- log10(1 + pmax(d[[tg]], 0))
      R <- suppressWarnings(stats::cor(as.matrix(d)))
      if (anyNA(R)) next

      idx <- stats::setNames(seq_along(VARS) + 1L, VARS)
      for (v in VARS) {
        j <- idx[[v]]
        k <- k + 1L
        out[[k]] <- data.frame(
          basin    = b,
          target   = tg,
          variable = v,
          n        = nrow(d),
          r_none   = R[1, j],
          r_climate = pcorr(R, 1, j, setdiff(idx[CLIM], j)),
          r_full    = pcorr(R, 1, j, setdiff(idx[VARS], j)),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  dplyr::bind_rows(out)
}

build_pair <- function(df_obs) {
  a <- df_obs[df_obs$target == "Q_pred", c("basin", "variable", "n", "r_full")]
  o <- df_obs[df_obs$target == "Q_obs",  c("basin", "variable", "n", "r_full")]
  p <- merge(a, o, by = c("basin", "variable"), suffixes = c("_pred", "_obs"))
  p$r_diff    <- p$r_full_pred - p$r_full_obs
  p$abs_r_diff <- abs(p$r_diff)
  p$sign_agree <- sign(p$r_full_pred) == sign(p$r_full_obs)
  p
}

theme_pub <- function() {
  theme_bw(base_family = FONT, base_size = 9) +
    theme(
      panel.grid.major.y = element_line(colour = "grey88", linewidth = 0.25,
                                        linetype = "22"),
      panel.grid.major.x = element_blank(),
      panel.grid.minor   = element_blank(),
      panel.border       = element_rect(colour = "black", linewidth = 0.5),
      axis.text          = element_text(colour = "black"),
      axis.title         = element_text(face = "bold"),
      strip.background   = element_blank(),
      strip.text         = element_text(face = "bold", size = 9),
      legend.key         = element_blank(),
      legend.background  = element_blank()
    )
}

plot_a <- function(df) {
  d <- df %>%
    tidyr::pivot_longer(c(r_none, r_climate, r_full),
                        names_to = "spec", values_to = "r") %>%
    dplyr::group_by(target, variable, spec) %>%
    dplyr::summarise(m = median(r), .groups = "drop") %>%
    dplyr::mutate(
      spec = factor(spec, levels = c("r_none", "r_climate", "r_full"),
                    labels = c("No control", "Climate-only",
                               "Full (5 covariates)")),
      variable = factor(variable, levels = VARS, labels = LABEL[VARS]),
      target = factor(target, levels = TARGETS,
                      labels = c("RiverNet-predicted Q", "Observed Q"))
    )

  ggplot(d, aes(x = variable, y = m, group = spec,
                colour = spec, shape = spec, linetype = spec)) +
    geom_hline(yintercept = 0, colour = "grey20", linewidth = 0.4) +
    geom_vline(xintercept = length(CLIM) + 0.5,
               colour = "grey65", linetype = "22", linewidth = 0.3) +
    geom_line(linewidth = 0.6) +
    geom_point(size = 1.9, stroke = 0.7) +
    facet_wrap(~target, nrow = 1) +
    scale_colour_manual(values = c("No control" = C_NOCTRL,
                                   "Climate-only" = C_CLIM,
                                   "Full (5 covariates)" = C_FULL), name = NULL) +
    scale_shape_manual(values = c("No control" = 1,
                                  "Climate-only" = 15,
                                  "Full (5 covariates)" = 18), name = NULL) +
    scale_linetype_manual(values = c("No control" = "dashed",
                                     "Climate-only" = "solid",
                                     "Full (5 covariates)" = "solid"), name = NULL) +
    scale_y_continuous(limits = c(-0.33, 0.42),
                       breaks = round(seq(-0.3, 0.4, 0.1), 1),
                       labels = function(x) sprintf("%.1f", x)) +
    labs(x = NULL, y = expression("Median partial " * italic(r))) +
    theme_pub() +
    theme(legend.position = "bottom",
          legend.margin = margin(t = -4),
          axis.title.y = element_text(margin = margin(r = 4)))
}

plot_b <- function(pair) {
  pair <- pair %>%
    dplyr::mutate(variable = factor(variable, levels = VARS, labels = LABEL[VARS]),
                  sign_agree = factor(ifelse(sign_agree, "Same sign", "Sign flip"),
                                      levels = c("Same sign", "Sign flip")))

  ann <- pair %>%
    dplyr::group_by(variable) %>%
    dplyr::summarise(
      r  = stats::cor(r_full_pred, r_full_obs),
      dd = stats::median(abs_r_diff),
      .groups = "drop"
    ) %>%
    dplyr::mutate(label = sprintf("r = %.2f\n|\u0394r| = %.2f", r, dd))

  band <- expand.grid(variable = levels(pair$variable),
                      x = c(-0.8, 0.8), stringsAsFactors = FALSE) %>%
    dplyr::mutate(variable = factor(variable, levels = levels(pair$variable)),
                  ymin = x - 0.2, ymax = x + 0.2)

  ggplot(pair, aes(x = r_full_pred, y = r_full_obs)) +
    geom_ribbon(data = band, aes(x = x, ymin = ymin, ymax = ymax),
                inherit.aes = FALSE, fill = "grey93") +
    geom_abline(slope = 1, intercept = 0, colour = "grey55",
                linetype = "22", linewidth = 0.4) +
    geom_hline(yintercept = 0, colour = "grey20", linewidth = 0.3) +
    geom_vline(xintercept = 0, colour = "grey20", linewidth = 0.3) +
    geom_point(aes(colour = sign_agree), size = 1.6, alpha = 0.9) +
    geom_text(data = ann, aes(x = -0.78, y = 0.80, label = label),
              inherit.aes = FALSE, hjust = 0, vjust = 1,
              size = 2.35, colour = "grey15", lineheight = 0.95) +
    facet_wrap(~variable, ncol = 3) +
    coord_equal(xlim = c(-0.85, 0.85), ylim = c(-0.85, 0.85), expand = FALSE) +
    scale_colour_manual(values = c("Same sign" = C_SAME, "Sign flip" = C_FLIP),
                        name = NULL) +
    scale_x_continuous(breaks = c(-0.5, 0, 0.5)) +
    scale_y_continuous(breaks = c(-0.5, 0, 0.5)) +
    labs(x = expression(italic(r)~"(RiverNet " * italic(Q) * ")"),
         y = expression(italic(r)~"(observed " * italic(Q) * ")")) +
    theme_pub() +
    theme(legend.position = "bottom",
          panel.spacing = unit(4, "mm"))
}

main <- function() {
  cat("1/4 opening parquet ...\n")
  ds <- arrow::open_dataset(PARQUET)

  cat("2/4 aggregating to basin-month (all samples) ...\n")
  bm_all <- aggregate_basin_month(ds, only_obs = FALSE)
  cat(sprintf("    %d basins, %d basin-month rows\n",
              length(unique(bm_all$basin)), nrow(bm_all)))

  cat("3/4 aggregating to basin-month (observed segment-months only) ...\n")
  bm_obs <- aggregate_basin_month(ds, only_obs = TRUE)

  cat("4/4 computing partial correlations ...\n")
  df_all <- basin_stats(bm_all)
  df_obs <- basin_stats(bm_obs)
  pair   <- build_pair(df_obs)

  p_a <- plot_a(df_all)
  p_b <- plot_b(pair)

  ggsave(file.path(OUT_DIR, "fig10a_control_set.png"),
         p_a, width = SIZE_A[1], height = SIZE_A[2], dpi = DPI, bg = "white")
  ggsave(file.path(OUT_DIR, "fig10b_obs_vs_pred.png"),
         p_b, width = SIZE_B[1], height = SIZE_B[2], dpi = DPI, bg = "white")

  p_ab <- p_a / p_b +
    plot_layout(heights = c(1, 1.85)) +
    plot_annotation(tag_levels = list(c("a.", "b."))) &
    theme(plot.tag = element_text(face = "bold", size = 14, family = FONT))

  ggsave(file.path(OUT_DIR, "fig10_ab.png"),
         p_ab, width = SIZE_AB[1], height = SIZE_AB[2], dpi = DPI, bg = "white")

  cat("\n=== Panel a: median partial correlation (no control / climate-only / full) ===\n")
  print(as.data.frame(
    df_all %>%
      dplyr::group_by(target, variable) %>%
      dplyr::summarise(r_none    = round(median(r_none), 3),
                       r_climate = round(median(r_climate), 3),
                       r_full    = round(median(r_full), 3), .groups = "drop")
  ))

  cat("\n=== Panel b: observation-prediction consistency ===\n")
  print(as.data.frame(
    pair %>%
      dplyr::group_by(variable) %>%
      dplyr::summarise(r_pred  = round(median(r_full_pred), 3),
                       r_obs   = round(median(r_full_obs), 3),
                       absdiff = round(median(abs_r_diff), 3),
                       agree   = paste0(round(100 * mean(sign_agree)), "%"),
                       .groups = "drop")
  ))

  cat("\nWritten:\n  ", file.path(OUT_DIR, "fig10_ab.png"),
      "\n  ", file.path(OUT_DIR, "fig10a_control_set.png"),
      "\n  ", file.path(OUT_DIR, "fig10b_obs_vs_pred.png"), "\n")
}

main()
