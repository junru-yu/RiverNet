#!/usr/bin/env Rscript
# Purpose: Compare monthly RiverNet, LSTM, and no-pretraining discharge predictions with GloFAS at ungauged segments.
# Set the three model input paths and choose the inlet and outlet segments.

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(gridExtra)
  library(gtable)
  library(grid)
})

src_rivernet <- "E:/dr/riverNet/Q_pred_all_final/csv/pred_all.parquet"
src_lstm     <- "E:/dr/riverNet/Q_pred_all_final/csv/2030008500nograph.parquet"
src_nopt     <- "E:/dr/riverNet/Q_pred_all_final/csv/2030008500_nopt.parquet"

models <- c("RiverNet", "LSTM", "No Pretraining")
srcs   <- c("RiverNet"       = src_rivernet,
            "LSTM"           = src_lstm,
            "No Pretraining" = src_nopt)

seg_ids  <- c("20539971", "20546972")
seg_tags <- c("20539971" = "Inlet",
              "20546972" = "Outlet")

q_vars <- c("Q_pred", "Q_glo")

date_breaks_years <- 10

output_dir  <- "E:/dr/riverNet/Q_pred_all_final/plot/discharge_time_series"
output_name <- paste0("discharge_ts_3models_seg_",
                      paste(seg_ids, collapse = "_"), ".png")
output_path <- file.path(output_dir, output_name)

fig_width   <- 17
fig_height  <- 12.5
dpi         <- 500
font_family <- "Times New Roman"

fs_header <- 26    
fs_rowlab <- 24    
fs_axis   <- 18    
fs_legend <- 28    

legend_pad_top <- 8   

as_month_date <- function(x) {
  if (inherits(x, "Date")) return(x)
  if (inherits(x, c("POSIXct", "POSIXlt"))) {
    tz <- attr(x, "tzone")
    if (is.null(tz) || !nzchar(tz[1])) tz <- "UTC"
    return(as.Date(format(x, "%Y-%m-01", tz = tz[1])))
  }
  x <- trimws(as.character(x))
  x <- ifelse(grepl("^\\d{4}-\\d{1,2}$", x),
              paste0(sub("^(\\d{4})-(\\d)$", "\\1-0\\2", x), "-01"),
              x)
  as.Date(x)
}

read_q <- function(path, ids) {
  if (!file.exists(path)) stop("File not found: ", path)

  ids_chr <- as.character(ids)

  if (grepl("\\.parquet$", path, ignore.case = TRUE)) {
    ds <- arrow::open_dataset(path)

    if (!"seg_id_nat" %in% names(ds)) {
      cand <- intersect(c("HYRIV_ID", "hy_hybas", "seg_id", "reach_id",
                          "COMID", "LINKNO"), names(ds))
      if (!length(cand)) {
        stop("Source file has neither seg_id_nat nor a recognisable segment ID column: ", path)
      }
      ds <- dplyr::rename(ds, seg_id_nat = dplyr::all_of(cand[1]))
    }
    if (!"date" %in% names(ds)) stop("Source file has no date column: ", path)

    keep <- intersect(c("basin", "seg_id_nat", "date", "Q_pred", "Q_glo"),
                      names(ds))

    grab <- function(idv) {
      tryCatch(
        ds %>%
          dplyr::select(dplyr::all_of(keep)) %>%
          dplyr::filter(seg_id_nat %in% idv) %>%
          dplyr::collect(),
        error = function(e) NULL
      )
    }

    out <- grab(ids_chr)
    if (is.null(out) || nrow(out) == 0) {
      ids_num <- suppressWarnings(as.numeric(ids_chr))
      ids_num <- ids_num[!is.na(ids_num)]
      if (length(ids_num)) {
        out2 <- grab(ids_num)
        if (!is.null(out2) && nrow(out2) > 0) out <- out2
      }
    }
    if (is.null(out)) out <- data.frame()
    return(out)
  }

  d <- readr::read_csv(path, show_col_types = FALSE, progress = FALSE)
  d[as.character(d$seg_id_nat) %in% ids_chr, , drop = FALSE]
}

clean_q <- function(d) {
  if (is.null(d) || !nrow(d)) return(NULL)
  d %>%
    dplyr::mutate(
      seg_id_nat = as.character(seg_id_nat),
      date       = as_month_date(date),
      dplyr::across(dplyr::any_of(c("Q_pred", "Q_glo")), as.numeric)
    ) %>%
    dplyr::filter(!is.na(seg_id_nat), !is.na(date))
}

cat("Reading sources ...\n")
dat <- lapply(models, function(m) {
  cat(sprintf("  [%s] %s\n", m, srcs[[m]]))
  clean_q(read_q(srcs[[m]], seg_ids))
})
names(dat) <- models

found <- unique(unlist(lapply(dat, function(d) if (is.null(d)) character(0) else d$seg_id_nat)))
miss  <- setdiff(seg_ids, found)
if (length(miss)) {
  warning("These segments have no data in any of the three files, so their panels stay empty: ",
          paste(miss, collapse = ", "), call. = FALSE)
}
for (m in models) {
  if (is.null(dat[[m]])) {
    warning(sprintf("No data could be read from the file for model %s", m), call. = FALSE)
    next
  }
  m_miss <- setdiff(seg_ids, unique(dat[[m]]$seg_id_nat))
  if (length(m_miss)) {
    warning(sprintf("Model %s is missing segments: %s", m, paste(m_miss, collapse = ", ")),
            call. = FALSE)
  }
}

ref <- dat[["RiverNet"]]
glo_ref <- NULL
if (!is.null(ref) && "Q_glo" %in% names(ref)) {
  glo_ref <- ref %>% dplyr::select(seg_id_nat, date, Q_glo_ref = Q_glo)
} else {
  warning("pred_all.parquet has no Q_glo; using each model file's own Q_glo", call. = FALSE)
}

date_union <- dplyr::bind_rows(lapply(dat, function(d) {
  if (is.null(d)) NULL else dplyr::select(d, seg_id_nat, date)
})) %>%
  dplyr::distinct()

if (!nrow(date_union)) {
  stop("None of the three files has data for segment ", paste(seg_ids, collapse = " / "),
       "; check seg_ids or the source file paths")
}

pred_long <- dplyr::bind_rows(lapply(models, function(m) {
  d <- dat[[m]]
  if (is.null(d) || !"Q_pred" %in% names(d)) return(NULL)
  d %>% dplyr::select(seg_id_nat, date, Q_pred) %>% dplyr::mutate(model = m)
}))

glo_long <- dplyr::bind_rows(lapply(models, function(m) {
  d <- dat[[m]]
  if (is.null(d) || !"Q_glo" %in% names(d)) return(NULL)
  d %>% dplyr::select(seg_id_nat, date, Q_glo) %>% dplyr::mutate(model = m)
}))

panel <- tidyr::crossing(model = models, date_union)
panel$seg_id_nat <- as.character(panel$seg_id_nat)

if (!is.null(pred_long) && nrow(pred_long)) {
  panel <- dplyr::left_join(panel, pred_long,
                            by = c("model", "seg_id_nat", "date"))
}
if (!"Q_pred" %in% names(panel)) panel$Q_pred <- NA_real_

if (!is.null(glo_long) && nrow(glo_long)) {
  panel <- dplyr::left_join(panel, glo_long,
                            by = c("model", "seg_id_nat", "date"))
}
if (!"Q_glo" %in% names(panel)) panel$Q_glo <- NA_real_

if (!is.null(glo_ref)) {
  panel <- panel %>%
    dplyr::left_join(glo_ref, by = c("seg_id_nat", "date")) %>%
    dplyr::mutate(Q_glo = dplyr::coalesce(Q_glo_ref, Q_glo)) %>%
    dplyr::select(-Q_glo_ref)
}

panel <- panel %>%
  dplyr::filter(!(is.na(Q_pred) & is.na(Q_glo))) %>%
  dplyr::arrange(model, seg_id_nat, date)

cat("\nValid data points (model x segment):\n")
cnt <- panel %>%
  dplyr::group_by(model, seg_id_nat) %>%
  dplyr::summarise(n_pred = sum(!is.na(Q_pred)),
                   n_glo  = sum(!is.na(Q_glo)),
                   .groups = "drop")
print(as.data.frame(cnt))

panel <- panel %>%
  dplyr::mutate(model      = factor(model, levels = models),
                seg_id_nat = factor(seg_id_nat, levels = seg_ids))

label_map <- c(Q_glo  = "GloFAS-ERA5",
               Q_pred = "Prediction")

series_levels <- c("GloFAS-ERA5", "Prediction")

series_cols <- c("GloFAS-ERA5" = "#02B7A6",   
                 "Prediction" = "#000000")    

df_long <- panel %>%
  tidyr::pivot_longer(cols = dplyr::all_of(q_vars),
                      names_to = "var", values_to = "Q") %>%
  dplyr::mutate(series = factor(unname(label_map[var]), levels = series_levels))

x_lim <- range(panel$date, na.rm = TRUE)

create_plot <- function(seg_id, model_name, show_y_title = FALSE, legend = FALSE) {
  seg_id     <- as.character(seg_id)
  model_name <- as.character(model_name)

  d <- df_long %>%
    dplyr::filter(as.character(seg_id_nat) == seg_id,
                  as.character(model) == model_name)

  p <- ggplot(d, aes(x = date, y = Q, colour = series)) +
    geom_line(linewidth = 0.9, na.rm = TRUE) +
    scale_colour_manual(name = NULL, values = series_cols, drop = FALSE) +
    scale_x_date(limits = x_lim,
                 date_breaks = paste(date_breaks_years, "years"),
                 date_labels = "%Y",
                 expand = expansion(mult = c(0.01, 0.01))) +
    scale_y_continuous(expand = expansion(mult = c(0.04, 0.06))) +
    labs(x = NULL,
         y = if (show_y_title) expression(Discharge~(m^3~s^-1)) else NULL) +
    theme_classic(base_family = font_family, base_size = fs_axis) +
    theme(
      panel.border       = element_rect(colour = "black", fill = NA, linewidth = 0.9),
      panel.background   = element_rect(fill = "white", colour = NA),
      plot.background    = element_rect(fill = "white", colour = NA),
      panel.grid.major.y = element_line(colour = "grey90", linewidth = 0.3),
      axis.text.x        = element_text(size = fs_axis, colour = "black"),
      axis.text.y        = element_text(size = fs_axis, colour = "black",
                                        angle = 90, hjust = 0.5),
      axis.title.x       = element_blank(),
      axis.title.y       = if (show_y_title) {
        element_text(size = fs_axis, angle = 90, margin = margin(r = 6))
      } else {
        element_blank()
      },
      axis.ticks         = element_line(colour = "black"),
      plot.margin        = margin(4, 10, 6, 8)
    )

  if (legend) {
    p <- p + theme(
      legend.position    = "top",
      legend.text        = element_text(size = fs_legend),
      legend.key.width   = unit(3.2, "cm"),
      legend.key.height  = unit(1.2, "cm"),
      legend.spacing.x   = unit(0.9, "cm"),
      legend.margin      = margin(0, 0, 0, 0),
      legend.box.margin  = margin(0, 0, 0, 0),
      legend.box.spacing = unit(0.05, "cm")
    )
  } else {
    p <- p + theme(legend.position = "none")
  }

  p
}

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

n_seg <- length(seg_ids)
n_row <- length(models)

panels <- list()
for (m in models) {
  for (s in seg_ids) {
    panels[[length(panels) + 1L]] <- create_plot(s, m, show_y_title = (s == seg_ids[1]))
  }
}

header_grobs <- lapply(seg_ids, function(s) {
  tag <- unname(seg_tags[s])
  lab <- if (length(tag) && !is.na(tag)) paste(tag, "seg", s) else as.character(s)
  textGrob(lab, gp = gpar(fontsize = fs_header, fontface = "bold",
                          fontfamily = font_family, col = "black"))
})

row_grobs <- lapply(models, function(m) {
  textGrob(m, rot = 90,
           gp = gpar(fontsize = fs_rowlab, fontface = "bold",
                     fontfamily = font_family, col = "black"))
})

grob_list <- list()
layout    <- matrix(NA_integer_, nrow = n_row + 1L, ncol = n_seg + 1L)

for (j in seq_len(n_seg)) {
  grob_list[[length(grob_list) + 1L]] <- header_grobs[[j]]
  layout[1L, j + 1L] <- length(grob_list)
}

k <- 0L
for (i in seq_len(n_row)) {
  grob_list[[length(grob_list) + 1L]] <- row_grobs[[i]]
  layout[i + 1L, 1L] <- length(grob_list)

  for (j in seq_len(n_seg)) {
    k <- k + 1L
    grob_list[[length(grob_list) + 1L]] <- panels[[k]]
    layout[i + 1L, j + 1L] <- length(grob_list)
  }
}

open_device <- function() {
  if (requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_png(output_path, width = fig_width, height = fig_height,
                  units = "in", res = dpi, background = "white")
  } else {
    png(filename = output_path, width = fig_width, height = fig_height,
        units = "in", res = dpi, bg = "white", type = "cairo",
        family = font_family)
  }
}
open_device()

legend_grob <- gtable::gtable_filter(
  ggplot2::ggplotGrob(create_plot(seg_ids[1], models[1], legend = TRUE)),
  "guide-box"
)

legend_grob <- gtable::gtable_add_padding(
  legend_grob,
  unit(c(legend_pad_top, 0, 0, 0), "mm")
)

gridExtra::grid.arrange(
  grobs         = grob_list,
  layout_matrix = layout,
  widths        = c(0.9, rep(10, n_seg)),
  heights       = c(1.2, rep(10, n_row)),
  top           = legend_grob
)

invisible(dev.off())

cat("\nPlot saved to:", output_path, "\n")
cat(sprintf("rows (models):   %s\ncols (segments): %s\n",
            paste(models, collapse = " / "), paste(seg_ids, collapse = " / ")))
