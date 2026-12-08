#!/usr/bin/env Rscript
# Purpose: Plot monthly discharge series for selected gauged river segments.
# Set file_path to pred_all.parquet and choose seg_ids.

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(gtable)
  library(gridExtra)
  library(grid)
})

file_path <- "E:/dr/riverNet/Q_pred_all_final/csv/pred_all.parquet"

seg_ids <- c("20133089","20257440", "20221043",  "20369402", "20440695")

grdc_ids <- c("20133089" = "6970705","20257440" = "6976450","20221043" = "6975050",
              "20369402" = "6140481","20440695" = "6935300")

n_col <- 2

split_keep <- NULL

show_q_pred_pt <- FALSE

shade_test <- FALSE

x_lim_manual <- NULL

date_breaks_years <- 10
fig_width  <- 20
fig_height <- 12
dpi        <- 500

font_family <- "Times New Roman"

output_dir  <- "E:/dr/riverNet/Q_pred_all_final/plot/discharge_time_series"
run_tag     <- tools::file_path_sans_ext(basename(file_path))   
output_name <- paste0("all_stations_", run_tag, ".png")
output_path <- file.path(output_dir, output_name)

read_q <- function(path, ids) {
  if (grepl("\\.parquet$", path, ignore.case = TRUE)) {
    ds <- arrow::open_dataset(path)
    keep <- intersect(c("basin", "seg_id_nat", "date",
                        "Q_pred", "Q_pred_pt", "Q_obs", "Q_glo", "split"),
                      names(ds))
    if (!all(c("seg_id_nat", "date") %in% keep)) {
      stop("Source file is missing the seg_id_nat or date column: ", path)
    }
    ds %>%
      dplyr::select(dplyr::all_of(keep)) %>%
      dplyr::filter(seg_id_nat %in% ids) %>%
      dplyr::collect()
  } else {
    d <- readr::read_csv(path, show_col_types = FALSE, progress = FALSE)
    d[as.character(d$seg_id_nat) %in% ids, , drop = FALSE]
  }
}

as_month_date <- function(x) {
  if (inherits(x, "Date")) return(x)
  if (inherits(x, c("POSIXct", "POSIXlt"))) {
    return(as.Date(format(x, "%Y-%m-01")))
  }
  x <- trimws(as.character(x))
  x <- ifelse(grepl("^\\d{4}-\\d{1,2}$", x),
              paste0(sub("^(\\d{4})-(\\d)$", "\\1-0\\2", x), "-01"),
              x)
  as.Date(x)
}

series_levels <- c("GloFAS-ERA5", "RiverNet", "Observation")
series_cols   <- c("GloFAS-ERA5" = "#02B7A6",   
                   "RiverNet"     = "#000000",    
                   "Observation"  = "#F76B60")    
series_lty    <- c("GloFAS-ERA5" = "solid",
                   "RiverNet"     = "solid",
                   "Observation"  = "dashed")

col_map <- c(Q_glo = "GloFAS-ERA5", Q_pred = "RiverNet", Q_obs = "Observation")
if (show_q_pred_pt) {
  col_map <- c(col_map, Q_pred_pt = "RiverNet-pretrain")
  series_levels <- c(series_levels, "RiverNet-pretrain")
  series_cols <- c(series_cols, "RiverNet-pretrain" = "#8491B4B2")
  series_lty  <- c(series_lty,  "RiverNet-pretrain" = "dotdash")
}

cat("Reading:", file_path, "\n")
raw <- read_q(file_path, as.character(seg_ids))

if (nrow(raw) == 0) stop("No data left after filtering by seg_ids; check the segment IDs")

df <- raw %>%
  mutate(
    seg_id_nat = as.character(seg_id_nat),
    date       = as_month_date(date),
    across(any_of(c("Q_pred", "Q_pred_pt", "Q_obs", "Q_glo")), as.numeric)
  )

missing_ids <- setdiff(as.character(seg_ids), unique(df$seg_id_nat))
if (length(missing_ids)) {
  warning("These segments have no data in the source file: ", paste(missing_ids, collapse = ", "))
}

if (!is.null(split_keep) && "split" %in% names(df)) {
  df <- df %>% filter(split %in% split_keep)
}

df_long <- df %>%
  select(seg_id_nat, date, any_of(names(col_map))) %>%
  pivot_longer(cols = any_of(names(col_map)), names_to = "var", values_to = "Q") %>%
  mutate(series     = factor(unname(col_map[var]), levels = series_levels),
         seg_id_nat = as.character(seg_id_nat)) %>%
  select(-var)

test_span <- NULL
if (shade_test && "split" %in% names(df)) {
  test_span <- df %>%
    filter(split == "test") %>%
    group_by(seg_id_nat) %>%
    summarise(xmin = min(date), xmax = max(date), .groups = "drop")
}

x_lim <- if (!is.null(x_lim_manual)) {
  as.Date(x_lim_manual)
} else {
  range(df$date, na.rm = TRUE)
}

station_label <- function(id) {
  id  <- as.character(id)
  lab <- unname(grdc_ids[id])
  if (length(lab) == 0L || is.na(lab)) id else lab
}

create_plot <- function(seg_id, legend = FALSE, label_size = 10) {
  seg_id <- as.character(seg_id)
  d  <- df_long %>% filter(seg_id_nat == seg_id)
  sp <- if (!is.null(test_span)) test_span %>% filter(seg_id_nat == seg_id) else NULL

  p <- ggplot(d, aes(x = date, y = Q, colour = series, linetype = series))

  if (!is.null(sp) && nrow(sp) == 1) {
    p <- p + annotate("rect",
                      xmin = sp$xmin, xmax = sp$xmax,
                      ymin = -Inf, ymax = Inf,
                      fill = "grey85", alpha = 0.5)
  }

  p <- p +
    geom_line(linewidth = 0.8, na.rm = TRUE) +
    scale_colour_manual(name = "", values = series_cols, drop = FALSE) +
    scale_linetype_manual(name = "", values = series_lty, drop = FALSE) +
    scale_x_date(
      limits = x_lim,
      date_breaks = paste(date_breaks_years, "years"),
      date_labels = "%Y"
    ) +
    annotate("text",
             x = x_lim[1], y = Inf,
             label = station_label(seg_id),
             hjust = 0, vjust = 1.5,
             size = label_size,
             fontface = "bold") +
    theme_classic(base_family = font_family) +
    theme(
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
      panel.background = element_rect(fill = "white", color = NA),
      plot.background = element_rect(fill = "white", color = NA),
      axis.text.x = element_text(angle = 0, hjust = 0.5, size = 20),
      axis.text.y = element_text(angle = 90, hjust = 0.5, size = 20),
      axis.title.x = element_blank(),
      axis.title.y = element_blank(),
      plot.title = element_blank(),
      panel.grid.major.y = element_line(color = "grey90", linewidth = 0.3),
      plot.margin = margin(2, 10, 8, 10)
    )

  if (legend) {
    p <- p + theme(
      legend.position     = "top",
      legend.text         = element_text(size = 28),
      legend.key.width    = unit(2.5, "cm"),
      legend.spacing.x    = unit(0.8, "cm"),
      legend.margin       = margin(0, 0, 0, 0),
      legend.box.margin   = margin(0, 0, 0, 0),
      legend.box.spacing  = unit(0.05, "cm")
    )
  } else {
    p <- p + theme(legend.position = "none")
  }

  p
}

panel_ids <- intersect(as.character(seg_ids), unique(df_long$seg_id_nat))
plots <- lapply(panel_ids, create_plot)
names(plots) <- panel_ids

make_layout <- function(n, nc = n_col) {
  nr <- ceiling(n / nc)
  idx <- rep(NA_integer_, nr * nc)
  idx[seq_len(n)] <- seq_len(n)
  matrix(idx, nrow = nr, byrow = TRUE)
}

layout_matrix <- make_layout(length(plots))

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

if (requireNamespace("ragg", quietly = TRUE)) {
  ragg::agg_png(output_path, width = fig_width, height = fig_height,
                units = "in", res = dpi, background = "white")
} else {
  png(filename = output_path, width = fig_width, height = fig_height,
      units = "in", res = dpi, bg = "white", type = "cairo", family = font_family)
}

legend <- gtable::gtable_filter(
  ggplot2::ggplotGrob(create_plot(panel_ids[1], legend = TRUE)),
  "guide-box"
)

gridExtra::grid.arrange(
  grobs = plots,
  layout_matrix = layout_matrix,
  top = legend
)
invisible(dev.off())

cat("Plot saved to:", output_path, "\n")
cat(sprintf("panels: %d    segments: %s\n", length(plots),
            paste(names(plots), collapse = ", ")))
