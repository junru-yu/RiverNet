#!/usr/bin/env Rscript
# Purpose: Map river discharge trends across the four seasons.
# Set CSV_PATH to the results from mk_trend.py --agg all and configure the map and output paths.

suppressPackageStartupMessages({
  library(sf)
  library(ggplot2)
  library(dplyr)
  library(grid)
  library(patchwork)
})

CSV_PATH  <- "E:/dr/riverNet/Q_pred_all_final/csv/mk_trend_results.csv"
MIN_YEARS <- 35

SIG_COL <- "p_hrao"
ALPHA   <- 0.05

SEASONS <- c("spring", "summer", "autumn", "winter")
SEASON_LABEL <- c(spring = "Spring", summer = "Summer",
                  autumn = "Autumn", winter = "Winter")

VARS <- c("Q_pred", "Q_glo", "Q_obs")
VAR_LABEL <- c(Q_pred = "Q_RiverNet",
               Q_glo  = "Q_GloFAS-ERA5",
               Q_obs  = "Q_Obs")

RIVERS_SHP   <- "E:/dr/riverNet/basin/eu_lev03_monthly/eu_lev03_major_rivers.shp"
MOUNTAIN_SHP <- "E:/dr/riverNet/basin/montain/eu_mountain.shp"
BASIN_SHP    <- "E:/dr/riverNet/basin/basin/eu_lev02.shp"
OUT_DIR      <- "E:/dr/riverNet/Q_pred_all_final/plot/discharge_trend_analysis/mk_seasonal"

TARGET_CRS <- 3035L

EXTENT_MODE <- "manual"
MAP_LON <- c(-11, 42)
MAP_LAT <- c(35, 72)
PAD_DEG <- 0.8

GRATICULE_LON <- seq(-10, 55, by = 20)
GRATICULE_LAT <- seq(35, 70, by = 10)

DRAW_NONSIG  <- TRUE
NONSIG_COLOR <- "grey85"
NONSIG_LWD   <- 0.15
SIG_LWD      <- 0.45

LIM_Q        <- c(0.05, 0.95)
LIM_FALLBACK <- c(pct = 15, raw = 50)

UNIFIED_ACROSS_VARS <- TRUE

SHOW_SEASON_LABEL <- TRUE
SEASON_LABEL_PT   <- 30
SEASON_LABEL_PAD  <- c(x = 0.012, y = 0.02)

SHOW_MOUNTAIN      <- FALSE
SHOW_BASIN_OUTLINE <- TRUE

LEGEND_BARWIDTH_CM  <- 24
LEGEND_BARHEIGHT_CM <-1

FIG  <- list(w = 20, h = 16, dpi = 300)
FONT <- "Times New Roman"

PT_PER_MM <- 72.27 / 25.4
pt2mm <- function(pt) pt / PT_PER_MM

WIN <- list(lon = MAP_LON, lat = MAP_LAT)

get_blue_red_palette <- function(n = 100) {
  colorRampPalette(c(
    "#D61A1B", "#ED6E43", "#FDB96E", "#FFE479",
    "#E7F5B7", "#95E977", "#74B5AD", "#2C83B9"
  ))(n)
}

as_id <- function(x) {
  if (is.numeric(x)) x <- format(x, scientific = FALSE, trim = TRUE)
  x <- trimws(as.character(x))
  sub("\\.0+$", "", x)
}

format_lon <- function(x) {
  x <- round(x)
  ifelse(x == 0, "0\u00b0", paste0(abs(x), "\u00b0", ifelse(x < 0, "W", "E")))
}

format_lat <- function(y) {
  y <- round(y)
  ifelse(y == 0, "0\u00b0", paste0(abs(y), "\u00b0", ifelse(y < 0, "S", "N")))
}

sym_limits <- function(x, fallback) {
  x <- x[is.finite(x)]
  if (length(x) < 10) return(c(-fallback, fallback))
  a <- stats::quantile(x, LIM_Q[1], na.rm = TRUE)
  b <- stats::quantile(x, LIM_Q[2], na.rm = TRUE)
  v <- max(abs(a), abs(b))
  if (!is.finite(v) || v == 0) v <- fallback
  c(-v, v)
}

theme_panel <- function(position = "top_left") {
  th <- theme_bw(base_size = 22, base_family = FONT) +
    theme(
      panel.background = element_rect(fill = "white", color = NA),
      plot.background  = element_rect(fill = "white", color = NA),
      panel.grid.major = element_line(color = "grey78", linewidth = 0.35),
      panel.grid.minor = element_blank(),
      panel.border     = element_rect(color = "black", fill = NA, linewidth = 0.7),
      axis.text        = element_text(size = 20, color = "black"),
      axis.ticks       = element_line(color = "black", linewidth = 0.4),
      axis.ticks.length = unit(2.5, "pt"),
      plot.margin      = margin(6, 8, 6, 6),
      text             = element_text(family = FONT)
    )

  if (position %in% c("bottom_left", "bottom_right")) {
    th <- th + theme(axis.title.x = element_text(size = 24, face = "bold",
                                                 margin = margin(t = 6)))
  } else {
    th <- th + theme(axis.title.x = element_blank())
  }
  if (position %in% c("top_left", "bottom_left")) {
    th <- th + theme(axis.title.y = element_text(size = 24, face = "bold",
                                                 angle = 90, vjust = 0.5))
  } else {
    th <- th + theme(axis.title.y = element_blank())
  }
  th
}

set_window <- function(geom_list) {
  if (!identical(EXTENT_MODE, "auto")) {
    WIN <<- list(lon = MAP_LON, lat = MAP_LAT)
    cat("  window: manual  lon", paste(MAP_LON, collapse = " ~ "),
        " lat", paste(MAP_LAT, collapse = " ~ "), "\n")
    return(invisible(WIN))
  }
  bbox_of <- function(x) {
    if (is.null(x) || nrow(x) == 0) return(NULL)
    x <- x[!st_is_empty(x), ]
    if (nrow(x) == 0) return(NULL)
    sf::st_bbox(sf::st_transform(x, 4326))
  }
  bb <- bbox_of(geom_list$rivers)
  if (is.null(bb)) bb <- bbox_of(geom_list$boundary)
  if (is.null(bb)) stop("cannot determine the window in auto mode")
  lon <- c(floor(as.numeric(bb[["xmin"]]) - PAD_DEG),
           ceiling(as.numeric(bb[["xmax"]]) + PAD_DEG))
  lat <- c(floor(as.numeric(bb[["ymin"]]) - PAD_DEG),
           ceiling(as.numeric(bb[["ymax"]]) + PAD_DEG))
  WIN <<- list(lon = lon, lat = lat)
  cat("  window: auto    lon", paste(lon, collapse = " ~ "),
      " lat", paste(lat, collapse = " ~ "), "\n")
  invisible(WIN)
}

coord_laea <- function() {
  coord_sf(crs         = TARGET_CRS,
           default_crs = sf::st_crs(4326),
           datum       = sf::st_crs(4326),
           xlim        = WIN$lon,
           ylim        = WIN$lat,
           lims_method = "box",
           expand      = FALSE)
}

panel_poly <- function(n = 20) {
  xl <- WIN$lon; yl <- WIN$lat
  xx <- c(rep(xl[1], n), seq(xl[1], xl[2], length.out = n),
          rep(xl[2], n), seq(xl[2], xl[1], length.out = n))
  yy <- c(seq(yl[1], yl[2], length.out = n), rep(yl[2], n),
          seq(yl[2], yl[1], length.out = n), rep(yl[1], n))
  pts <- sf::st_sfc(sf::st_multipoint(cbind(xx, yy)), crs = 4326)
  co  <- sf::st_coordinates(sf::st_transform(pts, TARGET_CRS))
  sf::st_as_sfc(sf::st_bbox(c(xmin = min(co[, 1]), ymin = min(co[, 2]),
                              xmax = max(co[, 1]), ymax = max(co[, 2])),
                            crs = TARGET_CRS))
}

season_label_pos <- function() {
  bb <- sf::st_bbox(panel_poly())
  px <- as.numeric(bb[["xmin"]]) +
    SEASON_LABEL_PAD[["x"]] * as.numeric(bb[["xmax"]] - bb[["xmin"]])
  py <- as.numeric(bb[["ymax"]]) -
    SEASON_LABEL_PAD[["y"]] * as.numeric(bb[["ymax"]] - bb[["ymin"]])
  p  <- sf::st_sfc(sf::st_point(c(px, py)), crs = TARGET_CRS)
  ll <- sf::st_coordinates(sf::st_transform(p, 4326))
  c(x = unname(ll[1, "X"]), y = unname(ll[1, "Y"]))
}

read_trend <- function() {
  cat("reading trend results:", CSV_PATH, "\n")
  d <- read.csv(CSV_PATH, stringsAsFactors = FALSE, check.names = FALSE)

  need <- c("seg_id_nat", "var", "period", "n_years",
            "sen_pct_per_decade", "sen_raw_per_decade",
            "p_mk", "p_hrao", "q_hrao")
  miss <- setdiff(need, names(d))
  if (length(miss)) stop("result table is missing columns: ", paste(miss, collapse = ", "))

  have <- unique(d$period)
  cat("  periods in the table:", paste(have, collapse = ", "), "\n")
  if (!all(SEASONS %in% have)) {
    stop("missing seasonal data: ", paste(setdiff(SEASONS, have), collapse = ", "),
         "\n  run first:  python mk_trend.py --agg all")
  }

  d$seg_id_nat <- as_id(d$seg_id_nat)
  d <- d[d$period %in% SEASONS & d$n_years >= MIN_YEARS, ]
  if (nrow(d) == 0)
    stop("no seasonal rows satisfy n_years >= ", MIN_YEARS)

  for (v in c("sen_pct_per_decade", "sen_raw_per_decade",
              "p_mk", "p_hrao", "q_hrao")) {
    d[[v]] <- as.numeric(d[[v]])
  }

  alt <- if ("sen_pct_mean_per_decade" %in% names(d))
    as.numeric(d$sen_pct_mean_per_decade) else NA_real_
  d$pct <- ifelse(is.finite(d$sen_pct_per_decade), d$sen_pct_per_decade, alt)
  d$raw <- d$sen_raw_per_decade

  sv <- as.numeric(d[[SIG_COL]])
  d$sig <- is.finite(sv) & sv < ALPHA

  cat("  seasonal rows:", nrow(d), "| criterion:", SIG_COL, "<", ALPHA, "\n")
  d
}

load_geometry <- function() {
  if (!file.exists(RIVERS_SHP)) stop("river network file not found: ", RIVERS_SHP)
  cat("reading river network:", RIVERS_SHP, "\n")
  rivers <- st_read(RIVERS_SHP, quiet = TRUE)
  if (!"HYRIV_ID" %in% names(rivers)) stop("river network has no HYRIV_ID field")
  rivers <- rivers[!st_is_empty(rivers), ]
  rivers <- rivers[, "HYRIV_ID"]
  rivers$HYRIV_ID <- as_id(rivers$HYRIV_ID)
  rivers <- rivers[!duplicated(rivers$HYRIV_ID), ]
  if (is.na(st_crs(rivers))) st_crs(rivers) <- 4326
  cat("  segments:", nrow(rivers), "\n")

  boundary <- NULL; mountain <- NULL
  if (file.exists(BASIN_SHP)) {
    boundary <- st_read(BASIN_SHP, quiet = TRUE) %>% st_make_valid()
    boundary <- boundary[!st_is_empty(boundary), ]
    if (is.na(st_crs(boundary))) st_crs(boundary) <- 4326
  }
  if (isTRUE(SHOW_MOUNTAIN) && file.exists(MOUNTAIN_SHP)) {
    mountain <- st_read(MOUNTAIN_SHP, quiet = TRUE) %>% st_make_valid()
    if (is.na(st_crs(mountain))) st_crs(mountain) <- 4326
  }

  list(rivers   = st_transform(rivers, TARGET_CRS),
       boundary = if (is.null(boundary)) NULL else st_transform(boundary, TARGET_CRS),
       mountain = if (is.null(mountain)) NULL else st_transform(mountain, TARGET_CRS))
}

make_season_panel <- function(d, val_col, limits, geom_list, season,
                              position, show_legend, legend_title) {
  d_sig    <- d[which(d$sig & is.finite(d[[val_col]])), , drop = FALSE]
  d_nonsig <- d[which(!d$sig & is.finite(d[[val_col]])), , drop = FALSE]

  p <- ggplot()

  if (isTRUE(SHOW_MOUNTAIN) && !is.null(geom_list$mountain)) {
    p <- p + geom_sf(data = geom_list$mountain, fill = "#D2B48C",
                     color = NA, alpha = 0.5)
  }
  if (isTRUE(SHOW_BASIN_OUTLINE) && !is.null(geom_list$boundary)) {
    p <- p + geom_sf(data = geom_list$boundary, fill = "white",
                     color = "grey70", linewidth = 0.5)
  }
  if (isTRUE(DRAW_NONSIG) && nrow(d_nonsig) > 0) {
    p <- p + geom_sf(data = d_nonsig, color = NONSIG_COLOR,
                     linewidth = NONSIG_LWD)
  }
  if (nrow(d_sig) > 0) {
    p <- p + geom_sf(data = d_sig, aes(color = .data[[val_col]]),
                     linewidth = SIG_LWD)
  }

  if (isTRUE(SHOW_SEASON_LABEL)) {
    pos <- season_label_pos()
    p <- p + annotate("text", x = pos[["x"]], y = pos[["y"]],
                      label = SEASON_LABEL[[season]], hjust = 0, vjust = 1,
                      size = pt2mm(SEASON_LABEL_PT), fontface = "bold",
                      family = FONT)
  }

  p <- p +
    scale_color_gradientn(
      colors   = get_blue_red_palette(100),
      limits   = limits,
      oob      = scales::squish,
      name     = legend_title,
      na.value = "transparent",
      guide    = if (isTRUE(show_legend)) {
        guide_colorbar(
          direction      = "horizontal",
          barwidth       = unit(LEGEND_BARWIDTH_CM, "cm"),
          barheight      = unit(LEGEND_BARHEIGHT_CM, "cm"),
          title.position = "bottom",
          title.hjust    = 0.5,
          label.position = "bottom",
          frame.colour   = "black",
          frame.linewidth = 0.6,
          ticks.colour   = "black",
          ticks.linewidth = 0.6
        )
      } else "none"
    ) +
    scale_x_continuous(breaks = GRATICULE_LON, labels = format_lon) +
    scale_y_continuous(breaks = GRATICULE_LAT, labels = format_lat) +
    coord_laea() +
    theme_panel(position)

  if (position %in% c("bottom_left", "bottom_right")) {
    p <- p + labs(x = "Longitude")
  }
  if (position %in% c("top_left", "bottom_left")) {
    p <- p + labs(y = "Latitude")
  }
  p
}

make_seasonal_figure <- function(m, val_col, limits, geom_list, legend_title,
                                 out_file, title_text) {
  p1 <- make_season_panel(m[m$period == "spring", ], val_col, limits, geom_list,
                          "spring", "top_left", TRUE, legend_title)
  p2 <- make_season_panel(m[m$period == "summer", ], val_col, limits, geom_list,
                          "summer", "top_right", FALSE, legend_title)
  p3 <- make_season_panel(m[m$period == "autumn", ], val_col, limits, geom_list,
                          "autumn", "bottom_left", FALSE, legend_title)
  p4 <- make_season_panel(m[m$period == "winter", ], val_col, limits, geom_list,
                          "winter", "bottom_right", FALSE, legend_title)

  layout <- ((p1 | p2) / (p3 | p4)) +
    patchwork::plot_layout(guides = "collect") &
    theme(
      legend.position   = "bottom",
      legend.box.margin = margin(14, 0, 0, 0),
      legend.title      = element_text(size = 26, face = "bold", family = FONT),
      legend.text       = element_text(size = 20, family = FONT),
      text              = element_text(family = FONT)
    )

  layout <- layout + patchwork::plot_annotation(
    title = title_text,
    theme = theme(
      plot.title = element_text(size = 36, face = "bold", hjust = 0.5,
                                family = FONT, margin = margin(b = 10))
    )
  )

  ggsave(out_file, layout, width = FIG$w, height = FIG$h, dpi = FIG$dpi,
         bg = "white")
  cat("  saved:", out_file, "\n")
}

main <- function() {
  dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

  trend <- read_trend()
  geom_list <- load_geometry()
  set_window(geom_list)

  cat("\npairing rows per variable...\n")
  pairs <- list()
  for (v in VARS) {
    d <- trend[trend$var == v, , drop = FALSE]
    if (nrow(d) == 0) {
      cat("  ", v, ": not in the result table, skipping\n", sep = "")
      next
    }
    m <- dplyr::inner_join(geom_list$rivers, d, by = c("HYRIV_ID" = "seg_id_nat"))
    if (nrow(m) == 0) {
      cat("  ", v, ": nothing matched, skipping\n", sep = "")
      next
    }
    m <- st_transform(m, TARGET_CRS)
    pairs[[v]] <- m
    lab <- if (v %in% names(VAR_LABEL)) VAR_LABEL[[v]] else v
    cat(sprintf("  %-14s matched %d rows (all seasons)\n", lab, nrow(m)))
  }
  if (length(pairs) == 0) stop("no variable could be matched to the river network")

  pick <- function(col) {
    if (isTRUE(UNIFIED_ACROSS_VARS)) src <- pairs else src <- pairs[1]
    vals <- unlist(lapply(src, function(m) {
      x <- m[[col]]
      x[m$sig & is.finite(x)]
    }), use.names = FALSE)
    vals
  }
  lim_pct <- sym_limits(pick("pct"), LIM_FALLBACK[["pct"]])
  lim_raw <- sym_limits(pick("raw"), LIM_FALLBACK[["raw"]])
  cat(sprintf("\nshared ribbon limits: %%/decade [%.2f, %.2f] | m3/s/decade [%.2f, %.2f]\n",
              lim_pct[1], lim_pct[2], lim_raw[1], lim_raw[2]))

  for (v in names(pairs)) {
    m <- pairs[[v]]
    lab <- if (v %in% names(VAR_LABEL)) VAR_LABEL[[v]] else v

    cat("\n[", lab, "]\n", sep = "")
    for (s in SEASONS) {
      d <- m[m$period == s, ]
      cat(sprintf("  %-7s significant %6d / %6d (down %6d, up %6d)\n",
                  SEASON_LABEL[[s]], sum(d$sig, na.rm = TRUE), nrow(d),
                  sum(d$sig & d$pct < 0, na.rm = TRUE),
                  sum(d$sig & d$pct > 0, na.rm = TRUE)))
    }

    make_seasonal_figure(
      m, "pct", lim_pct, geom_list,
      legend_title = "Trend (% decade\u207b\u00b9)",
      out_file = file.path(OUT_DIR, paste0(lab, "_Seasonal_SenPctPerDecade.png")),
      title_text = paste0(lab, "  Seasonal Trends")
    )
    make_seasonal_figure(
      m, "raw", lim_raw, geom_list,
      legend_title = "Trend (m\u00b3 s\u207b\u00b9 decade\u207b\u00b9)",
      out_file = file.path(OUT_DIR, paste0(lab, "_Seasonal_SenRawPerDecade.png")),
      title_text = paste0(lab, "  Seasonal Trends")
    )
  }

  cat("\nall done, output directory:", OUT_DIR, "\n")
}

main()
