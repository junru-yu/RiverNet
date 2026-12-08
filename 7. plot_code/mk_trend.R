#!/usr/bin/env Rscript
# Purpose: Map segment-level discharge trends using Sen slopes and modified Mann-Kendall significance.
# Set CSV_PATH, PERIOD, and the map and output paths.

suppressPackageStartupMessages({
  library(sf)
  library(ggplot2)
  library(dplyr)
  library(grid)
})

CSV_PATH <- "E:/dr/riverNet/Q_pred_all_final/csv/mk_trend_results.csv"

PERIOD    <- "annual"     
MIN_YEARS <- 35           

SIG_COL <- "p_hrao"
ALPHA   <- 0.05

VARS <- c("Q_pred", "Q_glo", "Q_obs")
VAR_LABEL <- c(Q_pred = "Q_RiverNet",
               Q_glo  = "Q_GloFAS-ERA5",
               Q_obs  = "Q_Obs")

RIVERS_SHP   <- "E:/dr/riverNet/basin/eu_lev03_monthly/eu_lev03_major_rivers.shp"
MOUNTAIN_SHP <- "E:/dr/riverNet/basin/montain/eu_mountain.shp"
BASIN_SHP    <- "E:/dr/riverNet/basin/basin/eu_lev02.shp"
OUT_DIR      <- "E:/dr/riverNet/Q_pred_all_final/plot/discharge_trend_analysis/mk"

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
SIG_LWD      <- 0.55

LIM_Q        <- c(0.05, 0.95)          
LIM_FALLBACK <- c(pct = 10, raw = 40)  

LABEL_BASINS   <- TRUE
LABEL_SIZE_PT  <- 26        

ROTATE_LABELS  <- TRUE

TEXT_CHAR_W_RATIO <- 0.62   
PANEL_FRAC        <- 0.78   

LABEL_NUDGE <- list(
  "Volga"             = c(-6, 0),
  "Mediterranean Sea" = c(-8, 0)
)

LEGEND_BARHEIGHT_CM <- 20
LEGEND_BARWIDTH_CM  <- 1.0

FIG  <- list(w = 15, h = 12.5, dpi = 300)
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

theme_map_small <- function() {
  theme_bw(base_size = 18, base_family = FONT) +
    theme(
      panel.background = element_rect(fill = "white", color = NA),
      plot.background  = element_rect(fill = "white", color = NA),
      panel.grid.major = element_line(color = "grey78", linewidth = 0.35),
      panel.grid.minor = element_blank(),
      panel.border     = element_rect(color = "black", fill = NA, linewidth = 0.7),
      axis.text        = element_text(size = 22, color = "black"),
      axis.ticks       = element_line(color = "black", linewidth = 0.4),
      axis.ticks.length = unit(2.5, "pt"),
      axis.title.x     = element_text(size = 26, face = "bold", margin = margin(t = 8)),
      axis.title.y     = element_text(size = 26, face = "bold", angle = 90, vjust = 0.5),
      plot.margin      = margin(10, 14, 10, 10),
      legend.title     = element_text(size = 24, face = "bold", angle = 90,
                                      vjust = 0.5, hjust = 0.5),
      legend.text      = element_text(size = 19, angle = 90, vjust = 0.5, hjust = 0.5),
      text             = element_text(family = FONT)
    )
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
  if (is.null(bb)) stop("cannot determine the window in auto mode: river network and boundary are empty")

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

panel_extent <- function() {
  xl <- WIN$lon; yl <- WIN$lat
  xs <- c(xl[1], xl[1], xl[2], xl[2], mean(xl), mean(xl), xl[1], xl[2])
  ys <- c(yl[1], yl[2], yl[1], yl[2], yl[1], yl[2], mean(yl), mean(yl))
  sfc <- sf::st_sfc(lapply(seq_along(xs),
                           function(i) sf::st_point(c(xs[i], ys[i]))),
                    crs = 4326)
  bb <- sf::st_bbox(sf::st_transform(sfc, TARGET_CRS))
  c(width  = as.numeric(bb[["xmax"]] - bb[["xmin"]]),
    height = as.numeric(bb[["ymax"]] - bb[["ymin"]]))
}

rect_pts <- function(cx, cy, w, h, ang_deg) {
  a  <- ang_deg * pi / 180
  ca <- cos(a); sa <- sin(a)
  gx <- c(seq(-w / 2, w / 2, length.out = 4), rep(-w / 2, 3),
          rep(w / 2, 3), seq(-w / 2, w / 2, length.out = 4))
  gy <- c(rep(-h / 2, 4), seq(-h / 2, h / 2, length.out = 3),
          seq(-h / 2, h / 2, length.out = 3), rep(h / 2, 4))
  cbind(cx + gx * ca - gy * sa, cy + gx * sa + gy * ca)
}

inside_frac <- function(pts, poly) {
  pg <- sf::st_sfc(lapply(seq_len(nrow(pts)),
                          function(k) sf::st_point(pts[k, ])),
                   crs = sf::st_crs(poly))
  fr <- tryCatch(mean(lengths(sf::st_within(pg, poly)) > 0),
                 error = function(e) 0)
  if (!is.finite(fr)) 0 else fr
}

build_basin_labels <- function(boundary) {
  if (is.null(boundary) || nrow(boundary) == 0) return(NULL)
  if (!"name" %in% names(boundary)) {
    cat("[warn] basin boundary has no name field, skipping labels\n")
    return(NULL)
  }

  nm_all <- as.character(boundary$name)
  keep <- !is.na(nm_all) & trimws(nm_all) != ""
  if (!any(keep)) return(NULL)
  b  <- boundary[keep, ]
  nm <- trimws(as.character(b$name))

  ext <- panel_extent()
  mm_per_pt  <- 25.4 / 72.27
  m_per_mm_x <- ext[["width"]]  / (FIG$w * 25.4 * PANEL_FRAC)
  m_per_mm_y <- ext[["height"]] / (FIG$h * 25.4 * PANEL_FRAC)
  txt_h_mm   <- LABEL_SIZE_PT * mm_per_pt * 1.25

  geom_all <- sf::st_geometry(b)
  ca <- rep(list(NULL), length(nm))
  n_rot <- 0L; n_fail <- 0L; n_nudge <- 0L

  for (i in seq_along(nm)) {
    g <- geom_all[i]

    anchor <- tryCatch(suppressWarnings(sf::st_point_on_surface(g)),
                       error = function(e) suppressWarnings(sf::st_centroid(g)))

    for (k in names(LABEL_NUDGE)) {
      if (grepl(k, nm[i], fixed = TRUE)) {
        v  <- LABEL_NUDGE[[k]]
        ll <- sf::st_coordinates(sf::st_transform(anchor, 4326))
        anchor <- sf::st_transform(
          sf::st_sfc(sf::st_point(c(ll[1, "X"] + as.numeric(v[1]),
                                    ll[1, "Y"] + as.numeric(v[2]))),
                     crs = 4326), TARGET_CRS)
        n_nudge <- n_nudge + 1L
      }
    }

    xy <- sf::st_coordinates(anchor)
    cx <- xy[1, "X"]; cy <- xy[1, "Y"]

    w_m <- max(nchar(nm[i], type = "width"), 1) *
      LABEL_SIZE_PT * mm_per_pt * TEXT_CHAR_W_RATIO * m_per_mm_x
    h_m <- txt_h_mm * m_per_mm_y

    pca <- 0
    co <- tryCatch(sf::st_coordinates(g)[, 1:2, drop = FALSE],
                   error = function(e) NULL)
    if (!is.null(co) && nrow(co) >= 3) {
      pca <- tryCatch({
        v <- stats::prcomp(co, center = TRUE, scale. = FALSE)$rotation[, 1]
        ((atan2(v[2], v[1]) * 180 / pi + 90) %% 180) - 90
      }, error = function(e) 0)
    }
    cand <- c(0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, pca)

    best_ang <- 0; best_ok <- FALSE; best_frac <- -1
    for (a in cand) {
      if (!is.finite(a)) next
      fr <- inside_frac(rect_pts(cx, cy, w_m, h_m, a), g)
      if (fr >= 0.999) {
        if (!best_ok || abs(a) < abs(best_ang)) {
          best_ok <- TRUE; best_ang <- a
        }
      } else if (!best_ok && fr > best_frac) {
        best_frac <- fr; best_ang <- a
      }
    }
    if (!best_ok) n_fail <- n_fail + 1L
    if (abs(best_ang) > 0.5) n_rot <- n_rot + 1L

    ll <- sf::st_coordinates(sf::st_transform(anchor, 4326))
    ca[[i]] <- data.frame(name = nm[i], lon = ll[1, "X"], lat = ll[1, "Y"],
                          angle = best_ang, stringsAsFactors = FALSE)
  }

  out <- do.call(rbind, ca)
  cat("  basin labels:", nrow(out), "| rotated:", n_rot, "|",
      if (n_fail > 0) paste0("did not fit ", n_fail, " (best angle used)")
      else "all inside their basin",
      "| nudged:", n_nudge, "\n", sep = "")
  out
}

read_trend <- function() {
  cat("reading trend results:", CSV_PATH, "\n")
  d <- read.csv(CSV_PATH, stringsAsFactors = FALSE, check.names = FALSE)

  need <- c("seg_id_nat", "var", "period", "n_years",
            "sen_pct_per_decade", "sen_raw_per_decade",
            "p_mk", "p_hrao", "q_hrao")
  miss <- setdiff(need, names(d))
  if (length(miss)) stop("result table is missing columns: ", paste(miss, collapse = ", "))

  d$seg_id_nat <- as_id(d$seg_id_nat)
  d <- d[d$period == PERIOD & d$n_years >= MIN_YEARS, ]
  if (nrow(d) == 0)
    stop("no rows with period == ", PERIOD, " and n_years >= ", MIN_YEARS, "")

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

  cat("  ", PERIOD, " rows:", nrow(d),
      "| criterion: ", SIG_COL, " < ", ALPHA, "\n", sep = "")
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
  cat("  segments:", nrow(rivers), "(source CRS:",
      st_crs(rivers)$input, ")\n")

  boundary <- NULL
  if (file.exists(BASIN_SHP)) {
    boundary <- st_read(BASIN_SHP, quiet = TRUE) %>% st_make_valid()
    boundary <- boundary[!st_is_empty(boundary), ]
    if (is.na(st_crs(boundary))) st_crs(boundary) <- 4326
  } else {
    cat("[warn] basin boundary not found:", BASIN_SHP, "\n")
  }

  mountain <- NULL
  if (file.exists(MOUNTAIN_SHP)) {
    mountain <- st_read(MOUNTAIN_SHP, quiet = TRUE) %>% st_make_valid()
    if (is.na(st_crs(mountain))) st_crs(mountain) <- 4326
  } else {
    cat("[warn] mountain boundary not found:", MOUNTAIN_SHP, "\n")
  }

  list(rivers    = st_transform(rivers, TARGET_CRS),
       boundary  = if (is.null(boundary)) NULL else st_transform(boundary, TARGET_CRS),
       mountain  = if (is.null(mountain)) NULL else st_transform(mountain, TARGET_CRS))
}

make_trend_map <- function(dat, val_col, out_file, legend_title, geom_list,
                           limits) {
  d_sig    <- dat[which(dat$sig & is.finite(dat[[val_col]])), , drop = FALSE]
  d_nonsig <- dat[which(!dat$sig & is.finite(dat[[val_col]])), , drop = FALSE]

  p <- ggplot()

  if (!is.null(geom_list$mountain) && nrow(geom_list$mountain) > 0) {
    p <- p + geom_sf(data = geom_list$mountain, fill = "#D2B48C",
                     color = NA, alpha = 0.55)
  }
  if (!is.null(geom_list$boundary) && nrow(geom_list$boundary) > 0) {
    p <- p + geom_sf(data = geom_list$boundary, fill = NA,
                     color = "grey60", linewidth = 0.4)
  }

  if (isTRUE(DRAW_NONSIG) && nrow(d_nonsig) > 0) {
    p <- p + geom_sf(data = d_nonsig, color = NONSIG_COLOR,
                     linewidth = NONSIG_LWD)
  }
  if (nrow(d_sig) > 0) {
    p <- p + geom_sf(data = d_sig, aes(color = .data[[val_col]]),
                     linewidth = SIG_LWD)
  }

  if (isTRUE(LABEL_BASINS)) {
    if (isTRUE(ROTATE_LABELS) && !is.null(geom_list$labels)) {
      lbl <- geom_list$labels
      for (a in sort(unique(round(lbl$angle, 2)))) {
        sub <- lbl[abs(lbl$angle - a) < 0.01, , drop = FALSE]
        if (nrow(sub) == 0) next
        p <- p + geom_text(
          data = sub, aes(x = lon, y = lat, label = name),
          angle = a, size = pt2mm(LABEL_SIZE_PT), fontface = "bold",
          color = "black", family = FONT
        )
      }
    } else if (!is.null(geom_list$boundary) &&
               "name" %in% names(geom_list$boundary)) {
      p <- p + geom_sf_text(
        data = geom_list$boundary, aes(label = name),
        size = pt2mm(LABEL_SIZE_PT), fontface = "bold",
        color = "black", family = FONT
      )
    }
  }

  p <- p +
    scale_color_gradientn(
      colors   = get_blue_red_palette(100),
      limits   = limits,
      oob      = scales::squish,
      name     = legend_title,
      na.value = "transparent",
      guide    = guide_colorbar(
        direction      = "vertical",
        barheight      = unit(LEGEND_BARHEIGHT_CM, "cm"),
        barwidth       = unit(LEGEND_BARWIDTH_CM, "cm"),
        title.position = "right",
        title.hjust    = 0.5,
        label.position = "right",
        frame.colour   = "black",
        frame.linewidth = 0.6,
        ticks.colour   = "black",
        ticks.linewidth = 0.6
      )
    ) +
    theme_map_small() +
    theme(legend.position = "right") +
    scale_x_continuous(breaks = GRATICULE_LON, labels = format_lon) +
    scale_y_continuous(breaks = GRATICULE_LAT, labels = format_lat) +
    coord_laea() +
    labs(x = "Longitude", y = "Latitude")

  ggsave(out_file, p, width = FIG$w, height = FIG$h, dpi = FIG$dpi,
         bg = "white")
  cat("  saved:", out_file, "\n")
}

main <- function() {
  dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

  trend <- read_trend()
  geom_list <- load_geometry()
  set_window(geom_list)
  geom_list$labels <- if (isTRUE(LABEL_BASINS) && isTRUE(ROTATE_LABELS))
    build_basin_labels(geom_list$boundary) else NULL

  cat("  CRS: EPSG", TARGET_CRS, "(ETRS89 / LAEA Europe) | palette: blue-red\n")

  cat(sprintf("\n%-16s %9s %9s %9s %9s %9s\n",
              "variable", "matched", "sig", "sig down", "sig up", "sig share"))
  cat(strrep("-", 72), "\n")

  for (v in VARS) {
    d <- trend[trend$var == v, , drop = FALSE]
    if (nrow(d) == 0) {
      cat(sprintf("%-16s (no such variable in the result table)\n", v))
      next
    }
    d <- d[!duplicated(d$seg_id_nat), , drop = FALSE]

    m <- dplyr::inner_join(geom_list$rivers, d, by = c("HYRIV_ID" = "seg_id_nat"))
    if (nrow(m) == 0) {
      cat(sprintf("%-16s (nothing matched; check HYRIV_ID against seg_id_nat)\n", v))
      next
    }
    m <- st_transform(m, TARGET_CRS)

    lab  <- if (v %in% names(VAR_LABEL)) VAR_LABEL[[v]] else v
    nsig <- sum(m$sig, na.rm = TRUE)
    ndec <- sum(m$sig & m$pct < 0, na.rm = TRUE)
    ninc <- sum(m$sig & m$pct > 0, na.rm = TRUE)
    cat(sprintf("%-16s %9d %9d %9d %9d %8.2f%%\n",
                lab, nrow(m), nsig, ndec, ninc,
                100 * nsig / max(nrow(m), 1)))

    cov <- nrow(m) / max(nrow(d), 1)
    if (cov < 0.9) {
      cat(sprintf("  [warn] only %.1f%% matched (network incomplete, or HYRIV_ID types differ)\n",
                  100 * cov))
    }

    lim1 <- sym_limits(m$pct[m$sig], LIM_FALLBACK[["pct"]])
    cat(sprintf("  %%/decade ribbon limits: [%.2f, %.2f]\n", lim1[1], lim1[2]))
    make_trend_map(
      dat = m, val_col = "pct", geom_list = geom_list, limits = lim1,
      out_file = file.path(OUT_DIR, paste0(lab, "_SenPctPerDecade.png")),
      legend_title = "Trend (% decade\u207b\u00b9)"
    )

    lim2 <- sym_limits(m$raw[m$sig], LIM_FALLBACK[["raw"]])
    cat(sprintf("  m3/s/decade ribbon limits: [%.2f, %.2f]\n", lim2[1], lim2[2]))
    make_trend_map(
      dat = m, val_col = "raw", geom_list = geom_list, limits = lim2,
      out_file = file.path(OUT_DIR, paste0(lab, "_SenRawPerDecade.png")),
      legend_title = "Trend (m\u00b3 s\u207b\u00b9 decade\u207b\u00b9)"
    )
  }

  cat("\nall done, output directory:", OUT_DIR, "\n")
}

main()
