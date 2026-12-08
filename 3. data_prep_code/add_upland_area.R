#!/usr/bin/env Rscript
# "Add upstream drainage area from the river shapefile to each basin Parquet file."

library(arrow)

basin_root <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_basin"
prep_root  <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_prep"

# Read selected fields from the DBF file.
read_dbf <- function(path, fields) {
  con <- file(path, "rb"); on.exit(close(con), add = TRUE)
  hdr  <- readBin(con, "raw", 32L)
  le   <- function(b) sum(as.integer(b) * 256^(seq_along(b) - 1L))
  nrec <- le(hdr[5:8]); hlen <- le(hdr[9:10]); rlen <- le(hdr[11:12])
  if (nrec == 0L) stop("no records in DBF: ", path, call. = FALSE)

  desc <- readBin(con, "raw", hlen - 32L)            # field descriptor block
  nm <- character(0); len <- integer(0); p <- 1L
  while (p + 31L <= length(desc) && desc[p] != as.raw(0x0D)) {
    raw_nm <- desc[p:(p + 10L)]                      # field name, 11 bytes, NUL-terminated
    nm  <- c(nm, rawToChar(raw_nm[raw_nm != as.raw(0)]))
    len <- c(len, as.integer(desc[p + 16L]))         # field length
    p <- p + 32L
  }
  start <- 1L + c(0L, cumsum(len))[seq_along(len)]   # 0-based offset in record (byte 1 = delete flag)

  rec <- readBin(con, "raw", nrec * rlen)
  rec[rec == as.raw(0)] <- as.raw(0x20)              # Replace NUL bytes with spaces before converting the records to text.
  s <- rawToChar(rec); Encoding(s) <- "bytes"

  get_field <- function(want) {
    i <- which(toupper(nm) == toupper(want))
    if (!length(i)) i <- which(startsWith(toupper(nm), toupper(substr(want, 1L, 10L))))
    if (!length(i)) stop("DBF has no field ", want, ", actual fields: ", paste(nm, collapse = ", "), call. = FALSE)
    i  <- i[[1]]
    st <- (seq_len(nrec) - 1L) * rlen + start[i] + 1L
    trimws(substring(s, st, st + len[i] - 1L))       # pull the whole column in one pass
  }
  setNames(lapply(fields, get_field), fields)
}

# Normalise ids to integer text so "123" and 123.0 match
as_key <- function(x) {
  n <- suppressWarnings(as.numeric(x))
  ifelse(is.na(n), trimws(as.character(x)), sprintf("%.0f", n))
}

ids <- list.dirs(basin_root, full.names = FALSE, recursive = FALSE)

for (id in ids) {
  shp <- file.path(basin_root, id, "major_rivers.shp")
  pq  <- list.files(file.path(prep_root, id), pattern = "_input\\.parquet$", full.names = TRUE)

  if (!file.exists(shp) || length(pq) != 1) { message("skipping ", id); next }

  riv <- read_dbf(sub("\\.shp$", ".dbf", shp, ignore.case = TRUE), c("HYRIV_ID", "UPLAND_SKM"))
  df  <- read_parquet(pq)
  df$upland_area <- as.numeric(riv$UPLAND_SKM)[match(as_key(df$seg_id_nat), as_key(riv$HYRIV_ID))]
  write_parquet(df, pq)

  cat(sprintf("%s  %d rows  %d unmatched\n", id, nrow(df), sum(is.na(df$upland_area))))
}
