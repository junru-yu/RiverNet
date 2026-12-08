"""Aggregate daily GloFAS discharge into monthly mean NetCDF files."""

from __future__ import annotations

import argparse
import calendar
import csv
import os
import re
import shutil
import sys
from datetime import datetime

DEFAULT_INDIR = r"G:\eu_monthly\glofas_daily_nc1"
DEFAULT_OUTDIR = r"G:\eu_monthly\glofas_monthly_nc"
FILE_RE = re.compile(r"^(\d{4})-(\d{2})(?:_p\d+)?\.nc$", re.IGNORECASE)
ONE_DAY = None


def _np():
    global ONE_DAY
    import numpy as np

    if ONE_DAY is None:
        ONE_DAY = np.timedelta64(1, "D")
    return np


def human(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024 or unit == "TB":
            return f"{num_bytes:,.1f} {unit}" if unit != "B" else f"{int(num_bytes)} B"
        num_bytes /= 1024.0
    return f"{num_bytes:,.1f} TB"


def stamp_coord(ds) -> str:
    for candidate in ("valid_time", "time"):
        if candidate in ds.coords or candidate in ds.variables:
            return candidate
    raise ValueError("no time coordinate found (looked for 'valid_time' and 'time')")


def month_stamp(year: int, month: int, mode: str):
    np = _np()
    last = calendar.monthrange(year, month)[1]
    day = {"start": 1, "mid": 15, "end": last}[mode]
    return np.datetime64(f"{year:04d}-{month:02d}-{day:02d}")


def scan_daily(indir: str) -> dict[tuple[int, int], list[str]]:
    groups: dict[tuple[int, int], list[str]] = {}
    for name in sorted(os.listdir(indir)):
        match = FILE_RE.match(name)
        if not match:
            continue
        key = (int(match.group(1)), int(match.group(2)))
        groups.setdefault(key, []).append(os.path.join(indir, name))
    return groups


def open_month(paths: list[str]):
    """Open one month (several parts if the CDS split it) with dask when available."""
    import xarray as xr

    use_dask = False
    try:
        import dask  # noqa: F401

        use_dask = True
    except ImportError:
        pass

    parts = [xr.open_dataset(p, chunks={} if use_dask else None) for p in paths]
    if len(parts) == 1:
        return parts[0], parts
    dim = stamp_coord(parts[0])
    return xr.concat(parts, dim=dim), parts


def monthly_mean(paths: list[str], year: int, month: int, stamp_mode: str):
    """Return (mean Dataset with a 1-step time axis, n_days, warnings)."""
    np = _np()
    warnings: list[str] = []

    ds, parts = open_month(paths)
    try:
        dim = stamp_coord(ds)
        stamps = np.atleast_1d(np.asarray(ds[dim].values))
        days = stamps - ONE_DAY

        expected = f"{year:04d}-{month:02d}"
        wrong = sorted({
            str(np.datetime64(d, "D"))[:7] for d in days
            if str(np.datetime64(d, "D"))[:7] != expected
        })
        if wrong:
            warnings.append(
                f"{expected}: {len(wrong)} day(s) outside the month ({', '.join(wrong)})"
            )

        n_days = int(len(days))
        mean = ds.mean(dim=dim, keep_attrs=True)
        mean.load()  # materialise before the file handles are closed
    finally:
        for part in parts:
            part.close()

    mean = mean.expand_dims(time=[month_stamp(year, month, stamp_mode)])
    mean["n_days"] = ("time", np.array([n_days], dtype="int16"))
    mean["n_days"].attrs = {
        "long_name": "number of daily values averaged into this monthly value",
        "units": "1",
    }
    return mean, n_days, warnings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compute monthly means from the daily GloFAS files, one NetCDF per year.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--indir", default=DEFAULT_INDIR, help="Folder with the YYYY-MM.nc daily files")
    p.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Folder for the YYYY.nc monthly files")
    p.add_argument("--start-year", type=int, default=None, help="Only process from this year")
    p.add_argument("--end-year", type=int, default=None, help="Only process up to this year")
    p.add_argument(
        "--stamp",
        default="start",
        choices=["start", "mid", "end"],
        help="Which day of the month labels the monthly value",
    )
    p.add_argument("--compress", action="store_true", help="Deflate the output (lossless, smaller)")
    p.add_argument("--force", action="store_true", help="Recompute years whose file already exists")
    p.add_argument("--no-verify", action="store_true", help="Skip re-opening each output to check it")
    p.add_argument("--dry-run", action="store_true", help="Plan only, write nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not os.path.isdir(args.indir):
        print(f"ERROR: input folder not found: {args.indir}", file=sys.stderr)
        return 1

    try:
        import xarray as xr
    except ImportError:
        print('ERROR: xarray is required. Install with: pip install xarray netcdf4', file=sys.stderr)
        return 1

    print(f"Scanning {args.indir} ...")
    groups = scan_daily(args.indir)
    if not groups:
        print("ERROR: no YYYY-MM.nc files found.", file=sys.stderr)
        return 1

    years = sorted({y for y, _ in groups})
    if args.start_year:
        years = [y for y in years if y >= args.start_year]
    if args.end_year:
        years = [y for y in years if y <= args.end_year]

    all_months = sorted(groups)
    print(f"  daily files   : {sum(len(v) for v in groups.values())}")
    print(f"  months found  : {len(groups)}  ({all_months[0][0]}-{all_months[0][1]:02d} "
          f".. {all_months[-1][0]}-{all_months[-1][1]:02d})")
    print(f"  years to write: {len(years)}  ({years[0]} .. {years[-1]})")

    incomplete = []
    for (y, m), paths in sorted(groups.items()):
        if y not in years:
            continue
        # Use filenames to estimate daily coverage during planning. Verify coverage when opening each file.
        if len(paths) != 1:
            incomplete.append(f"{y}-{m:02d}: {len(paths)} file parts")
    if incomplete:
        print("  multi-part months (will be concatenated before averaging):")
        for line in incomplete[:5]:
            print(f"      {line}")

    os.makedirs(args.outdir, exist_ok=True)
    try:
        free = shutil.disk_usage(args.outdir).free
        print(f"  free on destination: {human(free)}")
    except OSError as exc:
        print(f"  (could not check free space: {exc})")

    if args.dry_run:
        print("\n(dry run - nothing written)")
        for y in years:
            months = sorted(m for yy, m in groups if yy == y)
            print(f"  {y}.nc   <- {len(months)} month(s): "
                  f"{', '.join(f'{y}-{m:02d}' for m in months)}")
        return 0

    manifest_path = os.path.join(args.outdir, "manifest_monthly.csv")
    rows: list[dict] = []
    failures: list[str] = []
    warnings: list[str] = []
    skipped = 0
    written_bytes = 0
    started = datetime.now()
    field_attrs: dict = {}

    for index, year in enumerate(years, 1):
        target = os.path.join(args.outdir, f"{year}.nc")
        months = sorted(m for yy, m in groups if yy == year)

        if not args.force and os.path.exists(target) and os.path.getsize(target) > 0:
            print(f"[{index}/{len(years)}] {year}  already present, skipped")
            skipped += 1
            written_bytes += os.path.getsize(target)
            continue

        print(f"[{index}/{len(years)}] {year}  {len(months)} month(s) ...", flush=True)
        means = []
        day_counts = []
        try:
            for month in months:
                mean, n_days, warns = monthly_mean(
                    groups[(year, month)], year, month, args.stamp
                )
                warnings.extend(warns)
                means.append(mean)
                day_counts.append(n_days)
                expected = calendar.monthrange(year, month)[1]
                flag = "" if n_days == expected else f"  <-- only {n_days} of {expected} days"
                print(f"    {year}-{month:02d}  mean of {n_days:2d} day(s){flag}")

            year_ds = xr.concat(means, dim="time").sortby("time")
            for v in means:
                v.close()

            if not field_attrs:
                field_attrs = dict(year_ds.attrs)

            year_ds.attrs = {
                **field_attrs,
                "title": "GloFAS historical monthly means of river discharge",
                "source": "CEMS Early Warning Data Store, dataset cems-glofas-historical",
                "history": f"created {datetime.now():%Y-%m-%d %H:%M} by monthly_mean_glofas.py",
                "comment": (
                    "Each value is the unweighted mean of the daily 24-hour means of that "
                    "calendar month. Daily files were grouped by file (one file per calendar "
                    "month) and each daily time stamp, which marks the END of the averaging "
                    "window, was first relabelled to the calendar day it describes."
                ),
                "time_label": f"{args.stamp} of the month the value refers to",
                "n_days": "number of daily values averaged into each monthly value",
            }

            encoding = {}
            if args.compress:
                for name in year_ds.data_vars:
                    encoding[name] = {"zlib": True, "complevel": 4}

            year_ds.to_netcdf(target, encoding=encoding or None)
            year_ds.close()

            size = os.path.getsize(target)
            written_bytes += size
            print(f"    -> {os.path.basename(target)}  {human(size)}  {len(months)} step(s)")

            if not args.no_verify:
                with xr.open_dataset(target) as check:
                    steps = int(check.sizes["time"])
                if steps != len(months):
                    failures.append(f"{year}: written file has {steps} steps, expected {len(months)}")

            rows.append(
                {
                    "year": year,
                    "months": len(months),
                    "months_list": ";".join(f"{year}-{m:02d}" for m in months),
                    "days_per_month": ";".join(str(d) for d in day_counts),
                    "total_days": sum(day_counts),
                    "bytes": size,
                    "output": os.path.basename(target),
                }
            )

        except Exception as exc:  # noqa: BLE001
            failures.append(f"{year}: {exc}")
            print(f"    FAILED: {exc}", file=sys.stderr)
            try:
                if os.path.exists(target):
                    os.remove(target)
            except OSError:
                pass

    if rows:
        with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nManifest written: {manifest_path}")

    elapsed = (datetime.now() - started).total_seconds()
    print(f"\nWrote {len(rows)} year file(s), skipped {skipped}, {human(written_bytes)}, "
          f"{elapsed / 60:.1f} min.")

    if warnings:
        print(f"\n{len(warnings)} data warning(s):")
        for line in warnings:
            print(f"  {line}")
        print("  (those months were still averaged, with n_days recording the real count)")

    if failures:
        print(f"\n{len(failures)} issue(s):")
        for line in failures:
            print(f"  {line}")
        print("\nRerun the same command: finished years are skipped.")
        return 2

    print("All years written and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
