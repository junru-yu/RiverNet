#!/usr/bin/env python3
"""Download historical GloFAS discharge in resumable monthly batches. Daily timestamps mark the end of each 24-hour averaging window."""

from __future__ import annotations

import argparse
import calendar
import os
import shutil
import sys
import time

import download_glofas as g

VARIABLE = "average_river_discharge_in_the_last_24_hours"
DEFAULT_OUTDIR = r"G:\eu_monthly\glofas_daily"
DEFAULT_START = "2025-01"
DEFAULT_END = "2026-11"


def parse_ym(text: str) -> tuple[int, int]:
    try:
        y, m = text.split("-")
        year, month = int(y), int(m)
    except Exception:
        raise SystemExit(f"Expected YYYY-MM, got {text!r}") from None
    if not 1 <= month <= 12 or not 1979 <= year <= 2026:
        raise SystemExit(f"Month out of range: {text!r}")
    return year, month


def month_range(start: tuple[int, int], end: tuple[int, int]):
    y, m = start
    while (y, m) <= end:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def covers(entry: dict, request: dict) -> bool:
    """True if this constraint entry allows every requested value."""
    for dim, values in request.items():
        allowed = entry.get(dim)
        if allowed and not set(map(str, values)) <= set(map(str, allowed)):
            return False
    return True


def allowed_values(constraints: list[dict], request: dict, dim: str) -> set[str]:
    """Values of `dim` that exist for the rest of the request being fixed."""
    others = {k: v for k, v in request.items() if k != dim}
    out: set[str] = set()
    for entry in constraints:
        if covers(entry, others):
            out |= set(map(str, entry.get(dim, [])))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chunked, resumable CEMS-GLOFAS historical downloader.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--start", default=DEFAULT_START, help="First month, YYYY-MM")
    p.add_argument("--end", default=DEFAULT_END, help="Last month, YYYY-MM")
    p.add_argument(
        "--outdir",
        default=DEFAULT_OUTDIR,
        help="Destination folder for the .zip chunks (default: %(default)s)",
    )
    p.add_argument("--system-version", default="version_4_0")
    p.add_argument("--product-type", default="consolidated", choices=g.ENUMS["product_type"])
    p.add_argument("--variable", default=VARIABLE, choices=g.ENUMS["variable"])
    p.add_argument("--data-format", default="netcdf", choices=g.ENUMS["data_format"])
    p.add_argument("--download-format", default="zip", choices=g.ENUMS["download_format"])
    p.add_argument("--limit", type=int, default=None, help="Only process the first N chunks")
    p.add_argument("--sleep", type=float, default=3.0, help="Seconds to wait between chunks")
    p.add_argument("--retries", type=int, default=3, help="Retries per chunk before giving up")
    p.add_argument("--force", action="store_true", help="Re-download chunks whose file already exists")
    p.add_argument("--mb-per-day", type=float, default=110.0, help="Used only for the size estimate")
    p.add_argument("--dry-run", action="store_true", help="List chunks and estimate size, download nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    start, end = parse_ym(args.start), parse_ym(args.end)
    if start > end:
        raise SystemExit("--start must not be after --end")

    timespan = g.TIMESPAN_BY_VARIABLE[args.variable]

    print(f"Fetching the official constraints file for {g.DATASET} ...")
    constraints = g.fetch_constraints()
    if constraints is None:
        print(
            "ERROR: could not fetch constraints, refusing to guess. "
            "Rerun when the network works.",
            file=sys.stderr,
        )
        return 1
    print(f"  {len(constraints)} constraint entries loaded.\n")

    os.makedirs(args.outdir, exist_ok=True)
    log_path = os.path.join(args.outdir, "download_log.txt")

    chunks = []
    skipped = []
    for year, month in month_range(start, end):
        base = {
            "system_version": [args.system_version],
            "hydrological_model": ["lisflood"],
            "product_type": [args.product_type],
            "timespan": [timespan],
            "variable": [args.variable],
            "year": [str(year)],
            "month": [f"{month:02d}"],
        }
        real_days = [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)]
        available = allowed_values(constraints, base, "day")
        days = [d for d in real_days if d in available]
        missing = [d for d in real_days if d not in available]

        if not days:
            skipped.append(f"{year}-{month:02d}: no data listed")
            continue

        target = os.path.join(args.outdir, f"glofas_v4_avgdis_{year}-{month:02d}.zip")
        chunks.append({"year": year, "month": month, "days": days, "target": target})
        if missing:
            skipped.append(f"{year}-{month:02d}: missing day(s) {', '.join(missing)}")

    if args.limit:
        chunks = chunks[: args.limit]

    total_days = sum(len(c["days"]) for c in chunks)
    estimate_gb = total_days * args.mb_per_day / 1024.0
    print(f"Chunks to fetch : {len(chunks)}")
    print(f"Days covered    : {total_days}")
    print(f"Rough size      : ~{estimate_gb:,.1f} GB ({args.mb_per_day:g} MB/day assumed, uncompressed upper bound)")

    if skipped:
        print(f"\nPartial/absent months ({len(skipped)}):")
        for line in skipped[:20]:
            print(f"  {line}")
        if len(skipped) > 20:
            print(f"  ... and {len(skipped) - 20} more (not repeated here)")

    try:
        free_gb = shutil.disk_usage(args.outdir).free / 1024**3
        print(f"\nFree space on target: {free_gb:,.1f} GB")
        if free_gb < estimate_gb:
            print("  WARNING: free space is below the estimate. Stage the run or use another disk.")
    except OSError as exc:
        print(f"\n(could not check free space: {exc})")

    if args.dry_run:
        print("\n(dry run - nothing downloaded)")
        for c in chunks[:10]:
            print(f"  {c['year']}-{c['month']:02d}  days={len(c['days'])}  -> {os.path.basename(c['target'])}")
        if len(chunks) > 10:
            print(f"  ... and {len(chunks) - 10} more")
        return 0

    try:
        import cdsapi
    except ImportError:
        print('\nERROR: cdsapi missing. Run: pip install "cdsapi>=0.7.7"', file=sys.stderr)
        return 1

    client = cdsapi.Client()
    failures: list[str] = []
    done_bytes = 0
    started = time.time()

    for index, chunk in enumerate(chunks, 1):
        target = chunk["target"]
        label = f"{chunk['year']}-{chunk['month']:02d}"

        if os.path.exists(target) and os.path.getsize(target) > 0 and not args.force:
            print(f"[{index}/{len(chunks)}] {label}  already present, skipped")
            done_bytes += os.path.getsize(target)
            continue

        request = {
            "system_version": [args.system_version],
            "hydrological_model": ["lisflood"],
            "product_type": [args.product_type],
            "timespan": [timespan],
            "variable": [args.variable],
            "year": [str(chunk["year"])],
            "month": [f"{chunk['month']:02d}"],
            "day": chunk["days"],
            "data_format": args.data_format,
            "download_format": args.download_format,
        }

        print(f"[{index}/{len(chunks)}] {label}  {len(chunk['days'])} day(s) ...", flush=True)
        for attempt in range(1, args.retries + 1):
            try:
                client.retrieve(g.DATASET, request, target)
                size = os.path.getsize(target)
                done_bytes += size
                line = f"{label} OK {size} bytes"
                print(f"    {line}")
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                break
            except Exception as exc:  # noqa: BLE001
                wait = args.sleep * (2 ** (attempt - 1))
                print(f"    attempt {attempt}/{args.retries} failed: {exc}")
                if attempt == args.retries:
                    failures.append(f"{label}: {exc}")
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(f"{label} FAILED {exc}\n")
                else:
                    print(f"    retrying in {wait:g}s")
                    time.sleep(wait)

        time.sleep(args.sleep)

    elapsed = time.time() - started
    print(f"\nFinished in {elapsed / 60:.1f} min, {done_bytes / 1024**3:,.2f} GB written to {args.outdir}")
    if failures:
        print(f"\n{len(failures)} chunk(s) failed:")
        for line in failures:
            print(f"  {line}")
        print("\nJust rerun the same command: existing files are skipped, failures are retried.")
        return 2
    print("All chunks downloaded. Rerun any time; nothing will be fetched twice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
