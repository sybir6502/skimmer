#!/usr/bin/env python3
"""Score skimmer spots against RBN spots recorded at the same time.

usage: rbn_eval.py --rbn rbn.txt --spots spots.txt --meta iq.cs16.meta \\
                   --band 7001.1-7054.9 [--near REGEX] [--list]

rbn.txt     from tools/rbn_log.py (all bands)
spots.txt   stdout of `skimmer decode` (cluster lines), live or from the
            recording played back with --source file
meta        the recording's .meta file (start time); the end is taken from
            the size of the recording beside it

RBN reference: a station counts as *confirmed* when at least two different
RBN skimmers spotted the same call within 0.5 kHz in the band, and as
*near* when at least two of those skimmers match --near (default: central
Europe), i.e. it was probably audible here too.

Our spots (one entry per call):
  correct   the call is confirmed on RBN at that frequency
  elsewhere the call is confirmed on RBN (two or more skimmers) on another
            frequency or band: a real station, e.g. a contest caller
            answering a CQ on someone else's frequency
  single    only one RBN skimmer spotted the call: uncertain
  unknown   RBN never spotted the call: most likely a misread
Recall: the share of *near* stations that we spotted correctly.
"""
import argparse
import os
import re
import statistics as st
from collections import defaultdict

SPOT = re.compile(r"DX de (\S+?):?\s+([\d.]+)\s+(\S+)\s+(?:(CW|RTTY|FT8|FT4|BCN|PSK\w*)\s+)?(-?\d+) dB\s+(\d+) (?:WPM|BPS)")
DEFAULT_NEAR = r"^(S[NOPQR]|3Z|HF|O[KL]|OM|D[A-R]|HA|HG|LY|YL|ES|OE|S5|9A|YO|U[R-Z]|EW|SM|SA|OZ|HB)\d"
FTOL = 0.5  # kHz


def read_meta(path):
    meta = {}
    for line in open(path):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    start = float(meta["start_unix"])
    rate = float(meta["rate"])
    data = path[: -len(".meta")]
    bps = {"cs16": 4, "cf32": 8, "s8": 2, "u8": 2}[meta.get("format", "cs16")]
    end = start + os.path.getsize(data) / bps / rate if os.path.exists(data) else start + 1e9
    return start, end


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rbn", required=True)
    ap.add_argument("--spots", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--band", required=True, help="decoded band in kHz, e.g. 7001.1-7054.9")
    ap.add_argument("--near", default=DEFAULT_NEAR, help="regex for RBN skimmers near us")
    ap.add_argument("--list", action="store_true", help="list every station")
    a = ap.parse_args()
    lo, hi = map(float, a.band.split("-"))
    t0, t1 = read_meta(a.meta)
    near_rx = re.compile(a.near)

    rbn_band = []        # CW spots in band and time window
    spotters_of = defaultdict(set)  # call -> RBN skimmers, any band
    for line in open(a.rbn, encoding="latin1"):
        t, _, s = line.partition("\t")
        m = SPOT.search(s)
        if not m:
            continue
        try:
            t = float(t)
        except ValueError:
            continue
        if not (t0 - 60 <= t <= t1 + 60):
            continue
        spotter, f, call, mode = m.group(1).replace("-#", ""), float(m.group(2)), m.group(3), m.group(4) or "CW"
        spotters_of[call].add(spotter)
        if mode == "CW" and lo <= f <= hi:
            rbn_band.append((spotter, f, call, int(m.group(5))))

    # RBN stations: call -> frequency, spotters
    by_call = defaultdict(list)
    for sp, f, call, snr in rbn_band:
        by_call[call].append((sp, f, snr))
    stations = {}
    for call, rs in by_call.items():
        f = st.median(r[1] for r in rs)
        sps = {r[0] for r in rs if abs(r[1] - f) <= FTOL}
        near = {s for s in sps if near_rx.match(s)}
        stations[call] = dict(f=f, fs=sorted({r[1] for r in rs}), n=len(sps), near=len(near),
                              snr=st.median(r[2] for r in rs if r[0] in near) if near else None)
    confirmed = {c: s for c, s in stations.items() if s["n"] >= 2}
    nearby = {c: s for c, s in confirmed.items() if s["near"] >= 2}

    # Our spot lines carry only the time of day (HHMMZ): skip those outside
    # the window, so that a live spots log can be passed whole.
    def in_window(line):
        z = re.search(r"\b(\d{2})(\d{2})Z\s*$", line)
        if not z or t1 - t0 >= 86400 - 120:
            return True
        m_of_day = int(z.group(1)) * 60 + int(z.group(2))
        a0, a1 = int((t0 // 60) % 1440), int(((t1 + 59) // 60) % 1440)
        return a0 <= m_of_day <= a1 if a0 <= a1 else (m_of_day >= a0 or m_of_day <= a1)

    ours = defaultdict(list)
    skipped = 0
    for line in open(a.spots, encoding="latin1"):
        m = SPOT.search(line)
        if m and not in_window(line):
            skipped += 1
            continue
        if m:
            ours[m.group(3)].append((float(m.group(2)), int(m.group(5)), int(m.group(6))))

    verdict = {}
    for call, os_ in ours.items():
        f = st.median(o[0] for o in os_)
        # Contest stations CQ on their own frequency, call others on theirs
        # and move: any of our frequencies may match any RBN one.
        hit = call in confirmed and any(abs(rf - o[0]) <= FTOL + 0.5 for o in os_ for rf in confirmed[call]["fs"])
        if hit:
            f = min((o[0] for o in os_), key=lambda x: min(abs(x - rf) for rf in confirmed[call]["fs"]))
        others = ",".join(sorted(c for c, s in confirmed.items() if abs(s["f"] - f) <= FTOL and c != call))
        if hit:
            v = "correct"
        elif len(spotters_of.get(call, ())) >= 2:
            v = "elsewhere"
        elif call in spotters_of:
            v = "single"
        else:
            v = "unknown"
        other = others if v in ("single", "unknown") else ""
        verdict[call] = (v, f, len(os_), other)

    n = len(verdict)
    cnt = defaultdict(int)
    for v in verdict.values():
        cnt[v[0]] += 1
    found = sum(1 for c in nearby if verdict.get(c, ("",))[0] == "correct")
    print(f"window {(t1 - t0) / 60:.0f} min, band {lo}-{hi} kHz")
    if skipped:
        print(f"({skipped} of our spots outside the window skipped)")
    print(f"RBN: {len(confirmed)} confirmed stations, {len(nearby)} near")
    print(f"ours: {n} calls: correct {cnt['correct']}, elsewhere {cnt['elsewhere']}, "
          f"single {cnt['single']}, unknown {cnt['unknown']}")
    bad = cnt["unknown"]
    if n:
        print(f"precision {100 * (n - bad) / n:.0f}% (unknown calls: {bad}), "
              f"strict {100 * (cnt['correct'] + cnt['elsewhere']) / n:.0f}% (single counted as bad)")
    if nearby:
        print(f"recall {100 * found / len(nearby):.0f}% ({found} of {len(nearby)} near stations)")
    print()
    for call, (v, f, k, other) in sorted(verdict.items(), key=lambda x: x[1][1]):
        if a.list or v != "correct":
            print(f"  {f:8.1f}  {call:<11}{v:<10}{k:3d}x  {('RBN: ' + other) if other else ''}")
    if a.list:
        print("\nnear stations we did not spot:")
        for c, s in sorted(nearby.items(), key=lambda x: x[1]["f"]):
            if verdict.get(c, ("",))[0] != "correct":
                print(f"  {s['f']:8.1f}  {c:<11}{s['near']:3d} near skimmers, SNR {s['snr']}")


if __name__ == "__main__":
    main()
