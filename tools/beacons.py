#!/usr/bin/env python3
"""NCDXF/IARU beacons in a recording made with `skimmer --record`.

usage: beacons.py iq.cs16[.zst] [more recordings] [--grid KO12DD] [--ppm X]
                  [--status IBPStatus.csv] [--csv out.csv]

Eighteen beacons share 14100, 18110, 21150, 24930 and 28200 kHz, one 10 s
slot each, repeating every 3 minutes: the callsign at 22 WPM and a 1 s dash
with 100 W, then dashes with 10 W, 1 W and 0.1 W. The clock tells who sends,
so nothing is decoded: each slot is compared with the keying of the one
beacon it belongs to. PATH.meta must be beside the recording (start time).

A slot counts as heard when the score (energy matching the callsign's
characters and the first dash, in units of the noise) exceeds --threshold
within --tol Hz of the nominal frequency. The same search on neighbouring
frequencies, where no beacon is, gives the control: its alarm rate shows
how far the detections can be trusted. A slot with a high score whose signal
does not pause between the dots and dashes, or does not weaken after the
first dash, is another signal and counts as QRM (a beacon may be under it).

SNR is that of the 100 W dash in 500 Hz. "weakest" is the lowest power whose
dash was still found, with all the stronger ones. Needs numpy (and zstd).
"""
import argparse
import csv
import math
import subprocess
import time

import numpy as np

BANDS = [14100000, 18110000, 21150000, 24930000, 28200000]
# In transmission order; approximate positions (latitude, longitude).
BEACONS = [
    ("4U1UN", 40.8, -74.0), ("VE8AT", 68.3, -133.5), ("W6WX", 37.2, -121.9), ("KH6RS", 20.8, -156.5),
    ("ZL6B", -41.0, 175.6), ("VK6RBP", -32.1, 116.0), ("JA2IGY", 34.5, 136.8), ("RR9O", 55.0, 82.9),
    ("VR2B", 22.3, 114.2), ("4S7B", 6.9, 79.9), ("ZS6DN", -25.9, 28.3), ("5Z4B", -1.3, 36.8),
    ("4X6TU", 32.1, 34.8), ("OH2B", 60.3, 24.4), ("CS3B", 32.8, -16.8), ("LU4AA", -34.6, -58.4),
    ("OA4B", -12.1, -77.0), ("YV5B", 10.4, -66.9),
]
MORSE = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", (
    ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. "
    "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----.").split()))
DOT = 1.2 / 22
FS = 1000  # sample rate of the narrow channel around a beacon frequency
USABLE = 400  # Hz each side of it that the channel filter passes flat
NFFT = 2 * FS  # 0.5 Hz bins
LATE = np.arange(-0.10, 0.601, 0.02)  # start of the call after the slot's start [s]
GAP1 = np.arange(0.10, 1.501, 0.05)  # callsign to the first dash [s]
GAPS = np.arange(0.05, 0.601, 0.05)  # between dashes [s]


def read_meta(path):
    meta = {}
    for line in open(path):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    if meta.get("format", "cs16") != "cs16":
        raise SystemExit(f"{path}: only cs16 recordings are supported")
    return float(meta["rate"]), float(meta["center_hz"]), float(meta["start_unix"])


def channel(path, rate, offset):
    """Samples around `offset` Hz from the centre, at FS (overlap-save FFT filter)."""
    rate = int(rate)
    n, ov, m = 8 * rate, rate, 8 * FS
    f = np.arange(-m // 2, m // 2)
    w = np.clip((FS / 2 - abs(f) / 8) / (FS / 2 - USABLE), 0, 1)
    k0 = round(offset * 8)
    proc = subprocess.Popen(["zstd", "-dcq", path], stdout=subprocess.PIPE) if path.endswith(".zst") else None
    src = proc.stdout if proc else open(path, "rb")
    x, out, total, last = np.zeros(ov, np.complex64), [], 0, False
    while not last:
        d = src.read(4 * (n - len(x)))
        a = np.frombuffer(d[: len(d) // 4 * 4], "<i2").astype(np.float32) / 32768
        total += len(a) // 2
        x = np.concatenate([x, a[::2] + 1j * a[1::2]])
        if len(x) < n:
            last = True
            x = np.concatenate([x, np.zeros(n - len(x), np.complex64)])
        y = np.fft.ifft(np.fft.ifftshift(np.fft.fft(x)[(k0 + f) % n] * w)) * m / n
        out.append(y[FS:-FS].astype(np.complex64))
        x = x[n - 2 * ov:]
    src.close()
    if proc:
        proc.wait()
    return np.concatenate(out)[: total * FS // rate]


def keying(call):
    """[(start, [(on, off), ...]) of each character] and the end of the call, in seconds."""
    t, chars = 0.0, []
    for c in call:
        marks = []
        for e in MORSE[c]:
            d = DOT * (3 if e == "-" else 1)
            marks.append((t, t + d))
            t += d + DOT
        chars.append(marks)
        t += 2 * DOT
    return chars, t - 3 * DOT


def energies(seg, starts, marks):
    """Matched energy at each start time (rows) and frequency (columns); white
    noise of unit power per sample gives an average of 1."""
    t0 = marks[0][0]
    ln = round((marks[-1][1] - t0) * FS)
    tpl = np.zeros(ln, np.float32)
    for a, b in marks:
        tpl[round((a - t0) * FS):round((b - t0) * FS)] = 1
    i = np.round((np.asarray(starts) + t0) * FS).astype(int)[:, None] + np.arange(ln)
    x = np.where((i >= 0) & (i < len(seg)), seg[np.clip(i, 0, len(seg) - 1)], 0) * tpl
    return np.abs(np.fft.fft(x, NFFT, axis=1)[:, KEEP]) ** 2 / tpl.sum()


FREQ = np.fft.fftfreq(NFFT, 1 / FS)
KEEP = np.nonzero(abs(FREQ) < USABLE)[0]
KEEP = KEEP[np.argsort(FREQ[KEEP])]
FREQ = FREQ[KEEP]
PRE = 0.5  # seconds kept before the slot


def pauses(marks):
    return [(a[1], b[0]) for a, b in zip(marks, marks[1:])]


def length(spans):
    return sum(b - a for a, b in spans) * FS


def analyse(seg, call, tol, shift):
    """One slot (starting PRE seconds early): result at the beacon's frequency
    and the best scores of the control blocks beside it."""
    dash = [(0.0, 1.0)]
    noise = np.median(energies(seg, np.arange(0, 9.5, 0.5), dash)) / math.log(2)
    if not noise > 0:
        return None
    seg = seg / math.sqrt(noise)
    chars, end = keying(call)
    score = sum(energies(seg, PRE + LATE, c) for c in chars)
    d1 = energies(seg, PRE + end + np.arange(LATE[0] + GAP1[0], LATE[-1] + GAP1[-1] + 0.01, 0.01), dash)
    row = lambda late, gap: np.round((late + gap - LATE[0] - GAP1[0]) / 0.01).astype(int)
    first = np.stack([d1[row(late, GAP1)] for late in LATE])  # late, gap, frequency
    total = score + first.max(1)
    # The same for the pauses inside the characters: silent if it is the beacon.
    gapped = [c for c in chars if len(c) > 1]
    quiet = sum(energies(seg, PRE + LATE, pauses(c)) for c in gapped)
    n_on, n_off = sum(map(length, chars)), sum(length(pauses(c)) for c in gapped)

    def keyed(il, k):
        on = (score[il, k] - len(chars)) / n_on
        off = (quiet[il, k] - len(gapped)) / n_off
        if off > 0.5 * on:
            return False
        ig = first[il, :, k].argmax()
        t = PRE + LATE[il] + end + GAP1[ig]
        # The second dash has a tenth of the power; allow for fading.
        second = max(energies(seg, [t + 1 + g], dash)[0, k] for g in GAPS)
        return second < 0.5 * first[il, ig, k] + 5

    f = FREQ - shift
    here = np.nonzero(abs(f) <= tol)[0]
    il, k = np.unravel_index(total[:, here].argmax(), (len(LATE), len(here)))
    k = here[k]
    ig = first[il, :, k].argmax()
    t1 = LATE[il] + end + GAP1[ig]
    # The 10 W, 1 W and 0.1 W dashes: the common gap that fits the 10 W one best.
    steps = np.array([[energies(seg, [PRE + t1 + j * (1 + g)], dash)[0, k] for j in (1, 2, 3)] for g in GAPS])
    ib = steps[:, 0].argmax()
    control = []
    for lo in np.arange(-USABLE, USABLE - 2 * tol + 1, 2 * tol):
        if lo + 2 * tol < shift - 2 * tol or lo > shift + 2 * tol:
            block = np.nonzero((FREQ >= lo) & (FREQ < lo + 2 * tol))[0]
            cl, ck = np.unravel_index(total[:, block].argmax(), (len(LATE), len(block)))
            control.append((float(total[cl, block[ck]]), keyed(cl, block[ck])))
    return dict(keyed=keyed(il, k), score=float(total[il, k]), hz=float(FREQ[k]), late=float(LATE[il]), gap1=float(GAP1[ig]),
                gap=float(GAPS[ib]), dashes=[float(first[il, ig, k])] + [float(v) for v in steps[ib]], control=control)


def locator(g):
    g = g.upper()
    lon, lat = (ord(g[0]) - 65) * 20 - 180 + int(g[2]) * 2, (ord(g[1]) - 65) * 10 - 90 + int(g[3])
    if len(g) >= 6:
        return lat + (ord(g[5]) - 64.5) / 24, lon + (ord(g[4]) - 64.5) / 12
    return lat + 0.5, lon + 1


def path_to(a, b):
    """Great-circle distance [km] and bearing [deg]."""
    la, lo, lb, lp = map(math.radians, (*a, *b))
    d = math.acos(max(-1, min(1, math.sin(la) * math.sin(lb) + math.cos(la) * math.cos(lb) * math.cos(lp - lo))))
    az = math.atan2(math.sin(lp - lo) * math.cos(lb),
                    math.cos(la) * math.sin(lb) - math.sin(la) * math.cos(lb) * math.cos(lp - lo))
    return 6371 * d, math.degrees(az) % 360


def db(x):
    return 10 * math.log10(max(x, 1e-3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--grid", default="KO12DD", help="our locator")
    ap.add_argument("--ppm", type=float, default=0.0, help="known frequency error of the receiver")
    ap.add_argument("--tol", type=float, default=20.0, help="search this many Hz around the frequency")
    ap.add_argument("--threshold", type=float, default=32.0, help="score from which a slot counts as heard")
    ap.add_argument("--status", help="IBPStatus.csv from ncdxf.org (which beacons are off the air)")
    ap.add_argument("--csv", help="write every slot to this file")
    a = ap.parse_args()
    status = {}
    if a.status:
        status = {r[0]: r[1] for r in csv.reader(open(a.status)) if len(r) > 1}
    rows = []
    for path in a.files:
        rate, center, start = read_meta(path.removesuffix(".zst") + ".meta")
        bands = [b for b in BANDS if abs(b - center) + USABLE < 0.45 * rate]
        if not bands:
            print(f"{path}: no beacon frequency in this recording")
        for band in bands:
            y = channel(path, rate, band - center)
            seen, control = {}, []
            s = math.ceil((start + PRE) / 10) * 10
            while s + 9.5 <= start + len(y) / FS:
                i = round((s - PRE - start) * FS)
                name = BEACONS[(int(s) % 180 // 10 - BANDS.index(band)) % 18][0]
                r = analyse(y[i:i + 10 * FS], name, a.tol, band * a.ppm * 1e-6)
                if r:
                    r["qrm"] = r["score"] >= a.threshold and not r["keyed"]
                    r["heard"] = r["score"] >= a.threshold and r["keyed"]
                    seen.setdefault(name, []).append(r)
                    if not r["heard"]:
                        control += r["control"]
                    rows.append([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(s)), band // 1000, name,
                                 int(r["heard"]), int(r["qrm"]), f"{r['score']:.1f}", f"{r['hz']:.1f}", f"{r['late']:.2f}",
                                 f"{r['gap1']:.2f}", f"{r['gap']:.2f}", *(f"{db(v):.1f}" for v in r["dashes"])])
                s += 10
            print(f"\n{band / 1000:.0f} kHz  {time.strftime('%Y-%m-%d %H:%M', time.gmtime(start))} UTC, "
                  f"{len(y) / FS / 60:.0f} min  ({path})")
            print("beacon      km   az  heard  best score  SNR/500Hz  weakest    Hz  late")
            for name, lat, lon in BEACONS:
                if name not in seen:
                    continue
                km, az = path_to(locator(a.grid), (lat, lon))
                h = [r for r in seen[name] if r["heard"]]
                line = f"{name:7} {km:6.0f}  {az:3.0f}  {len(h):2}/{len(seen[name]):<2}  {max(r['score'] for r in seen[name]):10.1f}"
                if h:
                    # A dash is found when 11 dB above the noise in 1 Hz.
                    n = max(next((j for j, v in enumerate(r["dashes"]) if db(v) < 11), 4) for r in h)
                    snr = np.median([db(r["dashes"][0]) for r in h]) - db(500)
                    line += (f"  {snr:6.0f} dB  {['-', '100 W', '10 W', '1 W', '0.1 W'][n]:>7}"
                             f"  {np.median([r['hz'] for r in h]):+5.1f}  {np.median([r['late'] for r in h]):.2f}")
                if q := sum(r["qrm"] for r in seen[name]):
                    line += f"  QRM in {q}"
                if status.get(name) == "OFF":
                    line += "  (reported off the air)"
                print(line)
            if control:
                high = [k for v, k in control if v >= a.threshold]
                print(f"control: {sum(high)} false alarms in {len(control)} searches beside the frequency "
                      f"(other signals rejected: {len(high) - sum(high)})")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("utc khz beacon heard qrm score hz late gap1 gap db100w db10w db1w db01w".split())
            w.writerows(rows)


if __name__ == "__main__":
    main()
