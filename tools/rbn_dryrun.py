#!/usr/bin/env python3
"""Dry run before feeding the RBN: log what we would send, compare it with the RBN.

usage: rbn_dryrun.py log HOST:PORT CALL DIR [UNTIL]
       rbn_dryrun.py report DIR [DATE...]

log     reads the skimmer's cluster port and the RBN telnet feed (login CALL)
        side by side, until the UTC date UNTIL (YYYY-MM-DD). Sends nothing.
        Files, one per UTC day: DIR/ours-DATE.txt, DIR/rbn-DATE.txt, lines
        "<unix time>\\t<line>". Connection changes are "#" lines.
report  unconfirmed: our calls (one entry per call and band) that no RBN
        skimmer spotted on any band within 15 minutes; "of these near a call"
        have one letter different from a call the RBN had on that frequency,
        most likely misreads. The same count for each nearby RBN skimmer
        (calls no OTHER skimmer had). Coverage: stations and hours heard by at
        least two other nearby skimmers, in hours when we were on that band.
        Our spots are left out while the RBN feed was down.
"""
import os
import re
import shutil
import socket
import statistics as st
import sys
import threading
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rbn_eval import DEFAULT_NEAR, SPOT  # noqa: E402

WIN = 900  # s, how far apart our spot and the RBN's may be
MIN_FREE = 20e9  # bytes left on the disk


def day(t):
    return time.strftime("%Y-%m-%d", time.gmtime(t))


def follow(name, addr, call, folder, end, silent):
    """Append every line from the cluster at addr; reconnect when it drops or
    stays silent for `silent` seconds."""
    def put(s):
        t = time.time()
        with open(f"{folder}/{name}-{day(t)}.txt", "a") as f:
            f.write("".join(f"{t:.1f}\t{x}\n" for x in s))

    while time.time() < end:
        try:
            with socket.create_connection(addr, timeout=30) as s:
                s.settimeout(5)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 20)
                buf, logged, last = b"", False, time.time()
                while time.time() < end:
                    try:
                        d = s.recv(65536)
                    except socket.timeout:
                        if time.time() - last > silent:
                            raise OSError("silent")
                        continue
                    if not d:
                        raise OSError("closed")
                    last = time.time()
                    buf += d
                    if not logged:
                        if b"call" in buf.lower():
                            s.sendall(call.encode() + b"\r\n")
                            logged, buf = True, b""
                            put(["# connected"])
                        continue
                    *lines, buf = buf.split(b"\n")
                    if lines:
                        put([x.decode("latin1").rstrip() for x in lines])
        except OSError as e:
            put([f"# {e}"])
            time.sleep(10)


def log(addr, call, folder, until="2100-01-01"):
    import calendar
    os.makedirs(folder, exist_ok=True)
    end = calendar.timegm(time.strptime(until, "%Y-%m-%d"))
    host, port = addr.rsplit(":", 1)
    for a in (("ours", (host, int(port)), 1e9), ("rbn", ("telnet.reversebeacon.net", 7000), 120)):
        threading.Thread(target=follow, args=(a[0], a[1], call, folder, end, a[2]), daemon=True).start()
    while time.time() < end:
        if shutil.disk_usage(folder).free < MIN_FREE:
            sys.exit(0)
        time.sleep(30)


def spots(path):
    if not os.path.exists(path):
        return
    for line in open(path, encoding="latin1"):
        t, _, s = line.partition("\t")
        m = SPOT.search(s)
        if m:
            yield float(t), m.group(1).replace("-#", ""), float(m.group(2)), m.group(3), m.group(4) or "CW", s


def near_miss(a, b):
    """One letter changed, lost or added."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] or a[i:] == b[i + 1:] or a[i + 1:] == b[i:]


def report(folder, dates):
    if not dates:
        dates = sorted(f[5:15] for f in os.listdir(folder) if re.fullmatch(r"ours-\d{4}-\d\d-\d\d\.txt", f))
    ours = [x for d in dates for x in spots(f"{folder}/ours-{d}.txt")]
    ours = [(t, f, c, bool(re.search(r"\bCQ\b", s))) for t, _, f, c, _, s in ours]
    band = lambda f: int(f // 1000)  # noqa: E731
    slots = defaultdict(set)
    for t, f, _, _ in ours:
        slots[band(f), int(t // 3600)].add(int(t // 600))
    hours = {k for k, v in slots.items() if len(v) >= 4}  # we were on this band in this hour
    lim = {b: (min(f for _, f, _, _ in ours if band(f) == b), max(f for _, f, _, _ in ours if band(f) == b))
           for b in {k[0] for k in slots}}
    near = re.compile(DEFAULT_NEAR)
    seen = defaultdict(list)  # call -> (time, skimmer), all bands and modes
    here = []  # CW spots on our bands while we listened
    alive = set()
    for d in dates:
        for t, sp, f, c, mode, _ in spots(f"{folder}/rbn-{d}.txt"):
            alive.add(int(t // 300))
            seen[c].append((t, sp))
            b = band(f)
            if mode == "CW" and b in lim and lim[b][0] <= f <= lim[b][1]:
                here.append((t, sp, f, c))
    freq = defaultdict(set)  # 1 kHz cell -> calls on the RBN, for near misses
    for t, _, f, c in here:
        freq[round(f), int(t // WIN)].add(c)

    def known(c, t, but=None):
        return any(abs(x - t) <= WIN and s != but for x, s in seen.get(c, ()))

    def heard(t):  # the RBN feed ran for the whole window around t
        return all(k in alive for k in range(int((t - WIN) // 300), int((t + WIN) // 300) + 1))

    print("days:", *dates, "| hours on a band:", len(hours), "| RBN feed:", f"{len(alive) / 12:.1f} h")
    for title, sel in (("everything", ours), ("CQ only", [o for o in ours if o[3]])):
        calls = defaultdict(list)
        for t, f, c, cq in sel:
            if heard(t):
                calls[c, band(f)].append((t, f, cq))
        bad = {k: v for k, v in calls.items() if not any(known(k[0], t) for t, _, _ in v)}
        close = {}
        for (c, b), v in bad.items():
            hit = {x for t, f, _ in v for df in (-1, 0, 1) for dt in (-1, 0, 1)
                   for x in freq.get((round(f) + df, int(t // WIN) + dt), ()) if near_miss(c, x)}
            if hit:
                close[c, b] = hit
        n = max(len(calls), 1)
        print(f"\n== {title}: {len(sel)} spots, {len(calls)} calls compared, "
              f"unconfirmed {len(bad)} ({100 * len(bad) / n:.1f}%), of these near a call: {len(close)}")
        for (c, b), v in sorted(bad.items(), key=lambda x: -len(x[1])):
            print(f"  {c:<11}{len(v):3d}x  {v[0][1]:8.1f}  {time.strftime('%d. %H:%M', time.gmtime(v[0][0]))}  "
                  f"{'CQ' if any(x[2] for x in v) else 'DE'}  {'RBN: ' + ','.join(sorted(close[c, b])) if (c, b) in close else ''}")

    theirs = defaultdict(dict)  # nearby skimmer -> (call, band) -> times
    for t, sp, f, c in here:
        if near.match(sp) and (band(f), int(t // 3600)) in hours and heard(t):
            theirs[sp].setdefault((c, band(f)), []).append(t)
    rate = {sp: 100 * sum(not any(known(c, t, sp) for t in ts) for (c, _), ts in v.items()) / len(v)
            for sp, v in theirs.items() if len(v) >= 30}
    if rate:
        print(f"\nnearby RBN skimmers, unconfirmed: median {st.median(rate.values()):.1f}%, "
              f"worst {max(rate.values()):.1f}% ({len(rate)} skimmers)")
    who = defaultdict(set)
    for t, sp, f, c in here:
        if near.match(sp) and (band(f), int(t // 3600)) in hours:
            who[c, band(f), int(t // 3600)].add(sp)
    mine = {cq: {(c, band(f), int(t // 3600)) for t, f, c, q in ours if q or not cq} for cq in (False, True)}
    ref = [k for k, v in who.items() if len(v) >= 2]
    cov = {}
    for sp in theirs:
        r = [k for k, v in who.items() if len(v - {sp}) >= 2]
        cov[sp] = 100 * sum(sp in who[k] for k in r) / max(len(r), 1)
    if ref:
        for title, cq in (("everything", False), ("CQ only", True)):
            q = 100 * sum(k in mine[cq] for k in ref) / len(ref)
            print(f"coverage, {title}: {q:.0f}% of {len(ref)}, place {1 + sum(x > q for x in cov.values())} "
                  f"of {len(cov) + 1}, median {st.median(cov.values()):.0f}%, best {max(cov.values()):.0f}%")


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "log":
        log(*sys.argv[2:6])
    elif len(sys.argv) >= 3 and sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
