#!/bin/sh
# Analyses the newest beacon recording; run by latarnie.service after latarnie.sh.
set -u
S=$HOME/skimmer
D=${1:-$(ls -d "$S"/latarnie/2*/ 2>/dev/null | tail -1)}
[ -n "$D" ] && ls "$D"/iq_*.cs16 >/dev/null 2>&1 || { echo "no beacon recording"; exit 1; }
[ -e "$D/wynik.txt" ] && { echo "$D: already analysed"; exit 0; }
python3 -c "import sys, urllib.request as u; r = u.Request(sys.argv[1], headers={\"User-Agent\": \"beacon-status/1.0\"}); d = u.urlopen(r, timeout=20).read(); open(sys.argv[2], \"wb\").write(d)" \
    https://www.ncdxf.org/beacon/IBPStatus.csv "$D/IBPStatus.csv" || rm -f "$D/IBPStatus.csv"
set -- "$D"/iq_*.cs16 --grid KO12DD --csv "$D/wynik.csv"
[ -f "$D/IBPStatus.csv" ] && set -- "$@" --status "$D/IBPStatus.csv"
if PYTHONPATH=$S/pylib nice -n 10 python3 "$S/tools/beacons.py" "$@" > "$D/wynik.tmp" 2>&1; then
    mv "$D/wynik.tmp" "$D/wynik.txt"; R=OK
else
    R="FAILED, see wynik.tmp"
fi
echo "$(date -u +%FT%TZ) analysis $R: $D" >> "$S/latarnie.log"
[ "$R" = OK ]
