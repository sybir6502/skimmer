#!/bin/sh
# One-off: records the five NCDXF beacon frequencies, 370 s each, then
# returns the skimmer to its normal service. Output: ~/skimmer/latarnie/
# (outside rec/, so the laptop's mover leaves it alone).
# The live skimmer is stopped meanwhile: the HL2 serves one program at a time.
set -u
S=${SKIMMER_DIR:-$HOME/skimmer}
SECS=${SECS:-370}
LOG=$S/latarnie.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

# The 10:00 recording must not be disturbed: only start with time to spare.
LAST=${LAST:-0922}
if [ "$(TZ=Europe/Warsaw date +%H%M)" -gt "$LAST" ]; then
    log "skipped: started too late"; exit 0
fi
if [ -e "$HOME/.config/systemd/user/skimmer.service.d/nagranie.conf" ]; then
    log "skipped: another recording is running"; exit 0
fi
if [ "$(df -k --output=avail "$S" | tail -1)" -lt 3000000 ]; then
    log "skipped: low disk space"; exit 0
fi
D=$S/latarnie/$(date -u +%F_%H%M)
mkdir -p "$D" || exit 1
[ -f "$S/antena.txt" ] && cp "$S/antena.txt" "$D/"

# Whatever happens, the skimmer service comes back.
trap 'systemctl --user start skimmer; log "skimmer service started again"' EXIT
trap 'exit 1' INT TERM
systemctl --user stop skimmer
sleep 3
for F in 14100 18110 21150 24930 28200; do
    log "recording $F kHz"
    # 5 kHz beside the centre; no cluster or web port, spots only to a file
    timeout -k 10 "$SECS" "$S/target/release/skimmer" decode --freq $((F + 5)) \
        --telnet-port 0 --http-port 0 --record "$D/iq_$F.cs16" \
        > "$D/spots_$F.txt" 2> "$D/log_$F.txt"
    log "$F kHz: exit $?, $(du -h "$D/iq_$F.cs16" 2>/dev/null | cut -f1)"
    sleep 3
done
log "done: $D"
