# skimmer — multi-channel CW decoder for SDR (Linux)

[Polski](README.pl.md)

Decodes every telegraphy (CW) signal in a chosen slice of a band
(25–200 kHz) at the same time. It shows a waterfall with callsigns and a list
of channels with the received text. Detected stations are published as spots
through a built-in DX cluster node.

> **Supported hardware:** at the moment only the **HackRF One** is fully
> supported and tested. Support for the **SDRplay RSP1** (and its Chinese
> clones) is experimental and **needs work**: with the clone tested so far
> (“MSI.SDR”, board “SDR Ver. 0.0.1.4”) no signals were received yet; see
> [SDRplay RSP1](#sdrplay-rsp1-and-clones). **RTL-SDR** dongles are supported
> as well (tested with a generic RTL2832U + R820T: VHF reception and the whole
> decoding chain work, HF needs direct sampling or an upconverter); see
> [RTL-SDR](#rtl-sdr). A **transceiver** can be used through its USB audio,
> with the dial frequency and mode read over CAT (tested with a Yaesu FTX-1);
> see [Audio from a transceiver](#audio-from-a-transceiver). The **Hermes Lite 2**
> works over Ethernet (tested with gateware 73.2, receive only); see
> [Hermes Lite 2](#hermes-lite-2). Support for more SDR devices is in
> progress. Until then, other receivers that can stream IQ samples to stdout
> may work through `--source stdin` (see [Other sources](#other-sources)), but
> they have not been tested.
>
> **Windows:** a build for Windows works with IQ sources only (file, stdin,
> HackRF, RTL-SDR); see [Windows](#windows).

## Requirements

* Rust (cargo)
* for HackRF: `sudo apt install hackrf` (the `hackrf_transfer` program and udev rules)
* for SDRplay RSP1 / clones: `sudo apt install miri-sdr` (see below)
* for RTL-SDR: `sudo apt install rtl-sdr` (see below)
* for a transceiver's USB audio: `arecord` (package `alsa-utils`, usually installed)

## Building

```sh
cargo build --release
```

### Windows

The program also builds and runs on Windows 10/11 (x86_64), with the same
command, or download `skimmer.exe` from the
[Releases](https://github.com/sybir6502/skimmer/releases) page. To build a
binary that does not need the Visual C++ runtime installed:

```powershell
$env:RUSTFLAGS = "-C target-feature=+crt-static"
cargo build --release
```

On Windows only IQ sources work:

* `--source file` and `--source stdin` (see [Other sources](#other-sources)),
* `--source hackrf` and `--source rtlsdr`, if `hackrf_transfer.exe` or
  `rtl_sdr.exe` is in `PATH` (not tested on Windows yet).

Transceiver audio (`--source audio`), CAT and the SDRplay RSP1 need Linux tools
(`arecord`, `stty`, `miri_sdr`) and are not available. The test signal
generator, `skimmer bench`, `skimmer dataset`, the DX cluster and the neural
decoder work the same as on Linux. Quick test without a receiver:

```powershell
skimmer gen --seconds 60 -o test.iq
skimmer --source file --file test.iq --input-center 7200 --freq 7020 --realtime --loop
```

## Running

GUI with a HackRF on 40 m (default 7020 kHz ±25 kHz):

```sh
target/release/skimmer
target/release/skimmer --freq 14030 --span 100 --lna 24 --vga 30
```

The HackRF is tuned 250 kHz above the band centre (`--lo-offset`), so its DC
spike falls outside the decoded range. HF reception needs an antenna connected
directly to the HackRF (it covers from 1 MHz). A band-pass filter or a
preamplifier helps. LNA/VGA gains are set with the sliders in the window.

### SDRplay RSP1 and clones

> **Needs work.** The tested Chinese clone (“MSI.SDR”, 12-bit, 10 kHz–2 GHz,
> board “SDR Ver. 0.0.1.4”) starts and streams samples, but only internal noise
> and spurs are received, on HF and on VHF alike. It is not yet known whether
> the cause is that particular unit or how libmirisdr programs the tuner.
> Reports from users with a genuine RSP1 or another clone are welcome.

The RSP1 (and the Chinese clones built on the same Mirics MSi2500 + MSi001
chips, USB ID `1df7:2500`) is used through the `miri_sdr` program from
libmirisdr-4. The Linux kernel has its own driver for these chips
(`msi2500`/`msi001`), but it only tunes 49–960 MHz, so it cannot be used for
HF. It also holds the device, so it has to be disabled.

One-time setup:

```sh
# 1. install the user-space driver and the miri_sdr tool
#    (type exactly this; the libmirisdr4 library is installed automatically)
sudo apt install miri-sdr

# 2. stop the kernel driver from taking the device
printf 'blacklist msi2500\nblacklist msi001\n' | sudo tee /etc/modprobe.d/blacklist-msi2500.conf
sudo modprobe -r msi2500 msi001
```

Then unplug the receiver and plug it in again. The kernel modules are not used
by any other device; to restore them, delete
`/etc/modprobe.d/blacklist-msi2500.conf`.

Running:

```sh
target/release/skimmer --source rsp1 --freq 7020
target/release/skimmer --source rsp1 --freq 14030 --rsp-gain 80
```

`--rsp-gain` is the total gain in dB, 1–102 (default 60; there is no automatic
gain); in the GUI choose “RSP1” as
the source and use the gain slider. The receiver is tuned 250 kHz above the
band centre like the HackRF (`--lo-offset`).

### RTL-SDR

RTL2832U dongles are used through the `rtl_sdr` program. The kernel DVB-T
driver claims the device, so disable it once:

```sh
sudo apt install rtl-sdr
printf 'blacklist dvb_usb_rtl28xxu\n' | sudo tee /etc/modprobe.d/blacklist-rtl.conf
sudo modprobe -r dvb_usb_rtl28xxu
```

Then unplug the dongle and plug it in again. The R820T/R828D tuner only covers
about 24 MHz and up, so how you reach the HF bands depends on the dongle:

* **RTL-SDR Blog V4** – HF works directly (built-in upconverter in the driver;
  this needs a librtlsdr version that supports the V4).
* **RTL-SDR Blog V3** – HF through direct sampling on the Q input:
  `--rtl-direct 2` (in the GUI: “Direct sampling” = Q).
* **generic DVB-T dongle** – direct sampling is usually not wired to the
  antenna socket, so use an upconverter (e.g. Ham It Up, 125 MHz:
  `--upconverter 125000`) or stay at 10 m and above.

```sh
target/release/skimmer --source rtlsdr --freq 28030
target/release/skimmer --source rtlsdr --freq 7020 --rtl-direct 2
target/release/skimmer --source rtlsdr --freq 14030 --upconverter 125000 --rtl-gain 30
```

`--rtl-gain` is the gain in dB (0–50, default 40, 0 = automatic). The dongle
delivers 8-bit samples, so its dynamic range is smaller than the HackRF's;
lower the gain if strong signals produce spurious channels.

### Hermes Lite 2

The Hermes Lite 2 is used directly over the network (openHPSDR protocol 1,
UDP port 1024); no extra program is needed. By default the radio is found by
a broadcast on the local networks; give its address with `--hl2-addr` if it
is on another subnet.

```sh
target/release/skimmer --source hl2 --freq 7020
target/release/skimmer --source hl2 --freq 14030 --span 200 --hl2-gain 10
target/release/skimmer --source hl2 --hl2-addr 192.168.1.21 --freq 3530
```

* `--hl2-gain` is the LNA gain in dB (-12 to 48, default 20). Lower it if
  strong signals produce spurious channels.
* The sample rate is picked from the width (96 kHz for 50 kHz, 192 kHz for
  60–100 kHz, 384 kHz for 200 kHz); `--rate` with 48000, 96000, 192000 or
  384000 forces it.
* The open-collector outputs are set by band for the **N2ADR filter board**
  (low-pass filter and the 3 MHz high-pass, the same bits as Quisk uses);
  `--hl2-no-filters` leaves them off.
* `--bands 7028,14035,18085,21035` (with `skimmer decode`) decodes up to
  four bands at once, one receiver each; spots of all bands go to the same
  telnet port, and SETT lists every segment. The N2ADR filter is the one the
  highest band needs (the receivers share it), and `--record` is ignored.
  The radio then sends about 40 Mbit/s at 192 kHz, or 10 Mbit/s with
  `--rate 48000 --span 40`: too much for most VPNs, so run the skimmer next
  to the radio and reach only its telnet port remotely. The GUI still shows
  one band.
* Otherwise only receiver 1 is used. The skimmer does not key the radio: MOX
  stays off and the TX drive level at 0, unless `--tx-port` and `--tx-drive` are
  both given (below).
* Only one program can receive from the radio at a time; if it is busy, close
  the other program (SparkSDR, Quisk, …) first.

#### Transmitting CW (experimental)

**Not tried on the air yet**, only with a simulated radio. A program that an operator sits
at, such as [ContestCompanion](https://github.com/sybir6502/ContestCompanion), can
send short CW texts with the HL2 while the skimmer goes on receiving:

```sh
skimmer decode --source hl2 --bands 7028 --words-port 7373 --tx-port 7375                # rehearsal
skimmer decode --source hl2 --bands 7028 --words-port 7373 --tx-port 7375 --tx-drive 1   # transmits
```

Without `--tx-drive` (1 to 15) everything runs but nothing is transmitted. The port is
open to programs on the same computer only; from another one use an ssh tunnel
(`ssh -L 7375:127.0.0.1:7375 ...`). The commands are described in `src/transmit.rs`.

It sends only on the bands being received, inside the amateur bands of IARU region 1 and not
on the NCDXF beacon frequencies, at most 25 s at a time, and only with the N2ADR filter board.
A transmission ends at once on `stop`, when the program that began it
disconnects, when the skimmer ends, when the SWR stays above 3, when the
radio is hotter than 50 °C or when data to it pauses. Before connecting an antenna try it
with a dummy load at the lowest drive. The licence and the rules for
remote operation are your responsibility.

### Audio from a transceiver

Instead of IQ, the skimmer can decode the audio of a transceiver connected
over USB. Only the receiver's passband is decoded (about 2.4 kHz), but every
CW signal in it is followed at the same time.

```sh
target/release/skimmer --source audio
```

By default the first USB sound card is used (`--audio-device auto`) and the
CAT port, protocol and baud rate are found automatically (`--cat auto`,
`--cat-protocol auto`: Yaesu, Icom and CP210x/FTDI/CH340 USB serial ports;
the baud rate is tried from `--cat-baud`, then 38400, 115200, 4800, 9600 and
19200). Only the first interface of a dual-port bridge (the Yaesu “Enhanced”
CAT port) is probed, never the port that may carry PTT, and DTR/RTS are
lowered right after the port is opened. The skimmer reads the dial frequency,
mode (USB/LSB/CW-U/CW-L/DATA) and CW pitch from the radio twice a second and
follows any retuning, so spots always carry the real RF frequency. CAT uses
either Yaesu commands (`FA`, `MD0`, `KP`), the same on the FTX-1, FTDX10,
FTDX101, FT-991A and FT-710 (tested with the FTX-1), or Icom CI-V (frequency,
mode and CW pitch; IC-7300 at address 94h, also tried: IC-705, IC-7610,
IC-7100, IC-9700, IC-7200, IC-7600, IC-7410, IC-7850/7851, IC-7000). CI-V has
been tested only against a simulator so far.

IC-7300: in *MENU > SET > Connectors* keep *CI-V USB Port* = “Unlink from
[REMOTE]”, *CI-V USB Baud Rate* = 115200 (or Auto) and the default CI-V
address 94h; set *USB AF/IF Output* = AF and a moderate *USB AF Output Level*.
If you changed the address, give it explicitly: `--cat-protocol 94`.

Without CAT give the dial frequency and mode yourself:

```sh
target/release/skimmer --source audio --cat none --freq 7012.0 --audio-mode usb
target/release/skimmer --source audio --cat none --freq 14030.0 --audio-mode cwu --cw-pitch 600
```

Radio settings: the widest receive filter (about 3 kHz, USB/LSB/DATA or CW),
AGC off or fast, no noise reduction or notch, and a USB audio level that does
not clip. The skimmer adapts the noise floor to the shape of the radio's audio
filter.

Check the computer side as well: some USB sound codecs built into radios
(e.g. C-Media in the FTX-1) have an automatic gain control on the capture input
that flattens the keying. Switch it off and set a moderate capture level
(`arecord -l` shows the card number):

```sh
amixer -c 1 cset name='Auto Gain Control' off
amixer -c 1 cset name='Mic Capture Volume' 18
```

### Configuration file

Settings you use every time can go into `~/.config/skimmer/skimmer.conf`
(or the file named by `--config PATH` / `$SKIMMER_CONFIG`), one
`key = value` per line, with the long option names as keys. Options given
on the command line override the file; `--no-config` ignores it. An
annotated example is in [`skimmer.conf.example`](skimmer.conf.example):

```sh
mkdir -p ~/.config/skimmer
cp skimmer.conf.example ~/.config/skimmer/skimmer.conf
```

```ini
mycall = SQ5TK
op-name = Jan
qth = Warszawa
grid = KO02MF
lang = pl
source = audio
```

### Terminal mode

Terminal mode (no window): spots on stdout, DX cluster node on port 7300:

```sh
target/release/skimmer decode --freq 7020 --mycall SP5XYZ
```

### Web dashboard

`--http-port 8080` (or `http-port = 8080` in the configuration file) serves a
read-only page at `http://<host>:8080/`: the latest spots, the active
channels with their text, and a waterfall of every decoded band. It is meant
for a skimmer running without a screen next to the radio. The waterfall can
be switched off on the page (the choice is remembered in the browser), which
helps over a slow link. The page has no password: do not expose the port to
the Internet. `0` (the default) turns it off.

### Words for other programs

`--words-port 7373` serves every word the decoder reads, with its time,
frequency, signal strength and confidence, as one JSON object per line over
TCP. `skimmer words FILE` writes the same for a recording made with
`--record`. The format is described in `src/words.rs`. ContestCompanion, a
separate program that tells a contest operator whom to call next, uses it.
Like the web page it has no password: keep it off the Internet.

```
{"t":1797689180.25,"ch":17,"hz":7014020,"snr":32,"wpm":30,"conf":0.97,"late":0.90,"word":"5NN"}
```

`--audio-port 7374` lets up to 16 programs listen, each to another station of the
bands being decoded: a client sends a frequency in Hz and gets the I/Q samples around
it (`src/listen.rs`).

With `--bands`, `--record iq.cs16` writes one file per band (`iq_7028.cs16`, ...).

### Running unattended

A skimmer next to the radio can run as a systemd user service with
`skimmer decode` and its settings in the configuration file. When the
receiver stops sending (the radio is switched off or unreachable, the SDR is
unplugged) the program exits with an error, so `Restart=always` starts it
again once the receiver is back:

```ini
# ~/.config/systemd/user/skimmer.service
[Unit]
Description=CW skimmer
After=network-online.target

[Service]
ExecStart=%h/skimmer/target/release/skimmer decode
Restart=always
RestartSec=20
StandardOutput=append:%h/skimmer/spots.log
StandardError=append:%h/skimmer/skimmer.log

[Install]
WantedBy=default.target
```

```sh
systemctl --user enable --now skimmer
sudo loginctl enable-linger $USER   # start at boot, without logging in
```

## Built-in DX cluster

The program runs a DX cluster node (telnet, port 7300 by default; change it
with `--telnet-port`, `0` disables it). `--mycall` sets the node name. Skimmer
spots are published as `MYCALL-#` (the Reverse Beacon Network convention).

Logging programs (N1MM, Log4OM, CQRLOG…) and people with a plain telnet
client can connect as to any other cluster:

```sh
telnet localhost 7300
```

Spot lines use CW Skimmer's telnet format (`DX de CALL-#: 7011.2 DL1ABC 30 dB
28 WPM CQ 0526Z`) and the port answers `SKIMMER/SETT`, so the RBN Aggregator
can read it. The Aggregator also needs the station's 6-character locator from
the greeting:

```sh
target/release/skimmer --mycall SP5XYZ --op-name Jan --qth Warszawa --grid KO02MF
```

The Aggregator (6.7) only registers a skimmer whose greeting starts with the
name of a program it knows (`Skimmer Server`, `CW Skimmer`, ...). With
`--rbn-compat` (or `rbn_compat = true` in the configuration file) the second
line of the greeting becomes `CW Skimmer v.<version> is operated by <name>, <call> in
<qth> (<grid>)`, which the Aggregator accepts. The option is off by default:
it makes this program introduce itself under the name of another program, and
the Aggregator passes that name on to the RBN. The version number stays this
program's own. Before you send spots to the RBN this way, ask the RBN team
whether they accept them.

The commands follow DXSpider and can be abbreviated (`SH/D`, `ACC/SPOTS`):

| Command | Meaning |
|---|---|
| `DX <freq> <call> [comment]` | post a spot (kHz, or MHz below 1000) |
| `SH/DX [n] [ON <band>] [call]` | last *n* spots, optionally per band or call (`G*`, `*ABC`) |
| `SH/USERS`, `SH/TIME`, `SH/FILTER` | users, UTC time, your filters |
| `ACCEPT/SPOTS ON 40m,20m` | receive spots from these bands only |
| `REJECT/SPOTS ON 7000/7040` | do not receive spots from a band or range (kHz) |
| `CLEAR/SPOTS` | remove band filters |
| `SET/NOSKIMMER`, `SET/NODX`, `SET/NOANNOUNCE` | turn off skimmer spots, all spots, announcements (`SET/…` turns them back on) |
| `ANNOUNCE <text>`, `TALK <call> <text>` | message to everyone or to one user |
| `HELP`, `BYE` | command list, disconnect |

Duplicates (same call, spotter and frequency ±1 kHz within 10 minutes) are
ignored. In the GUI the spot table shows every cluster spot (user spots in
orange), user spots within the decoded band appear on the waterfall, and the
button under a selected channel sends its callsign to the cluster.

The node listens on all network interfaces, so other stations on your network
(or, with port forwarding, on the Internet) can use it. Spots are kept in
memory only (the last 5000). Linking with other cluster nodes is not
supported yet.

### Sending spots to a web service (grid2grid.app)

With `spot-url` set, VHF/UHF spots (50 MHz and up) are also sent to a web
service by HTTP POST; HF spots go only to the DX cluster:

```
mycall = SP5XYZ
grid = KO02MF
spot-url = https://grid2grid-api.codesign.eu/v1/skimmer/spots
spot-auth = Header-Name: your-key
```

`spot-auth` is the whole HTTP header the service expects its key in. Keep it
in the configuration file: on the command line other users can see it. The
body is `{"spots":[{"callsign":"SP5ABC/P","frequency":144.0505,
"spotter":"SP5XYZ-#","spottedAt":"2026-12-22T18:12:00Z",
"spotterLocator":"KO02mf","cq":true,"snr":12,"wpm":20}]}` (frequency in MHz).

With more than one skimmer under the same callsign, number them:
`mycall = SP5XYZ-1`, `mycall = SP5XYZ-2`. Their spots are then sent as
`SP5XYZ-1-#` and `SP5XYZ-2-#`; the DX cluster node takes the same name.

Spots are sent every 5 seconds, when there are any. While the server does not
answer they wait (up to 1000) and are sent later; problems are printed on
stderr. Spots from recordings (`--source file` and `stdin`) are never sent.

### Recording and comparison with RBN

`--record FILE` saves the decoded band (cs16) while decoding, with
`FILE.meta` (rate, centre, start time) beside it. The samples are taken
after the down-converter, as the decoder gets them: with `--span 60` from a
192 kHz Hermes Lite 2 stream that is 64 kHz, about 0.9 GB an hour instead of
2.8 GB, and played back it decodes the same. Blocks dropped when the
computer cannot keep up are missing from the recording too. Played back with
`--source file --file FILE`, the meta file sets format, rate and centre, and
spot times follow the recording, so a recording can be scored again after
every change to the decoder (about 17x faster than real time at 192 kHz).
Ctrl-C ends a live `decode` cleanly (the recording is completed).

```sh
target/release/skimmer decode --source hl2 --freq 7028 --span 60 --record 40m.cs16
target/release/skimmer decode --source file --file 40m.cs16 --freq 7028 --span 60 > spots.txt
```

`tools/` holds scripts for comparing with the Reverse Beacon Network:
`rbn_log.py` logs RBN spots (RBN asks for a callsign), `rbn_eval.py` scores
our spots against them (correct, real station elsewhere, misread; share of
RBN stations near us that we spotted) and `missed.py` shows why stations
were missed (needs `SKIMMER_CHANNEL_LOG=chan.txt` when decoding).

### Callsign database

With a Super Check Partial file (`MASTER.SCP`, from supercheckpartial.com)
a callsign that is not in it needs more readings before it is spotted, which
removes most misreads. Put the file in `~/.config/skimmer/MASTER.SCP` or
give `--scp PATH` (`--scp none` turns it off).

### Bayesian decoder

`--decoder bayes` replaces the slicer and timing logic of the classic
decoder with a search over hypotheses (a Viterbi search with a beam). There
is no threshold: for every frame of the envelope the decoder computes how
likely the key is down (a carrier of the measured level, which may fade, in
noise) or up, and each hypothesis decides frame by frame when the key
changes. Each keeps its own speed and character spacing; marks are dots or
dashes, gaps element, character or word gaps, scored by length and by how
common the character is. Text is committed when nearly all of the
probability agrees, and that share is each character's confidence:
callsigns with an uncertain character do not count as readings.

Compared with RBN on recordings from a contest it finds 4–6 % more stations
than the classic decoder (30 min: 65% vs 60% of the stations heard by
nearby RBN skimmers); the extra calls are mostly stations answering a CQ,
which RBN does not spot. It needs about three times the CPU of the classic
decoder (60 kHz of a busy band: 6 minutes in 68 s on a 2-core laptop).
`SKIMMER_BAYES_FRAMES=0` uses the older variant that reads the classic
slicer's marks and gaps instead of frames.

### Other sources

```sh
# IQ file (s8/u8/cs16/cf32), e.g. recorded with hackrf_transfer -r file.iq
skimmer --source file --file file.iq --input-center 7200 --freq 7020 --realtime --loop

# any program writing IQ to stdout, e.g. rtl_sdr (u8) — untested
rtl_sdr -f 7200000 -s 2048000 - | skimmer decode --source stdin --format u8 \
        --rate 2048000 --input-center 7200 --freq 7020
```

### Test signal

The built-in generator creates a recording with eight CW stations at various
speeds (16–40 WPM) and SNRs (8–25 dB), including hand keying and fading (QSB):

```sh
skimmer gen --seconds 60 -o test.iq
skimmer --source file --file test.iq --input-center 7200 --freq 7020 --realtime --loop
```

### Measuring decoding quality

`skimmer bench` creates random stations with random callsigns, texts, speeds
(14–40 WPM) and SNRs (−3…25 dB in 50 Hz). Some of them have hand keying,
fading (QSB) or stretched gaps between characters. They go through the same
analyzer and decoder as live reception, and the decoded text is compared with
what was really sent:

```sh
skimmer bench                       # 20 runs × 12 stations × 60 s
skimmer bench --audio               # transceiver audio (3 kHz)
skimmer bench --json results.json   # per-station results
```

The report gives, by SNR and by condition, the share of stations that were
spotted with the right callsign and the character error rate (CER) of the
decoded text, plus the number of spots with callsigns that were not on the air
(busted spots). The same `--seed` gives the same stations, so two versions of
the decoder can be compared on identical signals.

### Training data for a neural decoder

`skimmer dataset` writes examples for training a neural decoder. Each example
is one transmission with known text, sometimes with other stations nearby,
passed through the same FFT analyzer as live reception:

```sh
skimmer dataset --out data --count 10000   # about 640 MB
```

The directory holds `features.f16` (float16, 6 values per analysis frame: the
complex values of the three FFT bins around the station, divided by the noise
amplitude), `keys.u8` (one byte per frame, 1 = key down), `index.jsonl` (one
line per example: first frame, frame count, text, SNR, speed, conditions) and
`meta.json`. In Python:

```python
import json, numpy as np
x = np.fromfile("data/features.f16", dtype="<f2").reshape(-1, 6)
keys = np.fromfile("data/keys.u8", dtype=np.uint8)
for e in map(json.loads, open("data/index.jsonl")):
    frames = x[e["frame"]:e["frame"] + e["frames"]]
    text = e["text"]
```

`skimmer dataset-real` makes the same kind of data from a real recording
(`--record`): every channel is cut into transmissions, labelled with the
Bayesian decoder's text. Only sure transmissions are kept: every character
read with confidence of at least `--min-conf` (0.5), SNR of at least
`--min-snr` (6 dB), every word a common word, a number or a callsign from
the call database, and at least one callsign. The key track is unknown
(`keys.u8` = 255) and `train_cw.py` then trains only the text output on
them; `--val-after UNIX_TIME` keeps the real transmissions from that time on
for validation.

```sh
skimmer dataset-real --file 40m.cs16 --out data_real --scp MASTER.SCP
```

Labels from the Bayesian decoder teach the network what that decoder already
reads well: on a contest recording this lowered the network's error rate on
real signals from 8% to 2%, but found no more stations.

### Neural decoder (experimental)

`train/train_cw.py` trains a small convolutional network (CTC output) on this
data and writes a `.cwnn` weight file. Training needs PyTorch, preferably with
an NVIDIA GPU (on a CPU it is only good for checking the script):

```sh
pip install torch numpy
python train/train_cw.py --data data --out model.cwnn --chunk-words 3 --join
python train/train_cw.py --data data --out model.cwnn --chunk-words 3 --join --resume   # continue
```

`--chunk-words 3` cuts each example into pieces of 1–3 words (the cut points
come from the key track). Without it the network does not learn to read the
code at all: on whole examples CTC only guesses frequent words. `--join` adds
pairs of transmissions with a long pause between them, so the pause is decoded
as a space. On GTX 10xx cards add `--no-amp`; with 8 GB of GPU memory add
`--batch-frames 600000`.

With `--model` the network runs alongside the classic decoder on every
channel; the channel shows the network's text. Callsigns read by the classic
decoder are spotted as before. A callsign read by the network is spotted only
if the classic decoder read exactly the same word on that channel: on a
contest recording this raised the share of RBN stations found from 62% to 68%
while keeping nearly all of the classic decoder's precision (84% vs 87%).
The network runs on all CPU cores; on a 2-core laptop a 60 kHz contest band
takes about half of real time. Strong signals are scaled down to 18 dB above
the noise before they reach the network, which was trained up to 20 dB.
Compare both decoders on the same stations with `skimmer bench`:

```sh
skimmer --model model.cwnn
skimmer bench --model model.cwnn
```

The network decodes in steps of about 4 s, so text appears a few seconds later
than with the classic decoder.

If the skimmer's computer is too slow for the network, live decoding leaves out
network steps instead of falling behind; the classic decoder loses nothing.
A faster computer can take over part of the work. Both need the same model file:

```sh
skimmer nn-server --model model.cwnn                       # on the faster computer
ssh -N -R 127.0.0.1:7390:127.0.0.1:7390 user@skimmer-host  # on the faster computer
skimmer --model model.cwnn --nn-remote 127.0.0.1:7390      # on the skimmer computer
```

If the other computer disappears, the skimmer goes on alone and reconnects by
itself. The connection has no password or encryption, so use it only through an
SSH tunnel as above. A busy contest band needs about 4 Mbit/s.

## Language

Messages, the GUI and `--help` are in English by default. Choose another
language anywhere on the command line (case-insensitive):

```sh
skimmer lang=PL
skimmer --lang de decode
SKIMMER_LANG=it skimmer --help
```

Available: `en`, `pl` (Polish), `it` (Italian), `de` (German), `es` (Spanish),
`uk` (Ukrainian, also `ua`), `hr` (Croatian). In the GUI the language can also
be switched from the list in the top-right corner.

## How it works

1. **DDC** — frequency shift (NCO) and multi-stage decimation with FIR
   filters (Kaiser window, 70 dB) from 2 MS/s down to the span.
2. **Spectrum analysis** — FFT with a Hann window, ~48 Hz bins and a hop of
   1/8 of the window (~2.6 ms). Noise is estimated as the 30th percentile of
   the average power within ±2 kHz.
3. **Detection** — a channel is created when a bin often exceeds the noise by
   8 dB, is a local maximum and is not a sidelobe of a stronger signal. It is
   dropped after 30 s of silence.
4. **Decoder (one per channel)**
   * coherent matched filter: complex bin output, residual frequency offset
     removed, averaged over ½ dot (bandwidth narrows for slower stations);
   * signal level as the 80th percentile of the envelope over 2.5 s plus a
     fast peak follower; threshold halfway (in dB) between noise and signal,
     with hysteresis;
   * speed from 2-means clustering of element lengths, with correction of
     the threshold bias (difference between mean dot and mean gap);
   * interference rejection: short pulses, short gaps, carriers, isolated
     “E/I/T” between transmissions;
   * with `--decoder bayes` a hypothesis search reads the envelope frame by
     frame instead (see “Bayesian decoder”).
5. **Spots** — a call is reported after at least 2 occurrences in a CQ/DE/TEST
   context (or 3 without context). Variants differing by one character from a
   more frequent call are rejected. The same call is reported again after
   10 minutes. A spot is marked `CQ` only for a station calling CQ (“CQ TEST
   SP5A”, “SP5A TEST”) and clearly more often than it is given a report;
   a station answering (“TEST LZ4A RV6HV”, “RV6HV 5NN 28”) is marked `DE`.
   The decision waits for the word after the call, and a `DE` spot is sent
   once more as `CQ` if the station turns out to be calling CQ.

## Diagnostics

* `SKIMMER_TRACE=7040.0 skimmer decode ...` — prints element timings for the
  channel at that frequency (kHz).
* `SKIMMER_SCREENSHOT=file.png:20 skimmer ...` — saves a screenshot of the
  window after 20 s and exits.
* `SKIMMER_CHANNEL_LOG=file` — writes the text of every closed channel.
* `SKIMMER_CONF_LOG=file` — writes every callsign read by the neural decoder
  with its confidence; `SKIMMER_CONF_MIN=0.5` is the confidence (of the neural
  or Bayesian decoder) below which a reading does not count.

## License

MIT, see [LICENSE](LICENSE).
