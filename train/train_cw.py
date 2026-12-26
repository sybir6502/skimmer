#!/usr/bin/env python3
"""Train a neural CW decoder on data written by `skimmer dataset`.

The model reads the decoder's own input (three FFT bins around a station,
about 380 frames per second) and outputs characters with CTC. It is a small
convolutional network (stride 4, dilated depthwise-separable blocks, about
1.3 s of context on each side). The result is written as a `.cwnn` weight
file that `skimmer --model FILE` loads (also `skimmer bench --model FILE`).

    python train_cw.py --data data --out model.cwnn --chunk-words 3 --join
    python train_cw.py --data data1 data2 --epochs 60 --chunk-words 3 --join --out model.cwnn
    python train_cw.py --data data --out model.cwnn --chunk-words 3 --join --resume   # continue

Use --chunk-words: on whole examples (6-40 s, 20+ characters) CTC stays on a
plateau where it only guesses frequent words (CER about 0.73 even at 20 dB);
on pieces of 1-3 words it learns to read the code. --join adds pairs of
transmissions with a long pause between them, labelled with a space, so the
network does not glue the last word of one transmission to the next.

On cards without fast fp16 (GTX 10xx) add --no-amp; with 8 GB of memory use
--batch-frames 600000 (500000 for --channels 128).

Needs PyTorch (with CUDA for a GPU) and NumPy.
"""

import argparse
import json
import math
import os
import random
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/?"  # class 0 is the CTC blank
V = len(VOCAB) + 1
DECIM = 4


# ---------------------------------------------------------------- model


def preprocess(x):
    """x: (B, 6, T) raw bins (re, im of bins b-1, b, b+1) -> (B, 9, T).

    Mirrored exactly in src/neural.rs.
    """
    re = x[:, 0::2]
    im = x[:, 1::2]
    p = re * re + im * im
    s = torch.rsqrt(1.0 + p / 25.0)
    out = torch.empty(x.shape[0], 9, x.shape[2], dtype=x.dtype, device=x.device)
    out[:, 0:6:2] = re * s
    out[:, 1:6:2] = im * s
    out[:, 6:9] = torch.log1p(p)
    return out


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.d = d
        self.dw = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d, groups=c)
        self.bn1 = nn.BatchNorm1d(c)
        self.pw = nn.Conv1d(c, c, 1)
        self.bn2 = nn.BatchNorm1d(c)

    def forward(self, x):
        y = F.gelu(self.bn1(self.dw(x)), approximate="tanh")
        y = F.gelu(self.bn2(self.pw(y)), approximate="tanh")
        return x + y


class CwNet(nn.Module):
    def __init__(self, c=96, dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16)):
        super().__init__()
        self.c = c
        self.dilations = list(dilations)
        self.stem1 = nn.Conv1d(9, c, 7, stride=2, padding=3)
        self.bn_s1 = nn.BatchNorm1d(c)
        self.stem2 = nn.Conv1d(c, c, 5, stride=2, padding=2)
        self.bn_s2 = nn.BatchNorm1d(c)
        self.blocks = nn.ModuleList(Block(c, d) for d in self.dilations)
        self.head = nn.Conv1d(c, V, 1)
        self.key_head = nn.Conv1d(c, 1, 1)  # auxiliary: key down (training only)

    def trunk(self, x):
        x = preprocess(x)
        x = F.gelu(self.bn_s1(self.stem1(x)), approximate="tanh")
        x = F.gelu(self.bn_s2(self.stem2(x)), approximate="tanh")
        for b in self.blocks:
            x = b(x)
        return x

    def forward(self, x):
        h = self.trunk(x)
        return self.head(h), self.key_head(h)


def out_len(t):
    return (((t + 1) // 2) + 1) // 2


# ---------------------------------------------------------------- data


MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....", "I": "..",
    "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....", "6": "-....",
    "7": "--...", "8": "---..", "9": "----.", "/": "-..-.", "?": "..--..",
}


def word_chunks(keys, text, max_words, rng):
    """Cut one example into pieces of 1..max_words words.

    Word boundaries come from the key track: the number of key-down runs of
    each word is known from its Morse code, and the cut goes in the middle of
    the gap between two words. Returns [(start, frames, text)] relative to the
    example, or None when the key track does not match the text.
    """
    words = text.split()
    k = np.asarray(keys, dtype=np.int8)
    d = np.diff(np.concatenate(([0], k, [0])))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    counts = [sum(len(MORSE[c]) for c in w) for w in words]
    if sum(counts) != len(st) or len(words) < 2:
        return None
    first = np.cumsum([0] + counts)  # first run of each word
    cuts = [0]
    i = 0
    groups = []
    while i < len(words):
        g = rng.randint(1, max_words)
        groups.append(words[i:i + g])
        i += g
        if i < len(words):
            cuts.append((int(en[first[i] - 1]) + int(st[first[i]])) // 2)
    cuts.append(len(k))
    return [(cuts[j], cuts[j + 1] - cuts[j], " ".join(g)) for j, g in enumerate(groups)]


def impossible(text, seconds, wpm):
    """A label too long for its signal: it would need over 60 WPM and twice
    the measured speed (a real recording: "TU DE YU0A" on one second)."""
    units = sum(sum(3 if s == "-" else 1 for s in MORSE[c]) + len(MORSE[c]) + 2 for w in text.split() for c in w)
    units += 4 * (len(text.split()) - 1) - 3
    needed = 1.2 * units / max(seconds, 1e-3)
    return needed > 60 and needed > 2 * wpm


def noise_bank(frames, seed=7):
    """Noise as the analyzer sees it in bins b-1, b, b+1: a sliding Hann
    window (128 samples, step 16), so it is correlated between frames and
    between bins. Shape (6, frames), mean power 1 per bin."""
    n, hop = 128, 16
    rng = np.random.default_rng(seed)
    m = frames * hop + n
    x = (rng.standard_normal(m, np.float32) + 1j * rng.standard_normal(m, np.float32)).astype(np.complex64)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    k = np.array([-1, 0, 1])
    tones = (w[:, None] * np.exp(-2j * np.pi * k * np.arange(n)[:, None] / n) / np.sqrt(2 * np.sum(w * w))).astype(np.complex64)
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::hop][:frames]
    out = np.empty((6, frames), dtype=np.float32)
    for s in range(0, frames, 20000):
        t = np.arange(s, min(s + 20000, frames))
        y = (fr[s:s + 20000] @ tones) * np.exp(-2j * np.pi * k * hop * t[:, None] / n)
        out[0::2, s:s + 20000] = y.real.T
        out[1::2, s:s + 20000] = y.imag.T
    return out


def weaken(f, level_db, snr_db, bank, at):
    """A strong real signal brought down to `level_db` over the noise, which
    is added: nearly all labelled transmissions are strong ones, though the
    weak ones are those the network is needed for. Weaker signals stay."""
    p = np.percentile(f[2] ** 2 + f[3] ** 2, 90)
    g2 = 10 ** (level_db / 10) / max(p, 1e-6)
    if g2 >= 1:
        return f
    own = min(1.0, 10 ** ((18 - snr_db) / 10))  # noise left in f by the level cap
    return (f * math.sqrt(g2) + bank[:, at:at + f.shape[1]]) / math.sqrt(1 + g2 * own)


class Data:
    def __init__(self, dirs, max_frames, min_snr=None, chunk_words=0, weak=0.0, max_same=0):
        self.weak = weak  # share of real examples weakened in training
        self.bank = None
        self.dirs = dirs
        same = {}
        self.items = []  # (dir index, first frame, frames, text, meta); joined: (None, (a, gap, b), ...)
        self.firsts, self.lasts = [], []  # items that start / end a transmission
        self.feat = []
        self.keys = []
        skipped = wrong = repeated = 0
        for di, d in enumerate(dirs):
            n = os.path.getsize(os.path.join(d, "keys.u8"))
            self.feat.append(np.memmap(os.path.join(d, "features.f16"), dtype="<f2", mode="r", shape=(n, 6)))
            self.keys.append(np.memmap(os.path.join(d, "keys.u8"), dtype=np.uint8, mode="r", shape=(n,)))
            with open(os.path.join(d, "index.jsonl"), encoding="utf-8") as f:
                for line in f:
                    e = json.loads(line)
                    text = e["text"]
                    if min_snr is not None and e.get("snr_db", float("inf")) < min_snr:
                        continue
                    if not text or any(c not in VOCAB for c in text):
                        skipped += 1
                        continue
                    if e.get("real") and impossible(text, e["frames"] / e["fr"], e["wpm"]):
                        wrong += 1
                        continue
                    if max_same and e.get("real"):
                        same[di, text] = same.get((di, text), 0) + 1
                        if same[di, text] > max_same:
                            repeated += 1
                            continue
                    if chunk_words:
                        rng = random.Random(e["id"])
                        parts = word_chunks(self.keys[di][e["frame"]:e["frame"] + e["frames"]], text, chunk_words, rng)
                        if parts is not None:
                            for s0, n, t in parts:
                                if n <= max_frames:
                                    self.items.append((di, e["frame"] + s0, n, t, e))
                                    if s0 == 0:
                                        self.firsts.append(len(self.items) - 1)
                                    if s0 + n == e["frames"]:
                                        self.lasts.append(len(self.items) - 1)
                            continue
                    if e["frames"] > max_frames:
                        skipped += 1
                        continue
                    self.items.append((di, e["frame"], e["frames"], text, e))
                    self.firsts.append(len(self.items) - 1)
                    self.lasts.append(len(self.items) - 1)
        if skipped:
            print(f"skipped {skipped} examples (too long or unknown characters)")
        if repeated:
            print(f"skipped {repeated} real examples with a text already seen {max_same} times in that recording")
        if wrong:
            print(f"skipped {wrong} real examples whose label cannot fit in the signal")

    def split(self, every, val_after=None):
        """Validation: every n-th example by id; with val_after, also every
        real-recording example from that unix time on (and none before), so
        that the network is checked on minutes of the band it never heard."""
        def is_val(e):
            if val_after is not None and "unix" in e:
                return e["unix"] >= val_after
            return e["id"] % every == 0
        # a directory given several times (to weigh it more) is checked once
        val = [i for i, it in enumerate(self.items) if is_val(it[4]) and self.dirs.index(self.dirs[it[0]]) == it[0]]
        train = [i for i, it in enumerate(self.items) if not is_val(it[4])]
        return train, val

    def add_joins(self, idx, max_frames, seed):
        """Two transmissions separated by a long pause, labelled with a space.

        Each example holds one transmission, so without these the network
        never learns that a pause between transmissions is a word boundary
        ("... K CQ CQ" came out as "KCQ CQ", gluing callsigns to the next word).
        The end of one transmission is followed by 0.5..3 s of generated
        noise (plus the silence both examples already have) and the start of
        another, both from `idx`. Returns the indices of the new items.
        """
        rng = random.Random(seed)
        sel = set(idx)
        lasts = [i for i in self.lasts if i in sel]
        firsts = [i for i in self.firsts if i in sel]
        new = []
        for a in lasts:
            b = firsts[rng.randrange(len(firsts))]
            ia, ib = self.items[a], self.items[b]
            if ia[4]["id"] == ib[4]["id"]:
                continue
            gap = int(rng.uniform(0.5, 3.0) * 385)
            n = ia[2] + gap + ib[2]
            if n > max_frames:
                continue
            self.items.append((None, (a, gap, b), n, ia[3] + " " + ib[3], ia[4]))
            new.append(len(self.items) - 1)
        return new

    def frames(self, i, augment, level=None):
        """Features (6, n) and key flags (n,) of item i; `level`: real
        signals weakened to this many dB over the noise (same every time)."""
        di, f0, n, _, e = self.items[i]
        if di is None:
            a, gap, b = f0
            fa, ka = self.frames(a, augment, level)
            fb, kb = self.frames(b, augment, level)
            noise = np.random.standard_normal((6, gap)).astype(np.float32) * 0.707
            return np.concatenate([fa, noise, fb], axis=1), np.concatenate([ka, np.zeros(gap, np.float32), kb])
        f = np.asarray(self.feat[di][f0:f0 + n], dtype=np.float32).T
        if e.get("real") and (level is not None or augment and random.random() < self.weak):
            if self.bank is None:
                self.bank = noise_bank(300_000)
            at = i * 7919 if level is not None else random.randrange(1 << 30)
            f = weaken(f, random.uniform(5, 16) if level is None else level, e["snr_db"], self.bank, at % (self.bank.shape[1] - n))
        if augment:
            # random carrier phase: rotate all three bins together
            a = random.uniform(0, 2 * math.pi)
            c, s = math.cos(a), math.sin(a)
            re, im = f[0::2].copy(), f[1::2].copy()
            f[0::2] = re * c - im * s
            f[1::2] = re * s + im * c
        return f, np.asarray(self.keys[di][f0:f0 + n], dtype=np.float32)

    def batches(self, idx, batch_frames, shuffle):
        idx = sorted(idx, key=lambda i: self.items[i][2])
        out, cur, longest = [], [], 0
        for i in idx:
            n = self.items[i][2]
            if cur and max(longest, n) * (len(cur) + 1) > batch_frames:
                out.append(cur)
                cur, longest = [], 0
            cur.append(i)
            longest = max(longest, n)
        if cur:
            out.append(cur)
        if shuffle:
            random.shuffle(out)
        return out

    def load(self, batch, augment, level=None):
        t = max(self.items[i][2] for i in batch)
        t = (t + DECIM - 1) // DECIM * DECIM
        x = np.zeros((len(batch), 6, t), dtype=np.float32)
        k = np.zeros((len(batch), t), dtype=np.float32)
        lens, targets, tlens, texts = [], [], [], []
        for j, i in enumerate(batch):
            _, _, n, text, _ = self.items[i]
            f, kk = self.frames(i, augment, level)
            x[j, :, :n] = f
            k[j, :n] = kk
            lens.append(n)
            ids = [VOCAB.index(ch) + 1 for ch in text]
            targets.extend(ids)
            tlens.append(len(ids))
            texts.append(text)
        kd = k.reshape(len(batch), -1, DECIM).mean(axis=2)
        return (
            torch.from_numpy(x),
            torch.from_numpy(kd),
            torch.tensor(lens),
            torch.tensor(targets, dtype=torch.long),
            torch.tensor(tlens),
            texts,
        )


# ---------------------------------------------------------------- decoding


def greedy(logits_tv):
    """logits_tv: (T, V) -> text."""
    best = logits_tv.argmax(dim=1).tolist()
    out, prev = [], 0
    for b in best:
        if b != prev and b != 0:
            out.append(VOCAB[b - 1])
        prev = b
    return " ".join("".join(out).split())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j - 1] + (a[i - 1] != b[j - 1]), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------- export


def fold(conv_w, conv_b, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv_w * s.reshape(-1, *([1] * (conv_w.dim() - 1)))
    b = (conv_b - bn.running_mean) * s + bn.bias
    return w, b


def export(model, path, device):
    model.eval()
    m = model
    tensors = []
    w, b = fold(m.stem1.weight, m.stem1.bias, m.bn_s1)
    tensors += [w, b]
    w, b = fold(m.stem2.weight, m.stem2.bias, m.bn_s2)
    tensors += [w, b]
    for blk in m.blocks:
        w, b = fold(blk.dw.weight, blk.dw.bias, blk.bn1)
        tensors += [w, b]
        w, b = fold(blk.pw.weight, blk.pw.bias, blk.bn2)
        tensors += [w, b]
    tensors += [m.head.weight, m.head.bias]

    # test vector: Rust checks that it computes the same logits
    g = torch.Generator().manual_seed(1)
    t = 403
    x = torch.randn(1, 6, t, generator=g) * 2.0
    with torch.no_grad():
        logits, _ = model(x.to(device))
    logits = logits[0].T.float().cpu()  # (T', V)

    with open(path, "wb") as f:
        f.write(b"CWNN")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<II", m.c, len(m.dilations)))
        f.write(struct.pack(f"<{len(m.dilations)}I", *m.dilations))
        vb = VOCAB.encode("ascii")
        f.write(struct.pack("<I", len(vb)))
        f.write(vb)
        f.write(struct.pack("<I", DECIM))
        f.write(struct.pack("<I", len(tensors)))
        for ten in tensors:
            a = ten.detach().float().cpu().contiguous().numpy().astype("<f4").ravel()
            f.write(struct.pack("<I", a.size))
            f.write(a.tobytes())
        f.write(struct.pack("<I", t))
        f.write(x[0].T.contiguous().numpy().astype("<f4").tobytes())  # (T, 6)
        f.write(struct.pack("<II", logits.shape[0], logits.shape[1]))
        f.write(logits.contiguous().numpy().astype("<f4").tobytes())
    model.train()


# ---------------------------------------------------------------- training


def evaluate(model, data, val, device, batch_frames, limit=None, level=None):
    model.eval()
    errs = chars = 0
    examples = []
    with torch.no_grad():
        for batch in data.batches(val, batch_frames, False):
            x, _, lens, _, _, texts = data.load(batch, False, level)
            logits, _ = model(x.to(device))
            for j, text in enumerate(texts):
                n = out_len(int(lens[j]))
                hyp = greedy(logits[j, :, :n].T.float())
                errs += edit_distance(text, hyp)
                chars += len(text)
                if len(examples) < 4:
                    examples.append((text, hyp))
            if limit and chars > limit:
                break
    model.train()
    return errs / max(chars, 1), examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="directories written by `skimmer dataset`")
    ap.add_argument("--out", default="model.cwnn", help="output weight file")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--channels", type=int, default=96, help="network width")
    ap.add_argument("--dilations", default="1,2,4,8,16,1,2,4,8,16", help="comma-separated dilations, one block each (longer = more context)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-frames", type=int, default=0, help="input frames per batch (default: 1.5M on GPU, 100k on CPU)")
    ap.add_argument("--max-seconds", type=float, default=40.0, help="skip longer examples")
    ap.add_argument("--val-every", type=int, default=50, help="every n-th example (by id) is held out for validation")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (quick test)")
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint next to --out")
    ap.add_argument("--device", default="auto", help="cuda, cpu or auto")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chunk-words", type=int, default=0, help="cut examples into pieces of 1..N words (CTC learns far faster on short pieces)")
    ap.add_argument("--join", action="store_true", help="add pairs of transmissions separated by a long pause (teaches the space between them)")
    ap.add_argument("--min-snr", type=float, default=None, help="use only examples with at least this SNR in dB (curriculum: start clean)")
    ap.add_argument("--init", default=None, help="start from the weights in this checkpoint (fresh optimizer and schedule)")
    ap.add_argument("--val-after", type=float, default=None, help="real recordings: validate on examples from this unix time on, train on those before")
    ap.add_argument("--eval-only", action="store_true", help="only report the CER of --init on all of --data (no training)")
    ap.add_argument("--weak", type=float, default=0.0, help="real recordings: share of examples weakened to 5..16 dB with added noise in training")
    ap.add_argument("--max-same", type=int, default=0, help="real recordings: at most this many examples with the same text per recording")
    ap.add_argument("--no-amp", action="store_true", help="train in fp32 on GPU (faster on cards without fast fp16, e.g. GTX 10xx)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        # nearly every batch of the first epoch has a new shape: benchmarking
        # each of them made that epoch ten times slower (3 s per step)
        torch.backends.cudnn.benchmark = False
    else:
        print("CPU (no CUDA): fine for a quick test, slow for real training")
    batch_frames = args.batch_frames or (1_500_000 if device.type == "cuda" else 100_000)

    data = Data(args.data, int(args.max_seconds * 391), args.min_snr, args.chunk_words, args.weak, args.max_same)
    train, val = data.split(args.val_every, args.val_after)
    if args.join:
        max_frames = int(args.max_seconds * 391)
        train += data.add_joins(train, max_frames, args.seed)
        val += data.add_joins(val, max_frames, args.seed + 1)
    print(f"examples: {len(train)} training, {len(val)} validation")

    model = CwNet(args.channels, tuple(int(v) for v in args.dilations.split(","))).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"initialized from {args.init}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    if args.eval_only:
        every = val if args.val_after is not None else list(range(len(data.items)))
        cer, ex = evaluate(model, data, every, device, batch_frames)
        print(f"CER {cer:.3f} on {len(every)} examples")
        for ref, hyp in ex:
            print(f"   sent: {ref}\n    got: {hyp}")
        real = [i for i in every if data.items[i][4].get("real")]
        for level in (12, 9, 6) if real else ():
            print(f"   real weakened to {level} dB: CER {evaluate(model, data, real, device, batch_frames, level=level)[0]:.3f}")
        return 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = len(data.batches(train, batch_frames, False))
    total = args.steps or steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt = args.out + ".checkpoint"
    step, epoch0, best = 0, 0, float("inf")
    if args.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, epoch0, best = st["step"], st["epoch"], st["best"]
        print(f"resumed at epoch {epoch0}, step {step}, best CER {best:.3f}")

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    for epoch in range(epoch0, args.epochs):
        seen = 0
        for batch in data.batches(train, batch_frames, True):
            x, kd, lens, targets, tlens, _ = data.load(batch, True)
            x, kd = x.to(device, non_blocking=True), kd.to(device)
            olens = torch.tensor([out_len(int(n)) for n in lens])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, keylog = model(x)
            lp = F.log_softmax(logits.float(), dim=1).permute(2, 0, 1)  # (T, B, V)
            loss_ctc = ctc(lp, targets, olens, tlens)
            mask = torch.arange(kd.shape[1], device=device)[None, :] < olens.to(device)[:, None]
            # real recordings (`skimmer dataset-real`) have no key track: 255 = unknown
            mask = mask & (kd <= 1)
            loss_key = (F.binary_cross_entropy_with_logits(keylog[:, 0].float()[mask], kd[mask])
                        if mask.any() else torch.zeros((), device=device))
            loss = loss_ctc + 0.5 * loss_key
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            seen += len(batch)
            if step % 50 == 0 or step == 1:
                el = time.time() - t0
                print(f"epoch {epoch + 1} step {step}/{total}  ctc {loss_ctc.item():.3f}  key {loss_key.item():.3f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}  {el / 60:.1f} min", flush=True)
            if args.steps and step >= args.steps:
                break
        cer, ex = evaluate(model, data, val, device, batch_frames)
        print(f"epoch {epoch + 1}: validation CER {cer:.3f}")
        val_real = [i for i in val if data.items[i][4].get("real")]
        if val_real and len(val_real) < len(val):
            cer_real, ex_real = evaluate(model, data, val_real, device, batch_frames)
            print(f"   real recordings: CER {cer_real:.3f} ({len(val_real)} examples)")
            weak = [f"{level} dB {evaluate(model, data, val_real, device, batch_frames, level=level)[0]:.3f}" for level in (12, 9, 6)]
            print(f"   the same weakened: CER {', '.join(weak)}")
            ex = ex[:2] + ex_real[:3]
        for ref, hyp in ex:
            print(f"   sent: {ref}\n    got: {hyp}")
        if cer < best:
            best = cer
            export(model, args.out, device)
            print(f"   saved {args.out}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "epoch": epoch + 1, "best": best}, ckpt)
        if args.steps and step >= args.steps:
            break
    print(f"done, best validation CER {best:.3f}, model in {args.out}")


if __name__ == "__main__":
    sys.exit(main())
