//! Every word read, with its time and frequency, for other programs
//! (`--words-port` live, `skimmer words` from a recording). One JSON object
//! per line:
//!
//! {"t":1797689180.25,"ch":17,"hz":7014020,"snr":32,"wpm":30,"conf":0.97,"late":0.9,"word":"5NN"}
//!
//! `t`: when the word was handed out (unix time). `ch`: decoder channel, new
//! after a longer silence. `conf`: confidence of its least certain
//! character, 1 if the decoder has none. `late`: seconds since the decoder wrote the end of
//! the word, missing if the next one had begun. A line with `t` alone comes
//! at least once a second, so that a silent band is not taken for a broken
//! connection.

use crate::analyzer::{Analyzer, ChannelView};
use crate::bench::jstr;
use crate::dsp::Ddc;
use crate::engine::Shared;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A word is handed out when nothing was added to it for this many dots. The
/// text itself is watched: `quiet_s` of a channel comes from the classic
/// decoder, which hears nothing of the weaker stations that Bayes reads, and
/// words of those were cut apart.
const WORD_QUIET: f64 = 16.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    /// Time of the end of the word (unix time of the update that showed it).
    pub t: f64,
    pub channel: u64,
    pub freq_hz: f64,
    pub snr_db: f32,
    pub wpm: f32,
    /// Confidence of the least certain character.
    pub conf: f32,
    /// Silence since the end of the word, if nothing followed it yet: how
    /// late it was handed out.
    pub late_s: Option<f32>,
    pub text: String,
}

#[derive(Default)]
struct Seen {
    /// Text handed out so far (its last part).
    tail: String,
    /// Length of the text and when it last grew.
    len: usize,
    grew: f64,
}

/// Enough of the text to find the place again after the decoder has cut off
/// its beginning.
const TAIL: usize = 60;

#[derive(Default)]
pub struct WordStream {
    seen: HashMap<u64, Seen>,
}

impl WordStream {
    /// New finished words of `views` at time `t`.
    pub fn update(&mut self, t: f64, views: &[ChannelView]) -> Vec<Word> {
        let mut out = Vec::new();
        for v in views {
            let s = self.seen.entry(v.id).or_default();
            if v.text.len() != s.len {
                (s.len, s.grew) = (v.text.len(), t);
            }
            let start = match v.text.rfind(&s.tail) {
                _ if s.tail.is_empty() => 0,
                Some(i) => i + s.tail.len(),
                // The text was rewritten: go on from its end rather than
                // hand out the same words twice.
                None => {
                    s.tail = tail_of(&v.text);
                    continue;
                }
            };
            let new = &v.text[start..];
            let end = if t - s.grew >= WORD_QUIET * 1.2 / v.wpm.clamp(12.0, 60.0) as f64 { new.len() } else { new.rfind(' ').map_or(0, |i| i + 1) };
            if end == 0 {
                continue;
            }
            for w in new[..end].split_whitespace() {
                let i = w.as_ptr() as usize - v.text.as_ptr() as usize;
                let conf = v.conf.get(i..i + w.len()).map_or(1.0, |c| c.iter().copied().fold(1.0, f32::min));
                out.push(Word { t, channel: v.id, freq_hz: v.freq_hz, snr_db: v.snr_db, wpm: v.wpm, conf, late_s: v.text[i + w.len()..].trim().is_empty().then_some((t - s.grew) as f32), text: w.to_string() });
            }
            s.tail = tail_of(&v.text[..start + end]);
        }
        self.seen.retain(|id, _| views.iter().any(|v| v.id == *id));
        out
    }
}

fn tail_of(s: &str) -> String {
    let mut i = s.len().saturating_sub(TAIL);
    while !s.is_char_boundary(i) {
        i += 1;
    }
    s[i..].to_string()
}

/// How often a recording is looked at, and how often live channels are [s].
const STEP: f64 = 0.25;
const LIVE_STEP: Duration = Duration::from_millis(150);

fn line(w: &Word) -> String {
    let late = w.late_s.map(|l| format!("\"late\":{l:.2},")).unwrap_or_default();
    format!(
        "{{\"t\":{:.2},\"ch\":{},\"hz\":{:.0},\"snr\":{:.0},\"wpm\":{:.0},\"conf\":{:.2},{late}\"word\":{}}}\n",
        w.t,
        w.channel,
        w.freq_hz,
        w.snr_db,
        w.wpm,
        w.conf,
        jstr(&w.text)
    )
}

/// Words of a recording made with `--record`, in recording time.
pub fn from_file(file: &Path, span_hz: f64, skip_s: f64, seconds: f64, out: &mut dyn Write) -> Result<()> {
    let meta = crate::record::read_meta(file)?.with_context(|| format!("{}: no .meta beside the recording", file.display()))?;
    let decim = (meta.rate / span_hz).round().max(1.0) as usize;
    let mut ddc = Ddc::new(meta.rate, 0.0, decim);
    let mut an = Analyzer::new(ddc.out_rate, meta.center_hz);
    an.start_unix = Some(meta.start_unix.unwrap_or(0.0) + skip_s);
    let mut r = std::fs::File::open(file).with_context(|| file.display().to_string())?;
    let bps = meta.format.bytes_per_sample();
    std::io::Seek::seek(&mut r, std::io::SeekFrom::Start((skip_s * meta.rate) as u64 * bps as u64))?;
    let block = (meta.rate * STEP) as usize * bps;
    let blocks = if seconds > 0.0 { (seconds / STEP) as u64 } else { u64::MAX };
    let mut ws = WordStream::default();
    let (mut bytes, mut iq, mut bb) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..blocks {
        bytes.clear();
        if Read::by_ref(&mut r).take(block as u64).read_to_end(&mut bytes)? == 0 {
            break;
        }
        iq.clear();
        bb.clear();
        meta.format.convert(&bytes, &mut iq);
        ddc.process(&iq, &mut bb);
        an.process(&bb);
        an.wf_out.clear();
        an.spots_out.clear();
        let t = an.time_now();
        for w in ws.update(t, &an.views()) {
            out.write_all(line(&w).as_bytes())?;
        }
        if i % 4 == 0 {
            writeln!(out, "{{\"t\":{t:.2}}}")?;
        }
    }
    Ok(())
}

/// Serve the words of the running receivers to every client that connects.
pub fn serve(port: u16, bands: Vec<Arc<Mutex<Shared>>>) -> std::io::Result<u16> {
    let listener = TcpListener::bind(("0.0.0.0", port))?;
    let port = listener.local_addr()?.port();
    let clients: Arc<Mutex<Vec<TcpStream>>> = Arc::default();
    {
        let clients = clients.clone();
        std::thread::spawn(move || {
            for s in listener.incoming().flatten() {
                let _ = s.set_nodelay(true);
                // A client that does not read must not hold up the others.
                let _ = s.set_write_timeout(Some(Duration::from_millis(200)));
                clients.lock().unwrap().push(s);
            }
        });
    }
    std::thread::spawn(move || {
        let mut streams: Vec<WordStream> = bands.iter().map(|_| WordStream::default()).collect();
        let mut beat = 0u32;
        loop {
            std::thread::sleep(LIVE_STEP);
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
            let mut text = String::new();
            for (i, (b, ws)) in bands.iter().zip(&mut streams).enumerate() {
                let views = b.lock().unwrap().channels.clone();
                for mut w in ws.update(t, &views) {
                    // Every receiver numbers its channels from 1.
                    w.channel = w.channel * bands.len() as u64 + i as u64;
                    text += &line(&w);
                }
            }
            beat += 1;
            if beat.is_multiple_of(5) {
                text += &format!("{{\"t\":{t:.2}}}\n");
            }
            if !text.is_empty() {
                clients.lock().unwrap().retain_mut(|c| c.write_all(text.as_bytes()).is_ok());
            }
        }
    });
    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(id: u64, text: &str, quiet_s: f32) -> ChannelView {
        ChannelView { id, freq_hz: 7e6, wpm: 30.0, snr_db: 20.0, text: text.into(), conf: Vec::new(), call: None, quiet_s }
    }

    fn texts(w: &[Word]) -> Vec<&str> {
        w.iter().map(|w| w.text.as_str()).collect()
    }

    #[test]
    fn hands_out_each_word_once() {
        let mut s = WordStream::default();
        assert_eq!(texts(&s.update(0.0, &[view(1, "CQ TES", 0.0)])), ["CQ"]);
        assert!(s.update(0.2, &[view(1, "CQ TEST", 0.1)]).is_empty());
        let w = s.update(1.2, &[view(1, "CQ TEST", 1.0)]);
        assert_eq!((texts(&w), w[0].late_s), (vec!["TEST"], Some(1.0)));
        assert!(s.update(2.0, &[view(1, "CQ TEST ", 1.5)]).is_empty());
        assert_eq!(texts(&s.update(3.0, &[view(1, "CQ TEST 9A1A 9A1A ", 0.0)])), ["9A1A", "9A1A"]);
    }

    #[test]
    fn a_weak_station_keeps_its_words_whole() {
        // The classic decoder has heard nothing for a minute, Bayes reads on.
        let mut s = WordStream::default();
        for (i, text) in ["9", "9A", "9A1", "9A1A"].iter().enumerate() {
            assert!(s.update(0.4 * i as f64, &[view(1, text, 60.0)]).is_empty());
        }
        assert_eq!(texts(&s.update(2.0, &[view(1, "9A1A", 60.0)])), ["9A1A"]);
    }

    #[test]
    fn takes_the_lowest_confidence_of_a_word() {
        let mut v = view(1, "CQ 28 ", 0.0);
        v.conf = vec![0.9, 0.8, 1.0, 0.7, 0.4, 1.0];
        let c: Vec<f32> = WordStream::default().update(0.0, &[v]).iter().map(|w| w.conf).collect();
        assert_eq!(c, [0.8, 0.4]);
    }

    #[test]
    fn survives_the_decoder_cutting_the_beginning() {
        let mut s = WordStream::default();
        let long = "SP5XX 5NN 28 ".repeat(20);
        assert_eq!(s.update(0.0, &[view(1, &long, 0.0)]).len(), 60);
        let cut = format!("{}TU 9A1A ", &long[100..]);
        assert_eq!(texts(&s.update(1.0, &[view(1, &cut, 0.0)])), ["TU", "9A1A"]);
    }

    #[test]
    fn serves_words_over_the_network() {
        use std::io::BufRead;
        let sh = Arc::new(Mutex::new(Shared::default()));
        let port = serve(0, vec![sh.clone(), sh.clone()]).unwrap();
        let c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut r = std::io::BufReader::new(c);
        let mut l = String::new();
        r.read_line(&mut l).unwrap(); // connected: the first sign of life
        assert!(l.starts_with("{\"t\":") && l.ends_with("}\n"), "{l}");
        sh.lock().unwrap().channels = vec![view(3, "TEST ", 1.0)];
        let mut got = Vec::new();
        while got.len() < 2 {
            l.clear();
            r.read_line(&mut l).unwrap();
            if l.contains("word") {
                got.push(l[l.find("\"ch\"").unwrap()..].to_string());
            }
        }
        assert_eq!(got[0], "\"ch\":6,\"hz\":7000000,\"snr\":20,\"wpm\":30,\"conf\":1.00,\"late\":0.00,\"word\":\"TEST\"}\n");
        assert!(got[1].starts_with("\"ch\":7,"));
    }
}
