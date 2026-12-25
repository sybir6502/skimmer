//! egui front-end: waterfall with callsign labels, channel list and spot table.

use crate::cluster::{Cluster, ClusterSpot};
use crate::engine::{Engine, Shared};
use crate::i18n::{self, t, tf, Lang, M};
use crate::cat;
use crate::source;
use crate::spots::Spot;
use crate::upload::Uploader;
use crate::{RunArgs, SourceArg};
use crossbeam_channel::Sender;
use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, RichText, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BANDS: &[(&str, f64)] = &[
    ("160 m", 1830.0),
    ("80 m", 3530.0),
    ("40 m", 7020.0),
    ("30 m", 10120.0),
    ("20 m", 14030.0),
    ("17 m", 18080.0),
    ("15 m", 21030.0),
    ("12 m", 24905.0),
    ("10 m", 28030.0),
];
const SPANS_KHZ: &[f64] = &[25.0, 50.0, 100.0, 200.0];
const MAX_TEX_ROWS: usize = 1024;

pub fn run(args: RunArgs) -> anyhow::Result<()> {
    let (spot_tx, spot_rx) = crossbeam_channel::unbounded::<Spot>();
    let mut cluster_err = None;
    let cluster = if args.telnet_port != 0 {
        match Cluster::start(args.telnet_port, &args.station()) {
            Ok(c) => Some(c),
            Err(e) => {
                cluster_err = Some(tf(M::TelnetErrShort, &[&e]));
                None
            }
        }
    } else {
        None
    };
    let uploader = args.uploader().map(Arc::new);
    let (c2, u2) = (cluster.clone(), uploader.clone());
    std::thread::spawn(move || {
        for s in spot_rx {
            if let Some(c) = &c2 {
                c.add_skimmer_spot(&s);
            }
            if let Some(u) = &u2 {
                u.send(&s);
            }
        }
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 850.0])
            .with_title(t(M::WinTitle)),
        ..Default::default()
    };
    eframe::run_native(
        "skimmer",
        options,
        Box::new(move |_cc| Ok(Box::new(App::new(args, spot_tx, cluster, cluster_err, uploader)))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

struct App {
    args: RunArgs,
    running_args: Option<RunArgs>,
    shared: Arc<Mutex<Shared>>,
    engine: Option<Engine>,
    spot_tx: Sender<Spot>,
    cluster: Option<Cluster>,
    cluster_err: Option<String>,
    uploader: Option<Arc<Uploader>>,
    tex: Option<TextureHandle>,
    wf_seen: u64,
    last_tex: Instant,
    error: Option<String>,
    selected: Option<u64>,
    file_text: String,
    started: Instant,
    shot: Option<(String, f32)>,
    shot_done: Arc<Mutex<bool>>,
}

impl App {
    fn new(
        args: RunArgs,
        spot_tx: Sender<Spot>,
        cluster: Option<Cluster>,
        cluster_err: Option<String>,
        uploader: Option<Arc<Uploader>>,
    ) -> Self {
        let file_text = args.file.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        let mut app = Self {
            args,
            running_args: None,
            shared: Arc::new(Mutex::new(Shared::default())),
            engine: None,
            spot_tx,
            cluster,
            cluster_err,
            uploader,
            tex: None,
            wf_seen: 0,
            last_tex: Instant::now(),
            error: None,
            selected: None,
            file_text,
            started: Instant::now(),
            // Diagnostics: SKIMMER_SCREENSHOT=path.png:seconds saves the window and exits.
            shot: std::env::var("SKIMMER_SCREENSHOT").ok().and_then(|v| {
                let (p, t) = v.rsplit_once(':')?;
                Some((p.to_string(), t.parse().ok()?))
            }),
            shot_done: Arc::new(Mutex::new(false)),
        };
        app.start();
        app
    }

    fn start(&mut self) {
        self.stop();
        if let Some(u) = &self.uploader {
            u.set_enabled(self.args.live());
        }
        let missing = match self.args.source {
            SourceArg::Hackrf if !source::tool_available("hackrf_transfer") => Some(M::NoHackrf),
            SourceArg::Rsp1 if !source::tool_available("miri_sdr") => Some(M::NoMiriSdr),
            SourceArg::Rtlsdr if !source::tool_available("rtl_sdr") => Some(M::NoRtlSdr),
            SourceArg::Audio if !source::tool_available("arecord") => Some(M::NoArecord),
            _ => None,
        };
        if let Some(m) = missing {
            self.error = Some(t(m).into());
            return;
        }
        if self.args.source == SourceArg::File {
            self.args.file = Some(self.file_text.clone().into());
            if self.args.input_center.is_none() {
                self.args.input_center = Some(self.args.freq);
            }
        }
        let cfg = match self.args.engine_config() {
            Ok(c) => c,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        match Engine::start(cfg, self.shared.clone(), Some(self.spot_tx.clone())) {
            Ok(e) => {
                self.engine = Some(e);
                self.running_args = Some(self.args.clone());
                self.error = None;
            }
            Err(e) => self.error = Some(format!("{e:#}")),
        }
    }

    fn stop(&mut self) {
        if let Some(e) = self.engine.take() {
            e.stop();
        }
        self.running_args = None;
    }

    fn settings_changed(&self) -> bool {
        match &self.running_args {
            None => false,
            Some(r) => {
                r.freq != self.args.freq
                    || r.span != self.args.span
                    || r.lna != self.args.lna
                    || r.vga != self.args.vga
                    || r.amp != self.args.amp
                    || r.rsp_gain != self.args.rsp_gain
                    || r.rtl_gain != self.args.rtl_gain
                    || r.rtl_direct != self.args.rtl_direct
                    || r.upconverter != self.args.upconverter
                    || r.hl2_addr != self.args.hl2_addr
                    || r.hl2_gain != self.args.hl2_gain
                    || r.audio_device != self.args.audio_device
                    || r.cat != self.args.cat
                    || r.cat_protocol != self.args.cat_protocol
                    || r.audio_mode != self.args.audio_mode
                    || r.cw_pitch != self.args.cw_pitch
                    || r.source != self.args.source
                    || (self.args.source == SourceArg::File
                        && r.file.as_ref().map(|p| p.display().to_string()) != Some(self.file_text.clone()))
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(t(M::Source));
            egui::ComboBox::from_id_salt("src")
                .selected_text(match self.args.source {
                    SourceArg::Hackrf => "HackRF",
                    SourceArg::Rsp1 => "RSP1",
                    SourceArg::Sdrplay => "SDRplay",
                    SourceArg::Rtlsdr => "RTL-SDR",
                    SourceArg::Hl2 => "Hermes Lite 2",
                    SourceArg::Audio => t(M::SrcAudio),
                    SourceArg::File => t(M::SrcFile),
                    SourceArg::Stdin => "stdin",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.args.source, SourceArg::Hackrf, "HackRF");
                    ui.selectable_value(&mut self.args.source, SourceArg::Rsp1, "RSP1");
                    ui.selectable_value(&mut self.args.source, SourceArg::Sdrplay, "SDRplay");
                    ui.selectable_value(&mut self.args.source, SourceArg::Rtlsdr, "RTL-SDR");
                    ui.selectable_value(&mut self.args.source, SourceArg::Hl2, "Hermes Lite 2");
                    ui.selectable_value(&mut self.args.source, SourceArg::Audio, t(M::SrcAudio));
                    ui.selectable_value(&mut self.args.source, SourceArg::File, t(M::SrcFile));
                });
            if self.args.source == SourceArg::File {
                ui.add(egui::TextEdit::singleline(&mut self.file_text).desired_width(220.0));
                ui.label(t(M::RecCenter));
                let mut ic = self.args.input_center.unwrap_or(self.args.freq);
                if ui.add(egui::DragValue::new(&mut ic).speed(1.0).max_decimals(1)).changed() {
                    self.args.input_center = Some(ic);
                }
            }
            let audio = self.args.source == SourceArg::Audio;
            // With CAT the transceiver sets the frequency; without it the
            // centre field is the dial frequency. The width is fixed for audio.
            if !audio || self.args.cat == "none" {
            ui.separator();
            ui.label(t(M::Band));
            let cur = BANDS
                .iter()
                .find(|b| (b.1 - self.args.freq).abs() < 1.0)
                .map(|b| b.0)
                .unwrap_or("—");
            egui::ComboBox::from_id_salt("band").selected_text(cur).show_ui(ui, |ui| {
                for (name, f) in BANDS {
                    if ui.selectable_label(cur == *name, *name).clicked() {
                        self.args.freq = *f;
                    }
                }
            });
            ui.label(t(M::Center));
            ui.add(egui::DragValue::new(&mut self.args.freq).speed(1.0).max_decimals(1));
            }
            if !audio {
            ui.label(t(M::Width));
            egui::ComboBox::from_id_salt("span")
                .selected_text(format!("{} kHz", self.args.span))
                .show_ui(ui, |ui| {
                    for s in SPANS_KHZ {
                        ui.selectable_value(&mut self.args.span, *s, format!("{s} kHz"));
                    }
                });
            }
            if self.args.source == SourceArg::Hackrf {
                ui.separator();
                ui.label("LNA");
                ui.add(egui::Slider::new(&mut self.args.lna, 0..=40).step_by(8.0));
                ui.label("VGA");
                ui.add(egui::Slider::new(&mut self.args.vga, 0..=62).step_by(2.0));
                ui.checkbox(&mut self.args.amp, "AMP");
            }
            if self.args.source == SourceArg::Rsp1 {
                ui.separator();
                ui.label(t(M::Gain));
                ui.add(egui::Slider::new(&mut self.args.rsp_gain, 1.0..=102.0).step_by(1.0));
            }
            if self.args.source == SourceArg::Rtlsdr {
                ui.separator();
                ui.label(t(M::Gain));
                ui.add(egui::Slider::new(&mut self.args.rtl_gain, 0.0..=50.0).step_by(1.0));
                ui.label(t(M::DirectSampling));
                egui::ComboBox::from_id_salt("rtl_direct")
                    .selected_text(["—", "I", "Q"][self.args.rtl_direct.min(2) as usize])
                    .show_ui(ui, |ui| {
                        for (v, l) in [(0u8, "—"), (1, "I"), (2, "Q")] {
                            ui.selectable_value(&mut self.args.rtl_direct, v, l);
                        }
                    });
                ui.label(t(M::Upconverter));
                ui.add(egui::DragValue::new(&mut self.args.upconverter).speed(100.0).range(0.0..=2_000_000.0));
            }
            if self.args.source == SourceArg::Hl2 {
                ui.separator();
                ui.label(t(M::Gain));
                ui.add(egui::Slider::new(&mut self.args.hl2_gain, -12..=48));
                ui.label(t(M::Hl2Address));
                ui.add(egui::TextEdit::singleline(&mut self.args.hl2_addr).desired_width(110.0));
            }
            if self.args.source == SourceArg::Audio {
                ui.separator();
                ui.label(t(M::AudioDevice));
                ui.add(egui::TextEdit::singleline(&mut self.args.audio_device).desired_width(170.0));
                ui.label("CAT");
                ui.add(egui::TextEdit::singleline(&mut self.args.cat).desired_width(110.0));
                if self.args.cat == "none" {
                    egui::ComboBox::from_id_salt("amode")
                        .selected_text(format!("{:?}", self.args.audio_mode).to_uppercase())
                        .show_ui(ui, |ui| {
                            for m in [cat::Sideband::Usb, cat::Sideband::Lsb, cat::Sideband::Cwu, cat::Sideband::Cwl] {
                                ui.selectable_value(&mut self.args.audio_mode, m, format!("{m:?}").to_uppercase());
                            }
                        });
                }
            }
            ui.separator();
            if self.engine.is_some() {
                if self.settings_changed() && ui.button(t(M::Apply)).clicked() {
                    self.start();
                }
                if ui.button(t(M::Stop)).clicked() {
                    self.stop();
                }
            } else if ui.button(t(M::Start)).clicked() {
                self.start();
            }
        });
        let sh = self.shared.lock().unwrap();
        if let Some(c) = &self.cluster
            && sh.running
        {
            c.set_segment(sh.freq_range.0, sh.freq_range.1);
        }
        ui.horizontal(|ui| {
            if let Some(e) = &self.error {
                ui.colored_label(Color32::from_rgb(255, 110, 90), e);
            } else {
                ui.label(&sh.status);
            }
            if !sh.rig.is_empty() {
                ui.separator();
                ui.label(format!("TRX: {}", sh.rig));
            }
            ui.separator();
            ui.label(tf(
                M::StatusLine,
                &[
                    &sh.channels.len(),
                    &format!("{:.0}", sh.dsp_load * 100.0),
                    &format!("{:.2}", sh.input_msps),
                    &self.cluster_status(),
                ],
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let cur = i18n::get();
                egui::ComboBox::from_id_salt("lang").selected_text(cur.native_name()).show_ui(ui, |ui| {
                    for l in Lang::ALL {
                        if ui.selectable_label(l == cur, l.native_name()).clicked() && l != cur {
                            i18n::set(l);
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Title(t(M::WinTitle).into()));
                        }
                    }
                });
                ui.label(t(M::Language));
            });
        });
    }

    fn update_texture(&mut self, ctx: &egui::Context) {
        let sh = self.shared.lock().unwrap();
        if sh.wf_generation == self.wf_seen && self.tex.is_some() {
            return;
        }
        if self.last_tex.elapsed() < Duration::from_millis(60) && self.tex.is_some() {
            return;
        }
        self.wf_seen = sh.wf_generation;
        self.last_tex = Instant::now();
        let nb = sh.waterfall.back().map(|c| c.len()).unwrap_or(1);
        let rows = nb.min(MAX_TEX_ROWS);
        let cols = crate::engine::WATERFALL_COLS;
        let mut px = vec![Color32::BLACK; rows * cols];
        let offset = cols - sh.waterfall.len();
        for (x, col) in sh.waterfall.iter().enumerate() {
            if col.len() != nb {
                continue;
            }
            for r in 0..rows {
                // row 0 = top = highest frequency
                let b0 = (rows - 1 - r) * nb / rows;
                let b1 = ((rows - r) * nb / rows).max(b0 + 1);
                let v = col[b0..b1].iter().copied().max().unwrap_or(0);
                px[r * cols + x + offset] = palette(v);
            }
        }
        drop(sh);
        let img = ColorImage::new([cols, rows], px);
        match &mut self.tex {
            Some(t) => t.set(img, TextureOptions::LINEAR),
            None => self.tex = Some(ctx.load_texture("wf", img, TextureOptions::LINEAR)),
        }
    }

    fn waterfall(&mut self, ui: &mut egui::Ui) {
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click());
        let full = resp.rect;
        let axis_w = 62.0;
        let rect = Rect::from_min_max(Pos2::new(full.left() + axis_w, full.top()), full.max);
        painter.rect_filled(full, 0.0, Color32::from_gray(12));
        if let Some(t) = &self.tex {
            painter.image(
                t.id(),
                rect,
                Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let sh = self.shared.lock().unwrap();
        let (f_lo, f_hi) = sh.freq_range;
        if f_hi <= f_lo {
            return;
        }
        let y_of = |f: f64| rect.bottom() - ((f - f_lo) / (f_hi - f_lo)) as f32 * rect.height();
        // Frequency axis
        let span = f_hi - f_lo;
        let step = if span > 150e3 {
            10e3
        } else if span > 60e3 {
            5e3
        } else if span > 30e3 {
            2e3
        } else if span > 8e3 {
            1e3
        } else {
            200.0
        };
        let mut f = (f_lo / step).ceil() * step;
        while f <= f_hi {
            let y = y_of(f);
            painter.line_segment(
                [Pos2::new(full.left() + axis_w - 6.0, y), Pos2::new(full.left() + axis_w, y)],
                Stroke::new(1.0, Color32::GRAY),
            );
            painter.text(
                Pos2::new(full.left() + axis_w - 8.0, y),
                Align2::RIGHT_CENTER,
                if step < 1e3 { format!("{:.1}", f / 1e3) } else { format!("{:.0}", f / 1e3) },
                FontId::monospace(11.0),
                Color32::LIGHT_GRAY,
            );
            f += step;
        }
        // Labels at the newest (right) edge of the waterfall.
        let mut last_y = f32::MAX;
        let mut chans: Vec<_> = sh.channels.iter().collect();
        chans.sort_by(|a, b| a.freq_hz.partial_cmp(&b.freq_hz).unwrap());
        for c in chans {
            let y = y_of(c.freq_hz);
            let sel = self.selected == Some(c.id);
            if sel {
                painter.line_segment(
                    [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 0, 90)),
                );
            }
            let label = match &c.call {
                Some(call) => call.clone(),
                None if sel => "•".into(),
                None => continue,
            };
            if (last_y - y).abs() < 12.0 && !sel {
                continue; // avoid overlap
            }
            last_y = y;
            let font = FontId::monospace(12.0);
            let galley = painter.layout_no_wrap(label, font, if sel { Color32::YELLOW } else { Color32::WHITE });
            let pos = Pos2::new(rect.right() - galley.size().x - 6.0, y - galley.size().y / 2.0);
            painter.rect_filled(
                Rect::from_min_size(pos - Vec2::new(3.0, 1.0), galley.size() + Vec2::new(6.0, 2.0)),
                3.0,
                Color32::from_rgba_unmultiplied(0, 0, 0, 170),
            );
            painter.galley(pos, galley, Color32::WHITE);
        }
        // Spots posted by cluster users (last 15 min): orange, at the left edge.
        if let Some(cl) = &self.cluster {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut shown: Vec<String> = Vec::new();
            for s in cl.recent_spots(200) {
                let f = s.freq_khz * 1e3;
                if s.skimmer || now.saturating_sub(s.unix_time) > 900 || f < f_lo || f > f_hi || shown.contains(&s.call) {
                    continue;
                }
                shown.push(s.call.clone());
                let y = y_of(f);
                let galley = painter.layout_no_wrap(
                    format!("{} ({})", s.call, s.spotter),
                    FontId::monospace(11.0),
                    Color32::from_rgb(255, 170, 60),
                );
                let pos = Pos2::new(rect.left() + 6.0, y - galley.size().y / 2.0);
                painter.rect_filled(
                    Rect::from_min_size(pos - Vec2::new(3.0, 1.0), galley.size() + Vec2::new(6.0, 2.0)),
                    3.0,
                    Color32::from_rgba_unmultiplied(0, 0, 0, 170),
                );
                painter.galley(pos, galley, Color32::WHITE);
            }
        }
        // Hover readout and click selection
        if let Some(p) = resp.hover_pos()
            && rect.contains(p) {
                let f = f_lo + ((rect.bottom() - p.y) / rect.height()) as f64 * (f_hi - f_lo);
                painter.text(
                    rect.left_top() + Vec2::new(6.0, 4.0),
                    Align2::LEFT_TOP,
                    format!("{:.2} kHz", f / 1e3),
                    FontId::monospace(13.0),
                    Color32::YELLOW,
                );
            }
        if resp.clicked()
            && let Some(p) = resp.interact_pointer_pos() {
                self.selected = sh
                    .channels
                    .iter()
                    .map(|c| (c.id, (y_of(c.freq_hz) - p.y).abs()))
                    .filter(|(_, d)| *d < 10.0)
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                    .map(|(id, _)| id);
            }
    }

    fn channel_list(&mut self, ui: &mut egui::Ui) {
        let sh = self.shared.lock().unwrap();
        ui.heading(t(M::Decoded));
        let font = egui::TextStyle::Monospace.resolve(ui.style());
        let char_w = ui.painter().layout_no_wrap("M".repeat(20), font, Color32::WHITE).size().x / 20.0;
        // fixed columns: freq, wpm, dB, call = 37 characters
        let text_chars = ((ui.available_width() - 24.0) / char_w - 37.0).max(10.0) as usize;
        let sel_text = self
            .selected
            .and_then(|id| sh.channels.iter().find(|c| c.id == id))
            .map(|c| (c.freq_hz, c.text.clone(), c.call.clone(), c.wpm));
        let list_h = ui.available_height() - if sel_text.is_some() { 120.0 } else { 0.0 };
        egui::ScrollArea::vertical().max_height(list_h).auto_shrink([false, false]).show(ui, |ui| {
            for c in sh.channels.iter().rev() {
                let tail: String = {
                    let t = c.text.trim_end();
                    let n = t.chars().count();
                    t.chars().skip(n.saturating_sub(text_chars)).collect()
                };
                let fresh = c.quiet_s < 3.0;
                let color = if fresh { Color32::WHITE } else { Color32::GRAY };
                let call = c.call.clone().unwrap_or_default();
                let line = format!(
                    "{:9.2} {:>2.0}wpm {:>2.0}dB {:<10} {}",
                    c.freq_hz / 1e3,
                    c.wpm,
                    c.snr_db.min(99.0),
                    call,
                    tail
                );
                let sel = self.selected == Some(c.id);
                let r = ui.add(
                    egui::Button::selectable(sel, RichText::new(line).monospace().color(color))
                        .wrap_mode(egui::TextWrapMode::Truncate),
                );
                if r.clicked() {
                    self.selected = if sel { None } else { Some(c.id) };
                }
            }
        });
        if let Some((f, text, call, wpm)) = sel_text {
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{:.2} kHz", f / 1e3)).strong());
                if let (Some(cl), Some(call)) = (&self.cluster, call)
                    && ui.button(tf(M::SendSpot, &[&call])).clicked() {
                        let now = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0);
                        cl.add_spot(ClusterSpot {
                            freq_khz: (f / 100.0).round() / 10.0,
                            call,
                            spotter: cl.node_call().to_string(),
                            comment: format!("CW {:.0} WPM", wpm),
                            unix_time: now,
                            skimmer: false,
                        });
                    }
            });
            egui::ScrollArea::vertical()
                .id_salt("seltext")
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add(egui::Label::new(RichText::new(text).monospace()).wrap());
                });
        }
    }

    fn cluster_status(&self) -> String {
        match (&self.cluster, &self.cluster_err) {
            (Some(c), _) => tf(M::ClusterStatus, &[&self.args.telnet_port, &c.user_count()]),
            (None, Some(e)) => e.clone(),
            _ => String::new(),
        }
    }

    fn spot_table(&mut self, ui: &mut egui::Ui) {
        // With the cluster running, show its spot list (skimmer + users);
        // otherwise the skimmer's own spots.
        let rows: Vec<ClusterSpot> = match &self.cluster {
            Some(c) => c.recent_spots(300),
            None => {
                let sh = self.shared.lock().unwrap();
                sh.spots
                    .iter()
                    .take(300)
                    .map(|s| ClusterSpot {
                        freq_khz: s.freq_hz / 1e3,
                        call: s.call.clone(),
                        spotter: format!("{}-#", self.args.mycall),
                        comment: format!("CW {:.0} dB {:.0} WPM {}", s.snr_db, s.wpm, if s.cq { "CQ" } else { "" }),
                        unix_time: s.unix_time,
                        skimmer: true,
                    })
                    .collect()
            }
        };
        ui.heading(tf(M::Spots, &[&rows.len()]));
        let sh = self.shared.lock().unwrap();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            egui::Grid::new("spots").striped(true).spacing([18.0, 2.0]).show(ui, |ui| {
                for h in ["UTC", "kHz", t(M::Call), t(M::Spotter), t(M::Comment)] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                for s in &rows {
                    ui.monospace(s.hhmm());
                    ui.monospace(format!("{:.1}", s.freq_khz));
                    let color = if s.skimmer { Color32::LIGHT_BLUE } else { Color32::from_rgb(255, 170, 60) };
                    let r = ui.add(
                        egui::Label::new(RichText::new(&s.call).monospace().strong().color(color))
                            .sense(Sense::click()),
                    );
                    if r.clicked() {
                        self.selected = sh
                            .channels
                            .iter()
                            .find(|c| c.call.as_deref() == Some(s.call.as_str()))
                            .map(|c| c.id);
                    }
                    ui.monospace(&s.spotter);
                    ui.monospace(&s.comment);
                    ui.end_row();
                }
            });
        });
    }
}

fn save_png(path: &str, img: &ColorImage) -> anyhow::Result<()> {
    let f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(f, img.width() as u32, img.height() as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header()?;
    w.write_image_data(img.as_raw())?;
    Ok(())
}

fn palette(v: u8) -> Color32 {
    let t = v as f32 / 255.0;
    let stops: [(f32, [f32; 3]); 5] = [
        (0.0, [0.0, 0.0, 0.04]),
        (0.25, [0.02, 0.1, 0.42]),
        (0.5, [0.0, 0.7, 0.9]),
        (0.75, [1.0, 0.9, 0.1]),
        (1.0, [1.0, 1.0, 1.0]),
    ];
    for w in stops.windows(2) {
        let (a, ca) = w[0];
        let (b, cb) = w[1];
        if t <= b {
            let k = (t - a) / (b - a);
            let c = |i: usize| ((ca[i] + (cb[i] - ca[i]) * k) * 255.0) as u8;
            return Color32::from_rgb(c(0), c(1), c(2));
        }
    }
    Color32::WHITE
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        ctx.request_repaint_after(Duration::from_millis(50));
        self.update_texture(&ctx);
        egui::Panel::top("controls").show(ui, |ui| {
            ui.add_space(4.0);
            self.controls(ui);
            ui.add_space(2.0);
        });
        egui::Panel::bottom("spots").resizable(true).default_size(190.0).show(ui, |ui| {
            self.spot_table(ui);
        });
        egui::Panel::right("channels").resizable(true).default_size(620.0).show(ui, |ui| {
            self.channel_list(ui);
        });
        egui::CentralPanel::default().show(ui, |ui| {
            self.waterfall(ui);
        });
        if *self.shot_done.lock().unwrap() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else if let Some((path, secs)) = &self.shot
            && self.started.elapsed().as_secs_f32() > *secs {
                let path = path.clone();
                let done = self.shot_done.clone();
                let ctx2 = ctx.clone();
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(
                    move |img| {
                        if let Err(e) = save_png(&path, &img) {
                            eprintln!("screenshot: {e}");
                        }
                        *done.lock().unwrap() = true;
                        ctx2.request_repaint();
                    },
                )));
                self.shot = None;
            }
    }

    fn on_exit(&mut self) {
        self.stop();
    }
}
