//! The native desktop window (egui): lessons on the left, the run in the middle with a timeline and
//! playback controls, the narration, the concept and the lesson on the right. Colours, texts and
//! parameters come from the Python app (i18n.json), so both windows look and read alike.
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Layout, Margin, Pos2, Rect,
    RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use serde_json::{json, Value};

use crate::i18n;
use crate::lessons::{self, Frame, Params, Run, Scene, GRID, KNN_GRID, LIM, P2};

const INTER: &[u8] = include_bytes!("../src/mindz/assets/fonts/Inter-Regular.ttf");
const INTER_SEMI: &[u8] = include_bytes!("../src/mindz/assets/fonts/Inter-SemiBold.ttf");
const MONO: &[u8] = include_bytes!("../src/mindz/assets/fonts/JetBrainsMono-Regular.ttf");
const ICON: &[u8] = include_bytes!("../src/mindz/assets/icon.png");
const SPEEDS: [f32; 8] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0];
/// Languages the window offers: Arabic and Persian need text shaping egui does not do yet,
/// so they stay in the Python app and the terminal.
const WINDOW_LANGS: [&str; 8] = ["tr", "en", "az", "de", "fr", "es", "ru", "zh"];

pub fn run(lang: &str) -> eframe::Result<()> {
    let icon = eframe::icon_data::from_png_bytes(ICON).ok();
    let mut vp = egui::ViewportBuilder::default().with_inner_size([1560.0, 960.0]).with_min_inner_size([1180.0, 720.0])
        .with_title(format!("mindz {}", crate::VERSION));
    if let Some(i) = icon {
        vp = vp.with_icon(Arc::new(i));
    }
    let opts = eframe::NativeOptions { viewport: vp, ..Default::default() };
    let lang = lang.to_string();
    eframe::run_native("mindz", opts, Box::new(move |cc| Ok(Box::new(App::new(cc, &lang)))))
}

// ------------------------------------------------------------------ colours
#[derive(Clone)]
struct Pal {
    name: String,
}

impl Pal {
    fn c(&self, key: &str) -> Color32 {
        let [r, g, b] = i18n::theme_color(&self.name, key);
        Color32::from_rgb(r, g, b)
    }
    fn a(&self, key: &str, alpha: f32) -> Color32 {
        let c = self.c(key);
        Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (alpha * 255.0) as u8)
    }
    fn cat(&self, k: usize) -> Color32 {
        self.c(["h", "pos", "i", "f", "g", "z", "o", "r"][k % 8])
    }
    fn dark(&self) -> bool {
        let c = self.c("bg");
        (c.r() as u32 + c.g() as u32 + c.b() as u32) < 380
    }
    /// −1 … 1 → teal … surface … amber
    fn heat(&self, v: f32) -> Color32 {
        let a = v.clamp(-1.0, 1.0);
        let base = self.c("zero");
        let tgt = if a >= 0.0 { self.c("pos") } else { self.c("neg") };
        let k = a.abs().powf(0.8);
        let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * k) as u8;
        Color32::from_rgb(m(base.r(), tgt.r()), m(base.g(), tgt.g()), m(base.b(), tgt.b()))
    }
}

// ------------------------------------------------------------------ settings on disk
fn config_path() -> std::path::PathBuf {
    let base = if cfg!(windows) {
        std::env::var("APPDATA").map(Into::into).unwrap_or_else(|_| std::path::PathBuf::from("."))
    } else if cfg!(target_os = "macos") {
        std::env::var("HOME").map(|h| std::path::PathBuf::from(h).join("Library/Application Support")).unwrap_or_default()
    } else {
        std::env::var("XDG_CONFIG_HOME").map(Into::into)
            .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".config"))
    };
    base.join("mindz").join("rust.json")
}

struct App {
    lang: String,
    pal: Pal,
    topic: String,
    params: Value,
    run: Run,
    index: usize,
    progress: f32,
    playing: bool,
    loop_: bool,
    speed: usize,
    last: Instant,
    level: String,
    tab: usize,
    lesson_i: usize,
    picked: Option<usize>,
    checked: Option<bool>,
    left: bool,
    right: bool,
    settings_open: bool,
    about_open: bool,
    cjk: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext, lang: &str) -> Self {
        let saved: Value = std::fs::read_to_string(config_path()).ok().and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(json!({}));
        let s = |k: &str| saved.get(k).and_then(Value::as_str).map(String::from);
        let mut lang = s("lang").unwrap_or_else(|| lang.to_string());
        if !WINDOW_LANGS.contains(&lang.as_str()) {
            lang = "en".into();
        }
        let theme = s("theme").filter(|t| i18n::theme_order().contains(t)).unwrap_or_else(|| "mint".into());
        let topic = s("topic").filter(|t| lessons::PORTED.contains(&t.as_str())).unwrap_or_else(|| "linreg".into());
        let params = saved.get("params").cloned().unwrap_or(json!({}));
        let mut app = App {
            run: Run { topic: topic.clone(), frames: vec![] },
            lang, pal: Pal { name: theme }, topic, params, index: 0, progress: 1.0, playing: false,
            loop_: saved.get("loop").and_then(Value::as_bool).unwrap_or(false),
            speed: saved.get("speed").and_then(Value::as_u64).unwrap_or(3) as usize % SPEEDS.len(),
            last: Instant::now(), level: s("level").unwrap_or_else(|| "simple".into()), tab: 0, lesson_i: 0,
            picked: None, checked: None, left: true, right: true, settings_open: false, about_open: false, cjk: false,
        };
        app.fonts(&cc.egui_ctx);
        app.style(&cc.egui_ctx);
        app.rebuild(false);
        // for screenshots and demos: MINDZ_FRAME=12 or MINDZ_FRAME=last opens at that step
        if let Ok(f) = std::env::var("MINDZ_FRAME") {
            let n = app.run.frames.len();
            app.index = if f == "last" { n.saturating_sub(1) } else { f.parse::<usize>().unwrap_or(0).min(n.saturating_sub(1)) };
        }
        app
    }

    fn save(&self) {
        let v = json!({"lang": self.lang, "theme": self.pal.name, "topic": self.topic, "params": self.params,
                       "loop": self.loop_, "speed": self.speed, "level": self.level});
        let p = config_path();
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let _ = std::fs::write(p, serde_json::to_string_pretty(&v).unwrap_or_default());
    }

    fn t(&self, key: &str) -> String {
        i18n::ui(&self.lang, key)
    }

    // ---------------------------------------------------------- fonts and style
    fn fonts(&mut self, ctx: &egui::Context) {
        let mut f = FontDefinitions::default();
        f.font_data.insert("inter".into(), Arc::new(FontData::from_static(INTER)));
        f.font_data.insert("inter_semi".into(), Arc::new(FontData::from_static(INTER_SEMI)));
        f.font_data.insert("mono".into(), Arc::new(FontData::from_static(MONO)));
        f.families.get_mut(&FontFamily::Proportional).unwrap().insert(0, "inter".into());
        f.families.get_mut(&FontFamily::Monospace).unwrap().insert(0, "mono".into());
        f.families.insert(FontFamily::Name("semi".into()), vec!["inter_semi".into(), "inter".into()]);
        // Chinese: a CJK font of the system, if there is one
        if let Some(bytes) = cjk_font() {
            f.font_data.insert("cjk".into(), Arc::new(FontData::from_owned(bytes)));
            for fam in [FontFamily::Proportional, FontFamily::Monospace] {
                f.families.get_mut(&fam).unwrap().push("cjk".into());
            }
            f.families.get_mut(&FontFamily::Name("semi".into())).unwrap().push("cjk".into());
            self.cjk = true;
        }
        ctx.set_fonts(f);
    }

    fn style(&self, ctx: &egui::Context) {
        let p = &self.pal;
        let mut v = if p.dark() { egui::Visuals::dark() } else { egui::Visuals::light() };
        v.panel_fill = p.c("surface");
        v.window_fill = p.c("surface");
        v.extreme_bg_color = p.c("bg");
        v.faint_bg_color = p.c("surface2");
        v.override_text_color = Some(p.c("text"));
        v.hyperlink_color = p.c("accent");
        v.selection.bg_fill = p.a("accent", 0.35);
        v.selection.stroke = Stroke::new(1.0_f32, p.c("accent"));
        v.window_stroke = Stroke::new(1.0_f32, p.c("line2"));
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, p.c("line"));
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, p.c("muted"));
        for (w, fill, line) in [(&mut v.widgets.inactive, "surface2", "line"), (&mut v.widgets.hovered, "raised", "line2"),
                                (&mut v.widgets.active, "raised", "accent"), (&mut v.widgets.open, "raised", "line2")] {
            w.bg_fill = p.c(fill);
            w.weak_bg_fill = p.c(fill);
            w.bg_stroke = Stroke::new(1.0_f32, p.c(line));
            w.fg_stroke = Stroke::new(1.0_f32, p.c("text"));
            w.corner_radius = CornerRadius::same(8);
        }
        v.widgets.noninteractive.corner_radius = CornerRadius::same(10);
        v.window_corner_radius = CornerRadius::same(14);
        ctx.set_visuals(v);
        ctx.style_mut(|s| {
            s.spacing.item_spacing = Vec2::new(8.0, 7.0);
            s.spacing.button_padding = Vec2::new(12.0, 6.0);
            s.spacing.slider_width = 170.0;
            s.text_styles.insert(egui::TextStyle::Body, FontId::proportional(14.0));
            s.text_styles.insert(egui::TextStyle::Button, FontId::proportional(13.5));
            s.text_styles.insert(egui::TextStyle::Small, FontId::proportional(11.5));
            s.text_styles.insert(egui::TextStyle::Heading, FontId::new(22.0, FontFamily::Name("semi".into())));
            s.text_styles.insert(egui::TextStyle::Monospace, FontId::monospace(13.0));
        });
    }

    // ---------------------------------------------------------- runs
    fn params(&self) -> Params {
        let mut p = Params::default();
        for (k, _, _, def) in i18n::params(&self.topic) {
            p.set(&k, value_str(&def));
        }
        if let Some(m) = self.params.get(&self.topic).and_then(Value::as_object) {
            for (k, v) in m {
                p.set(k, value_str(v));
            }
        }
        p
    }

    fn set_param(&mut self, k: &str, v: Value) {
        if !self.params.is_object() {
            self.params = json!({});
        }
        let obj = self.params.as_object_mut().unwrap();
        let e = obj.entry(self.topic.clone()).or_insert(json!({}));
        e[k] = v;
        self.rebuild(true);
        self.save();
    }

    fn rebuild(&mut self, keep: bool) {
        let data_lang = if self.lang == "zh" && !self.cjk { "en" } else { &self.lang };
        self.run = lessons::build(&self.topic, data_lang, &self.params()).unwrap_or(Run { topic: self.topic.clone(), frames: vec![] });
        self.index = if keep { self.index.min(self.run.frames.len().saturating_sub(1)) } else { 0 };
        self.progress = 1.0;
    }

    fn select(&mut self, topic: &str) {
        if !lessons::PORTED.contains(&topic) {
            return;
        }
        self.topic = topic.to_string();
        self.lesson_i = 0;
        self.picked = None;
        self.checked = None;
        self.playing = false;
        self.rebuild(false);
        self.save();
    }

    fn frame(&self) -> Option<&Frame> {
        self.run.frames.get(self.index)
    }

    fn seek(&mut self, i: usize) {
        if self.run.frames.is_empty() {
            return;
        }
        let i = i.min(self.run.frames.len() - 1);
        if i != self.index {
            self.index = i;
            self.progress = 0.0;
        }
    }

    fn tick(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32();
        self.last = now;
        if self.progress < 1.0 {
            self.progress = (self.progress + dt * 3.2 * SPEEDS[self.speed]).min(1.0);
            ctx.request_repaint();
        }
        if self.playing {
            let per = 1.1 / SPEEDS[self.speed];
            if self.progress >= 1.0 {
                if self.index + 1 < self.run.frames.len() {
                    self.index += 1;
                    self.progress = 0.0;
                } else if self.loop_ {
                    self.index = 0;
                    self.progress = 0.0;
                } else {
                    self.playing = false;
                }
            }
            ctx.request_repaint_after(Duration::from_secs_f32((per / 3.0).min(0.05)));
        }
    }
}

fn value_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        _ => String::new(),
    }
}

fn cjk_font() -> Option<Vec<u8>> {
    let cands = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
        "C:\\Windows\\Fonts\\msyh.ttc", "C:\\Windows\\Fonts\\simhei.ttf", "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc", "/Library/Fonts/Arial Unicode.ttf",
    ];
    cands.iter().find_map(|p| std::fs::read(p).ok())
}

// ------------------------------------------------------------------ the window
impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _f: &mut eframe::Frame) {
        self.tick(ctx);
        self.keys(ctx);
        self.menu(ctx);
        if self.left {
            self.sidebar(ctx);
        }
        if self.right {
            self.explain(ctx);
        }
        self.transport(ctx);
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(self.pal.c("bg"))).show(ctx, |ui| self.stage(ui));
        self.windows(ctx);
    }
}

impl App {
    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let n = self.run.frames.len();
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) {
                self.playing = !self.playing;
                if self.playing && self.index + 1 >= n {
                    self.index = 0;
                }
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                self.playing = false;
                self.seek(self.index + 1);
            }
            if i.key_pressed(egui::Key::ArrowLeft) {
                self.playing = false;
                self.seek(self.index.saturating_sub(1));
            }
            if i.key_pressed(egui::Key::Home) {
                self.seek(0);
            }
            if i.key_pressed(egui::Key::End) {
                self.seek(n.saturating_sub(1));
            }
        });
    }

    fn menu(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("menu").frame(egui::Frame::NONE.fill(self.pal.c("surface")).inner_margin(Margin::symmetric(10, 4)))
            .show(ctx, |ui| {
                egui::menu::bar(ui, |ui| {
                    ui.menu_button(self.t("menu_file"), |ui| {
                        if ui.button(self.t("settings")).clicked() {
                            self.settings_open = true;
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(self.t("quit")).clicked() {
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    });
                    ui.menu_button(self.t("menu_view"), |ui| {
                        ui.menu_button(self.t("theme"), |ui| {
                            for th in i18n::theme_order() {
                                if ui.radio(self.pal.name == th, self.t(&format!("theme_{th}"))).clicked() {
                                    self.pal = Pal { name: th };
                                    self.style(ui.ctx());
                                    self.save();
                                    ui.close_menu();
                                }
                            }
                        });
                        ui.menu_button(self.t("language"), |ui| self.lang_list(ui));
                        ui.separator();
                        let l = self.t("show_left");
                        ui.checkbox(&mut self.left, l);
                        let l = self.t("show_right");
                        ui.checkbox(&mut self.right, l);
                    });
                    ui.menu_button(self.t("menu_play"), |ui| {
                        if ui.button(format!("{}   Space", self.t("play_pause"))).clicked() {
                            self.playing = !self.playing;
                            ui.close_menu();
                        }
                        if ui.button(format!("{}   →", self.t("step_fwd"))).clicked() {
                            self.seek(self.index + 1);
                        }
                        if ui.button(format!("{}   ←", self.t("step_back"))).clicked() {
                            self.seek(self.index.saturating_sub(1));
                        }
                        ui.separator();
                        if { let l = self.t("loop"); ui.checkbox(&mut self.loop_, l).changed() } {
                            self.save();
                        }
                    });
                    ui.menu_button(self.t("menu_topic"), |ui| {
                        for (ch, keys) in i18n::chapters() {
                            ui.menu_button(self.t(&format!("mch_{ch}")), |ui| {
                                for k in keys {
                                    let ok = lessons::PORTED.contains(&k.as_str());
                                    let label = format!("{} — {}", self.t(&k), self.t(&format!("{k}_sub")));
                                    if ui.add_enabled(ok, egui::RadioButton::new(self.topic == k, label)).clicked() {
                                        self.select(&k);
                                        ui.close_menu();
                                    }
                                }
                            });
                        }
                        ui.separator();
                        if ui.button(self.t("reset_params")).clicked() {
                            if let Some(o) = self.params.as_object_mut() {
                                o.remove(&self.topic);
                            }
                            self.rebuild(false);
                            self.save();
                            ui.close_menu();
                        }
                    });
                    ui.menu_button(self.t("menu_help"), |ui| {
                        if ui.button(self.t("about")).clicked() {
                            self.about_open = true;
                            ui.close_menu();
                        }
                        ui.hyperlink_to("github.com/bayramkotan/mindz", "https://github.com/bayramkotan/mindz");
                    });
                });
            });
    }

    fn lang_list(&mut self, ui: &mut egui::Ui) {
        for l in WINDOW_LANGS {
            let mut name = i18n::lang_name(l);
            if l == "zh" && !self.cjk {
                name.push_str("  (CJK font?)");
            }
            if ui.radio(self.lang == l, name).clicked() {
                self.lang = l.to_string();
                self.rebuild(true);
                self.save();
                ui.close_menu();
            }
        }
    }

    // ---------------------------------------------------------- left
    fn sidebar(&mut self, ctx: &egui::Context) {
        let pal = self.pal.clone();
        egui::SidePanel::left("side").exact_width(300.0).resizable(false)
            .frame(egui::Frame::NONE.fill(pal.c("surface")).inner_margin(Margin { left: 14, right: 12, top: 14, bottom: 10 })
                .stroke(Stroke::new(1.0_f32, pal.c("line"))))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    // logo
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::new(38.0, 38.0), Sense::hover());
                        logo(ui.painter(), r, &pal);
                        ui.vertical(|ui| {
                            ui.label(RichText::new("mindz").font(FontId::new(22.0, FontFamily::Name("semi".into()))));
                            ui.label(RichText::new(self.t("app_tagline")).size(11.5).color(pal.c("muted")));
                        });
                    });
                    ui.add_space(6.0);
                    for (ch, keys) in i18n::chapters() {
                        ui.add_space(6.0);
                        eyebrow(ui, &self.t(&format!("ch_{ch}")), &pal);
                        for k in keys {
                            if self.card(ui, &k) {
                                self.select(&k);
                            }
                        }
                    }
                    ui.add_space(12.0);
                    eyebrow(ui, &self.t("params"), &pal);
                    self.param_widgets(ui);
                });
            });
    }

    fn card(&self, ui: &mut egui::Ui, k: &str) -> bool {
        let pal = &self.pal;
        let ok = lessons::PORTED.contains(&k);
        let sel = self.topic == k;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 54.0), if ok { Sense::click() } else { Sense::hover() });
        let p = ui.painter();
        if sel {
            p.rect_filled(rect, 12.0, pal.c("surface2"));
            p.rect_stroke(rect, 12.0, Stroke::new(1.5_f32, pal.c("accent")), StrokeKind::Inside);
            p.rect_filled(Rect::from_min_size(rect.min + Vec2::new(0.0, 14.0), Vec2::new(3.0, 26.0)), 2.0, pal.c("accent"));
        } else if resp.hovered() {
            p.rect_filled(rect, 12.0, pal.a("surface2", 0.8));
        }
        let ic = Rect::from_center_size(Pos2::new(rect.left() + 28.0, rect.center().y), Vec2::splat(36.0));
        p.rect_filled(ic, 9.0, pal.c("bg"));
        glyph(p, ic.shrink(7.0), k, pal, ok);
        let tc = if ok { pal.c("text") } else { pal.c("faint") };
        p.text(Pos2::new(rect.left() + 56.0, rect.top() + 18.0), Align2::LEFT_CENTER, self.t(k),
               FontId::new(14.0, FontFamily::Name("semi".into())), tc);
        let sub = if ok { self.t(&format!("{k}_sub")) } else { "Python · pip install mindz".into() };
        p.text(Pos2::new(rect.left() + 56.0, rect.top() + 37.0), Align2::LEFT_CENTER, sub, FontId::proportional(11.0),
               if ok { pal.c("muted") } else { pal.c("faint") });
        resp.clicked()
    }

    fn param_widgets(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal.clone();
        let cur = self.params();
        let mut change: Option<(String, Value)> = None;
        for (k, kind, spec, _def) in i18n::params(&self.topic) {
            ui.add_space(2.0);
            ui.label(RichText::new(self.t(&format!("p_{k}"))).size(12.0).color(pal.c("muted")));
            let now = cur.0.get(&k).cloned().unwrap_or_default();
            match kind.as_str() {
                "choice" => {
                    let items = spec.as_array().cloned().unwrap_or_default();
                    let numeric = items.iter().all(Value::is_number);
                    if numeric {
                        let vals: Vec<f64> = items.iter().filter_map(Value::as_f64).collect();
                        let cv: f64 = now.parse().unwrap_or(vals[0]);
                        let mut i = vals.iter().position(|v| (v - cv).abs() < 1e-12).unwrap_or(0);
                        let lab = self.choice_label(&k, &items[i]);
                        ui.horizontal(|ui| {
                            let r = ui.add(egui::Slider::new(&mut i, 0..=vals.len() - 1).show_value(false));
                            ui.label(RichText::new(lab).monospace().color(pal.c("text")));
                            if r.changed() {
                                change = Some((k.clone(), items[i].clone()));
                            }
                        });
                    } else {
                        let mut sel = now.clone();
                        egui::ComboBox::from_id_salt(&k).width(ui.available_width() - 8.0)
                            .selected_text(self.choice_label(&k, &Value::String(now.clone())))
                            .show_ui(ui, |ui| {
                                for it in &items {
                                    let s = value_str(it);
                                    ui.selectable_value(&mut sel, s.clone(), self.choice_label(&k, it));
                                }
                            });
                        if sel != now {
                            change = Some((k.clone(), Value::String(sel)));
                        }
                    }
                }
                "int" => {
                    let lo = spec[0].as_i64().unwrap_or(0);
                    let hi = spec[1].as_i64().unwrap_or(100);
                    let mut v: i64 = now.parse::<f64>().map(|f| f as i64).unwrap_or(lo);
                    let r = if hi - lo <= 160 {
                        ui.add(egui::Slider::new(&mut v, lo..=hi))
                    } else {
                        ui.add(egui::DragValue::new(&mut v).range(lo..=hi))
                    };
                    if r.changed() {
                        change = Some((k.clone(), json!(v)));
                    }
                }
                "text" => {
                    let mut s = now.clone();
                    let r = ui.add(egui::TextEdit::singleline(&mut s).desired_width(f32::INFINITY)
                        .hint_text(self.t("text_hint")).font(egui::TextStyle::Monospace));
                    if r.lost_focus() && s != now {
                        change = Some((k.clone(), Value::String(s)));
                    }
                }
                _ => {}
            }
        }
        ui.add_space(4.0);
        if ui.link(self.t("reset_params")).clicked() {
            if let Some(o) = self.params.as_object_mut() {
                o.remove(&self.topic);
            }
            self.rebuild(false);
            self.save();
        }
        if let Some((k, v)) = change {
            self.set_param(&k, v);
        }
    }

    fn choice_label(&self, key: &str, v: &Value) -> String {
        let s = value_str(v);
        let prefix = match key { "dataset" => "ds_", "image" => "img_", "kernel" => "k_", "shape" => "shape_", "method" => "m_", _ => "" };
        if !prefix.is_empty() {
            return self.t(&format!("{prefix}{s}"));
        }
        if matches!(key, "top_k" | "top_p" | "lam") && v.as_f64() == Some(0.0) {
            return self.t("topk_off");
        }
        s
    }

    // ---------------------------------------------------------- right
    fn explain(&mut self, ctx: &egui::Context) {
        let pal = self.pal.clone();
        egui::SidePanel::right("explain").exact_width(372.0).resizable(false)
            .frame(egui::Frame::NONE.fill(pal.c("surface")).inner_margin(Margin::symmetric(18, 14)).stroke(Stroke::new(1.0_f32, pal.c("line"))))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    for (i, key) in ["tab_explain", "tab_lesson"].iter().enumerate() {
                        let sel = self.tab == i;
                        let txt = RichText::new(self.t(key)).strong().color(if sel { pal.c("text") } else { pal.c("muted") });
                        let r = ui.add(egui::Label::new(txt).sense(Sense::click()));
                        if sel {
                            let y = r.rect.bottom() + 4.0;
                            ui.painter().line_segment([Pos2::new(r.rect.left(), y), Pos2::new(r.rect.right(), y)], Stroke::new(2.0_f32, pal.c("accent")));
                        }
                        if r.clicked() {
                            self.tab = i;
                        }
                        ui.add_space(10.0);
                    }
                });
                ui.add_space(12.0);
                egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    if self.tab == 0 {
                        self.explain_tab(ui);
                    } else {
                        self.lesson_tab(ui);
                    }
                });
            });
    }

    fn explain_tab(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal.clone();
        let Some(fr) = self.frame().cloned() else { return };
        let (_, body) = i18n::phase(&self.lang, fr.phase, &fr.extra);
        eyebrow(ui, &self.t("now"), &pal);
        egui::Frame::NONE.fill(pal.c("surface2")).corner_radius(12.0).inner_margin(Margin::same(14)).stroke(Stroke::new(1.0_f32, pal.c("line")))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(body).size(13.5).line_height(Some(20.0)));
                ui.add_space(6.0);
                eyebrow(ui, &self.t("formula"), &pal);
                egui::Frame::NONE.fill(pal.c("bg")).corner_radius(8.0).inner_margin(Margin::same(10)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(&fr.formula).monospace().size(12.0).color(pal.c("text")));
                });
            });
        ui.add_space(14.0);
        ui.horizontal(|ui| {
            eyebrow(ui, &self.t("explain"), &pal);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                for lv in ["math", "detail", "simple"] {
                    let sel = self.level == lv;
                    let b = egui::Button::new(RichText::new(self.t(&format!("level_{lv}"))).size(12.0)
                        .color(if sel { pal.c("accent_text") } else { pal.c("text") }))
                        .fill(if sel { pal.c("accent") } else { pal.c("surface2") });
                    if ui.add(b).clicked() {
                        self.level = lv.into();
                        self.save();
                    }
                }
            });
        });
        if let Some(c) = i18n::concept(&self.lang, fr.concept) {
            ui.add_space(4.0);
            ui.label(RichText::new(&c.title).font(FontId::new(19.0, FontFamily::Name("semi".into()))));
            ui.add_space(4.0);
            let text = match self.level.as_str() { "detail" => c.detail, "math" => c.math, _ => c.simple };
            if self.level == "math" {
                egui::Frame::NONE.fill(pal.c("bg")).corner_radius(8.0).inner_margin(Margin::same(10)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(text).monospace().size(12.5));
                });
            } else {
                ui.label(RichText::new(text).size(14.0).line_height(Some(22.0)));
            }
        }
    }

    fn lesson_tab(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal.clone();
        let Some(les) = i18n::lesson(&self.lang, &self.topic) else { return };
        let i = self.lesson_i.min(les.steps.len().saturating_sub(1));
        let (title, text, phase) = les.steps[i].clone();
        ui.label(RichText::new(format!("{} / {}", i + 1, les.steps.len())).monospace().color(pal.c("muted")));
        ui.label(RichText::new(title).font(FontId::new(17.0, FontFamily::Name("semi".into()))));
        ui.label(RichText::new(text).line_height(Some(21.0)));
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(i > 0, egui::Button::new(format!("← {}", self.t("prev")))).clicked() {
                self.lesson_i = i - 1;
                self.go_phase(&les.steps[i - 1].2);
            }
            let go = egui::Button::new(RichText::new(self.t("lesson_go")).color(pal.c("accent_text"))).fill(pal.c("accent"));
            if ui.add(go).clicked() {
                self.go_phase(&phase);
            }
            if ui.add_enabled(i + 1 < les.steps.len(), egui::Button::new(format!("{} →", self.t("next")))).clicked() {
                self.lesson_i = i + 1;
                self.go_phase(&les.steps[i + 1].2);
            }
        });
        ui.add_space(18.0);
        eyebrow(ui, &self.t("quiz"), &pal);
        ui.label(&les.q);
        for (k, o) in les.options.iter().enumerate() {
            if ui.radio(self.picked == Some(k), o).clicked() {
                self.picked = Some(k);
                self.checked = None;
            }
        }
        ui.horizontal(|ui| {
            if ui.button(self.t("check")).clicked() {
                self.checked = self.picked.map(|p| p == les.answer);
            }
            match self.checked {
                Some(true) => ui.label(RichText::new(format!("✓ {}", self.t("right"))).color(pal.c("good")).strong()),
                Some(false) => ui.label(RichText::new(format!("✗ {}", self.t("try_again"))).color(pal.c("bad")).strong()),
                None => ui.label(""),
            };
        });
    }

    fn go_phase(&mut self, ph: &str) {
        if let Some(i) = self.run.frames.iter().position(|f| f.phase == ph) {
            self.playing = false;
            self.seek(i);
        }
    }

    // ---------------------------------------------------------- bottom: timeline and transport
    fn transport(&mut self, ctx: &egui::Context) {
        let pal = self.pal.clone();
        egui::TopBottomPanel::bottom("transport").exact_height(104.0)
            .frame(egui::Frame::NONE.fill(pal.c("surface")).inner_margin(Margin::symmetric(24, 10)).stroke(Stroke::new(1.0_f32, pal.c("line"))))
            .show(ctx, |ui| {
                let n = self.run.frames.len().max(1);
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 30.0), Sense::click_and_drag());
                let p = ui.painter();
                let x_of = |i: usize| rect.left() + 8.0 + (rect.width() - 16.0) * i as f32 / (n.max(2) - 1) as f32;
                let y = rect.center().y;
                p.line_segment([Pos2::new(rect.left() + 8.0, y), Pos2::new(rect.right() - 8.0, y)], Stroke::new(2.0_f32, pal.c("line")));
                p.line_segment([Pos2::new(rect.left() + 8.0, y), Pos2::new(x_of(self.index), y)], Stroke::new(2.0_f32, pal.a("accent", 0.6)));
                let step = (n / 120).max(1);
                for i in (0..n).step_by(step) {
                    let done = i <= self.index;
                    p.circle_filled(Pos2::new(x_of(i), y), if done { 3.2 } else { 2.6 }, if done { pal.c("accent") } else { pal.c("line2") });
                }
                p.circle_filled(Pos2::new(x_of(self.index), y), 8.0, pal.c("accent"));
                p.circle_stroke(Pos2::new(x_of(self.index), y), 8.0, Stroke::new(2.5_f32, pal.c("bg")));
                if resp.clicked() || resp.dragged() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let t = ((pos.x - rect.left() - 8.0) / (rect.width() - 16.0)).clamp(0.0, 1.0);
                        self.playing = false;
                        self.seek((t * (n - 1) as f32).round() as usize);
                    }
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let btn = |ui: &mut egui::Ui, s: &str| ui.add(egui::Button::new(RichText::new(s).size(16.0)).min_size(Vec2::new(38.0, 34.0)));
                    if btn(ui, "⏮").clicked() {
                        self.seek(0);
                    }
                    if btn(ui, "◀").clicked() {
                        self.playing = false;
                        self.seek(self.index.saturating_sub(1));
                    }
                    let play = egui::Button::new(RichText::new(if self.playing { "⏸" } else { "▶" }).size(19.0).color(pal.c("accent_text")))
                        .fill(pal.c("accent")).corner_radius(22.0).min_size(Vec2::new(46.0, 40.0));
                    if ui.add(play).clicked() {
                        self.playing = !self.playing;
                        if self.playing && self.index + 1 >= self.run.frames.len() {
                            self.seek(0);
                        }
                        self.last = Instant::now();
                    }
                    if btn(ui, "▶").on_hover_text(self.t("step_fwd")).clicked() {
                        self.playing = false;
                        self.seek(self.index + 1);
                    }
                    if btn(ui, "⏭").clicked() {
                        self.seek(self.run.frames.len().saturating_sub(1));
                    }
                    ui.add_space(8.0);
                    let lp = egui::Button::new(RichText::new("⟲").size(16.0)).selected(self.loop_).min_size(Vec2::new(38.0, 34.0));
                    if ui.add(lp).on_hover_text(self.t("loop")).clicked() {
                        self.loop_ = !self.loop_;
                        self.save();
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("+").clicked() && self.speed + 1 < SPEEDS.len() {
                            self.speed += 1;
                            self.save();
                        }
                        ui.label(RichText::new(format!("{}×", SPEEDS[self.speed])).monospace());
                        if ui.button("−").clicked() && self.speed > 0 {
                            self.speed -= 1;
                            self.save();
                        }
                        ui.label(RichText::new(self.t("speed")).color(pal.c("muted")));
                    });
                });
            });
    }

    // ---------------------------------------------------------- centre
    fn stage(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal.clone();
        let Some(fr) = self.frame().cloned() else { return };
        let (title, _) = i18n::phase(&self.lang, fr.phase, &fr.extra);
        let full = ui.available_rect_before_wrap();
        let p = ui.painter_at(full);
        // dot grid
        let dot = pal.a("line", 0.45);
        let mut x = full.left() + 11.0;
        while x < full.right() {
            let mut y = full.top() + 11.0;
            while y < full.bottom() {
                p.circle_filled(Pos2::new(x, y), 0.9, dot);
                y += 22.0;
            }
            x += 22.0;
        }
        // header
        p.text(Pos2::new(full.left() + 28.0, full.top() + 34.0), Align2::LEFT_CENTER, &title,
               FontId::new(24.0, FontFamily::Name("semi".into())), pal.c("text"));
        let chapter = i18n::chapters().into_iter().find(|(_, k)| k.contains(&self.topic)).map(|(c, _)| self.t(&format!("ch_{c}"))).unwrap_or_default();
        let tw = p.layout_no_wrap(title.clone(), FontId::new(24.0, FontFamily::Name("semi".into())), pal.c("text")).size().x;
        let chip = p.layout_no_wrap(chapter, FontId::monospace(11.0), pal.c("muted"));
        let cr = Rect::from_min_size(Pos2::new(full.left() + 44.0 + tw, full.top() + 24.0), chip.size() + Vec2::new(18.0, 8.0));
        p.rect(cr, 9.0, pal.c("surface2"), Stroke::new(1.0_f32, pal.c("line2")), StrokeKind::Inside);
        p.galley(cr.min + Vec2::new(9.0, 4.0), chip, pal.c("muted"));
        p.text(Pos2::new(full.right() - 28.0, full.top() + 34.0), Align2::RIGHT_CENTER,
               format!("{} {} / {}", self.t("step"), self.index + 1, self.run.frames.len()), FontId::monospace(13.0), pal.c("muted"));
        // the virtual canvas 1200 × 680, scaled to fit
        let area = Rect::from_min_max(full.min + Vec2::new(20.0, 64.0), full.max - Vec2::new(20.0, 14.0));
        let s = (area.width() / 1200.0).min(area.height() / 680.0);
        let origin = area.center() - Vec2::new(600.0 * s, 340.0 * s);
        let cv = Cv { p: &p, o: origin, s, pal: &pal, t: ease(self.progress) };
        match &fr.scene {
            Scene::LinReg(x) => draw_linreg(&cv, x, &self.lang),
            Scene::LogReg(x) => draw_logreg(&cv, x, &self.lang),
            Scene::Overfit(x) => draw_overfit(&cv, x, &self.lang),
            Scene::Knn(x) => draw_knn(&cv, x, &self.lang),
            Scene::Tree(x) => draw_tree(&cv, x, &self.lang),
            Scene::KMeans(x) => draw_kmeans(&cv, x, &self.lang),
            Scene::Mlp(x) => draw_mlp(&cv, x, &self.lang),
            Scene::Tokens(x) => draw_tokens(&cv, x, &self.lang),
        }
        ui.allocate_rect(full, Sense::hover());
    }

    fn windows(&mut self, ctx: &egui::Context) {
        let mut open = self.settings_open;
        egui::Window::new(self.t("settings").trim_end_matches('…').to_string()).open(&mut open).resizable(false).collapsible(false)
            .default_width(520.0).anchor(Align2::CENTER_CENTER, Vec2::ZERO).show(ctx, |ui| {
                eyebrow(ui, &self.t("theme"), &self.pal.clone());
                ui.horizontal_wrapped(|ui| {
                    for th in i18n::theme_order() {
                        let pal = Pal { name: th.clone() };
                        let (r, resp) = ui.allocate_exact_size(Vec2::new(150.0, 70.0), Sense::click());
                        swatch(ui.painter(), r, &pal, self.pal.name == th, &self.t(&format!("theme_{th}")));
                        if resp.clicked() {
                            self.pal = pal;
                            self.style(ui.ctx());
                            self.save();
                        }
                    }
                });
                ui.add_space(8.0);
                eyebrow(ui, &self.t("language"), &self.pal.clone());
                ui.horizontal_wrapped(|ui| {
                    for l in WINDOW_LANGS {
                        if ui.selectable_label(self.lang == l, i18n::lang_name(l)).clicked() {
                            self.lang = l.into();
                            self.rebuild(true);
                            self.save();
                        }
                    }
                });
                ui.add_space(8.0);
                eyebrow(ui, &self.t("playback"), &self.pal.clone());
                ui.horizontal(|ui| {
                    ui.label(self.t("default_speed"));
                    egui::ComboBox::from_id_salt("speed").selected_text(format!("{}×", SPEEDS[self.speed])).show_ui(ui, |ui| {
                        for (i, s) in SPEEDS.iter().enumerate() {
                            if ui.selectable_label(self.speed == i, format!("{s}×")).clicked() {
                                self.speed = i;
                                self.save();
                            }
                        }
                    });
                    if { let l = self.t("loop"); ui.checkbox(&mut self.loop_, l).changed() } {
                        self.save();
                    }
                });
            });
        self.settings_open = open;
        let mut about = self.about_open;
        egui::Window::new(self.t("about")).open(&mut about).collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(RichText::new(format!("mindz {}", crate::VERSION)).heading());
                ui.label(i18n::strip(&i18n::uif(&self.lang, "about_text", &[("v", crate::VERSION.to_string())])));
                ui.label(RichText::new(format!("Rust · egui · {} / {}", lessons::PORTED.len(), crate::TOPICS.len())).color(self.pal.c("muted")));
            });
        self.about_open = about;
    }
}

// ------------------------------------------------------------------ painting helpers
fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn eyebrow(ui: &mut egui::Ui, text: &str, pal: &Pal) {
    ui.label(RichText::new(text.to_uppercase()).size(10.5).strong().color(pal.c("faint")).extra_letter_spacing(1.2));
}

fn logo(p: &egui::Painter, r: Rect, pal: &Pal) {
    p.rect_filled(r, 10.0, pal.c("surface2"));
    let cell = r.width() / 4.2;
    for i in 0..3 {
        for j in 0..3 {
            let on = (i + j) % 2 == 0 || (i == 1 && j == 1);
            let c = Rect::from_min_size(r.min + Vec2::new(cell * 0.55 + i as f32 * cell * 1.05, cell * 0.55 + j as f32 * cell * 1.05),
                                        Vec2::splat(cell * 0.8));
            p.rect_filled(c, 2.5, if on { pal.c("accent") } else { pal.a("accent", 0.35) });
        }
    }
}

/// A small picture of each lesson for its card.
fn glyph(p: &egui::Painter, r: Rect, k: &str, pal: &Pal, ok: bool) {
    let a = if ok { pal.c("accent") } else { pal.c("faint") };
    let st = Stroke::new(2.0_f32, a);
    let at = |x: f32, y: f32| Pos2::new(r.left() + x * r.width(), r.top() + y * r.height());
    match k {
        "linreg" => {
            p.line_segment([at(0.05, 0.9), at(0.95, 0.12)], st);
            for (x, y) in [(0.2, 0.62), (0.45, 0.6), (0.6, 0.35), (0.8, 0.3)] {
                p.circle_filled(at(x, y), 2.2, pal.c("neg"));
            }
        }
        "logreg" => {
            let pts: Vec<Pos2> = (0..20).map(|i| {
                let x = i as f32 / 19.0;
                at(x, 0.9 - 0.8 / (1.0 + (-(x - 0.5) * 12.0).exp()))
            }).collect();
            p.add(Shape::line(pts, st));
        }
        "overfit" => {
            let pts: Vec<Pos2> = (0..30).map(|i| {
                let x = i as f32 / 29.0;
                at(x, 0.5 - 0.32 * (x * 13.0).sin())
            }).collect();
            p.add(Shape::line(pts, st));
        }
        "knn" => {
            p.circle_stroke(at(0.5, 0.5), r.width() * 0.32, Stroke::new(1.5_f32, a));
            for (x, y, c) in [(0.4, 0.4, 0), (0.62, 0.55, 1), (0.48, 0.66, 0), (0.12, 0.15, 1), (0.88, 0.85, 0)] {
                p.circle_filled(at(x, y), 2.4, pal.cat(c));
            }
            p.circle_filled(at(0.5, 0.5), 2.6, a);
        }
        "tree" => {
            for (x1, y1, x2, y2) in [(0.5, 0.15, 0.25, 0.55), (0.5, 0.15, 0.75, 0.55), (0.25, 0.55, 0.1, 0.9), (0.25, 0.55, 0.4, 0.9)] {
                p.line_segment([at(x1, y1), at(x2, y2)], Stroke::new(1.6_f32, a));
            }
            for (x, y) in [(0.5, 0.15), (0.25, 0.55), (0.75, 0.55), (0.1, 0.9), (0.4, 0.9)] {
                p.circle_filled(at(x, y), 2.8, a);
            }
        }
        "kmeans" => {
            for (cx, cy, c) in [(0.25, 0.3, 0), (0.75, 0.35, 1), (0.5, 0.78, 2)] {
                for (dx, dy) in [(-0.08, 0.0), (0.07, 0.05), (0.0, -0.08), (0.05, -0.04)] {
                    p.circle_filled(at(cx + dx, cy + dy), 1.8, pal.cat(c));
                }
            }
        }
        "mlp" => {
            let l: [(f32, &[f32]); 3] = [(0.1, &[0.3, 0.7]), (0.5, &[0.15, 0.5, 0.85]), (0.9, &[0.5])];
            for w in l.windows(2) {
                for &y1 in w[0].1.iter() {
                    for &y2 in w[1].1.iter() {
                        p.line_segment([at(w[0].0, y1), at(w[1].0, y2)], Stroke::new(1.0_f32, pal.a("line2", 1.0)));
                    }
                }
            }
            for (x, ys) in l {
                for &y in ys {
                    p.circle_filled(at(x, y), 2.8, a);
                }
            }
        }
        "tokens" => {
            for (i, w) in [0.35, 0.25, 0.3].iter().enumerate() {
                let x0 = 0.05 + [0.0, 0.38, 0.66][i];
                p.rect_filled(Rect::from_min_max(at(x0, 0.38), at(x0 + w - 0.04, 0.62)), 2.0, if i == 1 { a } else { pal.a("accent", 0.5) });
            }
        }
        _ => {
            for i in 0..3 {
                for j in 0..3 {
                    p.rect_filled(Rect::from_min_size(at(0.1 + i as f32 * 0.3, 0.1 + j as f32 * 0.3), r.size() * 0.22), 2.0,
                                  if (i + j) % 2 == 0 { pal.a("faint", 0.8) } else { pal.a("faint", 0.4) });
                }
            }
        }
    }
}

fn swatch(p: &egui::Painter, r: Rect, pal: &Pal, sel: bool, name: &str) {
    p.rect(r, 10.0, pal.c("bg"), Stroke::new(if sel { 2.0_f32 } else { 1.0 }, if sel { pal.c("accent") } else { pal.c("line2") }), StrokeKind::Inside);
    p.rect_filled(Rect::from_min_size(r.min + Vec2::new(8.0, 8.0), Vec2::new(56.0, 36.0)), 7.0, pal.c("surface2"));
    for k in 0..4 {
        p.rect_filled(Rect::from_min_size(r.min + Vec2::new(14.0 + k as f32 * 12.0, 28.0), Vec2::new(9.0, 11.0)), 2.0, pal.cat(k));
    }
    for (k, v) in [-1.0f32, -0.5, 0.0, 0.5, 1.0].iter().enumerate() {
        p.rect_filled(Rect::from_min_size(r.min + Vec2::new(74.0 + k as f32 * 13.0, 10.0), Vec2::new(10.0, 32.0)), 3.0, pal.heat(*v));
    }
    p.text(Pos2::new(r.center().x, r.bottom() - 13.0), Align2::CENTER_CENTER, name, FontId::proportional(12.0), pal.c("text"));
}

/// Painter in the virtual 1200 × 680 space.
struct Cv<'a> {
    p: &'a egui::Painter,
    o: Pos2,
    s: f32,
    pal: &'a Pal,
    t: f32,
}

impl Cv<'_> {
    fn pt(&self, x: f32, y: f32) -> Pos2 {
        self.o + Vec2::new(x, y) * self.s
    }
    fn rect(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::from_min_size(self.pt(x, y), Vec2::new(w, h) * self.s)
    }
    fn font(&self, size: f32) -> FontId {
        FontId::proportional(size * self.s * 1.15)
    }
    fn mono(&self, size: f32) -> FontId {
        FontId::monospace(size * self.s * 1.15)
    }
    fn panel(&self, x: f32, y: f32, w: f32, h: f32, title: &str) -> Rect {
        let r = self.rect(x, y, w, h);
        self.p.rect(r, 14.0 * self.s, self.pal.c("surface"), Stroke::new(1.0_f32, self.pal.c("line")), StrokeKind::Inside);
        if !title.is_empty() {
            self.p.text(self.pt(x + 16.0, y + 18.0), Align2::LEFT_CENTER, title.to_uppercase(), self.mono(9.5), self.pal.c("faint"));
        }
        r
    }
    fn text(&self, x: f32, y: f32, s: &str, size: f32, c: Color32, al: Align2) {
        self.p.text(self.pt(x, y), al, s, self.font(size), c);
    }
    fn mtext(&self, x: f32, y: f32, s: &str, size: f32, c: Color32, al: Align2) {
        self.p.text(self.pt(x, y), al, s, self.mono(size), c);
    }
    fn big_number(&self, x: f32, y: f32, w: f32, label: &str, value: &str, c: Color32) {
        let r = self.rect(x, y, w, 64.0);
        self.p.rect(r, 10.0 * self.s, self.pal.c("surface2"), Stroke::new(1.0_f32, self.pal.c("line")), StrokeKind::Inside);
        self.text(x + 14.0, y + 32.0, label, 11.0, self.pal.c("muted"), Align2::LEFT_CENTER);
        self.mtext(x + w - 14.0, y + 32.0, value, 22.0, c, Align2::RIGHT_CENTER);
    }
}

/// Data coordinates → virtual canvas.
struct Plot {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl Plot {
    fn at(&self, cv: &Cv, x: f64, y: f64) -> Pos2 {
        cv.pt(self.x + ((x - self.x0) / (self.x1 - self.x0)) as f32 * self.w, self.y + self.h - ((y - self.y0) / (self.y1 - self.y0)) as f32 * self.h)
    }
    fn frame(&self, cv: &Cv) {
        let r = cv.rect(self.x, self.y, self.w, self.h);
        cv.p.rect(r, 8.0 * cv.s, cv.pal.c("bg"), Stroke::new(1.0_f32, cv.pal.c("line")), StrokeKind::Inside);
    }
    fn ticks(&self, cv: &Cv, xs: &[f64], ys: &[f64]) {
        let g = cv.pal.a("line", 0.6);
        for &t in xs {
            let a = self.at(cv, t, self.y0);
            let b = self.at(cv, t, self.y1);
            cv.p.line_segment([a, b], Stroke::new(1.0_f32, g));
            cv.p.text(a + Vec2::new(0.0, 12.0 * cv.s), Align2::CENTER_CENTER, fmt_tick(t), cv.mono(9.0), cv.pal.c("faint"));
        }
        for &t in ys {
            let a = self.at(cv, self.x0, t);
            let b = self.at(cv, self.x1, t);
            cv.p.line_segment([a, b], Stroke::new(1.0_f32, g));
            cv.p.text(a - Vec2::new(8.0 * cv.s, 0.0), Align2::RIGHT_CENTER, fmt_tick(t), cv.mono(9.0), cv.pal.c("faint"));
        }
    }
    /// A probability map (0…1) as coloured cells.
    fn heat(&self, cv: &Cv, grid: &[f32], n: usize) {
        let cw = self.w / n as f32;
        let ch = self.h / n as f32;
        for r in 0..n {
            for c in 0..n {
                let v = grid[r * n + c];
                let col = cv.pal.heat((v - 0.5) * 2.0 * 0.85);
                cv.p.rect_filled(cv.rect(self.x + c as f32 * cw, self.y + r as f32 * ch, cw + 0.6, ch + 0.6), 0.0, col);
            }
        }
    }
    fn classes(&self, cv: &Cv, grid: &[u8], n: usize) {
        let cw = self.w / n as f32;
        let ch = self.h / n as f32;
        for r in 0..n {
            for c in 0..n {
                let col = cv.pal.cat(grid[r * n + c] as usize);
                let col = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 70);
                cv.p.rect_filled(cv.rect(self.x + c as f32 * cw, self.y + r as f32 * ch, cw + 0.6, ch + 0.6), 0.0, col);
            }
        }
    }
    fn points(&self, cv: &Cv, x: &[P2], y: &[u8], r: f32) {
        for (q, &c) in x.iter().zip(y) {
            let p = self.at(cv, q[0], q[1]);
            cv.p.circle(p, r * cv.s, class_col(cv.pal, c as usize), Stroke::new(1.2 * cv.s, cv.pal.c("bg")));
        }
    }
    fn curve(&self, cv: &Cv, xs: &[f64], ys: &[f64], c: Color32, w: f32) {
        let pts: Vec<Pos2> = xs.iter().zip(ys).map(|(&x, &y)| self.at(cv, x, y.clamp(self.y0 - 1.0, self.y1 + 1.0))).collect();
        cv.p.add(Shape::line(pts, Stroke::new(w * cv.s, c)));
    }
}

fn class_col(pal: &Pal, c: usize) -> Color32 {
    match c {
        0 => pal.c("neg"),
        1 => pal.c("pos"),
        k => pal.cat(k + 2),
    }
}

fn fmt_tick(t: f64) -> String {
    if (t - t.round()).abs() < 1e-9 { format!("{}", t as i64) } else { format!("{t:.1}") }
}

/// A small loss curve.
fn loss_chart(cv: &Cv, x: f32, y: f32, w: f32, h: f32, title: &str, vals: &[f64], log: bool) {
    cv.panel(x, y, w, h, title);
    if vals.is_empty() {
        return;
    }
    let f = |v: f64| if log { v.max(1e-6).ln() } else { v };
    let lo = vals.iter().cloned().map(f).fold(f64::MAX, f64::min);
    let hi = vals.iter().cloned().map(f).fold(f64::MIN, f64::max).max(lo + 1e-9);
    let n = vals.len().max(2);
    let pts: Vec<Pos2> = vals.iter().enumerate().map(|(i, &v)| {
        cv.pt(x + 16.0 + (w - 32.0) * i as f32 / (n - 1) as f32, y + h - 16.0 - (h - 46.0) * ((f(v) - lo) / (hi - lo)) as f32)
    }).collect();
    let mut fill = pts.clone();
    fill.push(cv.pt(x + 16.0 + (w - 32.0) * (vals.len() - 1) as f32 / (n - 1) as f32, y + h - 16.0));
    fill.push(cv.pt(x + 16.0, y + h - 16.0));
    if pts.len() > 1 {
        cv.p.add(Shape::convex_polygon(vec![], Color32::TRANSPARENT, Stroke::NONE));
        cv.p.add(Shape::line(pts.clone(), Stroke::new(2.2 * cv.s, cv.pal.c("accent"))));
    }
    if let Some(last) = pts.last() {
        cv.p.circle_filled(*last, 4.0 * cv.s, cv.pal.c("accent"));
    }
    cv.mtext(x + w - 16.0, y + 18.0, &format!("L = {:.4}", vals.last().unwrap()), 11.0, cv.pal.c("text"), Align2::RIGHT_CENTER);
}

// ------------------------------------------------------------------ lessons
fn draw_linreg(cv: &Cv, s: &lessons::LinRegS, lang: &str) {
    let pal = cv.pal;
    cv.panel(20.0, 16.0, 640.0, 420.0, &i18n::ui(lang, "data_line"));
    let pl = Plot { x: 72.0, y: 50.0, w: 560.0, h: 340.0, x0: -2.6, x1: 4.6, y0: -3.0, y1: 7.0 };
    pl.frame(cv);
    pl.ticks(cv, &[-2.0, 0.0, 2.0, 4.0], &[-2.0, 0.0, 2.0, 4.0, 6.0]);
    if s.show_opt {
        let (w, b) = s.opt;
        pl.curve(cv, &[-2.6, 4.6], &[w * -2.6 + b, w * 4.6 + b], pal.a("faint", 0.9), 1.6);
    }
    let prev = if s.path.len() > 1 { s.path[s.path.len() - 2] } else { (s.w, s.b) };
    let t = cv.t as f64;
    let (w, b) = (prev.0 + (s.w - prev.0) * t, prev.1 + (s.b - prev.1) * t);
    for (&x, &y) in s.x.iter().zip(s.y.iter()) {
        if s.show_err {
            let yh = w * x + b;
            cv.p.line_segment([pl.at(cv, x, y), pl.at(cv, x, yh.clamp(-3.0, 7.0))], Stroke::new(1.5 * cv.s, pal.a("f", 0.8)));
        }
    }
    pl.curve(cv, &[-2.6, 4.6], &[w * -2.6 + b, w * 4.6 + b], pal.c("accent"), 3.0);
    for (&x, &y) in s.x.iter().zip(s.y.iter()) {
        cv.p.circle(pl.at(cv, x, y), 5.0 * cv.s, pal.c("neg"), Stroke::new(1.2 * cv.s, pal.c("bg")));
    }
    cv.mtext(90.0, 70.0, &format!("ŷ = {w:.2}·x + {b:.2}"), 13.0, pal.c("text"), Align2::LEFT_CENTER);
    // loss surface
    cv.panel(680.0, 16.0, 500.0, 420.0, &i18n::ui(lang, "loss_surface"));
    let sp = Plot { x: 720.0, y: 50.0, w: 430.0, h: 350.0, x0: -1.5, x1: 2.5, y0: -1.5, y1: 5.0 };
    let n = 44;
    let mut vals = vec![0.0; n * n];
    let mut lo = f64::MAX;
    let mut hi = f64::MIN;
    for r in 0..n {
        for c in 0..n {
            let ww = sp.x0 + (sp.x1 - sp.x0) * c as f64 / (n - 1) as f64;
            let bb = sp.y1 - (sp.y1 - sp.y0) * r as f64 / (n - 1) as f64;
            let l = s.x.iter().zip(s.y.iter()).map(|(x, y)| (ww * x + bb - y).powi(2)).sum::<f64>() / s.x.len() as f64;
            let l = l.ln();
            vals[r * n + c] = l;
            lo = lo.min(l);
            hi = hi.max(l);
        }
    }
    let cw = sp.w / n as f32;
    let ch = sp.h / n as f32;
    for r in 0..n {
        for c in 0..n {
            let v = ((vals[r * n + c] - lo) / (hi - lo)) as f32;
            let a = pal.c("accent");
            let bg = pal.c("bg");
            let k = (1.0 - v).powf(2.2) * 0.85;
            let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * k) as u8;
            cv.p.rect_filled(cv.rect(sp.x + c as f32 * cw, sp.y + r as f32 * ch, cw + 0.5, ch + 0.5), 0.0,
                             Color32::from_rgb(m(bg.r(), a.r()), m(bg.g(), a.g()), m(bg.b(), a.b())));
        }
    }
    let path: Vec<Pos2> = s.path.iter().map(|&(w, b)| sp.at(cv, w.clamp(-1.5, 2.5), b.clamp(-1.5, 5.0))).collect();
    if path.len() > 1 {
        cv.p.add(Shape::line(path.clone(), Stroke::new(2.0 * cv.s, pal.c("text"))));
    }
    if let Some(last) = path.last() {
        cv.p.circle(*last, 6.0 * cv.s, pal.c("accent"), Stroke::new(2.0 * cv.s, pal.c("bg")));
    }
    if let Some((dw, db)) = s.grad {
        let a = sp.at(cv, s.w, s.b);
        let len = ((dw * dw + db * db).sqrt()).max(1e-9);
        let b = a + Vec2::new((dw / len) as f32 * 60.0 * cv.s, -(db / len) as f32 * 60.0 * cv.s);
        cv.p.arrow(a, b - a, Stroke::new(2.4 * cv.s, pal.c("f")));
    }
    cv.mtext(1150.0, 418.0, "w", 11.0, pal.c("muted"), Align2::RIGHT_CENTER);
    cv.mtext(730.0, 62.0, "b", 11.0, pal.c("muted"), Align2::LEFT_CENTER);
    loss_chart(cv, 20.0, 452.0, 640.0, 210.0, &i18n::ui(lang, "loss_curve"), &s.losses, false);
    cv.panel(680.0, 452.0, 500.0, 210.0, "θ = (w, b)");
    cv.big_number(700.0, 490.0, 220.0, "w", &format!("{:+.3}", s.w), pal.c("accent"));
    cv.big_number(940.0, 490.0, 220.0, "b", &format!("{:+.3}", s.b), pal.c("accent"));
    if let Some((dw, db)) = s.grad {
        cv.big_number(700.0, 570.0, 220.0, "∂L/∂w", &format!("{dw:+.3}"), pal.c("f"));
        cv.big_number(940.0, 570.0, 220.0, "∂L/∂b", &format!("{db:+.3}"), pal.c("f"));
    } else if let Some(l) = s.losses.last() {
        cv.big_number(700.0, 570.0, 460.0, "L", &format!("{l:.4}"), pal.c("text"));
    }
}

fn draw_logreg(cv: &Cv, s: &lessons::LogRegS, lang: &str) {
    let pal = cv.pal;
    cv.panel(20.0, 16.0, 640.0, 648.0, &i18n::ui(lang, "region"));
    let pl = Plot { x: 60.0, y: 52.0, w: 580.0, h: 580.0, x0: -LIM, x1: LIM, y0: -LIM, y1: LIM };
    pl.frame(cv);
    pl.heat(cv, &s.grid, GRID);
    pl.ticks(cv, &[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]);
    // the line w·x + b = 0
    if s.w[1].abs() > 1e-9 {
        let f = |x: f64| -(s.w[0] * x + s.b) / s.w[1];
        pl.curve(cv, &[-LIM, LIM], &[f(-LIM), f(LIM)], pal.c("text"), 2.4);
    }
    pl.points(cv, &s.x, &s.y, 5.2);
    if let Some(i) = s.sample {
        cv.p.circle_stroke(pl.at(cv, s.x[i][0], s.x[i][1]), 11.0 * cv.s, Stroke::new(2.2 * cv.s, pal.c("accent")));
    }
    // sigmoid
    cv.panel(680.0, 16.0, 500.0, 300.0, "σ(z)");
    let sp = Plot { x: 720.0, y: 50.0, w: 430.0, h: 230.0, x0: -8.0, x1: 8.0, y0: -0.05, y1: 1.05 };
    sp.frame(cv);
    sp.ticks(cv, &[-6.0, 0.0, 6.0], &[0.0, 0.5, 1.0]);
    let xs: Vec<f64> = (0..100).map(|k| -8.0 + 16.0 * k as f64 / 99.0).collect();
    let ys: Vec<f64> = xs.iter().map(|&z| 1.0 / (1.0 + (-z).exp())).collect();
    sp.curve(cv, &xs, &ys, pal.c("accent"), 2.6);
    for (q, &c) in s.x.iter().zip(s.y.iter()) {
        let z = (s.w[0] * q[0] + s.w[1] * q[1] + s.b).clamp(-8.0, 8.0);
        cv.p.circle_filled(sp.at(cv, z, 1.0 / (1.0 + (-z).exp())), 3.2 * cv.s, class_col(pal, c as usize));
    }
    loss_chart(cv, 680.0, 332.0, 500.0, 180.0, &i18n::ui(lang, "loss_curve"), &s.losses, false);
    cv.panel(680.0, 528.0, 500.0, 136.0, "");
    cv.big_number(700.0, 560.0, 220.0, "‖w‖", &format!("{:.2}", (s.w[0].powi(2) + s.w[1].powi(2)).sqrt()), pal.c("text"));
    cv.big_number(940.0, 560.0, 220.0, "✓", &format!("{:.0}%", s.acc * 100.0), pal.c("good"));
}

fn draw_overfit(cv: &Cv, s: &lessons::OverfitS, lang: &str) {
    let pal = cv.pal;
    cv.panel(20.0, 16.0, 640.0, 648.0, &i18n::ui(lang, "data_line"));
    let pl = Plot { x: 72.0, y: 60.0, w: 560.0, h: 540.0, x0: -1.1, x1: 1.1, y0: -2.2, y1: 2.2 };
    pl.frame(cv);
    pl.ticks(cv, &[-1.0, 0.0, 1.0], &[-2.0, -1.0, 0.0, 1.0, 2.0]);
    pl.curve(cv, &s.xs, &s.truth, pal.a("faint", 0.9), 1.4);
    if let Some(c) = &s.curve {
        pl.curve(cv, &s.xs, c, pal.a(if s.best { "good" } else { "accent" }, 0.25), 9.0);
        pl.curve(cv, &s.xs, c, if s.best { pal.c("good") } else { pal.c("accent") }, 2.8);
    }
    for (&x, &y) in s.xt.iter().zip(s.yt.iter()) {
        cv.p.circle(pl.at(cv, x, y), 5.6 * cv.s, pal.c("h"), Stroke::new(1.4 * cv.s, pal.c("bg")));
    }
    for (&x, &y) in s.xv.iter().zip(s.yv.iter()) {
        let c = pl.at(cv, x, y);
        cv.p.rect(Rect::from_center_size(c, Vec2::splat(10.0 * cv.s)), 1.0, pal.c("pos"), Stroke::new(1.4 * cv.s, pal.c("bg")), StrokeKind::Inside);
    }
    let ly = 628.0;
    cv.p.circle_filled(cv.pt(80.0, ly), 5.0 * cv.s, pal.c("h"));
    cv.text(92.0, ly, &i18n::ui(lang, "train"), 11.0, pal.c("muted"), Align2::LEFT_CENTER);
    cv.p.rect_filled(Rect::from_center_size(cv.pt(250.0, ly), Vec2::splat(9.0 * cv.s)), 1.0, pal.c("pos"));
    cv.text(262.0, ly, &i18n::ui(lang, "validation"), 11.0, pal.c("muted"), Align2::LEFT_CENTER);
    // error by degree (log)
    cv.panel(680.0, 16.0, 500.0, 420.0, &i18n::ui(lang, "error_vs_degree"));
    let n = lessons::MAXDEG as f64;
    let all: Vec<f64> = s.tr.iter().chain(s.va.iter()).cloned().collect();
    let lo = all.iter().cloned().fold(1e9, f64::min).max(1e-5).log10() - 0.2;
    let hi = all.iter().cloned().fold(1e-9, f64::max).max(1e-4).log10() + 0.2;
    let ep = Plot { x: 730.0, y: 60.0, w: 420.0, h: 330.0, x0: 0.5, x1: n + 0.5, y0: lo, y1: hi.max(lo + 0.5) };
    ep.frame(cv);
    ep.ticks(cv, &[1.0, 3.0, 6.0, 9.0, 12.0], &[]);
    for (vals, key) in [(&s.tr, "h"), (&s.va, "pos")] {
        let xs: Vec<f64> = (1..=vals.len()).map(|d| d as f64).collect();
        let ys: Vec<f64> = vals.iter().map(|v| v.max(1e-5).log10()).collect();
        if xs.len() > 1 {
            ep.curve(cv, &xs, &ys, pal.c(key), 2.4);
        }
        for (x, y) in xs.iter().zip(&ys) {
            cv.p.circle_filled(ep.at(cv, *x, *y), 3.6 * cv.s, pal.c(key));
        }
    }
    cv.panel(680.0, 452.0, 500.0, 212.0, "");
    cv.big_number(700.0, 480.0, 220.0, i18n::ui(lang, "degree").as_str(), &s.deg.to_string(), pal.c("accent"));
    if let (Some(t), Some(v)) = (s.tr.get(s.deg.saturating_sub(1)), s.va.get(s.deg.saturating_sub(1))) {
        cv.big_number(940.0, 480.0, 220.0, &i18n::ui(lang, "train"), &format!("{t:.4}"), pal.c("h"));
        cv.big_number(700.0, 560.0, 460.0, &i18n::ui(lang, "validation"), &format!("{v:.4}"), pal.c("pos"));
    }
}

fn draw_knn(cv: &Cv, s: &lessons::KnnS, lang: &str) {
    let pal = cv.pal;
    cv.panel(20.0, 16.0, 640.0, 648.0, "");
    let pl = Plot { x: 50.0, y: 40.0, w: 590.0, h: 600.0, x0: -LIM, x1: LIM, y0: -LIM, y1: LIM };
    pl.frame(cv);
    if let Some(g) = &s.grid {
        pl.classes(cv, g, KNN_GRID);
    }
    pl.ticks(cv, &[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]);
    if let Some(q) = s.q {
        let qp = pl.at(cv, q[0], q[1]);
        if s.lines {
            for p in s.x.iter() {
                cv.p.line_segment([qp, pl.at(cv, p[0], p[1])], Stroke::new(0.8 * cv.s, pal.a("line2", 0.8 * cv.t)));
            }
        }
        if !s.near.is_empty() {
            let rr = (pl.at(cv, q[0] + s.radius, q[1]).x - qp.x) * cv.t;
            cv.p.circle(qp, rr, pal.a("accent", 0.08), Stroke::new(1.6 * cv.s, pal.c("accent")));
            for &j in &s.near {
                cv.p.line_segment([qp, pl.at(cv, s.x[j][0], s.x[j][1])], Stroke::new(1.6 * cv.s, pal.a("accent", 0.8)));
            }
        }
    }
    pl.points(cv, &s.x, &s.y, 5.0);
    if let Some(q) = s.q {
        let qp = pl.at(cv, q[0], q[1]);
        let c = s.pred.map(|c| class_col(pal, c as usize)).unwrap_or(pal.c("text"));
        cv.p.circle(qp, 9.0 * cv.s, c, Stroke::new(3.0 * cv.s, pal.c("text")));
    }
    cv.panel(680.0, 16.0, 500.0, 648.0, &format!("{} · k = {}", i18n::ui(lang, "nearest"), s.k));
    if !s.votes.is_empty() {
        let total: usize = s.votes.iter().sum();
        for (c, &v) in s.votes.iter().enumerate() {
            let y = 70.0 + c as f32 * 64.0;
            cv.p.rect_filled(cv.rect(700.0, y, 460.0, 48.0), 10.0 * cv.s, pal.c("surface2"));
            let w = 440.0 * v as f32 / total.max(1) as f32 * cv.t;
            cv.p.rect_filled(cv.rect(710.0, y + 10.0, w, 28.0), 6.0 * cv.s, class_col(pal, c));
            cv.mtext(1150.0, y + 24.0, &format!("{v}"), 16.0, pal.c("text"), Align2::RIGHT_CENTER);
        }
    } else if s.grid.is_some() {
        cv.big_number(700.0, 70.0, 460.0, "k", &s.k.to_string(), pal.c("accent"));
        cv.big_number(700.0, 150.0, 460.0, &i18n::ui(lang, "train"), &format!("{:.0}%", s.train_acc * 100.0), pal.c("good"));
        cv.big_number(700.0, 230.0, 460.0, "LOO", &format!("{:.0}%", s.loo * 100.0), pal.c("good"));
    } else if let Some(q) = s.q {
        let mut d: Vec<(f64, usize)> = s.x.iter().enumerate().map(|(i, p)| (((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt(), i)).collect();
        d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (row, (dd, i)) in d.iter().take(9).enumerate() {
            let y = 64.0 + row as f32 * 44.0;
            cv.p.circle_filled(cv.pt(716.0, y), 6.0 * cv.s, class_col(pal, s.y[*i] as usize));
            cv.mtext(736.0, y, &format!("d = {dd:.3}"), 13.0, pal.c("text"), Align2::LEFT_CENTER);
        }
    }
}

fn draw_tree(cv: &Cv, s: &lessons::TreeS, lang: &str) {
    let pal = cv.pal;
    cv.panel(20.0, 16.0, 640.0, 648.0, "");
    let pl = Plot { x: 50.0, y: 40.0, w: 590.0, h: 600.0, x0: -LIM, x1: LIM, y0: -LIM, y1: LIM };
    pl.frame(cv);
    for (i, n) in s.nodes.iter().enumerate() {
        if n.leaf {
            let a = pl.at(cv, n.bx[0], n.bx[3]);
            let b = pl.at(cv, n.bx[1], n.bx[2]);
            let col = class_col(pal, n.major);
            let alpha = if s.regions { 0.32 } else { 0.14 };
            cv.p.rect_filled(Rect::from_two_pos(a, b), 0.0, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), (alpha * 255.0) as u8));
            if Some(i) == s.cur {
                cv.p.rect_stroke(Rect::from_two_pos(a, b), 0.0, Stroke::new(2.2 * cv.s, pal.c("accent")), StrokeKind::Inside);
            }
        }
    }
    for n in &s.nodes {
        if let Some((f, t)) = n.split {
            let (a, b) = if f == 0 { (pl.at(cv, t, n.bx[2]), pl.at(cv, t, n.bx[3])) } else { (pl.at(cv, n.bx[0], t), pl.at(cv, n.bx[1], t)) };
            cv.p.line_segment([a, b], Stroke::new(2.0 * cv.s, pal.c("text")));
        }
    }
    if let Some((f, _, t)) = &s.scan {
        let (a, b) = if *f == 0 { (pl.at(cv, *t, -LIM), pl.at(cv, *t, LIM)) } else { (pl.at(cv, -LIM, *t), pl.at(cv, LIM, *t)) };
        cv.p.line_segment([a, b], Stroke::new(2.0 * cv.s, pal.a("accent", 0.9)));
    }
    pl.points(cv, &s.x, &s.y, 4.6);
    // the tree
    cv.panel(680.0, 16.0, 500.0, 420.0, &i18n::ui(lang, "tree_panel"));
    let maxd = s.nodes.iter().map(|n| n.depth).max().unwrap_or(0) + 1;
    let mut pos = vec![Pos2::ZERO; s.nodes.len()];
    let mut order: Vec<Vec<usize>> = vec![vec![]; maxd];
    fn place(s: &lessons::TreeS, i: usize, lo: f32, hi: f32, pos: &mut Vec<Pos2>, maxd: usize) {
        let n = &s.nodes[i];
        let y = 70.0 + n.depth as f32 * (330.0 / maxd.max(1) as f32);
        pos[i] = Pos2::new((lo + hi) / 2.0, y);
        let kids: Vec<usize> = (0..s.nodes.len()).filter(|&c| s.nodes[c].parent == Some(i)).collect();
        if kids.len() == 2 {
            place(s, kids[0], lo, (lo + hi) / 2.0, pos, maxd);
            place(s, kids[1], (lo + hi) / 2.0, hi, pos, maxd);
        }
    }
    place(s, 0, 700.0, 1160.0, &mut pos, maxd);
    for (i, n) in s.nodes.iter().enumerate() {
        order[n.depth].push(i);
        if let Some(pa) = n.parent {
            cv.p.line_segment([cv.pt(pos[pa].x, pos[pa].y), cv.pt(pos[i].x, pos[i].y)], Stroke::new(1.4 * cv.s, pal.c("line2")));
        }
    }
    for (i, n) in s.nodes.iter().enumerate() {
        let c = cv.pt(pos[i].x, pos[i].y);
        let col = if n.leaf { class_col(pal, n.major) } else { pal.c("surface2") };
        let r = Rect::from_center_size(c, Vec2::new(64.0, 30.0) * cv.s);
        cv.p.rect(r, 8.0 * cv.s, col, Stroke::new(if Some(i) == s.cur { 2.4 } else { 1.0 } * cv.s,
                                                  if Some(i) == s.cur { pal.c("accent") } else { pal.c("line2") }), StrokeKind::Inside);
        let label = match n.split {
            Some((f, t)) => format!("x{}≤{t:.2}", if f == 0 { "₁" } else { "₂" }),
            None => n.counts.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("·"),
        };
        cv.p.text(c, Align2::CENTER_CENTER, label, cv.mono(9.5), if n.leaf { pal.c("bg") } else { pal.c("text") });
    }
    // the Gini scan
    cv.panel(680.0, 452.0, 500.0, 212.0, &i18n::ui(lang, "gini_scan"));
    if let Some((_, sc, t)) = &s.scan {
        if sc.len() > 1 {
            let lo = sc.iter().map(|v| v.1).fold(1.0, f64::min);
            let hi = sc.iter().map(|v| v.1).fold(0.0, f64::max).max(lo + 1e-6);
            let gp = Plot { x: 710.0, y: 490.0, w: 440.0, h: 150.0, x0: -LIM, x1: LIM, y0: lo - 0.02, y1: hi + 0.02 };
            gp.frame(cv);
            let xs: Vec<f64> = sc.iter().map(|v| v.0).collect();
            let ys: Vec<f64> = sc.iter().map(|v| v.1).collect();
            gp.curve(cv, &xs, &ys, pal.c("accent"), 2.0);
            let best = sc.iter().find(|v| (v.0 - t).abs() < 1e-12).map(|v| v.1).unwrap_or(lo);
            cv.p.circle_filled(gp.at(cv, *t, best), 5.0 * cv.s, pal.c("text"));
        }
    }
}

fn draw_kmeans(cv: &Cv, s: &lessons::KMeansS, _lang: &str) {
    let pal = cv.pal;
    cv.panel(140.0, 16.0, 920.0, 648.0, "");
    let pl = Plot { x: 290.0, y: 36.0, w: 620.0, h: 610.0, x0: 0.0, x1: 10.0, y0: 0.0, y1: 10.0 };
    pl.frame(cv);
    pl.ticks(cv, &[0.0, 5.0, 10.0], &[0.0, 5.0, 10.0]);
    if let Some(l) = &s.labels {
        for (q, &c) in s.x.iter().zip(l) {
            cv.p.line_segment([pl.at(cv, q[0], q[1]), pl.at(cv, s.c[c][0], s.c[c][1])], Stroke::new(0.8 * cv.s, {
                let k = pal.cat(c);
                Color32::from_rgba_unmultiplied(k.r(), k.g(), k.b(), 60)
            }));
        }
    }
    for (i, q) in s.x.iter().enumerate() {
        let col = s.labels.as_ref().map(|l| pal.cat(l[i])).unwrap_or(pal.c("muted"));
        cv.p.circle(pl.at(cv, q[0], q[1]), 5.0 * cv.s, col, Stroke::new(1.2 * cv.s, pal.c("bg")));
    }
    for j in 0..s.c.len() {
        let pts: Vec<Pos2> = s.trail.iter().filter_map(|t| t.get(j)).map(|c| pl.at(cv, c[0], c[1])).collect();
        if pts.len() > 1 {
            cv.p.add(Shape::line(pts, Stroke::new(1.5 * cv.s, pal.cat(j))));
        }
        let prev = if s.trail.len() > 1 { s.trail[s.trail.len() - 2].get(j).copied().unwrap_or(s.c[j]) } else { s.c[j] };
        let t = cv.t as f64;
        let c = pl.at(cv, prev[0] + (s.c[j][0] - prev[0]) * t, prev[1] + (s.c[j][1] - prev[1]) * t);
        cv.p.circle(c, 11.0 * cv.s, pal.cat(j), Stroke::new(3.0 * cv.s, pal.c("text")));
    }
}

fn draw_mlp(cv: &Cv, s: &lessons::MlpS, lang: &str) {
    let pal = cv.pal;
    // the network
    cv.panel(20.0, 16.0, 560.0, 420.0, &i18n::ui(lang, "network"));
    let h = s.w1.len();
    let inp = [cv.pt(90.0, 160.0), cv.pt(90.0, 300.0)];
    let hid: Vec<Pos2> = (0..h).map(|j| cv.pt(300.0, 70.0 + 320.0 * (j as f32 + 0.5) / h as f32)).collect();
    let out = cv.pt(510.0, 230.0);
    let wmax = s.w1.iter().flat_map(|w| w.iter()).chain(s.w2.iter()).fold(0.1f64, |a, b| a.max(b.abs()));
    for (j, hp) in hid.iter().enumerate() {
        for (i, ip) in inp.iter().enumerate() {
            let w = s.w1[j][i];
            let col = if w >= 0.0 { pal.c("pos") } else { pal.c("neg") };
            cv.p.line_segment([*ip, *hp], Stroke::new((0.6 + 4.0 * (w.abs() / wmax) as f32) * cv.s, col));
        }
        let w = s.w2[j];
        let col = if w >= 0.0 { pal.c("pos") } else { pal.c("neg") };
        cv.p.line_segment([*hp, out], Stroke::new((0.6 + 4.0 * (w.abs() / wmax) as f32) * cv.s, col));
    }
    for (i, ip) in inp.iter().enumerate() {
        cv.p.circle(*ip, 22.0 * cv.s, pal.c("surface2"), Stroke::new(1.6 * cv.s, pal.c("line2")));
        cv.p.text(*ip, Align2::CENTER_CENTER, format!("x{}", if i == 0 { "₁" } else { "₂" }), cv.mono(12.0), pal.c("text"));
    }
    for (j, hp) in hid.iter().enumerate() {
        cv.p.circle(*hp, 20.0 * cv.s, pal.c("surface2"), Stroke::new(1.6 * cv.s, pal.cat(j)));
        cv.p.text(*hp, Align2::CENTER_CENTER, format!("h{}", j + 1), cv.mono(11.0), pal.c("text"));
    }
    cv.p.circle(out, 24.0 * cv.s, pal.c("surface2"), Stroke::new(2.0 * cv.s, pal.c("accent")));
    cv.p.text(out, Align2::CENTER_CENTER, "ŷ", cv.mono(14.0), pal.c("text"));
    loss_chart(cv, 20.0, 452.0, 560.0, 212.0, &i18n::ui(lang, "loss_curve"), &s.losses, true);
    // the plane
    cv.panel(600.0, 16.0, 580.0, 648.0, &i18n::ui(lang, "region"));
    let pl = Plot { x: 630.0, y: 56.0, w: 530.0, h: 530.0, x0: -LIM, x1: LIM, y0: -LIM, y1: LIM };
    pl.frame(cv);
    pl.heat(cv, &s.grid, GRID);
    if s.lines {
        for (j, w) in s.w1.iter().enumerate() {
            if w[1].abs() > 1e-9 {
                let f = |x: f64| -(w[0] * x + s.b1[j]) / w[1];
                pl.curve(cv, &[-LIM, LIM], &[f(-LIM), f(LIM)], pal.cat(j), 1.4);
            }
        }
    }
    pl.points(cv, &s.x, &s.y, 4.2);
    if let Some(i) = s.sample {
        cv.p.circle_stroke(pl.at(cv, s.x[i][0], s.x[i][1]), 11.0 * cv.s, Stroke::new(2.4 * cv.s, pal.c("accent")));
    }
    cv.mtext(1150.0, 620.0, &format!("✓ {:.0}%", s.acc * 100.0), 15.0, pal.c("good"), Align2::RIGHT_CENTER);
}

fn draw_tokens(cv: &Cv, s: &lessons::TokensS, lang: &str) {
    let pal = cv.pal;
    cv.panel(20.0, 16.0, 760.0, 648.0, &i18n::ui(lang, "words"));
    let mut y = 56.0;
    for (wi, (w, c)) in s.words.iter().enumerate() {
        if y > 640.0 {
            break;
        }
        cv.mtext(40.0, y + 14.0, &format!("{c}×"), 11.0, pal.c("faint"), Align2::LEFT_CENTER);
        let mut x = 80.0;
        let toks = s.split.get(wi).cloned().unwrap_or_default();
        let _ = w;
        for t in &toks {
            let wpx = 14.0 + 12.5 * t.chars().count() as f32;
            let merged = s.best.as_ref().map(|(a, b)| *t == format!("{a}{b}")).unwrap_or(false);
            let fill = if merged { pal.c("accent") } else if t.chars().count() > 1 { pal.a("accent", 0.28) } else { pal.c("surface2") };
            let r = cv.rect(x, y, wpx, 28.0);
            cv.p.rect(r, 7.0 * cv.s, fill, Stroke::new(1.0_f32, pal.c("line2")), StrokeKind::Inside);
            cv.p.text(r.center(), Align2::CENTER_CENTER, t, cv.mono(13.0), if merged { pal.c("accent_text") } else { pal.c("text") });
            x += wpx + 5.0;
        }
        y += 38.0;
    }
    cv.panel(800.0, 16.0, 380.0, 300.0, &format!("{} · {}", i18n::ui(lang, "pairs"), s.pairs.len()));
    let maxc = s.pairs.iter().map(|p| p.2).max().unwrap_or(1).max(1);
    for (i, (a, b, c)) in s.pairs.iter().take(7).enumerate() {
        let y = 56.0 + i as f32 * 34.0;
        let best = s.best.as_ref().map(|(x, z)| x == a && z == b).unwrap_or(false);
        cv.mtext(816.0, y + 12.0, &format!("{a} {b}"), 12.0, pal.c("text"), Align2::LEFT_CENTER);
        let w = 180.0 * *c as f32 / maxc as f32 * cv.t;
        cv.p.rect_filled(cv.rect(940.0, y + 2.0, w, 20.0), 5.0 * cv.s, if best { pal.c("accent") } else { pal.c("line2") });
        cv.mtext(1160.0, y + 12.0, &c.to_string(), 12.0, pal.c("muted"), Align2::RIGHT_CENTER);
    }
    cv.panel(800.0, 332.0, 380.0, 332.0, &format!("{} · {}", i18n::ui(lang, "vocab"), s.vocab.len()));
    let mut x = 816.0;
    let mut y = 370.0;
    for (i, t) in s.vocab.iter().enumerate() {
        let wpx = 12.0 + 10.0 * t.chars().count() as f32 + 22.0;
        if x + wpx > 1170.0 {
            x = 816.0;
            y += 30.0;
        }
        if y > 650.0 {
            break;
        }
        let r = cv.rect(x, y - 11.0, wpx, 24.0);
        let new = i + 1 == s.vocab.len() && s.best.is_some();
        cv.p.rect(r, 6.0 * cv.s, if new { pal.a("accent", 0.35) } else { pal.c("surface2") }, Stroke::new(1.0_f32, pal.c("line")), StrokeKind::Inside);
        cv.mtext(x + 6.0, y + 1.0, &i.to_string(), 8.5, pal.c("faint"), Align2::LEFT_CENTER);
        cv.mtext(x + wpx - 6.0, y + 1.0, t, 11.0, pal.c("text"), Align2::RIGHT_CENTER);
        x += wpx + 5.0;
    }
    if let Some(ids) = &s.ids {
        let line = ids.iter().take(24).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
        cv.mtext(40.0, 650.0, &format!("ids = [{line}{}]", if ids.len() > 24 { " …" } else { "" }), 11.0, pal.c("accent"), Align2::LEFT_CENTER);
    }
}
