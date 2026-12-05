//! Texts in ten languages, exported from the Python package by tools/export_i18n.py
//! (interface, step narration, concepts, lessons, parameters and colour themes).
use std::sync::OnceLock;

use serde_json::Value;

static RAW: &str = include_str!("i18n.json");
static DATA: OnceLock<Value> = OnceLock::new();

pub fn data() -> &'static Value {
    DATA.get_or_init(|| serde_json::from_str(RAW).expect("i18n.json"))
}

pub fn langs() -> Vec<String> {
    data()["langs"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect()
}

fn lang_data(lang: &str) -> &'static Value {
    let d = &data()["data"];
    if d.get(lang).is_some() { &d[lang] } else { &d["en"] }
}

pub fn lang_name(lang: &str) -> String {
    lang_data(lang)["name"].as_str().unwrap_or(lang).to_string()
}

pub fn ui(lang: &str, key: &str) -> String {
    let s = lang_data(lang)["ui"][key].as_str().or_else(|| data()["data"]["en"]["ui"][key].as_str()).unwrap_or(key);
    // the Qt menus mark their shortcut letter with "&"; egui has no such marks
    if s.contains('&') { s.replace("&&", "\u{0}").replace('&', "").replace('\u{0}', "&") } else { s.to_string() }
}

/// An interface text with {placeholders} filled.
pub fn uif(lang: &str, key: &str, args: &[(&str, String)]) -> String {
    crate::lessons::fill(&ui(lang, key), args)
}

/// Title and body of a step's narration (HTML tags removed).
pub fn phase(lang: &str, key: &str, extra: &[(&str, String)]) -> (String, String) {
    let v = &lang_data(lang)["phases"][key];
    let v = if v.is_array() { v } else { &data()["data"]["en"]["phases"][key] };
    let t = v[0].as_str().unwrap_or(key);
    let b = v[1].as_str().unwrap_or("");
    (strip(&crate::lessons::fill(t, extra)), strip(&crate::lessons::fill(b, extra)))
}

pub struct Concept {
    pub title: String,
    pub simple: String,
    pub detail: String,
    pub math: String,
}

pub fn concept(lang: &str, key: &str) -> Option<Concept> {
    let v = &lang_data(lang)["concepts"][key];
    if !v.is_object() {
        return None;
    }
    let f = |k: &str| strip(v[k].as_str().unwrap_or(""));
    Some(Concept { title: f("title"), simple: f("simple"), detail: f("detail"), math: f("math") })
}

pub struct Lesson {
    pub steps: Vec<(String, String, String)>,
    pub q: String,
    pub options: Vec<String>,
    pub answer: usize,
}

pub fn lesson(lang: &str, topic: &str) -> Option<Lesson> {
    let v = &lang_data(lang)["lessons"][topic];
    if !v.is_object() {
        return None;
    }
    let steps = v["steps"].as_array()?.iter()
        .map(|s| (strip(s[0].as_str().unwrap_or("")), strip(s[1].as_str().unwrap_or("")), s[2].as_str().unwrap_or("").to_string()))
        .collect();
    let options = v["options"].as_array()?.iter().map(|o| strip(o.as_str().unwrap_or(""))).collect();
    Some(Lesson { steps, q: strip(v["q"].as_str().unwrap_or("")), options, answer: v["answer"].as_u64().unwrap_or(0) as usize })
}

/// Chapters and their topics, in order.
pub fn chapters() -> Vec<(String, Vec<String>)> {
    data()["chapters"].as_array().unwrap().iter()
        .map(|c| (c[0].as_str().unwrap().to_string(),
                  c[1].as_array().unwrap().iter().map(|t| t.as_str().unwrap().to_string()).collect()))
        .collect()
}

/// Parameters of a topic: (name, kind, spec, default) exactly as in Python's PARAMS.
pub fn params(topic: &str) -> Vec<(String, String, Value, Value)> {
    let mut out = vec![];
    if let Some(m) = data()["params"][topic].as_object() {
        for (k, v) in m {
            out.push((k.clone(), v[0].as_str().unwrap_or("").to_string(), v[1].clone(), v[2].clone()));
        }
    }
    out
}

pub fn theme_order() -> Vec<String> {
    data()["theme_order"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect()
}

pub fn theme_color(theme: &str, key: &str) -> [u8; 3] {
    let h = data()["themes"][theme][key].as_str().or_else(|| data()["themes"]["mint"][key].as_str()).unwrap_or("#888888");
    let p = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap_or(128);
    [p(1), p(3), p(5)]
}

/// Remove HTML tags and the few entities the texts use.
pub fn strip(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut tag = false;
    for c in s.chars() {
        match c {
            '<' => tag = true,
            '>' if tag => tag = false,
            _ if !tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&nbsp;", " ")
}
