//! mindz for Rust: the lessons of the Python desktop app, recorded step by step, a command line
//! that prints every step in ten languages and (feature "gui") a native desktop window.
//! Linear regression and BPE use the same tiny random generator (mulberry32) as Python, so their
//! numbers match the Python package exactly (tests/golden.json).

pub mod i18n;
pub mod lessons;
#[cfg(feature = "gui")]
pub mod gui;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const TOPICS: [&str; 17] = ["linreg", "logreg", "overfit", "knn", "tree", "kmeans", "mlp", "conv", "tokens", "embed",
                                "attention", "block", "learnattn", "sampling", "beam", "qlearn", "diffusion"];
pub use lessons::PORTED;

// ------------------------------------------------------------------ random numbers
pub struct Rng {
    state: u32,
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng { state: seed }
    }

    pub fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_add(0x6D2B_79F5);
        let mut t = self.state;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        t ^ (t >> 14)
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next_u32() as f64 / 4294967296.0)
    }

    /// Normal numbers by Box–Muller (the lessons other than linear regression and BPE).
    pub fn normal(&mut self, mean: f64, sd: f64) -> f64 {
        let u1 = (self.next_u32() as f64 + 1.0) / 4294967297.0;
        let u2 = self.next_u32() as f64 / 4294967296.0;
        mean + sd * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

// ------------------------------------------------------------------ linear regression
pub const TRUE_W: f64 = 0.8;
pub const TRUE_B: f64 = 1.0;
pub const START_W: f64 = -0.6;
pub const START_B: f64 = 3.6;

pub fn linreg_data(seed: u32, noise: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng::new(seed);
    let mut pts: Vec<(f64, f64)> = (0..n)
        .map(|_| {
            let x = r.uniform(-2.0, 4.0);
            let y = TRUE_W * x + TRUE_B + r.uniform(-noise, noise);
            (x, y)
        })
        .collect();
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (pts.iter().map(|p| p.0).collect(), pts.iter().map(|p| p.1).collect())
}

#[derive(Debug, Clone)]
pub struct Step {
    pub k: usize,
    pub loss: f64,
    pub dw: f64,
    pub db: f64,
    pub w: f64,
    pub b: f64,
}

pub struct LinReg {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub steps: Vec<Step>,
    pub diverged: bool,
}

pub fn linreg(lr: f64, steps: usize, noise: f64, seed: u32) -> LinReg {
    let (x, y) = linreg_data(seed, noise, 18);
    let n = x.len() as f64;
    let (mut w, mut b) = (START_W, START_B);
    let mut out = Vec::new();
    let mut diverged = false;
    for k in 1..=steps {
        let (mut loss, mut dw, mut db) = (0.0, 0.0, 0.0);
        for i in 0..x.len() {
            let e = w * x[i] + b - y[i];
            loss += e * e;
            dw += e * x[i];
            db += e;
        }
        loss /= n;
        dw = 2.0 * dw / n;
        db = 2.0 * db / n;
        w -= lr * dw;
        b -= lr * db;
        out.push(Step { k, loss, dw, db, w, b });
        if !(w.abs() < 1e3 && b.abs() < 1e3 && loss.is_finite() && loss < 1e6) {
            diverged = true;
            break;
        }
    }
    LinReg { x, y, steps: out, diverged }
}

// ------------------------------------------------------------------ BPE tokenizer
pub const WORD_MARK: &str = "▁";
pub const DEFAULT_TEXT_TR: &str = "evler evlerde evde ev kitaplar kitaplarda kitap okullar okullarda okul";
pub const DEFAULT_TEXT_EN: &str = "low lower lowest new newer newest wide wider widest slow slower slowest";
const PUNCT: &str = ".,;:!?\"'()[]{}…“”‘’«»„،؛؟。，、！？";

/// The BPE lesson's default text in a language (the same as in Python).
pub fn default_text(lang: &str) -> &'static str {
    match lang {
        "tr" => "evler evlerde evde ev kitaplar kitaplarda kitap okullar okullarda okul",
        "az" => "evlər evlərdə evdə ev kitablar kitablarda kitab məktəblər məktəblərdə məktəb",
        "de" => "spielen spielte spielt gespielt lernen lernte lernt gelernt machen machte macht gemacht",
        "fr" => "manger mangeons mangez mangent parler parlons parlez parlent chanter chantons chantez chantent",
        "es" => "hablar hablamos hablaban comer comemos comían vivir vivimos vivían cantar cantamos cantaban",
        "ru" => "читать читаю читаешь читает писать пишу пишешь пишет играть играю играешь играет",
        "ar" => "كتب كاتب مكتوب كتاب مكتبة كتابة درس دارس مدرسة دروس علم عالم معلم",
        "fa" => "کتاب کتاب‌ها کتابخانه دانش دانشجو دانشگاه کار کارگر کارخانه خانه خانه‌ها",
        "zh" => "人工 智能 人工 神经 网络 机器 学习 深度 学习 学习 机器 学生",
        _ => DEFAULT_TEXT_EN,
    }
}

pub fn lower(text: &str, lang: &str) -> String {
    let t = if lang == "tr" || lang == "az" { text.replace('İ', "i").replace('I', "ı") } else { text.to_string() };
    t.to_lowercase().replace("i\u{0307}", "i")
}

pub fn split_words(text: &str, lang: &str) -> Vec<String> {
    let cleaned: String = lower(text, lang).chars().map(|c| if PUNCT.contains(c) { ' ' } else { c }).collect();
    cleaned.split_whitespace().map(String::from).collect()
}

pub struct Bpe {
    pub words: Vec<String>,
    pub merges: Vec<(String, String, usize)>,
    pub split: Vec<Vec<String>>,
    pub vocab: Vec<String>,
    pub tokens: Vec<String>,
    pub ids: Vec<usize>,
}

pub fn bpe(text: &str, merges: usize, lang: &str) -> Bpe {
    let words = split_words(text, lang);
    let mut order: Vec<String> = Vec::new();
    let mut count: Vec<usize> = Vec::new();
    for w in &words {
        match order.iter().position(|o| o == w) {
            Some(i) => count[i] += 1,
            None => {
                order.push(w.clone());
                count.push(1);
            }
        }
    }
    let mut split: Vec<Vec<String>> = order
        .iter()
        .map(|w| std::iter::once(WORD_MARK.to_string()).chain(w.chars().map(|c| c.to_string())).collect())
        .collect();
    let mut vocab: Vec<String> = Vec::new();
    for s in &split {
        for t in s {
            if !vocab.contains(t) {
                vocab.push(t.clone());
            }
        }
    }
    let mut history = Vec::new();
    for _ in 0..merges {
        let mut pc: Vec<((String, String), usize)> = Vec::new();
        for (wi, toks) in split.iter().enumerate() {
            for pair in toks.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                match pc.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, c)) => *c += count[wi],
                    None => pc.push((key, count[wi])),
                }
            }
        }
        if pc.is_empty() {
            break;
        }
        let mut best = 0;
        for (i, (_, c)) in pc.iter().enumerate() {
            if *c > pc[best].1 {
                best = i;
            }
        }
        let ((a, b), bc) = pc[best].clone();
        if bc < 2 {
            break;
        }
        let new = format!("{a}{b}");
        for toks in split.iter_mut() {
            let mut out = Vec::new();
            let mut i = 0;
            while i < toks.len() {
                if i + 1 < toks.len() && toks[i] == a && toks[i + 1] == b {
                    out.push(new.clone());
                    i += 2;
                } else {
                    out.push(toks[i].clone());
                    i += 1;
                }
            }
            *toks = out;
        }
        if !vocab.contains(&new) {
            vocab.push(new.clone());
        }
        history.push((a, b, bc));
    }
    let mut tokens = Vec::new();
    for w in &words {
        let i = order.iter().position(|o| o == w).unwrap();
        tokens.extend(split[i].iter().cloned());
    }
    let ids = tokens.iter().map(|t| vocab.iter().position(|v| v == t).unwrap()).collect();
    Bpe { words: order, merges: history, split, vocab, tokens, ids }
}

/// One merge of BPE: the pair, its count, all pair counts before it, and the words and vocabulary after it.
pub struct MergeStep {
    pub a: String,
    pub b: String,
    pub count: usize,
    pub pairs: Vec<(String, String, usize)>,
    pub split: Vec<Vec<String>>,
    pub vocab: Vec<String>,
}

pub struct BpeSteps {
    pub words: Vec<(String, usize)>,
    pub first: Vec<Vec<String>>,
    pub base_vocab: Vec<String>,
    pub merges: Vec<MergeStep>,
}

/// BPE recorded merge by merge (the same rules as `bpe`).
pub fn bpe_steps(text: &str, merges: usize, lang: &str) -> BpeSteps {
    let mut words: Vec<(String, usize)> = Vec::new();
    for w in split_words(text, lang) {
        match words.iter_mut().find(|(o, _)| *o == w) {
            Some((_, c)) => *c += 1,
            None => words.push((w, 1)),
        }
    }
    let first: Vec<Vec<String>> = words
        .iter()
        .map(|(w, _)| std::iter::once(WORD_MARK.to_string()).chain(w.chars().map(|c| c.to_string())).collect())
        .collect();
    let mut vocab: Vec<String> = Vec::new();
    for s in &first {
        for t in s {
            if !vocab.contains(t) {
                vocab.push(t.clone());
            }
        }
    }
    let base_vocab = vocab.clone();
    let mut split = first.clone();
    let mut out = Vec::new();
    for _ in 0..merges {
        let mut pc: Vec<(String, String, usize)> = Vec::new();
        for (wi, toks) in split.iter().enumerate() {
            for pair in toks.windows(2) {
                match pc.iter_mut().find(|(a, b, _)| *a == pair[0] && *b == pair[1]) {
                    Some((_, _, c)) => *c += words[wi].1,
                    None => pc.push((pair[0].clone(), pair[1].clone(), words[wi].1)),
                }
            }
        }
        if pc.is_empty() {
            break;
        }
        let mut best = 0;
        for (i, p) in pc.iter().enumerate() {
            if p.2 > pc[best].2 {
                best = i;
            }
        }
        let (a, b, bc) = pc[best].clone();
        if bc < 2 {
            break;
        }
        let new = format!("{a}{b}");
        for toks in split.iter_mut() {
            let mut o = Vec::new();
            let mut i = 0;
            while i < toks.len() {
                if i + 1 < toks.len() && toks[i] == a && toks[i + 1] == b {
                    o.push(new.clone());
                    i += 2;
                } else {
                    o.push(toks[i].clone());
                    i += 1;
                }
            }
            *toks = o;
        }
        if !vocab.contains(&new) {
            vocab.push(new);
        }
        out.push(MergeStep { a, b, count: bc, pairs: pc, split: split.clone(), vocab: vocab.clone() });
    }
    BpeSteps { words, first, base_vocab, merges: out }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN: &str = include_str!("../tests/golden.json");

    fn golden() -> serde_json_lite::Value {
        serde_json_lite::parse(GOLDEN)
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} != {b}");
    }

    #[test]
    fn random_numbers_match_python() {
        let g = golden();
        let mut r = Rng::new(42);
        for v in g.get("rng42").arr() {
            assert_eq!(r.next_u32() as f64, v.num());
        }
    }

    #[test]
    fn linreg_matches_python() {
        let g = golden();
        for c in g.get("linreg").arr() {
            let p = c.get("params");
            let r = linreg(p.get("lr").num(), p.get("steps").num() as usize, p.get("noise").num(),
                           p.get("seed").num() as u32);
            for (i, v) in c.get("x").arr().iter().enumerate() {
                close(r.x[i], v.num());
            }
            let steps = c.get("steps").arr();
            assert_eq!(r.steps.len(), steps.len());
            for (s, gs) in r.steps.iter().zip(steps.iter()) {
                close(s.loss, gs.get("loss").num());
                close(s.w, gs.get("w").num());
                close(s.b, gs.get("b").num());
            }
        }
    }

    #[test]
    fn bpe_matches_python() {
        let g = golden();
        for c in g.get("tokens").arr() {
            let p = c.get("params");
            let r = bpe(p.get("text").str(), p.get("merges").num() as usize, p.get("lang").str());
            let words: Vec<String> = c.get("words").arr().iter().map(|v| v.str().to_string()).collect();
            assert_eq!(r.words, words);
            let merges: Vec<(String, String, usize)> = c
                .get("merges")
                .arr()
                .iter()
                .map(|m| {
                    let m = m.arr();
                    (m[0].str().to_string(), m[1].str().to_string(), m[2].num() as usize)
                })
                .collect();
            assert_eq!(r.merges, merges);
            let vocab: Vec<String> = c.get("vocab").arr().iter().map(|v| v.str().to_string()).collect();
            assert_eq!(r.vocab, vocab);
        }
    }

    /// A very small JSON reader, just enough for golden.json (the crate has no dependencies).
    mod serde_json_lite {
        #[derive(Debug, Clone)]
        pub enum Value {
            Null,
            Bool(bool),
            Num(f64),
            Str(String),
            Arr(Vec<Value>),
            Obj(Vec<(String, Value)>),
        }

        impl Value {
            pub fn get(&self, k: &str) -> &Value {
                match self {
                    Value::Obj(v) => &v.iter().find(|(key, _)| key == k).unwrap().1,
                    _ => panic!("not an object"),
                }
            }
            pub fn arr(&self) -> &Vec<Value> {
                match self {
                    Value::Arr(v) => v,
                    _ => panic!("not an array"),
                }
            }
            pub fn num(&self) -> f64 {
                match self {
                    Value::Num(n) => *n,
                    _ => panic!("not a number"),
                }
            }
            pub fn str(&self) -> &str {
                match self {
                    Value::Str(s) => s,
                    _ => panic!("not a string"),
                }
            }
        }

        pub fn parse(s: &str) -> Value {
            let c: Vec<char> = s.chars().collect();
            let mut i = 0;
            value(&c, &mut i)
        }

        fn ws(c: &[char], i: &mut usize) {
            while *i < c.len() && c[*i].is_whitespace() {
                *i += 1;
            }
        }

        fn value(c: &[char], i: &mut usize) -> Value {
            ws(c, i);
            match c[*i] {
                '{' => {
                    *i += 1;
                    let mut out = Vec::new();
                    loop {
                        ws(c, i);
                        if c[*i] == '}' {
                            *i += 1;
                            break;
                        }
                        let k = match value(c, i) {
                            Value::Str(s) => s,
                            _ => panic!("key"),
                        };
                        ws(c, i);
                        *i += 1; // :
                        let v = value(c, i);
                        out.push((k, v));
                        ws(c, i);
                        if c[*i] == ',' {
                            *i += 1;
                        }
                    }
                    Value::Obj(out)
                }
                '[' => {
                    *i += 1;
                    let mut out = Vec::new();
                    loop {
                        ws(c, i);
                        if c[*i] == ']' {
                            *i += 1;
                            break;
                        }
                        out.push(value(c, i));
                        ws(c, i);
                        if c[*i] == ',' {
                            *i += 1;
                        }
                    }
                    Value::Arr(out)
                }
                '"' => {
                    *i += 1;
                    let mut s = String::new();
                    while c[*i] != '"' {
                        if c[*i] == '\\' {
                            *i += 1;
                            match c[*i] {
                                'n' => s.push('\n'),
                                't' => s.push('\t'),
                                'u' => {
                                    let hex: String = c[*i + 1..*i + 5].iter().collect();
                                    s.push(char::from_u32(u32::from_str_radix(&hex, 16).unwrap()).unwrap());
                                    *i += 4;
                                }
                                other => s.push(other),
                            }
                        } else {
                            s.push(c[*i]);
                        }
                        *i += 1;
                    }
                    *i += 1;
                    Value::Str(s)
                }
                't' => {
                    *i += 4;
                    Value::Bool(true)
                }
                'f' => {
                    *i += 5;
                    Value::Bool(false)
                }
                'n' => {
                    *i += 4;
                    Value::Null
                }
                _ => {
                    let start = *i;
                    while *i < c.len() && "+-0123456789.eE".contains(c[*i]) {
                        *i += 1;
                    }
                    Value::Num(c[start..*i].iter().collect::<String>().parse().unwrap())
                }
            }
        }
    }
}
