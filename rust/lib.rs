//! mindz for Rust: the same gradient-descent and BPE runs as the Python desktop app,
//! recorded step by step. The data come from the same tiny random generator (mulberry32),
//! so every number matches the Python package.

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const TOPICS: [&str; 6] = ["linreg", "kmeans", "mlp", "tokens", "attention", "sampling"];
pub const PORTED: [&str; 2] = ["linreg", "tokens"];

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
const PUNCT: &str = ".,;:!?\"'()[]{}…“”‘’";

pub fn lower(text: &str, lang: &str) -> String {
    let t = if lang == "tr" { text.replace('İ', "i").replace('I', "ı") } else { text.to_string() };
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
