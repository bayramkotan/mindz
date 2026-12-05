//! The lessons of the Rust version, recorded step by step like the Python app: every frame has the
//! narration key and values (texts come from i18n.json), the formula line, the concept to explain and
//! a scene with everything the window draws. Data come from mulberry32 (Rng), so a run is the same on
//! every computer; the algorithms are the Python ones.
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::{bpe_steps, split_words, Rng, START_B, START_W};

pub const PORTED: [&str; 8] = ["linreg", "logreg", "overfit", "knn", "tree", "kmeans", "mlp", "tokens"];

pub type P2 = [f64; 2];

#[derive(Clone)]
pub struct Frame {
    pub phase: &'static str,
    pub formula: String,
    pub concept: &'static str,
    pub extra: Vec<(&'static str, String)>,
    pub scene: Scene,
}

pub struct Run {
    pub topic: String,
    pub frames: Vec<Frame>,
}

#[derive(Clone)]
pub enum Scene {
    LinReg(LinRegS),
    LogReg(LogRegS),
    Overfit(OverfitS),
    Knn(KnnS),
    Tree(TreeS),
    KMeans(KMeansS),
    Mlp(MlpS),
    Tokens(TokensS),
}

/// Parameters of a run: numbers and texts by name (missing ones take the lesson default).
#[derive(Clone, Default)]
pub struct Params(pub BTreeMap<String, String>);

impl Params {
    pub fn f(&self, k: &str, d: f64) -> f64 {
        self.0.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    pub fn u(&self, k: &str, d: usize) -> usize {
        self.0.get(k).and_then(|v| v.parse::<f64>().ok()).map(|v| v.max(0.0) as usize).unwrap_or(d)
    }
    pub fn s<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self.0.get(k).map(String::as_str).filter(|s| !s.is_empty()).unwrap_or(d)
    }
    pub fn set(&mut self, k: &str, v: impl ToString) {
        self.0.insert(k.to_string(), v.to_string());
    }
}

/// Python's round(x, d) printed like str(): no trailing zeros.
pub fn r(x: f64, d: usize) -> String {
    let s = format!("{:.*}", d, x);
    let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
    if s == "-0" { "0".into() } else { s }
}

fn g(x: f64) -> String {
    r(x, 6)
}

struct Rec {
    frames: Vec<Frame>,
}

impl Rec {
    fn add(&mut self, phase: &'static str, formula: String, concept: &'static str, extra: Vec<(&'static str, String)>,
           scene: Scene) {
        self.frames.push(Frame { phase, formula, concept, extra, scene });
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn bce(p: &[f64], y: &[u8]) -> f64 {
    let eps = 1e-9;
    -p.iter().zip(y).map(|(&p, &y)| if y == 1 { (p + eps).ln() } else { (1.0 - p + eps).ln() }).sum::<f64>()
        / p.len() as f64
}

fn dist(a: P2, b: P2) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn fmt_vec(v: &[f64], d: usize) -> String {
    format!("[{}]", v.iter().map(|x| format!("{:.*}", d, x)).collect::<Vec<_>>().join(", "))
}

pub const LIM: f64 = 1.25;

fn grid_fn(n: usize, lim: f64, mut f: impl FnMut(P2) -> f64) -> Rc<Vec<f32>> {
    let mut out = Vec::with_capacity(n * n);
    for r in 0..n {
        let yv = lim - 2.0 * lim * r as f64 / (n - 1) as f64;
        for c in 0..n {
            let xv = -lim + 2.0 * lim * c as f64 / (n - 1) as f64;
            out.push(f([xv, yv]) as f32);
        }
    }
    Rc::new(out)
}

pub fn build(topic: &str, lang: &str, p: &Params) -> Option<Run> {
    let frames = match topic {
        "linreg" => linreg(p),
        "logreg" => logreg(p),
        "overfit" => overfit(p),
        "knn" => knn(p),
        "tree" => tree(p),
        "kmeans" => kmeans(p),
        "mlp" => mlp(p),
        "tokens" => tokens(p, lang),
        _ => return None,
    };
    Some(Run { topic: topic.to_string(), frames })
}

// ================================================================== datasets (mulberry32)
pub fn two_class(name: &str, seed: u32, n: usize) -> (Vec<P2>, Vec<u8>) {
    let mut rng = Rng::new(seed.wrapping_mul(2654435761).wrapping_add(17));
    let mut x = Vec::new();
    let mut y = Vec::new();
    match name {
        "moons" => {
            for c in 0..2u8 {
                for _ in 0..n {
                    let t = rng.uniform(0.0, std::f64::consts::PI);
                    let (a, b) = if c == 0 { (t.cos(), t.sin()) } else { (1.0 - t.cos(), 0.5 - t.sin()) };
                    let p = [(a + rng.normal(0.0, 0.12) - 0.5) * 0.72, (b + rng.normal(0.0, 0.12) - 0.25) * 1.15];
                    x.push(p);
                    y.push(c);
                }
            }
        }
        "xor" => {
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    for _ in 0..n / 2 {
                        x.push([rng.normal(0.5 * sx, 0.2), rng.normal(0.5 * sy, 0.2)]);
                        y.push(if sx * sy > 0.0 { 1 } else { 0 });
                    }
                }
            }
        }
        "circle" => {
            for _ in 0..n {
                let rr = rng.uniform(0.0, 1.0).sqrt() * 0.42;
                let t = rng.uniform(0.0, std::f64::consts::TAU);
                x.push([rr * t.cos(), rr * t.sin()]);
                y.push(1);
            }
            for _ in 0..n {
                let rr = rng.uniform(0.66, 0.98);
                let t = rng.uniform(0.0, std::f64::consts::TAU);
                x.push([rr * t.cos(), rr * t.sin()]);
                y.push(0);
            }
        }
        "spiral" => {
            for c in 0..2u8 {
                for k in 0..n {
                    let rr = 0.12 + 0.88 * k as f64 / (n - 1) as f64;
                    let t = 1.75 * std::f64::consts::PI * k as f64 / (n - 1) as f64;
                    let s = if c == 0 { 1.0 } else { -1.0 };
                    x.push([s * rr * t.cos() + rng.normal(0.0, 0.03), s * rr * t.sin() + rng.normal(0.0, 0.03)]);
                    y.push(c);
                }
            }
        }
        "logreg" => {
            for (c, m) in [(0u8, [-0.45, -0.35]), (1u8, [0.45, 0.4])] {
                for _ in 0..n {
                    x.push([rng.normal(m[0], 0.28).clamp(-1.15, 1.15), rng.normal(m[1], 0.28).clamp(-1.15, 1.15)]);
                    y.push(c);
                }
            }
        }
        _ => {
            let cs = [[-0.55, 0.45], [0.55, 0.5], [0.0, -0.55]];
            for (c, m) in cs.iter().enumerate() {
                for _ in 0..n * 2 / 3 {
                    x.push([rng.normal(m[0], 0.26), rng.normal(m[1], 0.26)]);
                    y.push(c as u8);
                }
            }
        }
    }
    for p in x.iter_mut() {
        p[0] = p[0].clamp(-1.2, 1.2);
        p[1] = p[1].clamp(-1.2, 1.2);
    }
    (x, y)
}

// ================================================================== linear regression
#[derive(Clone)]
pub struct LinRegS {
    pub x: Rc<Vec<f64>>,
    pub y: Rc<Vec<f64>>,
    pub w: f64,
    pub b: f64,
    pub path: Vec<(f64, f64)>,
    pub losses: Vec<f64>,
    pub show_err: bool,
    pub grad: Option<(f64, f64)>,
    pub opt: (f64, f64),
    pub show_opt: bool,
}

fn linreg(p: &Params) -> Vec<Frame> {
    let lr = p.f("lr", 0.08);
    let steps = p.u("steps", 40);
    let (x, y) = crate::linreg_data(p.u("seed", 3) as u32, p.f("noise", 0.8), 18);
    let n = x.len() as f64;
    // least squares for the comparison at the end
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let sxy: f64 = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx).powi(2)).sum();
    let wo = sxy / sxx;
    let bo = my - wo * mx;
    let (x, y) = (Rc::new(x), Rc::new(y));
    let mut rec = Rec { frames: vec![] };
    let (mut w, mut b) = (START_W, START_B);
    let mut s = LinRegS { x: x.clone(), y: y.clone(), w, b, path: vec![(w, b)], losses: vec![], show_err: false,
                          grad: None, opt: (wo, bo), show_opt: false };
    let (xmin, xmax) = x.iter().fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    rec.add("lr_data", format!("n = {}   ({} ≤ x ≤ {})", x.len(), r(xmin, 2), r(xmax, 2)), "dataset",
            vec![("n", x.len().to_string())], Scene::LinReg(s.clone()));
    rec.add("lr_init", format!("ŷ = w·x + b = {}·x + {}", r(w, 2), r(b, 2)), "model_line",
            vec![("w", r(w, 2)), ("b", r(b, 2))], Scene::LinReg(s.clone()));
    let mut diverged = false;
    let mut loss = 0.0;
    for k in 1..=steps {
        let e: Vec<f64> = x.iter().zip(y.iter()).map(|(a, t)| w * a + b - t).collect();
        loss = e.iter().map(|v| v * v).sum::<f64>() / n;
        let dw = 2.0 * e.iter().zip(x.iter()).map(|(e, a)| e * a).sum::<f64>() / n;
        let db = 2.0 * e.iter().sum::<f64>() / n;
        s.losses.push(loss);
        if k == 1 {
            rec.add("lr_predict", format!("ŷ₁ = {}·({}) + {} = {}   …", r(w, 2), r(x[0], 2), r(b, 2), r(w * x[0] + b, 3)),
                    "prediction", vec![("k", "1".into())], Scene::LinReg(LinRegS { losses: vec![], ..s.clone() }));
            s.show_err = true;
            rec.add("lr_error", format!("e = ŷ − y = {}", fmt_vec(&e[..e.len().min(5)], 2)), "residual",
                    vec![("k", "1".into())], Scene::LinReg(LinRegS { losses: vec![], ..s.clone() }));
            rec.add("lr_loss", format!("L = (1/n)·Σ e² = {}", r(loss, 4)), "mse", vec![("loss", r(loss, 4))],
                    Scene::LinReg(s.clone()));
            s.grad = Some((dw, db));
            rec.add("lr_grad", format!("∂L/∂w = (2/n)·Σ e·x = {}\n∂L/∂b = (2/n)·Σ e = {}", r(dw, 4), r(db, 4)),
                    "gradient", vec![("dw", r(dw, 4)), ("db", r(db, 4))], Scene::LinReg(s.clone()));
        }
        let (w0, b0) = (w, b);
        w -= lr * dw;
        b -= lr * db;
        s.w = w;
        s.b = b;
        s.path.push((w, b));
        if !(w.abs() < 1e3 && b.abs() < 1e3 && loss.is_finite() && loss < 1e6) {
            diverged = true;
        }
        if k == 1 {
            rec.add("lr_update", format!("w ← w − η·∂L/∂w = {} − {}·({}) = {}\nb ← b − η·∂L/∂b = {} − {}·({}) = {}",
                                         r(w0, 3), g(lr), r(dw, 3), r(w, 3), r(b0, 3), g(lr), r(db, 3), r(b, 3)),
                    "update", vec![("lr", g(lr)), ("w", r(w, 3)), ("b", r(b, 3))], Scene::LinReg(s.clone()));
            s.grad = None;
        } else {
            rec.add("lr_step", format!("#{k}   L = {}   w = {}   b = {}", r(loss, 4), r(w, 3), r(b, 3)), "learning_rate",
                    vec![("k", k.to_string()), ("loss", r(loss, 4)), ("w", r(w, 3)), ("b", r(b, 3))],
                    Scene::LinReg(s.clone()));
        }
        if diverged {
            rec.add("lr_diverged", format!("η = {}  →  L = {:.3e}", g(lr), loss), "learning_rate", vec![("lr", g(lr))],
                    Scene::LinReg(s.clone()));
            break;
        }
    }
    if !diverged {
        let fin = x.iter().zip(y.iter()).map(|(a, t)| (w * a + b - t).powi(2)).sum::<f64>() / n;
        let best = x.iter().zip(y.iter()).map(|(a, t)| (wo * a + bo - t).powi(2)).sum::<f64>() / n;
        s.show_opt = true;
        let _ = loss;
        rec.add("lr_done", format!("GD   w = {},  b = {},  L = {}\nθ*   w = {},  b = {},  L = {}", r(w, 3), r(b, 3), r(fin, 4),
                                   r(wo, 3), r(bo, 3), r(best, 4)), "convergence",
                vec![("w", r(w, 3)), ("b", r(b, 3)), ("wo", r(wo, 3)), ("bo", r(bo, 3))], Scene::LinReg(s));
    }
    rec.frames
}

// ================================================================== logistic regression
#[derive(Clone)]
pub struct LogRegS {
    pub x: Rc<Vec<P2>>,
    pub y: Rc<Vec<u8>>,
    pub w: P2,
    pub b: f64,
    pub grid: Rc<Vec<f32>>,
    pub losses: Vec<f64>,
    pub sample: Option<usize>,
    pub acc: f64,
}

pub const GRID: usize = 36;

fn logreg(p: &Params) -> Vec<Frame> {
    let lr = p.f("lr", 1.0);
    let (x, y) = two_class("logreg", p.u("seed", 4) as u32, 30);
    let (x, y) = (Rc::new(x), Rc::new(y));
    let n = x.len() as f64;
    let mut w = [-0.9, 0.6];
    let mut b = 0.3;
    let probs = |w: P2, b: f64| -> Vec<f64> { x.iter().map(|q| sigmoid(w[0] * q[0] + w[1] * q[1] + b)).collect() };
    let snap = |w: P2, b: f64, losses: &Vec<f64>, sample| {
        let pp = probs(w, b);
        let acc = pp.iter().zip(y.iter()).filter(|(p, &t)| (**p > 0.5) == (t == 1)).count() as f64 / n;
        LogRegS { x: x.clone(), y: y.clone(), w, b, grid: grid_fn(GRID, LIM, |q| sigmoid(w[0] * q[0] + w[1] * q[1] + b)),
                  losses: losses.clone(), sample, acc }
    };
    let mut rec = Rec { frames: vec![] };
    let mut losses = vec![bce(&probs(w, b), &y)];
    rec.add("lg_data", format!("n = {}   y ∈ {{0, 1}}", x.len()), "classification", vec![("n", x.len().to_string())],
            Scene::LogReg(snap(w, b, &vec![], None)));
    rec.add("lg_init", format!("z = w·x + b = {:.2}·x₁ + {:.2}·x₂ + {:.2}", w[0], w[1], b), "logistic_regression", vec![],
            Scene::LogReg(snap(w, b, &losses, None)));
    let i = (0..x.len()).max_by(|&a, &c| (x[a][0] + x[a][1]).partial_cmp(&(x[c][0] + x[c][1])).unwrap()).unwrap();
    let z = w[0] * x[i][0] + w[1] * x[i][1] + b;
    rec.add("lg_z", format!("z = {:.2}·{:.2} + {:.2}·{:.2} + {:.2} = {:.3}", w[0], x[i][0], w[1], x[i][1], b, z), "neuron",
            vec![("z", format!("{z:.3}"))], Scene::LogReg(snap(w, b, &losses, Some(i))));
    rec.add("lg_sigmoid", format!("p = σ(z) = 1 / (1 + e^(−{z:.3})) = {:.3}", sigmoid(z)), "sigmoid",
            vec![("p", format!("{:.3}", sigmoid(z))), ("yv", y[i].to_string())], Scene::LogReg(snap(w, b, &losses, Some(i))));
    rec.add("lg_loss", format!("L = −mean(y·log p + (1−y)·log(1−p)) = {:.4}", losses[0]), "cross_entropy",
            vec![("loss", format!("{:.4}", losses[0]))], Scene::LogReg(snap(w, b, &losses, None)));
    let grad = |w: P2, b: f64| {
        let pp = probs(w, b);
        let mut gw = [0.0, 0.0];
        let mut gb = 0.0;
        for k in 0..x.len() {
            let e = pp[k] - y[k] as f64;
            gw[0] += e * x[k][0] / n;
            gw[1] += e * x[k][1] / n;
            gb += e / n;
        }
        (gw, gb)
    };
    let (gw, gb) = grad(w, b);
    rec.add("lg_grad", format!("∂L/∂w = mean((p − y)·x) = {}\n∂L/∂b = mean(p − y) = {gb:.3}", fmt_vec(&gw, 3)),
            "gradient", vec![], Scene::LogReg(snap(w, b, &losses, None)));
    w = [w[0] - lr * gw[0], w[1] - lr * gw[1]];
    b -= lr * gb;
    losses.push(bce(&probs(w, b), &y));
    rec.add("lg_update", format!("w ← w − η·∂L/∂w = {},  b = {b:.3}   (η = {})", fmt_vec(&w, 3), g(lr)), "update",
            vec![("lr", g(lr))], Scene::LogReg(snap(w, b, &losses, None)));
    let mut ep = 1;
    for target in [2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300] {
        while ep < target {
            let (gw, gb) = grad(w, b);
            w = [w[0] - lr * gw[0], w[1] - lr * gw[1]];
            b -= lr * gb;
            ep += 1;
            losses.push(bce(&probs(w, b), &y));
        }
        let s = snap(w, b, &losses, None);
        let l = *losses.last().unwrap();
        rec.add("lg_epoch", format!("#{ep}   L = {l:.4}   ✓ {:.0}%   ‖w‖ = {:.2}", s.acc * 100.0, (w[0] * w[0] + w[1] * w[1]).sqrt()),
                "epoch", vec![("ep", ep.to_string()), ("loss", format!("{l:.4}")), ("acc", format!("{:.0}", s.acc * 100.0))],
                Scene::LogReg(s));
    }
    let s = snap(w, b, &losses, None);
    rec.add("lg_done", format!("w = {}, b = {b:.2}   ✓ {:.0}%", fmt_vec(&w, 2), s.acc * 100.0), "decision_boundary",
            vec![("acc", format!("{:.0}", s.acc * 100.0))], Scene::LogReg(s));
    rec.frames
}

// ================================================================== overfitting
#[derive(Clone)]
pub struct OverfitS {
    pub xt: Rc<Vec<f64>>,
    pub yt: Rc<Vec<f64>>,
    pub xv: Rc<Vec<f64>>,
    pub yv: Rc<Vec<f64>>,
    pub xs: Rc<Vec<f64>>,
    pub truth: Rc<Vec<f64>>,
    pub curve: Option<Vec<f64>>,
    pub tr: Vec<f64>,
    pub va: Vec<f64>,
    pub deg: usize,
    pub best: bool,
}

pub const MAXDEG: usize = 12;

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
        a.swap(c, piv);
        b.swap(c, piv);
        let d = if a[c][c].abs() < 1e-300 { 1e-300 } else { a[c][c] };
        for rr in c + 1..n {
            let f = a[rr][c] / d;
            for k in c..n {
                a[rr][k] -= f * a[c][k];
            }
            b[rr] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| a[c][k] * x[k]).sum();
        x[c] = (b[c] - s) / if a[c][c].abs() < 1e-300 { 1e-300 } else { a[c][c] };
    }
    x
}

fn ridge(x: &[f64], y: &[f64], d: usize, lam: f64) -> Vec<f64> {
    let m = d + 1;
    let mut ata = vec![vec![0.0; m]; m];
    let mut aty = vec![0.0; m];
    for (xi, yi) in x.iter().zip(y) {
        let row: Vec<f64> = (0..m).map(|k| xi.powi(k as i32)).collect();
        for a in 0..m {
            aty[a] += row[a] * yi;
            for c in 0..m {
                ata[a][c] += row[a] * row[c];
            }
        }
    }
    for k in 0..m {
        ata[k][k] += 1e-12 + if k > 0 { lam } else { 0.0 };
    }
    solve(ata, aty)
}

fn poly(w: &[f64], x: f64) -> f64 {
    w.iter().rev().fold(0.0, |acc, c| acc * x + c)
}

fn overfit(p: &Params) -> Vec<Frame> {
    let lam = p.f("lam", 0.0);
    let noise = p.f("noise", 0.25);
    let mut rng = Rng::new((p.u("seed", 5) as u32).wrapping_mul(2246822519).wrapping_add(3));
    let f = |x: f64| (std::f64::consts::PI * x).sin() * 0.9 + 0.3 * x;
    let mut xt: Vec<f64> = (0..12).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mut xv: Vec<f64> = (0..12).map(|_| rng.uniform(-1.0, 1.0)).collect();
    xt.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xv.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let yt: Vec<f64> = xt.iter().map(|&x| f(x) + rng.normal(0.0, noise)).collect();
    let yv: Vec<f64> = xv.iter().map(|&x| f(x) + rng.normal(0.0, noise)).collect();
    let xs: Vec<f64> = (0..160).map(|k| -1.05 + 2.1 * k as f64 / 159.0).collect();
    let truth: Vec<f64> = xs.iter().map(|&x| f(x)).collect();
    let mut s = OverfitS { xt: Rc::new(xt), yt: Rc::new(yt), xv: Rc::new(xv), yv: Rc::new(yv), xs: Rc::new(xs),
                           truth: Rc::new(truth), curve: None, tr: vec![], va: vec![], deg: 0, best: false };
    let mut rec = Rec { frames: vec![] };
    rec.add("of_data", format!("n_train = {}   n_val = {}", s.xt.len(), s.xv.len()), "train_val",
            vec![("n", s.xt.len().to_string())], Scene::Overfit(s.clone()));
    let mse = |w: &[f64], x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, t)| (poly(w, *a) - t).powi(2)).sum::<f64>() / x.len() as f64;
    for d in 1..=MAXDEG {
        let wv = ridge(&s.xt, &s.yt, d, lam);
        let et = mse(&wv, &s.xt, &s.yt);
        let ev = mse(&wv, &s.xv, &s.yv);
        s.tr.push(et);
        s.va.push(ev);
        s.curve = Some(s.xs.iter().map(|&x| poly(&wv, x)).collect());
        s.deg = d;
        let mn = s.va.iter().cloned().fold(f64::MAX, f64::min);
        let concept = if d <= 2 { "underfitting" } else if ev > 1.6 * mn && d > 4 { "overfitting" } else { "model_capacity" };
        rec.add("of_fit", format!("ŷ = w₀ + w₁x + … + w_{d}x^{d}   (λ = {})\nMSE train = {et:.4}   MSE val = {ev:.4}", g(lam)),
                concept, vec![("d", d.to_string()), ("et", format!("{et:.4}")), ("ev", format!("{ev:.4}"))],
                Scene::Overfit(s.clone()));
    }
    let best = s.va.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 + 1;
    let wv = ridge(&s.xt, &s.yt, best, lam);
    s.curve = Some(s.xs.iter().map(|&x| poly(&wv, x)).collect());
    s.deg = best;
    s.best = true;
    let ev = s.va[best - 1];
    rec.add("of_done", format!("best degree = {best}   MSE val = {ev:.4}"), "regularization",
            vec![("best", best.to_string()), ("ev", format!("{ev:.4}")), ("lam", g(lam))], Scene::Overfit(s));
    rec.frames
}

// ================================================================== k nearest neighbours
#[derive(Clone)]
pub struct KnnS {
    pub k: usize,
    pub x: Rc<Vec<P2>>,
    pub y: Rc<Vec<u8>>,
    pub nc: usize,
    pub q: Option<P2>,
    pub lines: bool,
    pub near: Vec<usize>,
    pub radius: f64,
    pub votes: Vec<usize>,
    pub pred: Option<u8>,
    pub grid: Option<Rc<Vec<u8>>>,
    pub train_acc: f64,
    pub loo: f64,
}

pub fn knn_predict(x: &[P2], y: &[u8], q: P2, k: usize, nc: usize) -> u8 {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| dist(x[a], q).partial_cmp(&dist(x[b], q)).unwrap());
    let top = &idx[..k.min(idx.len())];
    let mut votes = vec![0usize; nc];
    for &i in top {
        votes[y[i] as usize] += 1;
    }
    let mx = *votes.iter().max().unwrap();
    top.iter().map(|&i| y[i]).find(|&c| votes[c as usize] == mx).unwrap()
}

pub const KNN_GRID: usize = 60;

fn knn(p: &Params) -> Vec<Frame> {
    let seed = p.u("seed", 3) as u32;
    let (x, y) = two_class(p.s("dataset", "blobs"), seed, 40);
    let k = p.u("k", 5).min(x.len()).max(1);
    let nc = *y.iter().max().unwrap() as usize + 1;
    let mut rng = Rng::new(seed.wrapping_add(100));
    let queries: Vec<P2> = (0..3).map(|_| [rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)]).collect();
    let (x, y) = (Rc::new(x), Rc::new(y));
    let base = KnnS { k, x: x.clone(), y: y.clone(), nc, q: None, lines: false, near: vec![], radius: 0.0, votes: vec![], pred: None,
                      grid: None, train_acc: 0.0, loo: 0.0 };
    let mut rec = Rec { frames: vec![] };
    rec.add("kn_data", format!("n = {}   classes = {nc}   k = {k}", x.len()), "knn",
            vec![("n", x.len().to_string()), ("k", k.to_string())], Scene::Knn(base.clone()));
    for (qi, &q) in queries.iter().enumerate() {
        let mut order: Vec<usize> = (0..x.len()).collect();
        order.sort_by(|&a, &b| dist(x[a], q).partial_cmp(&dist(x[b], q)).unwrap());
        let qn = (qi + 1).to_string();
        let mut s = KnnS { q: Some(q), ..base.clone() };
        rec.add("kn_query", format!("q = ({:.2}, {:.2})", q[0], q[1]), "knn", vec![("qn", qn.clone())], Scene::Knn(s.clone()));
        s.lines = true;
        rec.add("kn_dist", format!("dᵢ = ‖xᵢ − q‖ = √((x₁ − {:.2})² + (x₂ − {:.2})²)", q[0], q[1]), "distance",
                vec![("qn", qn)], Scene::Knn(s.clone()));
        s.lines = false;
        s.near = order[..k].to_vec();
        s.radius = dist(x[order[k - 1]], q);
        let ds: Vec<String> = order.iter().take(k.min(6)).map(|&j| format!("{:.2}", dist(x[j], q))).collect();
        rec.add("kn_nearest", format!("k = {k}: d ≤ {:.3}   {}{}", s.radius, ds.join("  "), if k > 6 { " …" } else { "" }),
                "neighbours", vec![("k", k.to_string()), ("r", format!("{:.2}", s.radius))], Scene::Knn(s.clone()));
        let votes: Vec<usize> = (0..nc).map(|c| s.near.iter().filter(|&&j| y[j] as usize == c).count()).collect();
        let pred = knn_predict(&x, &y, q, k, nc);
        s.votes = votes.clone();
        s.pred = Some(pred);
        let vs: Vec<String> = votes.iter().map(|v| v.to_string()).collect();
        rec.add("kn_vote", format!("votes = [{}]  →  ŷ = {pred}", vs.join(", ")), "vote",
                vec![("k", k.to_string()), ("c", pred.to_string()), ("votes", vs.join(" / "))], Scene::Knn(s));
    }
    let n = KNN_GRID;
    let mut grid = Vec::with_capacity(n * n);
    for rr in 0..n {
        let yv = LIM - 2.0 * LIM * rr as f64 / (n - 1) as f64;
        for c in 0..n {
            let xv = -LIM + 2.0 * LIM * c as f64 / (n - 1) as f64;
            grid.push(knn_predict(&x, &y, [xv, yv], k, nc));
        }
    }
    let train = (0..x.len()).filter(|&i| knn_predict(&x, &y, x[i], k, nc) == y[i]).count() as f64 / x.len() as f64;
    let mut ok = 0;
    for i in 0..x.len() {
        let xs: Vec<P2> = x.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, v)| *v).collect();
        let ys: Vec<u8> = y.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, v)| *v).collect();
        if knn_predict(&xs, &ys, x[i], k.min(xs.len()), nc) == y[i] {
            ok += 1;
        }
    }
    let loo = ok as f64 / x.len() as f64;
    let s = KnnS { grid: Some(Rc::new(grid)), train_acc: train, loo, ..base };
    rec.add("kn_map", format!("ŷ(x) for x ∈ [−1.25, 1.25]²,  k = {k}"), "decision_boundary", vec![("k", k.to_string())],
            Scene::Knn(s.clone()));
    rec.add("kn_done", format!("train ✓ {:.0}%   LOO ✓ {:.0}%", train * 100.0, loo * 100.0), "k_tradeoff",
            vec![("k", k.to_string()), ("tr", format!("{:.0}", train * 100.0)), ("lo", format!("{:.0}", loo * 100.0))],
            Scene::Knn(s));
    rec.frames
}

// ================================================================== decision tree
#[derive(Clone)]
pub struct Node {
    pub bx: [f64; 4],
    pub depth: usize,
    pub parent: Option<usize>,
    pub split: Option<(usize, f64)>,
    pub leaf: bool,
    pub counts: Vec<usize>,
    pub major: usize,
    idx: Rc<Vec<usize>>,
}

#[derive(Clone)]
pub struct TreeS {
    pub x: Rc<Vec<P2>>,
    pub y: Rc<Vec<u8>>,
    pub nc: usize,
    pub nodes: Vec<Node>,
    pub cur: Option<usize>,
    pub scan: Option<(usize, Vec<(f64, f64)>, f64)>,
    pub regions: bool,
}

fn gini(y: &[u8], idx: &[usize], nc: usize) -> f64 {
    if idx.is_empty() {
        return 0.0;
    }
    let mut c = vec![0usize; nc];
    for &i in idx {
        c[y[i] as usize] += 1;
    }
    1.0 - c.iter().map(|&v| (v as f64 / idx.len() as f64).powi(2)).sum::<f64>()
}

fn counts(y: &[u8], idx: &[usize], nc: usize) -> Vec<usize> {
    let mut c = vec![0usize; nc];
    for &i in idx {
        c[y[i] as usize] += 1;
    }
    c
}

fn tree(p: &Params) -> Vec<Frame> {
    let depth = p.u("depth", 3);
    let (x, y) = two_class(p.s("dataset", "moons"), p.u("seed", 2) as u32, 40);
    let nc = *y.iter().max().unwrap() as usize + 1;
    let (x, y) = (Rc::new(x), Rc::new(y));
    let all: Vec<usize> = (0..x.len()).collect();
    let c0 = counts(&y, &all, nc);
    let major = |c: &Vec<usize>| c.iter().enumerate().max_by_key(|(i, v)| (**v, std::cmp::Reverse(*i))).unwrap().0;
    let mut nodes = vec![Node { bx: [-LIM, LIM, -LIM, LIM], depth: 0, parent: None, split: None, leaf: true, major: major(&c0),
                                counts: c0, idx: Rc::new(all.clone()) }];
    let mut rec = Rec { frames: vec![] };
    let snap = |nodes: &Vec<Node>, cur, scan, regions| TreeS { x: x.clone(), y: y.clone(), nc, nodes: nodes.clone(), cur, scan, regions };
    let g_all = gini(&y, &all, nc);
    rec.add("tr_data", format!("n = {}   Gini = 1 − Σ pₖ² = {g_all:.3}", x.len()), "decision_tree", vec![("g", format!("{g_all:.3}"))],
            Scene::Tree(snap(&nodes, Some(0), None, false)));
    let mut queue = std::collections::VecDeque::from([0usize]);
    let sub = ['₁', '₂'];
    while let Some(nid) = queue.pop_front() {
        let idx = nodes[nid].idx.clone();
        let g0 = gini(&y, &idx, nc);
        if nodes[nid].depth >= depth || g0 == 0.0 || idx.len() < 4 {
            continue;
        }
        let mut best: Option<(usize, f64, f64)> = None;
        let mut best_g = g0;
        let mut scans = vec![];
        for f in 0..2 {
            let mut xs: Vec<f64> = idx.iter().map(|&i| x[i][f]).collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            xs.dedup();
            let mut sc = vec![];
            for w in xs.windows(2) {
                let t = (w[0] + w[1]) / 2.0;
                let (l, rr): (Vec<usize>, Vec<usize>) = idx.iter().partition(|&&i| x[i][f] <= t);
                let gs = (l.len() as f64 * gini(&y, &l, nc) + rr.len() as f64 * gini(&y, &rr, nc)) / idx.len() as f64;
                sc.push((t, gs));
                if gs < best_g - 1e-12 {
                    best_g = gs;
                    best = Some((f, t, gs));
                }
            }
            scans.push(sc);
        }
        let Some((f, t, gs)) = best else { continue };
        let feat = format!("x{}", sub[f]);
        rec.add("tr_scan", format!("#{nid}: n = {}, G = {g0:.3}\n{feat} ≤ {t:.2}  →  G_split = {gs:.3}", idx.len()), "gini",
                vec![("nid", nid.to_string()), ("feat", feat.clone()), ("thr", format!("{t:.2}")), ("g0", format!("{g0:.3}")),
                     ("g", format!("{gs:.3}"))],
                Scene::Tree(snap(&nodes, Some(nid), Some((f, scans[f].clone(), t)), false)));
        let [x0, x1, y0, y1] = nodes[nid].bx;
        let (l, rr): (Vec<usize>, Vec<usize>) = idx.iter().partition(|&&i| x[i][f] <= t);
        let (lb, rb) = if f == 0 { ([x0, t, y0, y1], [t, x1, y0, y1]) } else { ([x0, x1, y0, t], [x0, x1, t, y1]) };
        nodes[nid].split = Some((f, t));
        nodes[nid].leaf = false;
        let (nl, nr) = (l.len(), rr.len());
        for (bx, sel) in [(lb, l), (rb, rr)] {
            let c = counts(&y, &sel, nc);
            nodes.push(Node { bx, depth: nodes[nid].depth + 1, parent: Some(nid), split: None, leaf: true, major: major(&c), counts: c,
                              idx: Rc::new(sel) });
            queue.push_back(nodes.len() - 1);
        }
        rec.add("tr_split", format!("{feat} ≤ {t:.2}:  {nl} ← | → {nr}   ΔGini = {:.3}", g0 - gs), "split",
                vec![("feat", feat), ("thr", format!("{t:.2}")), ("gain", format!("{:.3}", g0 - gs))],
                Scene::Tree(snap(&nodes, Some(nid), None, false)));
    }
    let predict = |q: P2| {
        let mut nid = 0;
        while let Some((f, t)) = nodes[nid].split {
            let kids: Vec<usize> = (0..nodes.len()).filter(|&c| nodes[c].parent == Some(nid)).collect();
            nid = if q[f] <= t { kids[0] } else { kids[1] };
        }
        nodes[nid].major as u8
    };
    let acc = (0..x.len()).filter(|&i| predict(x[i]) == y[i]).count() as f64 / x.len() as f64;
    let leaves = nodes.iter().filter(|n| n.leaf).count();
    rec.add("tr_done", format!("#leaves = {leaves}   depth ≤ {depth}   ✓ {:.0}%", acc * 100.0), "tree_depth",
            vec![("acc", format!("{:.0}", acc * 100.0)), ("leaves", leaves.to_string()), ("depth", depth.to_string())],
            Scene::Tree(snap(&nodes, None, None, true)));
    rec.frames
}

// ================================================================== k-means
#[derive(Clone)]
pub struct KMeansS {
    pub x: Rc<Vec<P2>>,
    pub c: Vec<P2>,
    pub labels: Option<Vec<usize>>,
    pub trail: Vec<Vec<P2>>,
}

fn kmeans(p: &Params) -> Vec<Frame> {
    let blobs = p.u("blobs", 3).clamp(2, 5);
    let centres = [[2.6, 7.2], [7.4, 7.0], [5.0, 2.6], [8.0, 2.4], [1.8, 2.2]];
    let mut rng = Rng::new(11);
    let mut x = vec![];
    for c in centres.iter().take(blobs) {
        for _ in 0..22 {
            x.push([rng.normal(c[0], 0.95).clamp(0.3, 9.7), rng.normal(c[1], 0.95).clamp(0.3, 9.7)]);
        }
    }
    let k = p.u("k", 3).clamp(1, x.len());
    let x = Rc::new(x);
    let mut pick = Rng::new(p.u("seed", 4) as u32);
    let mut chosen: Vec<usize> = vec![];
    while chosen.len() < k {
        let i = (pick.uniform(0.0, 1.0) * x.len() as f64) as usize % x.len();
        if !chosen.contains(&i) {
            chosen.push(i);
        }
    }
    let mut c: Vec<P2> = chosen.iter().map(|&i| x[i]).collect();
    let mut trail = vec![c.clone()];
    let mut rec = Rec { frames: vec![] };
    rec.add("km_data", format!("n = {}, k = {k}", x.len()), "clustering", vec![("n", x.len().to_string()), ("k", k.to_string())],
            Scene::KMeans(KMeansS { x: x.clone(), c: vec![], labels: None, trail: vec![] }));
    rec.add("km_init", format!("C = {}", c.iter().map(|q| format!("({:.1}, {:.1})", q[0], q[1])).collect::<Vec<_>>().join("  ")),
            "centroid", vec![("k", k.to_string())], Scene::KMeans(KMeansS { x: x.clone(), c: c.clone(), labels: None, trail: trail.clone() }));
    let mut labels: Option<Vec<usize>> = None;
    for it in 1..=20 {
        let new: Vec<usize> = x.iter().map(|q| (0..k).min_by(|&a, &b| dist(*q, c[a]).partial_cmp(&dist(*q, c[b])).unwrap()).unwrap()).collect();
        let inertia: f64 = x.iter().zip(&new).map(|(q, &l)| dist(*q, c[l]).powi(2)).sum();
        let changed = match &labels { None => x.len(), Some(old) => old.iter().zip(&new).filter(|(a, b)| a != b).count() };
        let sizes: Vec<String> = (0..k).map(|j| new.iter().filter(|&&l| l == j).count().to_string()).collect();
        rec.add("km_assign", format!("cᵢ = argminⱼ ‖xᵢ − μⱼ‖   |Sⱼ| = [{}]   Δ = {changed}", sizes.join(", ")), "assignment",
                vec![("it", it.to_string()), ("changed", changed.to_string())],
                Scene::KMeans(KMeansS { x: x.clone(), c: c.clone(), labels: Some(new.clone()), trail: trail.clone() }));
        if changed == 0 {
            rec.add("km_done", format!("J = Σ ‖xᵢ − μ_cᵢ‖² = {inertia:.2}"), "convergence_km",
                    vec![("it", it.to_string()), ("J", format!("{inertia:.2}"))],
                    Scene::KMeans(KMeansS { x: x.clone(), c: c.clone(), labels: Some(new), trail: trail.clone() }));
            break;
        }
        for (j, cj) in c.iter_mut().enumerate() {
            let pts: Vec<&P2> = x.iter().zip(&new).filter(|(_, &l)| l == j).map(|(q, _)| q).collect();
            if !pts.is_empty() {
                *cj = [pts.iter().map(|q| q[0]).sum::<f64>() / pts.len() as f64, pts.iter().map(|q| q[1]).sum::<f64>() / pts.len() as f64];
            }
        }
        trail.push(c.clone());
        let j2: f64 = x.iter().zip(&new).map(|(q, &l)| dist(*q, c[l]).powi(2)).sum();
        rec.add("km_update", format!("μⱼ = mean(Sⱼ)   J = {j2:.2}"), "centroid_update", vec![("it", it.to_string()), ("J", format!("{j2:.2}"))],
                Scene::KMeans(KMeansS { x: x.clone(), c: c.clone(), labels: Some(new.clone()), trail: trail.clone() }));
        labels = Some(new);
    }
    rec.frames
}

// ================================================================== neural network
#[derive(Clone)]
pub struct MlpS {
    pub x: Rc<Vec<P2>>,
    pub y: Rc<Vec<u8>>,
    pub w1: Vec<P2>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
    pub grid: Rc<Vec<f32>>,
    pub losses: Vec<f64>,
    pub sample: Option<usize>,
    pub lines: bool,
    pub acc: f64,
}

fn mlp(p: &Params) -> Vec<Frame> {
    let h = p.u("hidden", 4).clamp(1, 16);
    let lr = p.f("lr", 1.0);
    let ds = p.s("dataset", "circle");
    let per = match ds { "xor" => 50, "spiral" => 60, _ => 50 };
    let (x, y) = two_class(ds, 5, per);
    let (x, y) = (Rc::new(x), Rc::new(y));
    let n = x.len() as f64;
    let mut rng = Rng::new(p.u("seed", 2) as u32);
    let mut w1: Vec<P2> = (0..h).map(|_| [rng.normal(0.0, 1.2), rng.normal(0.0, 1.2)]).collect();
    let mut b1: Vec<f64> = (0..h).map(|_| rng.normal(0.0, 0.3)).collect();
    let mut w2: Vec<f64> = (0..h).map(|_| rng.normal(0.0, 0.8)).collect();
    let mut b2 = 0.0;
    let fwd = |w1: &Vec<P2>, b1: &Vec<f64>, w2: &Vec<f64>, b2: f64, q: P2| {
        let hid: Vec<f64> = (0..w1.len()).map(|j| (w1[j][0] * q[0] + w1[j][1] * q[1] + b1[j]).tanh()).collect();
        (sigmoid(hid.iter().zip(w2).map(|(a, b)| a * b).sum::<f64>() + b2), hid)
    };
    let snap = |w1: &Vec<P2>, b1: &Vec<f64>, w2: &Vec<f64>, b2: f64, losses: &Vec<f64>, sample, lines| {
        let correct = x.iter().zip(y.iter()).filter(|(q, &t)| (fwd(w1, b1, w2, b2, **q).0 > 0.5) == (t == 1)).count();
        MlpS { x: x.clone(), y: y.clone(), w1: w1.clone(), b1: b1.clone(), w2: w2.clone(), b2,
               grid: grid_fn(GRID, LIM, |q| fwd(w1, b1, w2, b2, q).0), losses: losses.clone(), sample, lines, acc: correct as f64 / n }
    };
    let loss_of = |w1: &Vec<P2>, b1: &Vec<f64>, w2: &Vec<f64>, b2: f64| {
        let pp: Vec<f64> = x.iter().map(|q| fwd(w1, b1, w2, b2, *q).0).collect();
        bce(&pp, &y)
    };
    let mut rec = Rec { frames: vec![] };
    let mut losses = vec![loss_of(&w1, &b1, &w2, b2)];
    rec.add("nn_data", format!("{} × (x₁, x₂) → y ∈ {{0, 1}}", x.len()), "classification", vec![("n", x.len().to_string())],
            Scene::Mlp(snap(&w1, &b1, &w2, b2, &vec![], None, false)));
    rec.add("nn_init", format!("W₁ ∈ ℝ^({h}×2), b₁ ∈ ℝ^{h}, w₂ ∈ ℝ^{h}, b₂ ∈ ℝ   ~ N(0, σ²)"), "weights", vec![("h", h.to_string())],
            Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, None, false)));
    let i = 0;
    let (o, hid) = fwd(&w1, &b1, &w2, b2, x[i]);
    rec.add("nn_input", format!("x = ({:.2}, {:.2})   y = {}", x[i][0], x[i][1], y[i]), "input_layer",
            vec![("x1", format!("{:.2}", x[i][0])), ("x2", format!("{:.2}", x[i][1])), ("yv", y[i].to_string())],
            Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, Some(i), false)));
    let z: Vec<f64> = (0..h).map(|j| w1[j][0] * x[i][0] + w1[j][1] * x[i][1] + b1[j]).collect();
    rec.add("nn_hidden", format!("z = W₁·x + b₁ = {}", fmt_vec(&z, 2)), "neuron", vec![], Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, Some(i), false)));
    rec.add("nn_act", format!("h = tanh(z) = {}", fmt_vec(&hid, 2)), "activation", vec![], Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, Some(i), false)));
    rec.add("nn_out", format!("ŷ = σ(w₂·h + b₂) = {o:.3}"), "output_neuron", vec![("o", format!("{o:.3}"))],
            Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, Some(i), false)));
    rec.add("nn_loss", format!("L = −mean(y·log ŷ + (1−y)·log(1−ŷ)) = {:.4}", losses[0]), "cross_entropy",
            vec![("loss", format!("{:.4}", losses[0]))], Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, None, false)));
    let step = |w1: &mut Vec<P2>, b1: &mut Vec<f64>, w2: &mut Vec<f64>, b2: &mut f64| {
        let mut gw1 = vec![[0.0; 2]; h];
        let mut gb1 = vec![0.0; h];
        let mut gw2 = vec![0.0; h];
        let mut gb2 = 0.0;
        for (q, &t) in x.iter().zip(y.iter()) {
            let (o, hid) = fwd(w1, b1, w2, *b2, *q);
            let d = (o - t as f64) / n;
            gb2 += d;
            for j in 0..h {
                gw2[j] += d * hid[j];
                let dh = d * w2[j] * (1.0 - hid[j] * hid[j]);
                gw1[j][0] += dh * q[0];
                gw1[j][1] += dh * q[1];
                gb1[j] += dh;
            }
        }
        for j in 0..h {
            w1[j][0] -= lr * gw1[j][0];
            w1[j][1] -= lr * gw1[j][1];
            b1[j] -= lr * gb1[j];
            w2[j] -= lr * gw2[j];
        }
        *b2 -= lr * gb2;
    };
    rec.add("nn_backward", "∂L/∂w₂ = (ŷ − y)·h,   ∂L/∂W₁ = ((ŷ − y)·w₂ ⊙ (1 − h²))·xᵀ".into(), "backprop", vec![],
            Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, None, false)));
    step(&mut w1, &mut b1, &mut w2, &mut b2);
    losses.push(loss_of(&w1, &b1, &w2, b2));
    rec.add("nn_update", format!("W ← W − η·∂L/∂W   (η = {})", g(lr)), "update", vec![("lr", g(lr))],
            Scene::Mlp(snap(&w1, &b1, &w2, b2, &losses, None, false)));
    let mut epoch = 1;
    for target in [2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200, 280, 400, 550, 750, 1000] {
        while epoch < target {
            step(&mut w1, &mut b1, &mut w2, &mut b2);
            epoch += 1;
            losses.push(loss_of(&w1, &b1, &w2, b2));
        }
        let s = snap(&w1, &b1, &w2, b2, &losses, None, false);
        let l = *losses.last().unwrap();
        rec.add("nn_epoch", format!("#{epoch}   L = {l:.4}   ✓ {:.0}%", s.acc * 100.0), "epoch",
                vec![("ep", epoch.to_string()), ("loss", format!("{l:.4}")), ("acc", format!("{:.0}", s.acc * 100.0))], Scene::Mlp(s));
    }
    let s = snap(&w1, &b1, &w2, b2, &losses, None, true);
    rec.add("nn_done", format!("✓ {:.0}%   L = {:.4}   zⱼ(x) = 0  (j = 1…{h})", s.acc * 100.0, losses.last().unwrap()), "hidden_lines",
            vec![("acc", format!("{:.0}", s.acc * 100.0)), ("h", h.to_string())], Scene::Mlp(s));
    rec.frames
}

// ================================================================== BPE tokens
#[derive(Clone)]
pub struct TokensS {
    pub words: Rc<Vec<(String, usize)>>,
    pub split: Vec<Vec<String>>,
    pub vocab: Vec<String>,
    pub pairs: Vec<(String, String, usize)>,
    pub best: Option<(String, String)>,
    pub ids: Option<Vec<usize>>,
}

fn tokens(p: &Params, lang: &str) -> Vec<Frame> {
    let default = crate::default_text(lang);
    let text = p.s("text", default).trim().to_string();
    let text = if text.is_empty() { default.to_string() } else { text };
    let steps = bpe_steps(&text, p.u("merges", 10), lang);
    let words = Rc::new(steps.words.clone());
    let mut rec = Rec { frames: vec![] };
    let total: usize = words.iter().map(|w| w.1).sum();
    let s0 = TokensS { words: words.clone(), split: steps.first.clone(), vocab: steps.base_vocab.clone(), pairs: vec![], best: None, ids: None };
    rec.add("tk_text", format!("N = {total}   |W| = {}", words.len()), "corpus", vec![("n", total.to_string())], Scene::Tokens(s0.clone()));
    let shown: Vec<String> = steps.base_vocab.iter().take(14).cloned().collect();
    rec.add("tk_split", format!("V = {{{}{}}}   |V| = {}", shown.join(", "), if steps.base_vocab.len() > 14 { ", …" } else { "" },
                               steps.base_vocab.len()),
            "characters", vec![("nv", steps.base_vocab.len().to_string())], Scene::Tokens(s0.clone()));
    let mut prev_split = steps.first.clone();
    let mut prev_vocab = steps.base_vocab.clone();
    for (m, st) in steps.merges.iter().enumerate() {
        let m = m + 1;
        let mut top = st.pairs.clone();
        top.sort_by(|a, b| b.2.cmp(&a.2));
        top.truncate(8);
        let head: Vec<String> = top.iter().take(4).map(|(a, b, c)| format!("{a}{b}:{c}")).collect();
        let best = (st.a.clone(), st.b.clone());
        rec.add("tk_count", format!("count(a, b) = Σ freq(w)·[ab ∈ w]   {}", head.join("  ")), "pair_count",
                vec![("m", m.to_string()), ("a", st.a.clone()), ("b", st.b.clone()), ("bc", st.count.to_string())],
                Scene::Tokens(TokensS { words: words.clone(), split: prev_split.clone(), vocab: prev_vocab.clone(), pairs: top.clone(),
                                        best: Some(best.clone()), ids: None }));
        let ntok: usize = st.split.iter().zip(words.iter()).map(|(s, w)| s.len() * w.1).sum();
        let ab = format!("{}{}", st.a, st.b);
        rec.add("tk_merge", format!("{} + {} → {ab}   |V| = {}   #tokens = {ntok}", st.a, st.b, st.vocab.len()), "merge",
                vec![("m", m.to_string()), ("a", st.a.clone()), ("b", st.b.clone()), ("ab", ab)],
                Scene::Tokens(TokensS { words: words.clone(), split: st.split.clone(), vocab: st.vocab.clone(), pairs: top, best: Some(best),
                                        ids: None }));
        prev_split = st.split.clone();
        prev_vocab = st.vocab.clone();
    }
    let chars: usize = words.iter().map(|(w, c)| (w.chars().count() + 1) * c).sum();
    let ntok: usize = prev_split.iter().zip(words.iter()).map(|(s, w)| s.len() * w.1).sum();
    let mut seq = vec![];
    for w in split_words(&text, lang) {
        let i = words.iter().position(|(o, _)| *o == w).unwrap();
        seq.extend(prev_split[i].iter().cloned());
    }
    let ids: Vec<usize> = seq.iter().map(|t| prev_vocab.iter().position(|v| v == t).unwrap()).collect();
    let shown: Vec<String> = ids.iter().take(16).map(|i| i.to_string()).collect();
    rec.add("tk_done", format!("#chars = {chars} → #tokens = {ntok}   (×{:.2})\nids = [{}{}]", chars as f64 / ntok.max(1) as f64,
                               shown.join(", "), if ids.len() > 16 { ", …" } else { "" }),
            "token_id", vec![("chars", chars.to_string()), ("ntok", ntok.to_string())],
            Scene::Tokens(TokensS { words, split: prev_split, vocab: prev_vocab, pairs: vec![], best: None, ids: Some(ids) }));
    rec.frames
}

/// Fill the {placeholders} of a narration text with a frame's values.
pub fn fill(text: &str, extra: &[(&str, String)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        match tail.find('}') {
            Some(j) if tail[..j].chars().all(|c| c.is_alphanumeric() || c == '_') => {
                let key = &tail[..j];
                if let Some((_, v)) = extra.iter().find(|(k, _)| *k == key) {
                    out.push_str(v);
                }
                rest = &tail[j + 1..];
            }
            _ => {
                out.push('{');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_ported_lesson_runs_and_speaks_every_language() {
        for t in PORTED {
            for lang in crate::i18n::langs() {
                let run = build(t, &lang, &Params::default()).unwrap();
                assert!(run.frames.len() > 4, "{t}");
                for fr in &run.frames {
                    let (title, body) = crate::i18n::phase(&lang, fr.phase, &fr.extra);
                    assert!(!title.is_empty() && title != fr.phase, "{t} {lang} {}", fr.phase);
                    assert!(!title.contains('{') && !body.contains("{"), "{t} {lang} {}: {title} {body}", fr.phase);
                    assert!(crate::i18n::concept(&lang, fr.concept).is_some(), "{t} {}", fr.concept);
                }
            }
        }
    }

    #[test]
    fn linear_regression_matches_python() {
        let run = build("linreg", "en", &Params::default()).unwrap();
        let last = run.frames.last().unwrap();
        assert_eq!(last.phase, "lr_done");
        assert!(last.formula.contains("w = 0.794") && last.formula.contains("b = 0.909"), "{}", last.formula);
    }

    #[test]
    fn parameters_change_the_run() {
        let mut p = Params::default();
        p.set("lr", 0.3);
        let run = build("linreg", "en", &p).unwrap();
        assert_eq!(run.frames.last().unwrap().phase, "lr_diverged");
        p = Params::default();
        p.set("depth", 1);
        let run = build("tree", "en", &p).unwrap();
        assert_eq!(run.frames.iter().filter(|f| f.phase == "tr_split").count(), 1);
    }
}
