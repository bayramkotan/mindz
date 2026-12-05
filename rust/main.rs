//! mindz command line: open the desktop window, or print every step of a lesson in the terminal.
use mindz::{i18n, lessons};
use std::io::Write;
use std::process::exit;

/// Print a line; a closed pipe (`mindz run … | head`) ends the program quietly.
fn out(s: &str) {
    if writeln!(std::io::stdout(), "{s}").is_err() {
        exit(0);
    }
}

fn help(lang: &str) {
    let ported = lessons::PORTED.join(", ");
    println!(
        "mindz {v}\n\n  mindz                                          open the desktop window\n  mindz gui                                      open the desktop window\n  mindz topics                                   the lessons\n  mindz run <lesson> [--param value …] [--lang xx]\n                                                 every step in the terminal ({ported})\n  mindz params <lesson>                          the settings of a lesson\n  mindz explain <concept> [--level simple|detail|math]\n  mindz -v | --version\n\n  --lang: {langs}   (now: {lang})\n\n  mindz run linreg --lr 0.3\n  mindz run knn --k 1 --dataset xor\n  mindz run tokens --text \"evler evlerde\" --lang tr",
        v = mindz::VERSION,
        langs = i18n::langs().join(" ")
    );
}

fn system_lang() -> String {
    let v = std::env::var("LC_ALL").or_else(|_| std::env::var("LANG")).unwrap_or_default().to_lowercase();
    let code: String = v.chars().take(2).collect();
    if i18n::langs().contains(&code) { code } else { "en".into() }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let version_flags = ["-v", "-V", "--version", "--Version", "-version", "--v", "--V"];
    if args.iter().any(|a| version_flags.contains(&a.as_str())) {
        println!("mindz {}", mindz::VERSION);
        return;
    }
    let mut lang = system_lang();
    if let Some(i) = args.iter().position(|a| a == "--lang") {
        if let Some(l) = args.get(i + 1) {
            if i18n::langs().contains(l) {
                lang = l.clone();
            }
        }
        args.drain(i..(i + 2).min(args.len()));
    }
    match args.first().map(String::as_str) {
        None | Some("gui") => open_window(&lang),
        Some("topics") => {
            for (ch, keys) in i18n::chapters() {
                println!("{}", i18n::ui(&lang, &format!("ch_{ch}")));
                for t in keys {
                    let mark = if lessons::PORTED.contains(&t.as_str()) { "●" } else { "○" };
                    println!("  {mark} {t:<10} {} — {}", i18n::ui(&lang, &t), i18n::ui(&lang, &format!("{t}_sub")));
                }
            }
            println!("\n● Rust (terminal + window)   ○ Python app (pip install mindz)");
        }
        Some("params") => {
            let t = args.get(1).map(String::as_str).unwrap_or("linreg");
            for (k, kind, spec, def) in i18n::params(t) {
                println!("--{k:<12} {kind:<9} {spec}   default {def}   {}", i18n::ui(&lang, &format!("p_{k}")));
            }
        }
        Some("explain") => {
            let key = args.get(1).map(String::as_str).unwrap_or("ai");
            let level = args.iter().position(|a| a == "--level").and_then(|i| args.get(i + 1)).map(String::as_str).unwrap_or("simple");
            match i18n::concept(&lang, key) {
                Some(c) => {
                    println!("{}\n", c.title);
                    println!("{}", match level { "detail" => c.detail, "math" => c.math, _ => c.simple });
                }
                None => {
                    eprintln!("unknown concept: {key}");
                    exit(2)
                }
            }
        }
        Some("run") => {
            let t = args.get(1).map(String::as_str).unwrap_or("");
            let mut p = lessons::Params::default();
            let mut i = 2;
            while i + 1 < args.len() {
                if let Some(k) = args[i].strip_prefix("--") {
                    p.set(&k.replace('-', "_"), &args[i + 1]);
                }
                i += 2;
            }
            match lessons::build(t, &lang, &p) {
                Some(run) => {
                    for (n, fr) in run.frames.iter().enumerate() {
                        let (title, _) = i18n::phase(&lang, fr.phase, &fr.extra);
                        out(&format!("{:>3}  {title}", n + 1));
                        for line in fr.formula.lines() {
                            out(&format!("     {line}"));
                        }
                    }
                }
                None if mindz::TOPICS.contains(&t) => {
                    println!("\"{t}\" runs in the Python app for now: pip install mindz && mindz");
                }
                None => {
                    help(&lang);
                    exit(2)
                }
            }
        }
        _ => help(&lang),
    }
}

#[cfg(feature = "gui")]
fn open_window(lang: &str) {
    if let Err(e) = mindz::gui::run(lang) {
        eprintln!("mindz: {e}");
        exit(1);
    }
}

#[cfg(not(feature = "gui"))]
fn open_window(lang: &str) {
    help(lang);
}
