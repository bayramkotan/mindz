//! mindz command line (crates.io): print every step of a run; `mindz gui` opens the desktop app.
use std::process::{exit, Command};

fn help() {
    println!(
        "mindz {}\n\n  mindz topics                                   list the topics\n  mindz run linreg [--lr 0.08] [--steps 40] [--noise 0.8] [--seed 3]\n  mindz run tokens [--text \"...\"] [--merges 10] [--lang tr|en]\n  mindz gui                                      open the desktop app (needs: pip install mindz)\n  mindz -v | -V | --version",
        mindz::VERSION
    );
}

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == &format!("--{name}")).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    match opt(args, name) {
        Some(v) => v.parse().unwrap_or_else(|_| {
            eprintln!("bad value for --{name}: {v}");
            exit(2)
        }),
        None => default,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let version_flags = ["-v", "-V", "--version", "--Version", "-version", "--v", "--V"];
    if args.iter().any(|a| version_flags.contains(&a.as_str())) {
        println!("mindz {}", mindz::VERSION);
        return;
    }
    match (args.first().map(String::as_str), args.get(1).map(String::as_str)) {
        (Some("topics"), _) => {
            for t in mindz::TOPICS {
                let where_ = if mindz::PORTED.contains(&t) { "terminal + desktop" } else { "desktop app" };
                println!("{t:<10} {where_}");
            }
        }
        (Some("run"), Some("linreg")) => {
            let r = mindz::linreg(num(&args, "lr", 0.08), num(&args, "steps", 40), num(&args, "noise", 0.8),
                                  num(&args, "seed", 3));
            println!("  k   loss        w         b         ∂L/∂w     ∂L/∂b");
            for s in &r.steps {
                println!("{:>3}  {:>10.4}  {:>8.4}  {:>8.4}  {:>8.4}  {:>8.4}", s.k, s.loss, s.w, s.b, s.dw, s.db);
            }
            if r.diverged {
                println!("diverged: the learning rate is too large");
            }
        }
        (Some("run"), Some("tokens")) => {
            let lang = opt(&args, "lang").unwrap_or("en");
            let default = if lang == "tr" { mindz::DEFAULT_TEXT_TR } else { mindz::DEFAULT_TEXT_EN };
            let r = mindz::bpe(opt(&args, "text").unwrap_or(default), num(&args, "merges", 10), lang);
            for (i, (a, b, c)) in r.merges.iter().enumerate() {
                println!("{:>3}  {a} + {b} → {a}{b}   ({c}×)", i + 1);
            }
            println!("vocabulary ({}): {}", r.vocab.len(), r.vocab.join(" "));
            println!("tokens ({}): {}", r.tokens.len(), r.tokens.join(" | "));
            println!("ids: {:?}", r.ids);
        }
        (Some("run"), Some(t)) if mindz::TOPICS.contains(&t) => {
            println!("\"{t}\" runs in the desktop app: pip install mindz && mindz");
        }
        (Some("gui"), _) => {
            for py in ["python3", "python", "py"] {
                if let Ok(status) = Command::new(py).args(["-m", "mindz", "gui"]).status() {
                    exit(status.code().unwrap_or(0));
                }
            }
            eprintln!("mindz desktop app not found: pip install mindz");
            exit(1);
        }
        _ => help(),
    }
}
