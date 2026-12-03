#!/usr/bin/env node
// mindz command line (npm): print every step of a run; `mindz gui` opens the desktop app.
import { spawnSync } from "node:child_process";
import { DEFAULT_TEXT, PORTED, TOPICS, bpe, linreg, version } from "./index.js";

const args = process.argv.slice(2);
const VERSION_FLAGS = ["-v", "-V", "--version", "--Version", "-version", "--v", "--V"];
const opt = (name, def) => {
  const i = args.indexOf("--" + name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
};
const help = () =>
  console.log(`mindz ${version}

  mindz topics                                   list the topics
  mindz run linreg [--lr 0.08] [--steps 40] [--noise 0.8] [--seed 3]
  mindz run tokens [--text "..."] [--merges 10] [--lang tr|en]
  mindz gui                                      open the desktop app (needs: pip install mindz)
  mindz -v | -V | --version`);

if (args.some((a) => VERSION_FLAGS.includes(a))) {
  console.log(`mindz ${version}`);
} else if (args[0] === "topics") {
  for (const t of TOPICS) console.log(`${t.padEnd(10)} ${PORTED.includes(t) ? "terminal + desktop" : "desktop app"}`);
} else if (args[0] === "run" && args[1] === "linreg") {
  const r = linreg({ lr: Number(opt("lr", 0.08)), steps: Number(opt("steps", 40)), noise: Number(opt("noise", 0.8)),
                     seed: Number(opt("seed", 3)) });
  console.log(`  k   loss        w         b         ∂L/∂w     ∂L/∂b`);
  for (const s of r.steps)
    console.log(`${String(s.k).padStart(3)}  ${s.loss.toFixed(4).padStart(10)}  ${s.w.toFixed(4).padStart(8)}  ${s.b.toFixed(4).padStart(8)}  ${s.dw.toFixed(4).padStart(8)}  ${s.db.toFixed(4).padStart(8)}`);
  if (r.diverged) console.log("diverged: the learning rate is too large");
} else if (args[0] === "run" && args[1] === "tokens") {
  const lang = opt("lang", "en");
  const r = bpe(opt("text", DEFAULT_TEXT[lang] || DEFAULT_TEXT.en), Number(opt("merges", 10)), lang);
  r.merges.forEach(([a, b, c], i) => console.log(`${String(i + 1).padStart(3)}  ${a} + ${b} → ${a + b}   (${c}×)`));
  console.log(`vocabulary (${r.vocab.length}): ${r.vocab.join(" ")}`);
  console.log(`tokens (${r.tokens.length}): ${r.tokens.join(" | ")}`);
  console.log(`ids: [${r.ids.join(", ")}]`);
} else if (args[0] === "run" && TOPICS.includes(args[1])) {
  console.log(`"${args[1]}" runs in the desktop app: pip install mindz && mindz`);
} else if (args[0] === "gui") {
  for (const py of ["python3", "python", "py"]) {
    const r = spawnSync(py, ["-m", "mindz", "gui"], { stdio: "inherit" });
    if (!r.error) process.exit(r.status ?? 0);
  }
  console.error("mindz desktop app not found: pip install mindz");
  process.exit(1);
} else {
  help();
}
