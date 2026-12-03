# mindz

**Learn AI by watching it think: machine learning, neural networks, tokenization, attention and language models, one operation at a time.**

mindz is an educational desktop app. Every lesson runs a real algorithm with real arithmetic,
records every step and lets you play, pause, step and scrub through it like a video. Every
number on screen is a number the algorithm actually computed; every point, line, neuron,
token and matrix can be clicked for an explanation in plain language, in detail or as a formula.

It belongs with [qubitz](https://github.com/bayramkotan/qubitz) (quantum computing) and
[neurz](https://github.com/bayramkotan/neurz) (RNN, LSTM, GRU and CNN up close).

## What you can watch

| Chapter | Lesson | What is animated |
|---|---|---|
| **Machine learning** | **Linear regression** | the line, the errors and their squares, the loss, the gradient as an arrow on the loss surface, every gradient-descent step; pick a learning rate that is too large and watch it diverge |
| | **K-means** | random centres, every point joining its nearest centre, the centres walking to their group's mean, the regions of the plane, J falling until nothing changes |
| **Deep learning** | **Neural network** | one sample through the network (weighted sum, tanh, sigmoid), the loss, backpropagation flowing back through the weights, then hundreds of epochs bending the decision boundary; at the end, the straight line each hidden neuron draws |
| **Language (NLP)** | **Tokenization (BPE)** | text split into characters, pair counts, merge after merge growing the vocabulary until stems and endings appear, the final token ids; type your own text |
| **Transformer · LLM** | **Self-attention** | embeddings with readable dimensions and a positional encoding, Q, K and V, scores, softmax and the weighted sum row by row, the attention map and arcs between words; switch on the causal mask to see how GPT looks |
| | **Next word** | a small language model: logits, temperature, softmax, top-k, the dice on the cumulative bar, the text growing word by word |

![Linear regression](docs/linreg.png)

- **Playback:** play / pause, step forward and back, jump to start or end, loop, speed 0.25×–8×, a timeline grouped by step that you can click or drag.
- **Click to learn:** every element opens a short bubble; the right panel explains it at three levels (Simple · Detailed · Math) with links to related concepts; hovering shows the exact numbers.
- **Lessons:** a guided lesson per topic, each step jumping to the moment it talks about, with a question at the end.
- **Change everything:** learning rate, steps, noise, number of clusters, dataset, hidden neurons, your own text and sentences, temperature, top-k, seeds. The run is recomputed at once.
- **Turkish and English**, **9 themes**, your own interface and number fonts and text sizes.

![Neural network](docs/network.png)

![Self-attention](docs/attention.png)

![Next word](docs/sampling.png)

## Download (portable, nothing to install)

Every release on the [Releases page](https://github.com/bayramkotan/mindz/releases) carries ready-to-run builds:

| System | File | How to start |
|---|---|---|
| Windows 10/11 | `mindz-<version>-windows-x64.exe` | double-click (SmartScreen: *More info → Run anyway*) |
| Linux x86-64 | `mindz-<version>-linux-x86_64.AppImage` | `chmod +x mindz-*.AppImage && ./mindz-*.AppImage` |
| macOS (Apple silicon) | `mindz-<version>-macos-arm64.zip` | unzip, then right-click `mindz.app` → *Open* (the app is not notarised) |

## Install

The desktop app (Python, PyPI):

```bash
pip install mindz
mindz        # or: mz
```

Python 3.10+ with PySide6 and NumPy; runs on Windows, Linux and macOS.

Gradient descent and the BPE tokenizer also run in the terminal or in your own code, without the window:

```bash
npm install -g mindz         # JavaScript (npm)
mindz run linreg --lr 0.18

cargo install mindz          # Rust (crates.io)
mindz run tokens --text "low lower lowest newer newest" --merges 5
```

```js
import { linreg, bpe } from "mindz";
const r = linreg({ lr: 0.08, steps: 40 });   // r.steps: [{ k, loss, w, b, dw, db }]
const t = bpe("low lower lowest", 4);         // t.merges, t.vocab, t.tokens, t.ids
```

```rust
let r = mindz::linreg(0.08, 40, 0.8, 3);           // r.steps, r.diverged
let t = mindz::bpe("low lower lowest", 4, "en");   // t.merges, t.vocab, t.tokens, t.ids
```

All three packages are called `mindz`. The data come from the same small random generator,
so the JavaScript and Rust results match the Python app number for number (the test suites
check this against `tests/golden.json`). `mindz gui` in the npm and Rust versions opens the
Python desktop app if it is installed.

## Command line

```bash
mz topics                                  # the six lessons
mz run linreg --lr 0.3                     # every step with its numbers (this one diverges)
mz run kmeans --k 4 --seed 9
mz run mlp --dataset spiral --hidden 8 --lr 3
mz run tokens --text "evler evlerde kitaplar kitaplarda" --lang tr
mz run attention --sentence "the small dog brought the big ball" --causal true
mz run sampling --temperature 1.5 --top-k 5
mz concepts                                # every concept key
mz explain temperature --level math        # simple | detail | math
mz update                                  # upgrade with this Python's pip
mz -v
```

`--lang tr` or `--lang en` may stand anywhere on the line; without it the system language is used.

## Keyboard

| Key | Action |
|---|---|
| Space | play / pause |
| ← / → | step back / forward |
| Home / End | start / end |
| + / − | faster / slower |
| L | loop |
| 1 … 6 | choose a topic |
| F1 / F2 / F3 | Simple / Detailed / Math explanations |
| Ctrl+B / Ctrl+E | left / right panel |
| Ctrl+L | lesson |
| Ctrl+, | settings |

## How it works

`src/mindz/core/topics.py` runs each algorithm once and records every operation as a frame
(phase, values, the formula with its own numbers, the concept it explains). The window only
moves through these frames, so pausing, stepping back and scrubbing never recompute anything.
The attention lesson uses a hand-made embedding whose six dimensions have a meaning (noun,
living, verb, pronoun, adjective, function word) plus two for position, and hand-written
W_Q, W_K, W_V, so the attention pattern can be explained; real Transformers learn all of these.
The next-word lesson is a bigram model counted from a small built-in text.

## Development

```bash
git clone https://github.com/bayramkotan/mindz && cd mindz
pip install -e .[dev]
pytest -q                 # Python
npm test                  # JavaScript
cargo test                # Rust
python tools/make_golden.py   # after changing the shared runs
python packaging/build.py     # portable build for this system
```

## License

MIT © 2026 Bayram Kotan. Bundled fonts: Inter and JetBrains Mono (SIL Open Font License).
