import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Rng, bpe, linreg, linregData } from "./index.js";

const golden = JSON.parse(readFileSync(new URL("../tests/golden.json", import.meta.url), "utf8"));
const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${a} != ${b}`);

test("random numbers match Python", () => {
  const r = new Rng(42);
  assert.deepEqual(golden.rng42.map(() => r.nextU32()), golden.rng42);
});

test("linear regression data and gradient descent match Python", () => {
  for (const c of golden.linreg) {
    const { x, y } = linregData(c.params.seed, c.params.noise);
    x.forEach((v, i) => close(v, c.x[i], 1e-12));
    y.forEach((v, i) => close(v, c.y[i], 1e-12));
    const r = linreg(c.params);
    assert.equal(r.steps.length, c.steps.length);
    r.steps.forEach((s, i) => {
      close(s.loss, c.steps[i].loss);
      close(s.w, c.steps[i].w);
      close(s.b, c.steps[i].b);
    });
  }
});

test("BPE merges match Python", () => {
  for (const c of golden.tokens) {
    const r = bpe(c.params.text, c.params.merges, c.params.lang);
    assert.deepEqual(r.words, c.words);
    assert.deepEqual(r.merges, c.merges);
    assert.deepEqual(r.split, c.split);
    assert.deepEqual(r.vocab, c.vocab);
  }
});
