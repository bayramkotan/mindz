"""Reinforcement learning and generative diffusion, recorded step by step.

    qlearn     Q-learning on a 5×5 grid world: ε-greedy steps, the update rule, the policy
    diffusion  noise added step by step (forward) and removed step by step (reverse, DDIM)
               with the ideal denoiser of the training set, for 2-D points or tiny pictures
"""
from __future__ import annotations

import math

import numpy as np

from .trace import Recorder, Trace

# ====================================================================== Q-learning
N = 5
START = (4, 0)
GOAL = (0, 4)
PITS = [(1, 1), (2, 3), (3, 1), (1, 3)]
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # up, right, down, left
ARROWS = "↑→↓←"
STEP_R, GOAL_R, PIT_R = -0.04, 1.0, -1.0
ALPHA, GAMMA = 0.5, 0.9
QL_SNAPS = [2, 3, 5, 10, 20, 40, 80, 150, 250, 400]


def env_step(s, a):
    r, c = s[0] + ACTIONS[a][0], s[1] + ACTIONS[a][1]
    if not (0 <= r < N and 0 <= c < N):
        r, c = s
    s2 = (r, c)
    if s2 == GOAL:
        return s2, GOAL_R, True
    if s2 in PITS:
        return s2, PIT_R, True
    return s2, STEP_R, False


def greedy_path(Q, limit=20):
    s, path = START, [START]
    for _ in range(limit):
        a = int(np.argmax(Q[s]))
        s, _, done = env_step(s, a)
        path.append(s)
        if done:
            break
    return path


def build_qlearn(epsilon=0.2, seed=1) -> Trace:
    eps = float(epsilon)
    rng = np.random.default_rng(int(seed))
    Q = np.zeros((N, N, 4))
    rec = Recorder()
    rec.set(Q=Q)
    rec.add("ql_world", -1, ["grid"], [], f"S = 5×5,  A = {{↑ → ↓ ←}},  r = +1 / −1 / {STEP_R}",
            "reinforcement", s=START, path=[])
    returns = []
    ep = 0

    def episode(record: bool):
        nonlocal Q
        s = START
        total = 0.0
        trail = [s]
        for k in range(60):
            explore = rng.uniform() < eps
            a = int(rng.integers(4)) if explore else int(np.argmax(Q[s] + rng.uniform(0, 1e-6, 4)))
            s2, r, done = env_step(s, a)
            target = r + (0.0 if done else GAMMA * float(np.max(Q[s2])))
            old = float(Q[s][a])
            Q[s][a] = old + ALPHA * (target - old)
            total += r
            trail.append(s2)
            if record and k < 10:
                rec.set(Q=Q)
                rec.add("ql_step", 1, ["agent", "q"], ["move"],
                        f"Q({s},{ARROWS[a]}) ← {old:.3f} + {ALPHA}·({r:+.2f} + {GAMMA}·{0.0 if done else float(np.max(Q[s2])):.3f} − {old:.3f})"
                        f" = {Q[s][a]:.3f}", "q_update" if k else "epsilon_greedy",
                        s=s, s2=s2, a=ARROWS[a], ai=a, r=f"{r:+.2f}", explore=explore, path=list(trail),
                        kind="explore" if explore else "exploit", q=f"{Q[s][a]:.3f}")
            s = s2
            if done:
                break
        return total, trail

    total, trail = episode(True)
    returns.append(total)
    ep = 1
    rec.set(Q=Q, ret=np.array(returns))
    rec.add("ql_episode", 1, ["q", "policy"], [], f"#1   G = {total:.2f}   T = {len(trail) - 1}", "episode",
            ep=1, ret=f"{total:.2f}", path=trail, s=trail[-1])
    for target in QL_SNAPS:
        while ep < target:
            total, trail = episode(False)
            returns.append(total)
            ep += 1
        rec.set(Q=Q, ret=np.array(returns))
        rec.add("ql_episode", ep, ["q", "policy"], [], f"#{ep}   G = {total:.2f}   T = {len(trail) - 1}   "
                f"mean₁₀(G) = {np.mean(returns[-10:]):.2f}", "episode", ep=ep, ret=f"{total:.2f}", path=trail, s=trail[-1])
    path = greedy_path(Q)
    ok = path[-1] == GOAL
    rec.add("ql_done", ep + 1, ["q", "policy", "best"], [], "π(s) = argmaxₐ Q(s, a)   " + ("→ goal" if ok else "→ ✗"),
            "policy", path=path, s=path[-1], steps=len(path) - 1, ok=ok)
    return Trace("qlearn", rec.frames, {"eps": eps})


# ====================================================================== diffusion
T_STEPS = 60
FWD = [0, 3, 8, 15, 25, 38, 60]
REV = [60, 50, 40, 30, 22, 15, 9, 4, 0]

_ICONS = {
    "heart": ["............", ".###....###.", "#####..#####", "############", "############", "############",
              ".##########.", "..########..", "...######...", "....####....", ".....##.....", "............"],
    "smile": ["....####....", "..##....##..", ".#........#.", ".#..#..#...#", "#..........#", "#..........#",
              "#.#......#.#", "#..#....#..#", ".#..####..#.", ".#........#.", "..##....##..", "....####...."],
    "star": [".....##.....", ".....##.....", "....####....", "....####....", "############", ".##########.",
             "...######...", "...######...", "..###..###..", "..##....##..", ".##......##.", "............"],
    "house": [".....##.....", "....####....", "...######...", "..########..", ".##########.", "############",
              ".#........#.", ".#.##..##.#.", ".#.##..##.#.", ".#........#.", ".#...##...#.", ".##########."],
}


def schedule():
    beta = np.linspace(1e-4, 0.12, T_STEPS)
    return np.r_[1.0, np.cumprod(1 - beta)]          # ᾱ_0 … ᾱ_T


def diff_data(shape: str, seed: int):
    rng = np.random.default_rng(seed)
    if shape == "images":
        X = np.array([[1.0 if ch == "#" else -1.0 for row in _ICONS[k] for ch in row] for k in _ICONS])
        return X
    n = 400
    if shape == "ring":
        t = rng.uniform(0, 2 * math.pi, n)
        X = np.c_[np.cos(t), np.sin(t)] * 1.2 + rng.normal(0, 0.05, (n, 2))
    elif shape == "moons":
        t = rng.uniform(0, math.pi, n // 2)
        a = np.c_[np.cos(t), np.sin(t)]
        b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
        X = (np.vstack([a, b]) - [0.5, 0.25]) * 1.25 + rng.normal(0, 0.05, (n, 2))
    else:
        t = np.sqrt(rng.uniform(0.04, 1, n)) * 3.2 * math.pi
        X = np.c_[t * np.cos(t), t * np.sin(t)] / (3.2 * math.pi) * 1.6 + rng.normal(0, 0.03, (n, 2))
    return X


def ideal_x0(xt, X0, abar):
    """E[x₀ | x_t] when x₀ is drawn from the training set: a softmax-weighted mean of the training points."""
    d = ((xt[:, None, :] - math.sqrt(abar) * X0[None, :, :]) ** 2).sum(axis=2)
    w = -d / (2 * (1 - abar) + 1e-12)
    w -= w.max(axis=1, keepdims=True)
    w = np.exp(w)
    w /= w.sum(axis=1, keepdims=True)
    return w @ X0


def build_diffusion(shape="spiral", seed=2, data=None) -> Trace:
    if data and shape != "images":
        X0 = np.array(data, float)[:, :2]
    else:
        X0 = diff_data(shape, int(seed))
    ab = schedule()
    rng = np.random.default_rng(int(seed) + 9)
    images = shape == "images"
    rec = Recorder()
    rec.set(x=X0, ab=ab)
    rec.add("df_data", -1, ["x"], [], f"N = {len(X0)}   x ∈ ℝ^{X0.shape[1]}", "generative",
            n=len(X0), tt=0)
    # forward: one noisy copy of each training item
    eps = rng.normal(size=X0.shape)
    for t in FWD[1:]:
        xt = math.sqrt(ab[t]) * X0 + math.sqrt(1 - ab[t]) * eps
        rec.set(x=xt)
        rec.add("df_forward", t, ["x", "sched"], ["noise"],
                f"x_t = √ᾱ_t·x₀ + √(1 − ᾱ_t)·ε = {math.sqrt(ab[t]):.3f}·x₀ + {math.sqrt(1 - ab[t]):.3f}·ε",
                "forward_diffusion", tt=t, s=f"{math.sqrt(ab[t]):.2f}", nz=f"{math.sqrt(1 - ab[t]):.2f}")
    m = 6 if images else 300
    x = rng.normal(size=(m, X0.shape[1]))
    rec.set(x=x, x0hat=np.full_like(x, np.nan))
    rec.add("df_noise", T_STEPS, ["x"], [], f"x_T ~ N(0, I),   m = {m}", "reverse_diffusion", m=m, tt=T_STEPS)
    for t0, t1 in zip(REV, REV[1:]):
        # DDIM (deterministic) steps from t0 down to t1, one schedule step at a time
        for t in range(t0, t1, -1):
            x0h = ideal_x0(x, X0, ab[t])
            e = (x - math.sqrt(ab[t]) * x0h) / math.sqrt(1 - ab[t])
            x = math.sqrt(ab[t - 1]) * x0h + math.sqrt(1 - ab[t - 1]) * e
        rec.set(x=x, x0hat=ideal_x0(x, X0, ab[max(t1, 1)]) if t1 > 0 else x)
        rec.add("df_reverse", t1, ["x", "sched", "x0hat"], ["denoise"],
                f"x̂₀ = D(x_t, t);   x_(t−1) = √ᾱ_(t−1)·x̂₀ + √(1 − ᾱ_(t−1))·ε̂   (t: {t0} → {t1})", "denoiser",
                tt=t1, a=t0, b=t1)
    if images:
        near = [int(np.argmin(((X0 - s) ** 2).sum(axis=1))) for s in x]
        rec.add("df_done", -2, ["x"], [], "argminᵢ ‖x − x⁽ⁱ⁾‖ → " + ", ".join(list(_ICONS)[k] for k in near),
                "memorization", tt=0)
    else:
        d = np.sqrt(((x[:, None, :] - X0[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        rec.add("df_done", -2, ["x"], [], f"mean minᵢ ‖x − x⁽ⁱ⁾‖ = {d.mean():.3f}", "memorization",
                tt=0)
    return Trace("diffusion", rec.frames, {"shape": shape, "images": images, "ab": ab, "data": X0})
