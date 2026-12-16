import os
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.datasets import make_moons
from threadpoolctl import threadpool_limits

T = 100
GROUPS = [("DDPM", 100), ("DDIM", 100), ("DDIM", 50),
          ("DDIM", 20), ("DDIM", 10), ("DDIM", 5)]
SEEDS = (101, 202, 303)
FREQUENCIES = np.geomspace(1, 32, 8).astype(np.float32) * (2 * np.pi)


def cosine_schedule(beta_max):
    curve = np.cos(((np.arange(T + 1) / T) + 0.008) / 1.008 * np.pi / 2) ** 2
    beta = np.minimum(1 - curve[1:] / curve[:-1], beta_max)
    return np.r_[1.0, np.cumprod(1 - beta)]


def features(x, t):
    angle = np.asarray(t, dtype=np.float32).reshape(-1, 1) / T * FREQUENCIES
    embedding = np.concatenate((np.sin(angle), np.cos(angle)), axis=1)
    return np.concatenate((x, np.broadcast_to(embedding, (len(x), 16))), axis=1)


class NoiseMLP:
    def __init__(self, rng):
        widths = (18, 64, 64, 64, 2)
        self.weights = [
            rng.normal(0, (2 / (a + b)) ** 0.5, (a, b)).astype(np.float32)
            for a, b in zip(widths, widths[1:])
        ]
        self.biases = [np.zeros(b, dtype=np.float32) for b in widths[1:]]
        self.params = self.weights + self.biases
        self.first = [np.zeros_like(p) for p in self.params]
        self.second = [np.zeros_like(p) for p in self.params]

    def forward(self, x):
        hidden = [x]
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            hidden.append(np.tanh(hidden[-1] @ w + b))
        return hidden[-1] @ self.weights[-1] + self.biases[-1], hidden

    def train_step(self, x, noise, step):
        predicted, hidden = self.forward(x)
        error = predicted - noise
        grad = 2 / error.size * error
        dw, db = [], []
        for layer in reversed(range(len(self.weights))):
            dw.insert(0, hidden[layer].T @ grad)
            db.insert(0, grad.sum(axis=0))
            if layer:
                grad = (grad @ self.weights[layer].T) * (1 - hidden[layer] ** 2)
        lr = 0.001 * (1 - 0.999 ** step) ** 0.5 / (1 - 0.9 ** step)
        for param, m, v, g in zip(self.params, self.first, self.second, dw + db):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g ** 2
            param -= lr * m / (np.sqrt(v) + 1e-8)
        return float(np.mean(error ** 2))


def sample(model, start, rng, alpha_bar, method, steps):
    # Including T and 1 gives exactly 'steps' model evaluations and ends at x_0.
    grid = np.rint(np.linspace(T, 1, steps)).astype(int)
    x = start
    for t, s in zip(grid, np.r_[grid[1:], 0]):
        a, b = alpha_bar[t], alpha_bar[s]
        eps, _ = model.forward(features(x, t))
        if method == "DDPM":
            beta = 1 - a / b
            mean = (x - beta / np.sqrt(1 - a) * eps) / np.sqrt(1 - beta)
            variance = beta * (1 - b) / (1 - a)
            x = mean + np.sqrt(variance) * rng.standard_normal(x.shape, dtype=np.float32) if s else mean
        else:
            # Deterministic DDIM, eta = 0.
            x0 = (x - np.sqrt(1 - a) * eps) / np.sqrt(a)
            x = np.sqrt(b) * x0 + np.sqrt(1 - b) * eps
    return x


def kernel(x, y, sigma):
    return np.exp(-cdist(x, y, "sqeuclidean") / (2 * sigma ** 2)).mean()


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    raw, _ = make_moons(5000, noise=0.06, random_state=11)
    ref_raw, _ = make_moons(args.samples, noise=0.06, random_state=23)
    center, scale = raw.mean(0), raw.std(0)
    train = ((raw - center) / scale).astype(np.float32)
    ref = ((ref_raw - center) / scale).astype(np.float32)
    sigma = float(np.median(pdist(train[:1000])))
    ref_kernel = kernel(ref, ref, sigma)
    alpha_bar = cosine_schedule(args.beta_max)
    rng = np.random.default_rng(17)
    model = NoiseMLP(rng)

    started = perf_counter()
    losses = []
    for step in range(1, args.iterations + 1):
        data = train[rng.integers(0, len(train), 256)]
        t = rng.integers(1, T + 1, len(data))
        a = alpha_bar[t, None].astype(np.float32)
        eps = rng.standard_normal(data.shape, dtype=np.float32)
        xt = np.sqrt(a) * data + np.sqrt(1 - a) * eps
        losses.append(model.train_step(features(xt, t), eps, step))
    train_seconds = perf_counter() - started
    np.savetxt(out / "loss.csv", np.c_[np.arange(1, len(losses) + 1), losses],
               delimiter=",", header="iteration,noise_mse", comments="")
    weights = {f"w{i}": p for i, p in enumerate(model.weights)}
    biases = {f"b{i}": p for i, p in enumerate(model.biases)}
    np.savez_compressed(out / "weights.npz", **weights, **biases, alpha_bar=alpha_bar,
                        center=center, scale=scale)

    plots = {}
    rows = []
    generated = {"reference": ref}
    warmup = np.random.default_rng(0)
    for method, steps in GROUPS:
        sample(model, warmup.standard_normal(ref.shape, dtype=np.float32),
               warmup, alpha_bar, method, steps)
    for seed in SEEDS:
        start = np.random.default_rng(seed).standard_normal(ref.shape, dtype=np.float32)
        order = np.random.default_rng(seed + 1).permutation(len(GROUPS))
        for index in order:
            method, steps = GROUPS[index]
            noise = np.random.default_rng(seed + 10000)
            started = perf_counter()
            x = sample(model, start, noise, alpha_bar, method, steps)
            elapsed = perf_counter() - started
            if not np.isfinite(x).all():
                raise RuntimeError(f"Nonfinite samples: {method}, {steps}, {seed}")
            mmd2 = kernel(x, x, sigma) + ref_kernel - 2 * kernel(x, ref, sigma)
            rows.append(dict(method=method, steps=steps, seed=seed,
                             mmd2=mmd2, seconds=elapsed))
            generated[f"{method}_{steps}_{seed}"] = x
            if seed == SEEDS[0]:
                plots[method, steps] = x
    np.savez_compressed(out / "samples.npz", **generated)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for method, steps in GROUPS:
        group = [row for row in rows if (row["method"], row["steps"]) == (method, steps)]
        mmd = [row["mmd2"] for row in group]
        times = [row["seconds"] for row in group]
        summary.append(dict(method=method, steps=steps, mmd2_mean=np.mean(mmd),
                            mmd2_sd=np.std(mmd, ddof=1), seconds_mean=np.mean(times),
                            seconds_sd=np.std(times, ddof=1)))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    metadata = dict(python=platform.python_version(), numpy=np.__version__,
                    cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                    blas_threads=1, train_samples=len(train), generated_per_seed=len(ref),
                    iterations=args.iterations, beta_max=args.beta_max, parameters=sum(p.size for p in model.params),
                    alpha_bar_T=alpha_bar[-1], snr_T=alpha_bar[-1] / (1 - alpha_bar[-1]),
                    rbf_sigma=sigma, train_seconds=train_seconds)
    (out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    make_figures(out, train, ref, plots, losses, alpha_bar, summary)


def make_figures(out, train, ref, plots, losses, alpha_bar, summary):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey=True,
                             constrained_layout=True)
    panels = [("Independent reference", ref)] + [
        (f"{method} / {steps} steps", plots[method, steps]) for method, steps in GROUPS
    ]
    for ax, (label, data) in zip(axes.flat, panels):
        ax.scatter(*data.T, s=6, alpha=0.6, color="#276781", linewidths=0)
        outside = np.any(np.abs(data) > 4, axis=1).sum()
        if outside:
            ax.text(0.98, 0.03, f"{outside}/{len(data)} outside",
                    transform=ax.transAxes, ha="right", color="#8c3d17", fontsize=8)
        ax.set(title=label, xlim=(-4, 4), ylim=(-4, 4), aspect="equal")
    axes.flat[-1].axis("off")
    fig.supxlabel("Standardized x")
    fig.supylabel("Standardized y")
    fig.savefig(out / "distributions.png", dpi=170)
    plt.close(fig)

    rng = np.random.default_rng(37)
    points = train[:700]
    eps = rng.standard_normal(points.shape)
    fig, axes = plt.subplots(1, 4, figsize=(10, 3), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, t in zip(axes, (0, 25, 50, 100)):
        a = alpha_bar[t]
        xt = np.sqrt(a) * points + np.sqrt(1 - a) * eps
        ax.scatter(*xt.T, s=5, alpha=0.55, color="#276781", linewidths=0)
        ax.set(title=f"t = {t}", xlim=(-4, 4), ylim=(-4, 4), aspect="equal")
    fig.savefig(out / "forward.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
    ax.plot(np.arange(1, len(losses) + 1), losses, alpha=0.22, color="#276781")
    window = min(50, len(losses))
    smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
    ax.plot(np.arange(window, len(losses) + 1), smoothed, color="#276781",
            label=f"{window}-iteration rolling mean")
    ax.set(xlabel="Iteration", ylabel="Noise prediction MSE")
    ax.legend(frameon=False)
    fig.savefig(out / "loss.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), constrained_layout=True)
    for ax, name, label, factor in zip(axes, ("mmd2", "seconds"),
                                       ("RBF MMD squared", "Sampling time (ms)"), (1, 1000)):
        ddim = [row for row in reversed(summary) if row["method"] == "DDIM"]
        baseline = summary[0]
        ax.errorbar([row["steps"] for row in ddim],
                    [factor * row[f"{name}_mean"] for row in ddim],
                    yerr=[factor * row[f"{name}_sd"] for row in ddim],
                    color="#276781", marker="o", capsize=3, label="DDIM")
        ax.errorbar([100], [factor * baseline[f"{name}_mean"]],
                    yerr=[factor * baseline[f"{name}_sd"]],
                    color="#a14e17", marker="D", capsize=3, label="DDPM")
        ax.set(xlabel="Sampling steps", ylabel=label, xticks=[5, 10, 20, 50, 100])
        ax.legend(frameon=False)
    fig.savefig(out / "quality_speed.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--beta-max", type=float, default=0.3)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.iterations < 1 or args.samples < 2:
        parser.error("Require at least 1 iteration and 2 samples.")
    if not 0 < args.beta_max < 1:
        parser.error("--beta-max must be between 0 and 1.")
    with threadpool_limits(limits=1):
        run(args)