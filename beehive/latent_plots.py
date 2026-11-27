"""Latent-space figures (07-13): what the posterior encodes, how the modality experts share it, and what the decoder
makes of it. Statistics use the --eval-split windows (--latent-windows) encoded with all modalities; linear probes
are fitted on --latent-probe-windows training windows. Neighbouring windows overlap by C-1 steps, so the effective
sample size is the number of distinct days: confidence intervals resample whole days.

07_latent_tsne                   t-SNE of the joint posterior mean, coloured by state variables, hour and date
08_latent_dimensions             per dimension: KL to the prior, activity, posterior sigma (joint and single-modality)
09_latent_expert_shares          share of the joint posterior precision held by every expert and by the prior
10_latent_cross_modal_agreement  do the single-modality posteriors place a window at the same point?
11_latent_linear_probes          R² of the current state from every input subset's posterior, day-bootstrap CIs
12_latent_time_dynamics          state variables and the top joint PCs over time, single-modality posteriors projected
13_latent_decoder_traversal      decoded change of every modality along the top joint PCs
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from mmvae import LatentSet, cross_modal_agreement, encode_latents, expert_precision_shares, kl_per_dim
from mmvae.latent import ACTIVE_VARIANCE

from .plots import PALETTE, color, column_quantity, column_scale, column_unit, is_image, save, style
from .run import MAX_COLUMNS_SHOWN, Run, inputs_label

KNN_K = 15


# ---------------------------------------------------------------------------------------------------------------------
# State variables and helpers
# ---------------------------------------------------------------------------------------------------------------------
def state_variables(run: Run, origins: np.ndarray) -> dict[str, np.ndarray]:
    """Physical state at each window's last context step, from *all* prepared modalities and columns (independent of
    the model's inputs, so every model is probed on the same targets): every feature of small modalities, and the
    band level of image modalities. Temperature differences are shown as rates per hour."""
    state = {}
    for name, info in run.dataset.modalities.items():
        values = info.to_physical(run.dataset.data.arrays[name][origins])
        if info.dim > MAX_COLUMNS_SHOWN:
            state[f"{info.label} level [{info.unit}]"] = values.mean(axis=1)
        else:
            for j in range(info.dim):
                state[f"{column_quantity(info, j)} [{column_unit(info, j)}]"] = column_scale(info, j) * values[:, j]
    return state


def _hour_of_day(times: np.ndarray) -> np.ndarray:
    return (times - times.astype("datetime64[D]")).astype("timedelta64[s]").astype(np.float64) / 3600.0


def day_index(times: np.ndarray) -> tuple[np.ndarray, int]:
    """Resampling unit: consecutive 24 h chunks counted from the start of each contiguous run of windows."""
    if times.size == 0:
        return np.zeros(0, dtype=np.int64), 0
    t = times.astype("datetime64[s]").astype(np.int64)
    step = np.diff(t)
    breaks = step > max(1.5 * float(np.median(step)), 300.0) if step.size else np.zeros(0, dtype=bool)
    run_id = np.r_[0, np.cumsum(breaks)]
    run_start = t[np.r_[0, np.flatnonzero(breaks) + 1]][run_id]
    _, index = np.unique(np.stack([run_id, (t - run_start) // 86400], axis=1), axis=0, return_inverse=True)
    index = index.reshape(-1)
    return index, int(index.max()) + 1


def _r2(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """R² along the last axis."""
    sst = ((y - y.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1)
    return 1.0 - ((y - p) ** 2).sum(axis=-1) / np.maximum(sst, 1e-12)


def knn_preservation(x: np.ndarray, embedding: np.ndarray, k: int = KNN_K) -> float:
    """Mean fraction of each point's k nearest latent neighbours that are also its k nearest map neighbours."""
    k = min(k, x.shape[0] - 1)
    a = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]
    b = NearestNeighbors(n_neighbors=k + 1).fit(embedding).kneighbors(embedding, return_distance=False)[:, 1:]
    return float(np.mean([np.intersect1d(p, q, assume_unique=True).size / k for p, q in zip(a, b)]))


def _even_index(n: int, k: int) -> np.ndarray:
    return np.arange(n) if k <= 0 or n <= k else np.linspace(0, n - 1, num=k, dtype=np.int64)


# ---------------------------------------------------------------------------------------------------------------------
# 07 t-SNE
# ---------------------------------------------------------------------------------------------------------------------
def plot_tsne(run: Run, lat: LatentSet, times: np.ndarray, state: dict[str, np.ndarray], path: Path) -> float:
    idx = _even_index(lat.mu.shape[0], run.args.latent_tsne_windows)
    perplexity = float(max(2.0, min(run.args.latent_tsne_perplexity, (idx.size - 1) / 3.0 - 1.0)))
    emb = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=run.args.seed).fit_transform(lat.mu[idx])
    knn = knn_preservation(lat.mu[idx], emb)
    panels = [(name, values[idx], "coolwarm") for name, values in state.items()]
    panels += [("Hour of day", _hour_of_day(times[idx]), "twilight"), ("Date", mdates.date2num(times[idx]), "viridis")]
    ncols = 4
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows), constrained_layout=True, squeeze=False)
    order = np.random.default_rng(run.args.seed).permutation(idx.size)
    for ax, (name, values, cmap) in zip(axes.flat, panels):
        lo, hi = (0, 24) if name == "Hour of day" else np.nanpercentile(values, [1, 99])
        sc = ax.scatter(emb[order, 0], emb[order, 1], c=values[order], cmap=cmap, vmin=lo, vmax=hi, s=2.0, linewidths=0, rasterized=True)
        bar = fig.colorbar(sc, ax=ax, pad=0.01)
        if name == "Date":
            bar.ax.yaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.set(title=name, xticks=[], yticks=[])
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    save(fig, path)
    return knn


# ---------------------------------------------------------------------------------------------------------------------
# 08 dimensions, 09 expert shares, 10 agreement
# ---------------------------------------------------------------------------------------------------------------------
def plot_dimensions(run: Run, lat: LatentSet, order: np.ndarray, path: Path) -> None:
    z = lat.mu.shape[1]
    x = np.arange(z)
    sources = [("joint (inference)", lat.mu, lat.logvar, "black")]
    sources += [(f"{n} only", lat.single(n), lat.subset_logvar[lat.subsets.index((n,))], color(run, n)) for n in run.names if len(run.names) > 1]
    fig, axes = plt.subplots(3, 1, figsize=(max(12, 0.28 * z + 4), 11), sharex=True, constrained_layout=True)
    for i, (label, mu, logvar, c) in enumerate(sources):
        kl = kl_per_dim(mu, logvar)[order]
        var_mu = mu.var(axis=0)[order]
        active = int((var_mu > ACTIVE_VARIANCE).sum())
        if i == 0:
            axes[0].bar(x, kl, color="0.75", edgecolor="black", linewidth=0.4, label=f"{label} (total {kl.sum():.1f} nats)")
        else:
            axes[0].plot(x, kl, marker="o", markersize=3, linewidth=1.0, color=c, label=f"{label} (total {kl.sum():.1f} nats)")
        axes[1].plot(x, var_mu, marker="o", markersize=3, linewidth=1.0, color=c, label=f"{label}: {active}/{z} active")
        axes[2].plot(x, np.exp(0.5 * logvar).mean(axis=0)[order], marker="o", markersize=3, linewidth=1.0, color=c, label=label)
    axes[1].axhline(ACTIVE_VARIANCE, color="0.4", linestyle=":", label=f"active threshold {ACTIVE_VARIANCE}")
    axes[2].axhline(1.0, color="0.4", linestyle=":", label="prior")
    axes[0].set(ylabel="KL to N(0, 1) (nats)", title="Information per latent dimension")
    axes[1].set(ylabel="Var over windows of μ", yscale="log", title="Activity: spread of the posterior mean across windows")
    axes[2].set(ylabel="Mean posterior σ", yscale="log", title="Posterior uncertainty")
    axes[2].set_xticks(x, labels=[str(d) for d in order], fontsize=7 if z > 32 else 9)
    axes[2].set_xlabel("Latent dimension (sorted by joint KL)")
    for ax in axes:
        ax.legend(fontsize=8, ncol=2)
        style(ax)
    save(fig, path)


def plot_expert_shares(run: Run, lat: LatentSet, times: np.ndarray, order: np.ndarray, path: Path) -> np.ndarray:
    shares = expert_precision_shares(lat)
    labels = [*run.names, "prior"]
    colours = [*(color(run, n) for n in run.names), "0.7"]
    z = shares.shape[2]
    fig = plt.figure(figsize=(max(14, 0.28 * z + 4), 10), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1])
    ax = top.subplots()
    per_dim = shares.mean(axis=1)[:, order]
    base = np.zeros(z)
    for k in range(shares.shape[0]):
        ax.bar(np.arange(z), per_dim[k], bottom=base, color=colours[k], label=labels[k], width=0.85)
        base += per_dim[k]
    ax.set_xticks(np.arange(z), labels=[str(d) for d in order], fontsize=7 if z > 32 else 9)
    ax.set(xlim=(-0.6, z - 0.4), ylim=(0, 1), xlabel="Latent dimension (sorted by joint KL)", ylabel="Mean share of joint precision",
           title="Who sets each joint dimension: share of the product-of-experts precision (1/σ² weight of each expert mean)")
    ax.legend(ncol=len(labels), fontsize=9, loc="upper right")
    style(ax)
    left, right = bottom.subplots(1, 2)
    window_share = shares.mean(axis=2)
    for k in range(shares.shape[0]):
        left.hist(window_share[k], bins=np.linspace(0, 1, 51), histtype="step", linewidth=1.6, color=colours[k], density=True,
                  label=f"{labels[k]} (mean {window_share[k].mean():.2f})")
    left.set(xlabel="Dimension-averaged precision share", ylabel="Density", title="Per-window spread of the shares")
    left.legend(fontsize=9)
    style(left)
    hour = np.clip(_hour_of_day(times).astype(int), 0, 23)
    for k in range(shares.shape[0]):
        means = [window_share[k, hour == h].mean() if np.any(hour == h) else np.nan for h in range(24)]
        right.plot(np.arange(24) + 0.5, means, marker="o", markersize=3, color=colours[k], label=labels[k])
    right.set(xlabel="Hour of day", ylabel="Mean precision share", xlim=(0, 24), xticks=range(0, 25, 3), title="Diurnal pattern")
    right.legend(fontsize=9)
    style(right)
    save(fig, path)
    return window_share.mean(axis=1)


def plot_agreement(run: Run, lat: LatentSet, agreement: dict, order: np.ndarray, path: Path) -> None:
    pairs = list(agreement.items())
    ncols = 3
    nrows = -(-len(pairs) // ncols)
    fig = plt.figure(figsize=(18, 4.3 * (nrows + 1)), constrained_layout=True)
    grid = fig.add_gridspec(nrows + 1, ncols)
    keys = (("matched", "same window", "tab:green", "-"), ("shuffled", "random other window", "0.4", "-"),
            ("centred", "same window, centroids aligned", "tab:green", "--"), ("centred_shuffled", "random window, centroids aligned", "0.4", "--"))
    for i, ((a, b), stats) in enumerate(pairs):
        ax = fig.add_subplot(grid[i // ncols, i % ncols])
        values = np.concatenate([stats[k] for k, *_ in keys])
        lo = max(float(values.min()), 1e-6)
        bins = np.geomspace(lo, float(values.max()) * 1.01, 70)
        for key, label, c, ls in keys:
            v = np.maximum(stats[key], lo)
            ax.hist(v, bins=bins, histtype="step", linewidth=1.5, color=c, linestyle=ls, weights=np.full(v.size, 1.0 / v.size),
                    label=f"{label} (mean {stats[key].mean():.2f})")
        ax.set(xscale="log", xlabel="‖μ_a − μ_b‖² / Σ Var[μ_joint]", ylabel="Fraction of windows", title=f"{a} vs {b} | P(same < random, aligned) = {stats['auc']:.3f}")
        ax.legend(fontsize=7)
        style(ax)
    ax = fig.add_subplot(grid[nrows, :])
    for n in run.names:
        uni = lat.single(n)
        r = [np.corrcoef(uni[:, d], lat.mu[:, d])[0, 1] if uni[:, d].std() > 0 and lat.mu[:, d].std() > 0 else np.nan for d in order]
        ax.plot(np.arange(order.size), r, marker="o", markersize=3, color=color(run, n), label=f"{n} only vs joint (median r {np.nanmedian(r):.2f})")
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_xticks(np.arange(order.size), labels=[str(d) for d in order], fontsize=7 if order.size > 32 else 9)
    ax.set(ylim=(-1, 1), xlabel="Latent dimension (sorted by joint KL)", ylabel="Pearson r", title="Per-dimension agreement with the joint mean")
    ax.legend(fontsize=8)
    style(ax)
    save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# 11 probes
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class ProbeResult:
    sources: list[str]
    targets: list[str]
    r2: np.ndarray  # [S, T]
    lo: np.ndarray
    hi: np.ndarray


def block_bootstrap_r2(y: np.ndarray, predictions: np.ndarray, days: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """2.5/97.5 % R² quantiles when whole days are resampled. y [T, N], predictions [S, T, N]."""
    n_days = int(days.max()) + 1 if days.size else 0
    if n_boot <= 0 or n_days < 2:
        nan = np.full(predictions.shape[:2], np.nan)
        return nan, nan
    # Per-day sufficient statistics, so every resample is a matrix product.
    onehot = np.zeros((n_days, y.shape[1]))
    onehot[days, np.arange(y.shape[1])] = 1.0
    n_d = onehot.sum(axis=1)
    sy, syy = onehot @ y.T, onehot @ (y**2).T
    sse = np.einsum("dn,stn->dst", onehot, (y[None] - predictions) ** 2)
    counts = np.random.default_rng(seed).multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n_boot).astype(np.float64)
    n = counts @ n_d
    sst = counts @ syy - (counts @ sy) ** 2 / n[:, None]
    r2 = 1.0 - np.einsum("bd,dst->bst", counts, sse) / np.maximum(sst[:, None, :], 1e-12)
    return np.percentile(r2, 2.5, axis=0), np.percentile(r2, 97.5, axis=0)


def fit_probes(run: Run, train: LatentSet, train_state: dict, lat: LatentSet, state: dict, times: np.ndarray) -> ProbeResult:
    names = list(state)
    y_train = np.stack([train_state[k] for k in names], axis=1)
    y_eval = np.stack([state[k] for k in names], axis=0)
    predictions = np.stack([Ridge(alpha=1.0).fit(train.subset_mu[s], y_train).predict(lat.subset_mu[s]).T for s in range(len(lat.subsets))])
    lo, hi = block_bootstrap_r2(y_eval, predictions, day_index(times)[0], run.args.latent_bootstrap, run.args.seed)
    return ProbeResult([inputs_label(s) for s in lat.subsets], names, _r2(y_eval[None], predictions), lo, hi)


def plot_probes(run: Run, probes: ProbeResult, n_train: int, n_eval: int, n_days: int, path: Path) -> None:
    s, t = probes.r2.shape
    fig, ax = plt.subplots(figsize=(2.3 * t + 4, 0.75 * s + 2.5), constrained_layout=True)
    image = ax.imshow(np.clip(probes.r2, 0, 1), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(probes.r2):
        text = f"{value:.3f}" + (f"\n[{probes.lo[i, j]:.2f}, {probes.hi[i, j]:.2f}]" if np.isfinite(probes.lo[i, j]) else "")
        ax.text(j, i, text, ha="center", va="center", fontsize=8, color="black" if value > 0.6 else "white")
    ax.set_xticks(range(t), labels=[name.replace(" [", "\n[") for name in probes.targets], fontsize=8)
    ax.set_yticks(range(s), labels=probes.sources, fontsize=9)
    ax.set(xlabel="Current state (last context step)", ylabel="Posterior mean of inputs")
    fig.colorbar(image, ax=ax, label="R² (clipped to [0, 1])", pad=0.01)
    save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# 12 time dynamics, 13 traversal
# ---------------------------------------------------------------------------------------------------------------------
def plot_time_dynamics(run: Run, lat: LatentSet, times: np.ndarray, state: dict, pca: PCA, path: Path) -> None:
    n = lat.mu.shape[0]
    step = np.diff(times).astype("timedelta64[s]").astype(np.float64)
    breaks = np.flatnonzero(step > 1.5 * np.median(step)) + 1 if step.size else np.empty(0, dtype=np.int64)

    def gapped(values: np.ndarray) -> np.ndarray:
        return np.insert(values.astype(np.float64), breaks, np.nan)

    x = gapped(np.arange(n))
    n_pc = min(3, pca.n_components_)
    shown = [(k, v) for k, v in state.items() if "tilt" not in k][:4]
    fig, axes = plt.subplots(n_pc + len(shown), 1, figsize=(18, 2.6 * (n_pc + len(shown))), sharex=True, constrained_layout=True)
    for ax, (key, values) in zip(axes, shown):
        ax.plot(x, gapped(values), color="black", linewidth=0.9)
        ax.set(title=key)
    joint_pc = pca.transform(lat.mu)
    single_pc = {m: pca.transform(lat.single(m)) for m in run.names}
    for k in range(n_pc):
        ax = axes[len(shown) + k]
        ax.plot(x, gapped(joint_pc[:, k]), color="black", linewidth=1.3, label="joint")
        for m in run.names:
            ax.plot(x, gapped(single_pc[m][:, k]), color=color(run, m), linewidth=0.7, alpha=0.8, label=f"{m} only")
        ax.set(ylabel=f"PC{k + 1}", title=f"Joint PC{k + 1} ({pca.explained_variance_ratio_[k]:.0%} of joint variance); single-modality posteriors projected")
        ax.legend(fontsize=8, loc="upper left", ncol=len(run.names) + 1)
    starts = np.r_[0, breaks]
    every = max(1, -(-starts.size // 30))
    for ax in axes:
        for b in starts[1:]:
            ax.axvline(b - 0.5, color="0.6", linewidth=0.6, linestyle=":")
        style(ax)
    axes[-1].set_xticks(starts[::every], labels=[str(times[i].astype("datetime64[m]"))[5:16].replace("T", " ") for i in starts[::every]], rotation=45, ha="right", fontsize=8)
    axes[-1].set_xlabel(f"{run.args.eval_split} windows in time order (dotted: gaps between held-out blocks; ticks: block start, MM-DD hh:mm)")
    save(fig, path)


@torch.no_grad()
def plot_decoder_traversal(run: Run, lat: LatentSet, state: dict, pca: PCA, path: Path) -> None:
    coefs = np.linspace(-2.5, 2.5, 11)
    centre = int(np.argmin(np.abs(coefs)))
    r = run.reconstruct_steps
    first, first_label = (r - 1, "step 0") if r > 0 else (0, "step 1")
    n_pc = min(4, pca.n_components_)
    scores = pca.transform(lat.mu)
    names = list(state)
    panels = [(n, "lines") for n in run.names if not is_image(run, n)] + [(n, idx) for n in run.names if is_image(run, n) for idx in ("first", "last")]
    fig, axes = plt.subplots(n_pc, len(panels), figsize=(5.4 * len(panels), 3.5 * n_pc), constrained_layout=True, squeeze=False)
    for k in range(n_pc):
        z = pca.mean_ + coefs[:, None] * np.sqrt(pca.explained_variance_[k]) * pca.components_[k]
        decoded = run.model.decode(torch.as_tensor(z, dtype=torch.float32, device=run.device), run.horizon)
        corr = [abs(np.corrcoef(scores[:, k], state[nm])[0, 1]) if state[nm].std() > 0 else 0.0 for nm in names]
        best = int(np.nanargmax(corr))
        for ax, (name, what) in zip(axes[k], panels):
            info = run.info(name)
            out = decoded[name].cpu().numpy().astype(np.float64)
            # Changes in physical units: the standardisation scale (x10 for dB) without the mean.
            scale = info.scale * (10.0 if info.transform == "log10" else 1.0)
            change = (out - out[centre : centre + 1]) * scale
            if what == "lines":
                for j, column in enumerate(info.columns):
                    for idx, ls, label in ((first, "-", first_label), (-1, "--", f"step {run.horizon}")):
                        ax.plot(coefs, change[:, idx, j], linestyle=ls, marker="o", markersize=3, color=PALETTE[j % len(PALETTE)], label=f"{column}, {label}")
                ax.axhline(0, color="0.5", linewidth=0.7)
                ax.set(xlabel=f"PC{k + 1} (σ)", ylabel=f"Δ {info.label} ({info.unit})")
                ax.legend(fontsize=7)
                style(ax)
            else:
                idx, label = (first, first_label) if what == "first" else (-1, f"step {run.horizon}")
                values = change[:, idx, :]
                lim = float(np.percentile(np.abs(values), 99)) or 1.0
                image = ax.imshow(values.T, aspect="auto", origin="lower", extent=[coefs[0], coefs[-1], 0, info.dim], cmap="coolwarm", vmin=-lim, vmax=lim)
                ticks = np.linspace(0, info.dim - 1, 5).astype(int)
                ax.set_yticks(ticks + 0.5, labels=[info.columns[t] for t in ticks])
                ax.set(xlabel=f"PC{k + 1} (σ)", title=f"Δ {info.label}, {label}")
                fig.colorbar(image, ax=ax, pad=0.01, label=f"Δ {info.unit}")
        axes[k, 0].set_title(f"PC{k + 1} ({pca.explained_variance_ratio_[k]:.0%} var) | strongest correlate:\n{names[best]} (|r| = {corr[best]:.2f})", fontsize=9)
    save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------------
def plot_latent_space(run: Run) -> None:
    """Figures 07-13, the printed latent statistics and latent_summary.csv (one row per statistic: statistic, source,
    target, value, lo, hi), which batteries can collect across runs."""
    args = run.args
    out = args.output_dir
    origins = run.origins(horizon=0, max_windows=args.latent_windows)
    if origins.size < 20:
        print(f"Skipping latent plots: only {origins.size} {args.eval_split} windows.")
        return
    lat = encode_latents(run.model, run.data, origins, run.context_len, args.eval_batch_size, run.device)
    times = run.dataset.times[origins]
    state = state_variables(run, origins)
    _, n_days = day_index(times)
    print(f"\n--- Latent space: {origins.size} {args.eval_split} windows from {n_days} days ---")
    summary: list[dict] = []

    def record(statistic: str, value: float, source: str = "", target: str = "", lo: float = np.nan, hi: float = np.nan) -> None:
        summary.append({"split": args.eval_split, "statistic": statistic, "source": source, "target": target, "value": float(value), "lo": float(lo), "hi": float(hi)})

    order = np.argsort(-kl_per_dim(lat.mu, lat.logvar))
    pca = PCA(n_components=min(4, lat.mu.shape[1])).fit(lat.mu)
    knn = plot_tsne(run, lat, times, state, out / "07_latent_tsne.png")
    active = int((lat.mu.var(axis=0) > ACTIVE_VARIANCE).sum())
    record("tsne_knn_preservation", knn)
    record("active_units", active)
    record("mean_posterior_variance", np.exp(lat.logvar).mean())
    record("kl_nats_total", kl_per_dim(lat.mu, lat.logvar).sum())
    print(f"t-SNE {KNN_K}-NN preservation: {knn:.3f}")
    print(f"Active units (Var[mu] > {ACTIVE_VARIANCE}): {active}/{lat.mu.shape[1]}; mean posterior variance {np.exp(lat.logvar).mean():.4f}")
    plot_dimensions(run, lat, order, out / "08_latent_dimensions.png")
    shares = plot_expert_shares(run, lat, times, order, out / "09_latent_expert_shares.png")
    for name, value in zip([*run.names, "prior"], shares):
        record("precision_share", value, source=name)
    print("Mean share of the joint precision: " + ", ".join(f"{n} {v:.3f}" for n, v in zip([*run.names, "prior"], shares)))
    if len(run.names) > 1:
        agreement = cross_modal_agreement(lat, args.seed)
        plot_agreement(run, lat, agreement, order, out / "10_latent_cross_modal_agreement.png")
        print("Cross-modal distance (same window / random window / same, aligned / random, aligned; P(same < random, aligned)):")
        for (a, b), st in agreement.items():
            record("agreement_auc", st["auc"], source=a, target=b)
            record("distance_same_aligned", st["centred"].mean(), source=a, target=b)
            record("distance_random_aligned", st["centred_shuffled"].mean(), source=a, target=b)
            print(f"  {a:>10s} vs {b:<10s} {st['matched'].mean():7.3f} {st['shuffled'].mean():7.3f} {st['centred'].mean():7.3f} "
                  f"{st['centred_shuffled'].mean():7.3f}   {st['auc']:.3f}")
    if args.eval_split != "train":
        train_origins = run.origins("train", horizon=0, max_windows=args.latent_probe_windows)
        train = encode_latents(run.model, run.data, train_origins, run.context_len, args.eval_batch_size, run.device)
        probes = fit_probes(run, train, state_variables(run, train_origins), lat, state, times)
        plot_probes(run, probes, train_origins.size, origins.size, n_days, out / "11_latent_linear_probes.png")
        print(f"Linear-probe R^2 [95% day-block bootstrap] on {args.eval_split}; columns: " + " | ".join(probes.targets).replace("°", "deg"))
        for i, source in enumerate(probes.sources):
            print(f"  {source:<32s} " + "  ".join(f"{probes.r2[i, j]:.3f} [{probes.lo[i, j]:.2f},{probes.hi[i, j]:.2f}]" for j in range(len(probes.targets))))
            for j, target in enumerate(probes.targets):
                record("probe_r2", probes.r2[i, j], source=source.replace(" + ", "+"), target=target, lo=probes.lo[i, j], hi=probes.hi[i, j])
    plot_time_dynamics(run, lat, times, state, pca, out / "12_latent_time_dynamics.png")
    plot_decoder_traversal(run, lat, state, pca, out / "13_latent_decoder_traversal.png")
    pd.DataFrame(summary).to_csv(out / "latent_summary.csv", index=False, encoding="utf-8")
    print(f"Saved latent plots and latent_summary.csv to {out.resolve()}")
