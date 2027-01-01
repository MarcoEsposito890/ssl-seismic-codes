"""Figures of the notebooks, in the style of the paper. Encoders and decoders come from completed runs."""

from __future__ import annotations

import logging
import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.metrics import silhouette_score

from . import pipeline
from .data.augment import build_augmentation
from .data.datasets import ContrastivePairDataset
from .data.splits import sample_label_subset
from .data.windows import detrend
from .eval.codes import Binarizer
from .models import build_encoder
from .runs import set_seed
from .ssl import build_pretraining, variant_config

logging.getLogger("fontTools").setLevel(logging.ERROR)   # messages about system fonts when saving PDFs

# colours, markers and rcParams of the figures in the paper; the two basic methods take the lighter tint
METHODS = {
    "mae-stft": {"color": "#1f77b4", "marker": "o", "label": "MAE (STFT)"},
    "simclr-freqmask": {"color": "#ff7f0e", "marker": "s", "label": "SimCLR (freq. mask)"},
    "mae": {"color": "#aec7e8", "marker": "o", "label": "MAE"},
    "simclr": {"color": "#ffbb78", "marker": "s", "label": "SimCLR"},
    "handcrafted": {"color": "#9467bd", "marker": "D", "label": "Band energies"},
    "raw": {"color": "#d62728", "marker": "v", "label": "Raw samples"},
    "scratch": {"color": "#7f7f7f", "marker": "^", "label": "Scratch"},
}
CATEGORICAL = ["#7f7f7f", "#1f77b4", "#ff7f0e"]                        # noise, P, S
SEQUENTIAL = ["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]   # ordered classes, light to dark
ONE_COL, TWO_COL = 3.5, 7.16
REF = "0.55"
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.titlelocation": "left",
    "axes.titlepad": 4, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3,
    "ytick.major.size": 3, "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False,
    "legend.handlelength": 2.0, "figure.dpi": 130, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
}


@contextmanager
def paper_style():
    with mpl.rc_context(STYLE):
        yield


def method_label(name: str) -> str:
    return METHODS[name]["label"]


def save(fig, path) -> None:
    """Vector PDF with embedded TrueType fonts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with paper_style():
        fig.savefig(path)


def _panel_title(ax, letter: str, text: str) -> None:
    ax.set_title(f"$\\bf{{({letter})}}$  {text}", loc="left")


# -- representations -------------------------------------------------------
def sample_index(data, max_n: int, split: str = "test", seed: int = 0) -> np.ndarray:
    """Rows of a class-stratified sample. It does not depend on the encoder."""
    pool = data.items[data.items["split"] == split]
    rng = np.random.default_rng(seed)
    per_class = max(1, max_n // data.n_classes)
    picked = [np.sort(rng.choice(c.index.to_numpy(), size=min(per_class, len(c)), replace=False))
              for _, c in pool.groupby("label", sort=True)]
    return np.sort(np.concatenate(picked))


def embeddings(cfg, encoders: dict, data, idx) -> dict[str, np.ndarray]:
    """Frozen representations of the same windows for each encoder {name: run}."""
    out = {}
    for name, ref in encoders.items():
        set_seed(0)   # weights of "scratch"
        enc, _, _ = pipeline._load_encoder(cfg, str(ref), data.x.shape[1:])
        out[name], _ = pipeline._embed_idx(cfg, enc, data, idx)
    return out


# -- 1. MAE reconstructions ------------------------------------------------
def load_mae(cfg, method: str, seed: int, runs_dir):
    """Encoder and decoder of a pretraining run, or None if no run has `decoder.pt`."""
    cfg = variant_config(cfg, method)
    cfg.paths.runs_dir = str(runs_dir)
    runs = pipeline.find_runs(cfg, "pretrain", "decoder.pt", method=method, seed=seed)
    if not runs:
        return None
    state = torch.load(runs[-1] / "encoder.pt", map_location="cpu", weights_only=False)
    shape = state["input_shape"]
    encoder = build_encoder(cfg, n_channels=shape[0], n_samples=shape[1])
    module, _ = build_pretraining(method, cfg, encoder, np.zeros((1, *shape), dtype=np.float32), None, seed)
    decoder = torch.load(runs[-1] / "decoder.pt", map_location="cpu", weights_only=False)["decoder"]
    module.load_state_dict({**{f"encoder.{k}": v for k, v in state["encoder"].items()}, **decoder})
    return module.eval()


@torch.no_grad()
def reconstruct(module, x: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(windows with the hidden patches replaced by the prediction, mask). Same seed, same mask."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    torch.manual_seed(seed)
    pred, mask = module.reconstruct(t)
    patches = torch.where(mask.unsqueeze(-1), pred, module.patchify_target(t))
    return module.unpatchify(patches).numpy(), mask.numpy()


def _spectrogram(w: np.ndarray, n_fft: int = 128, hop: int = 8) -> np.ndarray:
    s = torch.stft(torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)), n_fft=n_fft, hop_length=hop,
                   window=torch.hann_window(n_fft), center=True, return_complex=True).abs()
    return 20 * np.log10(s.numpy() + 1e-3)


def plot_reconstructions(modules: dict, x: np.ndarray, titles, sampling_rate: int, seed: int = 0, component: int = 0):
    """For each window: waveform and spectrogram, original and one column per model. Hidden patches in grey."""
    outputs = {name: reconstruct(m, x, seed) for name, m in modules.items()}
    mask = next(iter(outputs.values()))[1]
    columns = [("Original", x)] + [(method_label(n), rec) for n, (rec, _) in outputs.items()]
    seconds = x.shape[-1] / sampling_rate
    t = np.arange(x.shape[-1]) / sampling_rate
    edges = np.linspace(0, seconds, mask.shape[1] + 1)
    with paper_style():
        fig, axes = plt.subplots(2 * len(x), len(columns), figsize=(TWO_COL, 2.3 * len(x)), squeeze=False,
                                 sharex=True, layout="constrained")
        for i in range(len(x)):
            lim = 1.05 * np.abs(x[i, component]).max()
            top = _spectrogram(x[i, component]).max()
            for j, (label, waves) in enumerate(columns):
                ax, sx = axes[2 * i, j], axes[2 * i + 1, j]
                for k in np.flatnonzero(mask[i]):
                    ax.axvspan(edges[k], edges[k + 1], color="0.9", lw=0)
                if j:
                    ax.plot(t, x[i, component], color="0.6", lw=0.5)
                ax.plot(t, waves[i, component], color="0.15" if j == 0 else "#d62728", lw=0.6)
                ax.set_ylim(-lim, lim)
                ax.set_yticks([])
                im = sx.imshow(_spectrogram(waves[i, component]), origin="lower", aspect="auto", cmap="magma",
                               extent=(0, seconds, 0, sampling_rate / 2), vmin=top - 60, vmax=top)
                _panel_title(ax, "abcdefghijklmnopqrstuvwxyz"[i * len(columns) + j],
                             f"{titles[i]}, original" if j == 0 else label)
                if j == 0:
                    sx.set_ylabel("Hz")
                else:
                    sx.set_yticklabels([])
            fig.colorbar(im, ax=axes[2 * i + 1, :], label="dB", pad=0.01)
        for ax in axes[-1]:
            ax.set_xlabel("Time [s]")
        axes[0, 0].set_xlim(0, seconds)
    return fig


# -- 2. maps ---------------------------------------------------------------
def silhouette(h: np.ndarray, labels) -> float:
    """Cosine silhouette in the original space."""
    return float(silhouette_score(np.asarray(h), np.asarray(labels), metric="cosine"))


def project(h: np.ndarray, metric: str = "cosine", seed: int = 0) -> np.ndarray:
    """2D UMAP: cosine for float representations, Hamming for codes (the distances used by the kNN)."""
    import umap

    x = np.asarray(h, dtype=bool if metric == "hamming" else np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module="umap")
        return umap.UMAP(n_components=2, metric=metric, n_neighbors=min(30, len(x) - 1), min_dist=0.15,
                         random_state=seed, n_jobs=1).fit_transform(x)


def palette(n: int, ordered: bool) -> np.ndarray:
    if not ordered:
        return np.array(CATEGORICAL[:n])
    return np.array(SEQUENTIAL)[np.linspace(0, len(SEQUENTIAL) - 1, n).round().astype(int)]


def class_labels(info: dict) -> list[str]:
    """Class names of a task for the legends."""
    if "bin_edges_km" in info:
        e = [f"{v:.0f}" for v in info["bin_edges_km"]]
        return [f"< {e[0]} km", *(f"{a}–{b}" for a, b in zip(e[:-1], e[1:])), f"> {e[-1]} km"]
    if "bin_edges" in info:
        e = [f"{v:.1f}" for v in info["bin_edges"]]
        return [f"< {e[0]}", *(f"{a}–{b}" for a, b in zip(e[:-1], e[1:])), f"≥ {e[-1]}"]
    return [n.capitalize() for n in info["class_names"]]


def umap_grid(maps: dict, rows, cols, legends, width: float = TWO_COL, row_height: float = 1.75, legend_cols: int = 3):
    """Grid of maps, `maps[(row, col)] = (xy, classes, legend index, note)`.

    `legends`: (title, class names, ordered), spread along the bottom.
    """
    with paper_style():
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(width, row_height * len(rows) + 0.5), squeeze=False)
        for k, (ax, (rkey, ckey)) in enumerate(zip(axes.flat, [(r, c) for r, _ in rows for c, _ in cols])):
            xy, values, which, note = maps[(rkey, ckey)]
            values = np.asarray(values, dtype=int)
            _, names, ordered = legends[which]
            order = np.random.default_rng(0).permutation(len(values))
            colors = palette(len(names), ordered)[values[order]]
            ax.scatter(xy[order, 0], xy[order, 1], c=colors, s=2.2, lw=0, alpha=0.85, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            if k < len(cols):
                ax.set_title(cols[k][1], loc="center")
            if k % len(cols) == 0:
                ax.set_ylabel(rows[k // len(cols)][1])
            ax.text(0.0, 1.0, f"({'abcdefghijklmnopqrstuvwxyz'[k]})", transform=ax.transAxes, fontweight="bold",
                    va="top")
            if note:
                ax.text(1.0, 0.0, note, transform=ax.transAxes, fontsize=6, color="0.3", ha="right", va="bottom")
        height = fig.get_size_inches()[1]
        fig.tight_layout(rect=(0, 0.5 / height, 1, 1), h_pad=0.4, w_pad=0.4)
        for j, (title, names, ordered) in enumerate(legends):
            handles = [Line2D([], [], ls="", marker="o", ms=4, color=c, label=k)
                       for c, k in zip(palette(len(names), ordered), names)]
            fig.legend(handles=handles, loc="upper center", ncol=legend_cols, title=title, title_fontsize=7,
                       bbox_to_anchor=((j + 0.5) / len(legends), 0.52 / height), columnspacing=0.8,
                       handletextpad=0.2)
    return fig


def plot_umap_encoders(emb: dict, data: dict, idx: dict, titles: dict, seed: int = 0):
    """Encoders by tasks, float representations, with the silhouette of the classes in the corner.

    `emb[task][encoder]`, `data[task]` and `idx[task]` refer to the same windows.
    """
    maps, legends = {}, []
    for task, title in titles.items():
        info = data[task].info
        ordered = bool(info.get("ordered", False))
        labels = data[task].items.loc[idx[task], "label"].to_numpy()
        legends.append((title, class_labels(info), ordered))
        for name, h in emb[task].items():
            maps[(name, task)] = (project(h, "cosine", seed), labels, len(legends) - 1,
                                  f"silhouette {silhouette(h, labels):.2f}")
    names = list(next(iter(emb.values())))
    return umap_grid(maps, [(n, method_label(n)) for n in names], list(titles.items()), legends)


def float_and_code(cfg, encoder: str, data, idx, bits: int = 32, pool_max: int | None = None, seed: int = 0):
    """(float, ITQ code) of the windows `idx`. The binarizer is fitted on `pool_max` unlabelled windows."""
    cfg = cfg.copy()
    cfg.codes.pool_max = pool_max or cfg.codes.pool_max
    set_seed(seed)
    pool, pool_idx = pipeline._code_pool(cfg)
    enc, _, _ = pipeline._load_encoder(cfg, str(encoder), data.x.shape[1:], pool)
    h_fit, _ = pipeline._embed_idx(cfg, enc, pool, pool_idx)
    h, _ = pipeline._embed_idx(cfg, enc, data, idx)
    binarizer = Binarizer(bits, "itq", seed=cfg.codes.seed + seed, itq_iterations=cfg.codes.itq_iterations).fit(h_fit)
    return h, binarizer.transform(h)


def plot_umap_codes(reps: dict, data, idx, title: str, bits: int = 32, seed: int = 0):
    """Float (cosine) and code (Hamming) side by side. `reps[name] = (h, code)`."""
    labels = data.items.loc[idx, "label"].to_numpy()
    ordered = bool(data.info.get("ordered", False))
    maps = {}
    for name, (h, code) in reps.items():
        maps[(name, "float")] = (project(h, "cosine", seed), labels, 0, None)
        maps[(name, "code")] = (project(code, "hamming", seed), labels, 0, None)
    return umap_grid(maps, [(n, method_label(n)) for n in reps], [("float", "Float"), ("code", f"{bits}-bit code")],
                     [(title, class_labels(data.info), ordered)], width=ONE_COL, row_height=1.45)


# -- 3. contrastive views --------------------------------------------------
def simclr_views(cfg, x: np.ndarray, method: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The two views of a window (C, L), drawn as in pretraining."""
    aug = build_augmentation(variant_config(cfg, method).pretrain.simclr.augmentations, cfg.data.sampling_rate)
    a, b, _ = ContrastivePairDataset(x[None], aug, seed=seed)[0]
    return a.numpy(), b.numpy()


def plot_views(cfg, x: np.ndarray, seed: int = 0):
    """Window and views without and with the frequency mask; vertical-component spectra in the last row.

    The spectrum of the window is repeated in light grey behind those of the views.
    """
    fs = cfg.data.sampling_rate
    t = np.arange(x.shape[-1]) / fs
    freqs = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    rows = [("simclr", "0.35"), ("simclr-freqmask", "#ff7f0e")]
    waves = {m: (x, *simclr_views(cfg, x, m, seed)) for m, _ in rows}
    scale = max(np.abs(w).max() for ws in waves.values() for w in ws)
    with paper_style():
        fig, axes = plt.subplots(3, 3, figsize=(TWO_COL, 5.0), layout="constrained", sharey="row")
        for j, column in enumerate(("Window", "View 1", "View 2")):
            if j:
                axes[2, j].semilogy(freqs, np.abs(np.fft.rfft(x[0])) + 1e-3, lw=0.7, color="0.78", label="Window")
            for i, (m, color) in enumerate(rows):
                ax = axes[i, j]
                for c, name in enumerate(cfg.data.component_order):
                    ax.plot(t, waves[m][j][c] / scale - c, color=color if j else "0.15", lw=0.5)
                    if j == 0:
                        ax.text(-0.02 * t[-1], -c, name, ha="right", va="center")
                ax.set_xlim(0, t[-1])
                ax.set_yticks([])
                _panel_title(ax, "abcdef"[3 * i + j], f"{column}, {method_label(m)}" if j else column)
                spectrum = np.abs(np.fft.rfft(waves[m][j][0]))
                axes[2, j].semilogy(freqs, spectrum + 1e-3, lw=0.7, color=color if j else "0.15",
                                    label=method_label(m) if j else None)
            axes[1, j].set_xlabel("Time [s]")
            axes[2, j].set_xlabel("Frequency [Hz]")
            axes[2, j].set_ylim(1e-2, None)
            _panel_title(axes[2, j], "ghi"[j], "Spectrum (Z)")
        axes[2, 0].set_ylabel("Amplitude")
        fig.legend(*axes[2, 2].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


# -- 4. CKA ----------------------------------------------------------------
def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al., 2019) between two representations of the same windows."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    cross = np.linalg.norm(y.T @ x, "fro") ** 2
    return float(cross / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))


def cka_matrix(emb: dict) -> pd.DataFrame:
    return pd.DataFrame([[linear_cka(a, b) for b in emb.values()] for a in emb.values()], index=list(emb),
                        columns=list(emb))


def plot_cka(emb: dict):
    table = cka_matrix(emb)
    names = [method_label(n) for n in table.index]
    with paper_style():
        fig, ax = plt.subplots(figsize=(ONE_COL, 2.7), layout="constrained")
        im = ax.imshow(table, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(table.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "0.15")
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
        ax.set_yticks(range(len(names)), names)
        fig.colorbar(im, ax=ax, label="Linear CKA")
    return fig


# -- 5. neighbours in Hamming space ----------------------------------------
def hamming_neighbours(cfg, encoder: str, task: str, query: int, bits: int = 32, k: int = 10, seed: int = 0) -> dict:
    """The k nearest labelled windows of the test row `query`, with the ITQ codes of `pipeline.codes`."""
    set_seed(seed)
    c = cfg.codes
    data = pipeline.load_task(cfg, task)
    archive = np.sort(np.asarray(sample_label_subset(data.items, c.label_fraction, seed=cfg.downstream.subset_seed,
                                                     group_key=cfg.splits.group_key)))
    pool, pool_idx = pipeline._code_pool(cfg)
    enc, _, _ = pipeline._load_encoder(cfg, str(encoder), data.x.shape[1:])
    h_fit, _ = pipeline._embed_idx(cfg, enc, pool, pool_idx)
    binarizer = Binarizer(bits, "itq", seed=c.seed + seed, itq_iterations=c.itq_iterations).fit(h_fit)
    code = binarizer.transform(pipeline._embed_idx(cfg, enc, data, [query])[0])[0]
    codes = binarizer.transform(pipeline._embed_idx(cfg, enc, data, archive)[0])
    distance = (codes != code).sum(axis=1)
    nearest = np.argsort(distance, kind="stable")[:k]
    rows = archive[nearest]
    return {"query": np.asarray(data.x[query]), "label": int(data.items.loc[query, "label"]), "code": code,
            "neighbours": np.asarray(data.x[rows]), "labels": data.items.loc[rows, "label"].to_numpy(int),
            "distances": distance[nearest], "class_names": data.info["class_names"]}


def plot_neighbours(r: dict, sampling_rate: int):
    """Query (three components), its code, and the vertical component of the neighbours with their distance."""
    t = np.arange(r["query"].shape[-1]) / sampling_rate
    names = r["class_names"]
    with paper_style():
        fig, (ax, cax, nax) = plt.subplots(3, 1, figsize=(5.0, 5.6), height_ratios=[1, 0.12, 2.4],
                                           layout="constrained")
        q = r["query"] / (np.abs(r["query"]).max() + 1e-12)
        for c, name in enumerate("ZNE"):
            ax.plot(t, 0.45 * q[c] - c, lw=0.6, color=CATEGORICAL[r["label"]])
            ax.text(-0.02 * t[-1], -c, name, ha="right", va="center")
        _panel_title(ax, "a", f"Query ({names[r['label']]})")
        cax.imshow(r["code"][None, :].astype(float), cmap="Greys", vmin=0, vmax=1.4, aspect="auto")
        _panel_title(cax, "b", f"{len(r['code'])}-bit ITQ code")
        cax.set_xticks([])
        for i, (w, label, d) in enumerate(zip(r["neighbours"][:, 0], r["labels"], r["distances"])):
            nax.plot(t, 0.42 * w / (np.abs(w).max() + 1e-12) - i, lw=0.5, color=CATEGORICAL[label])
            nax.text(1.01 * t[-1], -i, str(d), va="center")
        _panel_title(nax, "c", "Nearest codes in the labelled subset (Z); right: Hamming distance")
        nax.set_xlabel("Time [s]")
        for a in (ax, nax):
            a.set_xlim(0, t[-1])
        for a in (ax, cax, nax):
            a.set_yticks([])
        fig.legend(handles=[Line2D([], [], color=c, label=n) for n, c in zip(names, CATEGORICAL)],
                   loc="outside lower center", ncol=len(names))
    return fig


# -- schemes of the two methods --------------------------------------------
def _scheme_wave(ax, x0: float, y0: float, width: float, height: float, w: np.ndarray, color: str, hidden=None,
                 lw: float = 0.5) -> None:
    """One component drawn inside a box; `hidden`: mask of the patches covered in grey."""
    ax.add_patch(mpl.patches.Rectangle((x0, y0), width, height, fc="white", ec="0.6", lw=0.7))
    t = x0 + width * np.arange(len(w)) / (len(w) - 1)
    ax.plot(t, y0 + height / 2 + 0.45 * height * w, color=color, lw=lw)
    if hidden is not None:
        step = width / len(hidden)
        for k in np.flatnonzero(hidden):
            ax.add_patch(mpl.patches.Rectangle((x0 + k * step, y0), step, height, fc="0.85", ec="white", lw=0.4,
                                               zorder=3))


def _scheme_box(ax, x0: float, y0: float, width: float, height: float, text: str) -> None:
    ax.add_patch(mpl.patches.FancyBboxPatch((x0, y0), width, height, boxstyle="round,pad=0,rounding_size=0.08",
                                            fc="0.95", ec="0.3", lw=0.8))
    ax.text(x0 + width / 2, y0 + height / 2, text, ha="center", va="center")


def _scheme_arrow(ax, start, end, style: str = "-|>", color: str = "0.3", ls: str = "-") -> None:
    ax.annotate("", end, start, arrowprops={"arrowstyle": style, "color": color, "lw": 0.9, "ls": ls,
                                            "shrinkA": 1, "shrinkB": 1, "mutation_scale": 8})


def _scheme_axes(height: float):
    fig, ax = plt.subplots(figsize=(TWO_COL, TWO_COL * height / 10))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 10), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def plot_mae_scheme(x: np.ndarray, n_patches: int = 20, mask_ratio: float = 0.75, seed: int = 0):
    """Masked autoencoder, drawn with the vertical component of the window (C, L)."""
    w = x[0] / np.abs(x[0]).max()
    hidden = np.zeros(n_patches, dtype=bool)
    hidden[np.random.default_rng(seed).permutation(n_patches)[: int(round(mask_ratio * n_patches))]] = True
    with paper_style():
        fig, ax = _scheme_axes(1.9)
        y, h = 0.65, 0.8
        _scheme_wave(ax, 0.1, y, 2.6, h, w, "0.15", hidden)
        _scheme_box(ax, 3.3, y, 1.1, h, "Encoder")
        _scheme_box(ax, 5.2, y, 1.1, h, "Decoder")
        _scheme_wave(ax, 7.0, y, 2.6, h, w, "0.15")
        for a, b in ((2.7, 3.3), (4.4, 5.2), (6.3, 7.0)):
            _scheme_arrow(ax, (a, y + h / 2), (b, y + h / 2))
        for x0, text in ((1.4, f"{hidden.sum()} of {n_patches} patches are hidden"), (3.85, "sees the visible patches"),
                         (5.75, "used in training only"), (8.3, "target: the hidden patches")):
            ax.text(x0, y - 0.12, text, ha="center", va="top", fontsize=6.5, color="0.35")
    return fig


def plot_simclr_scheme(cfg, x: np.ndarray, other: np.ndarray, seed: int = 0):
    """SimCLR, drawn with two views of the window `x` and one of another window (vertical component)."""
    a, b = simclr_views(cfg, x, "simclr", seed)
    c, _ = simclr_views(cfg, other, "simclr", seed)
    blue, orange = CATEGORICAL[1], CATEGORICAL[2]
    with paper_style():
        fig, ax = _scheme_axes(3.1)
        h, rows = 0.7, (2.2, 1.25, 0.2)
        _scheme_wave(ax, 0.1, (rows[0] + rows[1]) / 2, 2.0, h, x[0] / np.abs(x[0]).max(), blue)
        _scheme_wave(ax, 0.1, rows[2], 2.0, h, other[0] / np.abs(other[0]).max(), orange)
        _scheme_box(ax, 5.6, rows[2], 1.1, rows[0] + h - rows[2], "Encoder")
        for y, w, color, name in zip(rows, (a, b, c), (blue, blue, orange), ("view 1", "view 2", "view")):
            _scheme_wave(ax, 3.0, y, 2.0, h, w[0] / np.abs(w[0]).max(), color)
            ax.text(3.0, y + h + 0.03, name, fontsize=6.5, color="0.35", va="bottom")
            _scheme_arrow(ax, (2.1, rows[2] + h / 2 if color == orange else (rows[0] + rows[1] + h) / 2),
                          (3.0, y + h / 2))
            _scheme_arrow(ax, (5.0, y + h / 2), (5.6, y + h / 2))
            _scheme_arrow(ax, (6.7, y + h / 2), (7.25, y + h / 2))
            ax.add_patch(mpl.patches.Circle((7.4, y + h / 2), 0.13, fc=color, ec="none"))
        for y0, y1, text in ((rows[0], rows[1], "same window: closer"), (rows[1], rows[2], "different windows: apart")):
            _scheme_arrow(ax, (7.4, y0 + h / 2 - 0.15), (7.4, y1 + h / 2 + 0.15), style="<|-|>",
                          ls="-" if y1 == rows[1] else ":")
            ax.text(7.65, (y0 + y1 + h) / 2, text, va="center")
    return fig


# -- figures of the paper --------------------------------------------------
PAPER_TASKS = {"trigger_class": ("Noise / P / S", 1 / 3), "distance_trig": ("Distance (5 classes)", 1 / 5),
               "magnitude_trig": ("Magnitude (3 classes)", 1 / 3)}   # title, chance


def code_similarity(cfg, encoder: str, query: int | None = None, task: str = "trigger_class", bits: int = 32,
                    k: int = 10, seed: int = 0) -> dict:
    """Hamming distances between the test windows and the labelled windows, and one example.

    `query`: row of a test window; by default a random one among the P windows with the median number of correct
    neighbours. With its `k` nearest codes come the S and the noise window at the median distance within their class.
    """
    set_seed(seed)
    c = cfg.codes
    data = pipeline.load_task(cfg, task)
    archive = np.sort(np.asarray(sample_label_subset(data.items, c.label_fraction, seed=cfg.downstream.subset_seed,
                                                     group_key=cfg.splits.group_key)))
    test = np.sort(data.indices("test"))
    pool, pool_idx = pipeline._code_pool(cfg)
    enc, _, _ = pipeline._load_encoder(cfg, str(encoder), data.x.shape[1:])
    binarizer = Binarizer(bits, "itq", seed=c.seed + seed, itq_iterations=c.itq_iterations)
    binarizer.fit(pipeline._embed_idx(cfg, enc, pool, pool_idx)[0])
    codes = binarizer.transform(pipeline._embed_idx(cfg, enc, data, archive)[0])
    queries = binarizer.transform(pipeline._embed_idx(cfg, enc, data, test)[0])
    y_archive = data.items.loc[archive, "label"].to_numpy(int)
    y_test = data.items.loc[test, "label"].to_numpy(int)
    distance = np.stack([(codes != q).sum(axis=1) for q in queries])

    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    correct = (y_archive[nearest] == y_test[:, None]).sum(axis=1)
    if query is None:
        p = y_test == 1
        gap = np.abs(correct - np.median(correct[p]))
        q = int(np.random.default_rng(seed).choice(np.flatnonzero(p & (gap == gap[p].min()))))
    else:
        q = int(np.flatnonzero(test == query)[0])
    rows = list(nearest[q])
    for label in (2, 0):
        of_class = np.flatnonzero(y_archive == label)
        of_class = of_class[np.argsort(distance[q][of_class], kind="stable")]
        rows.append(of_class[len(of_class) // 2])
    same = y_test[:, None] == y_archive[None]
    return {"query": np.asarray(data.x[test[q]]), "query_label": y_test[q], "code": queries[q],
            "windows": np.asarray(data.x[archive[rows]]),
            "codes": codes[rows], "labels": y_archive[rows], "distances": distance[q][rows],
            "pairs": np.bincount(distance.ravel(), minlength=bits + 1),
            "same_class": np.bincount(distance[same], minlength=bits + 1), "class_names": data.info["class_names"]}


def plot_similarity(r: dict, n_nearest: int = 5, min_pairs: int = 1000):
    """(a) Query, nearest codes and two distant ones, different bits in red. (b) Same-class pairs against distance."""
    show = [*range(n_nearest), len(r["labels"]) - 2, len(r["labels"]) - 1]
    y = [0, *(1.35 + np.arange(n_nearest)), *(1.7 + n_nearest + np.arange(2))]
    rows = [(r["query"][0], r["code"], r["query_label"], None)] + [(r["windows"][i][0], r["codes"][i], r["labels"][i],
                                                     r["distances"][i]) for i in show]
    n_bits = len(r["code"])
    step = 11.5 / n_bits
    with paper_style():
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(ONE_COL, 2.7), height_ratios=[2.3, 1], layout="constrained")
        for yi, (w, code, label, d) in zip(y, rows):
            t = np.linspace(0, 10, len(w))
            ax.plot(t, yi - 0.42 * w / np.abs(w).max(), color=CATEGORICAL[label], lw=0.45)
            ax.text(-0.25, yi, "Query" if d is None else r["class_names"][label].capitalize(), ha="right",
                    va="center", fontsize=6.5)
            for j, bit in enumerate(code):
                on, off = ("0.25", "0.9") if bit == r["code"][j] else ("#d62728", "#f4b6b6")
                ax.add_patch(mpl.patches.Rectangle((10.6 + step * j, yi - 0.34), 0.86 * step, 0.68,
                                                   fc=on if bit else off, lw=0))
            if d is not None:
                ax.text(22.4, yi, str(d), va="center", fontsize=6.5)
        ax.axhline(0.68, color="0.75", lw=0.5)
        ax.axhline(1.03 + n_nearest, color="0.75", lw=0.5, ls=":")
        for x0, text in ((5, "Window (Z)"), (16.3, f"{n_bits}-bit code"), (22.55, "$d_H$")):
            ax.text(x0, -0.75, text, ha="center", fontsize=6.5)
        ax.set(xlim=(-2.2, 23.2), ylim=(3.2 + n_nearest, -1.0))
        ax.axis("off")
        _panel_title(ax, "a", "")
        d = np.flatnonzero(r["pairs"] >= min_pairs)
        bx.plot(d, r["same_class"][d] / r["pairs"][d], color=CATEGORICAL[1], marker="o", ms=2.5, lw=1.2)
        bx.axhline(1 / 3, color=REF, lw=0.7, ls=":")
        bx.set(xlabel="Hamming distance $d_H$ [bits]", ylabel="Same class", ylim=(0, 1.03))
        _panel_title(bx, "b", "")
    return fig


def raw_windows(cfg, traces, task: str, rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(windows before the normalisation, windows as seen by the encoder, magnitudes). `traces`: dataset."""
    data = pipeline.load_task(cfg, task)
    length = data.x.shape[-1]
    raw = []
    for row in data.items.loc[list(rows)].itertuples():
        start = int(round(row.anchor)) - int(row.anchor_in_window)
        raw.append(detrend(np.asarray(traces.get_waveforms(int(row.row_index)))[:, start:start + length]))
    return np.stack(raw), np.asarray(data.x[list(rows)]), data.items.loc[list(rows), "magnitude"].to_numpy(float)


def plot_examples(modules: dict, x: np.ndarray, raw: np.ndarray, normalised: np.ndarray, magnitudes,
                  sampling_rate: int, seed: int = 0):
    """(a)-(c) masked reconstruction of the window `x`; (d)-(e) two windows before and after the normalisation."""
    outputs = {name: reconstruct(m, x[None], seed) for name, m in modules.items()}
    mask = next(iter(outputs.values()))[1][0]
    z = x[0]
    t = np.arange(len(z)) / sampling_rate
    edges = np.linspace(0, len(z) / sampling_rate, len(mask) + 1)
    hidden = np.repeat(mask, len(z) // len(mask))
    lim, top = 1.05 * np.abs(z).max(), _spectrogram(z).max()
    small = {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
             "axes.titlepad": 3}
    with paper_style(), mpl.rc_context(small):
        fig = plt.figure(figsize=(ONE_COL, 2.45), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03, hspace=0.03)
        upper, lower = fig.subfigures(2, 1, height_ratios=[1.35, 1.1])
        axes = upper.subplots(2, 1 + len(outputs), sharex=True, height_ratios=[1, 1.1])
        for j, (name, w) in enumerate([("Original", z), *((method_label(n), o[0][0, 0]) for n, o in outputs.items())]):
            ax, sx = axes[:, j]
            for i in np.flatnonzero(mask):
                ax.axvspan(edges[i], edges[i + 1], color="0.9", lw=0)
            if j:
                ax.plot(t, z, color="0.65", lw=0.35)
            ax.plot(t, np.where(hidden, w, np.nan) if j else w, color="#d62728" if j else "0.15", lw=0.45)
            ax.set(xlim=(0, edges[-1]), ylim=(-lim, lim), yticks=[])
            _panel_title(ax, "abcde"[j], name)
            sx.imshow(_spectrogram(w), origin="lower", aspect="auto", cmap="magma", rasterized=True,
                      extent=(0, edges[-1], 0, sampling_rate / 2), vmin=top - 60, vmax=top)
            if j:
                sx.set_yticklabels([])
        axes[1, 0].set_ylabel("Freq. [Hz]")
        axes = lower.subplots(1, 2, sharey=True)
        for j, (windows, name) in enumerate(((raw, "As recorded"), (normalised, "Normalised (input)"))):
            scale = 2.1 * np.abs(windows[:, 0]).max()
            for i, color in enumerate((SEQUENTIAL[1], SEQUENTIAL[4])):
                axes[j].plot(t, windows[i, 0] / scale + 0.5 - i, color=color, lw=0.45)
            axes[j].set(xlim=(0, edges[-1]), ylim=(-1.02, 1.02), xlabel="Time [s]")
            axes[j].set_yticks([0.5, -0.5], [f"$M_L$ {m:.1f}" for m in magnitudes])
            axes[j].tick_params(axis="y", length=0)
            _panel_title(axes[j], "abcdefg"[1 + len(outputs) + j], name)
    return fig


def _score_line(ax, chunk: pd.DataFrame, x: str, method: str, filled: bool = True) -> None:
    m = METHODS[method]
    chunk = chunk.sort_values(x)
    ax.fill_between(chunk[x], chunk["min"], chunk["max"], color=m["color"], alpha=0.14, lw=0)
    ax.plot(chunk[x], chunk["mean"], color=m["color"], marker=m["marker"], ls="-" if filled else "--",
            mfc=m["color"] if filled else "white", mec=m["color"])


def _score_axes(height: float):
    fig, axes = plt.subplots(1, len(PAPER_TASKS), figsize=(TWO_COL, height), layout="constrained")
    for i, (ax, (title, chance)) in enumerate(zip(axes, PAPER_TASKS.values())):
        ax.axhline(chance, color=REF, lw=0.7, ls=":", zorder=1)
        ax.set_ylabel("Macro-F1")
        _panel_title(ax, "abc"[i], title)
    return fig, axes


def _score_legend(fig, methods, extra) -> None:
    handles = [Line2D([], [], color=METHODS[m]["color"], marker=METHODS[m]["marker"], label=METHODS[m]["label"])
               for m in methods]
    fig.legend(handles=[*handles, *extra], loc="outside upper center", ncol=len(handles) + len(extra),
               columnspacing=1.2, handletextpad=0.5)


def plot_label_fraction(scores: pd.DataFrame):
    """Test score against the labelled fraction. Columns: task, method, protocol, label_fraction, mean, min, max."""
    methods = ("mae-stft", "simclr-freqmask", "handcrafted", "scratch")
    with paper_style():
        fig, axes = _score_axes(2.1)
        for ax, task in zip(axes, PAPER_TASKS):
            for (method, protocol), chunk in scores[scores["task"] == task].groupby(["method", "protocol"]):
                if method in methods:
                    _score_line(ax, chunk, "label_fraction", method, filled=protocol == "linear_probe")
            fractions = sorted(scores["label_fraction"].unique())
            ax.set_xscale("log")
            ax.set_xticks(fractions, [f"{100 * f:g}%" for f in fractions])
            ax.minorticks_off()
            ax.set_xlabel("Labelled training windows")
        _score_legend(fig, methods, [
            Line2D([], [], color="0.25", marker="o", label="Frozen (linear probe)"),
            Line2D([], [], color="0.25", marker="o", ls="--", mfc="white", label="Fine-tuned")])
    return fig


def plot_code_length(scores: pd.DataFrame, binarizer: str = "itq"):
    """Test score against bits per window; dashes: the float representation.

    Columns: task, method, binarizer, n_bits, mean, min, max.
    """
    methods = ("mae-stft", "simclr-freqmask", "handcrafted", "raw")
    with paper_style():
        fig, axes = _score_axes(2.2)
        for ax, task in zip(axes, PAPER_TASKS):
            for method in methods:
                chunk = scores[(scores["task"] == task) & (scores["method"] == method)]
                _score_line(ax, chunk[chunk["binarizer"] == binarizer], "n_bits", method)
                ax.plot([280], chunk.loc[chunk["binarizer"] == "float32", "mean"], marker="_", ms=9, mew=1.8,
                        color=METHODS[method]["color"])
            ax.set_xscale("log", base=2)
            ax.set_xticks([8, 16, 32, 64, 128, 280], ["8", "16", "32", "64", "128", "float"])
            ax.minorticks_off()
            ax.set_xlabel("Bits per window")
        _score_legend(fig, methods, [Line2D([], [], color="0.25", marker="_", ms=9, mew=1.8, lw=0, label="Float")])
    return fig


# -- training and scores ---------------------------------------------------
def plot_windows(x: np.ndarray, labels, class_names, sampling_rate: int, patch_size: int | None = None):
    """Windows side by side, three components each; vertical lines mark the patches."""
    t = np.arange(x.shape[-1]) / sampling_rate
    with paper_style():
        fig, axes = plt.subplots(1, len(x), figsize=(TWO_COL, 1.9), layout="constrained", squeeze=False)
        for i, ax in enumerate(axes.flat):
            for c, name in enumerate("ZNE"):
                ax.plot(t, 0.45 * x[i, c] / np.abs(x[i]).max() - c, lw=0.5, color=CATEGORICAL[labels[i]])
                ax.text(-0.02 * t[-1], -c, name, ha="right", va="center")
            for edge in range(0, x.shape[-1], patch_size or x.shape[-1] + 1):
                ax.axvline(edge / sampling_rate, color="0.8", lw=0.4, zorder=0)
            ax.set_xlim(0, t[-1])
            ax.set_yticks([])
            ax.set_xlabel("Time [s]")
            _panel_title(ax, "abcdef"[i], class_names[labels[i]])
    return fig


def plot_losses(runs: dict):
    """Pretraining loss per epoch, one panel per method: the losses are not comparable."""
    with paper_style():
        fig, axes = plt.subplots(1, len(runs), figsize=(TWO_COL, 1.9), layout="constrained", squeeze=False)
        for i, (ax, (name, run)) in enumerate(zip(axes.flat, runs.items())):
            log = pd.read_json(f"{run}/metrics.jsonl", lines=True)
            ax.plot(log["epoch"] + 1, log["loss"], color=METHODS[name]["color"])
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            _panel_title(ax, "abcdef"[i], method_label(name))
    return fig


def plot_scores(scores: pd.DataFrame, chance: float):
    """Horizontal bars. Columns: method, name, score."""
    with paper_style():
        fig, ax = plt.subplots(figsize=(ONE_COL, 0.3 * len(scores) + 0.5), layout="constrained")
        y = np.arange(len(scores))[::-1]
        ax.barh(y, scores["score"], height=0.65, color=[METHODS[m]["color"] for m in scores["method"]])
        for yi, v in zip(y, scores["score"]):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7)
        ax.axvline(chance, color="0.3", lw=0.7, ls=":")
        ax.set_yticks(y, scores["name"])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Macro-F1")
    return fig


def plot_bits(codes: pd.DataFrame, chance: float, binarizer: str = "itq"):
    """Test score against bits per window; dashes: the same kNN on the float representation."""
    ticks = sorted(codes.loc[codes["binarizer"] == binarizer, "n_bits"].unique())
    right = 2.2 * max(ticks)
    with paper_style():
        fig, ax = plt.subplots(figsize=(ONE_COL, 2.4), layout="constrained")
        for name, chunk in codes.groupby("method", sort=False):
            m = METHODS[name]
            curve = chunk[chunk["binarizer"] == binarizer].sort_values("n_bits")
            ax.plot(curve["n_bits"], curve["score"], color=m["color"], marker=m["marker"], mec="white", mew=0.6,
                    label=m["label"])
            ax.plot([right], chunk.loc[chunk["binarizer"] == "float32", "score"], marker="_", ms=9, mew=1.8,
                    color=m["color"])
        ax.axhline(chance, color=REF, lw=0.7, ls=":", zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([*ticks, right], [*map(str, ticks), "float"])
        ax.minorticks_off()
        ax.set_xlabel("Bits per window")
        ax.set_ylabel("Macro-F1")
        fig.legend(loc="outside upper center", ncol=2)
    return fig
