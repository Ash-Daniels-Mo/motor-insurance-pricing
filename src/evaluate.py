"""Deviances, calibration, Lorenz / Gini, bootstrap."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_poisson_deviance, mean_gamma_deviance, mean_tweedie_deviance

P_TW = 1.9


def poisson_dev(d, freq):
    return mean_poisson_deviance(d["ClaimNb"] / d["Exposure"], freq, sample_weight=d["Exposure"])


def gamma_dev(d, sev_fn):
    s = d[(d.ClaimAmount > 0) & (d.ClaimNb > 0)]
    return mean_gamma_deviance(s.ClaimAmount / s.ClaimNb, sev_fn(s), sample_weight=s.ClaimNb)


def tweedie_dev(d, prem):
    return mean_tweedie_deviance(d["ClaimAmount"] / d["Exposure"], prem, sample_weight=d["Exposure"], power=P_TW)


def lorenz(y_amount, exposure, pred):
    """Order by predicted pure premium (ascending); cumulative exposure (x) vs cumulative claims (y)."""
    o = np.argsort(pred, kind="stable")
    cx = np.cumsum(exposure[o]); cy = np.cumsum(y_amount[o])
    return np.r_[0, cx / cx[-1]], np.r_[0, cy / cy[-1]]


def gini(y_amount, exposure, pred):
    x, y = lorenz(y_amount, exposure, pred)
    return 1 - 2 * np.trapezoid(y, x)


def balance(d, pred_prem=None, pred_freq=None):
    """Total predicted / total observed."""
    if pred_prem is not None:
        return float((pred_prem * d["Exposure"]).sum() / d["ClaimAmount"].sum())
    return float((pred_freq * d["Exposure"]).sum() / d["ClaimNb"].sum())


def decile_table(d, pred, n=10):
    """Deciles of predicted premium with equal exposure."""
    o = np.argsort(pred, kind="stable")
    e = d["Exposure"].to_numpy()[o]; a = d["ClaimAmount"].to_numpy()[o]; p = np.asarray(pred)[o]
    grp = np.minimum((np.cumsum(e) / e.sum() * n).astype(int), n - 1)
    t = pd.DataFrame({"g": grp, "e": e, "a": a, "pe": p * e}).groupby("g").sum()
    return pd.DataFrame({"observed": t.a / t.e, "predicted": t.pe / t.e})


def plot_calibration(d, preds):
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4), sharey=True)
    for ax, (name, p) in zip(np.atleast_1d(axes), preds.items()):
        t = decile_table(d, p)
        ax.plot(t.index + 1, t.observed, "o-", label="observed"); ax.plot(t.index + 1, t.predicted, "s--", label="predicted")
        ax.set_title(name); ax.set_xlabel("risk decile (by predicted premium)"); ax.legend()
    np.atleast_1d(axes)[0].set_ylabel("pure premium per unit exposure")
    return fig


def plot_lorenz(d, preds):
    fig, ax = plt.subplots(figsize=(6, 5))
    a, e = d["ClaimAmount"].to_numpy(), d["Exposure"].to_numpy()
    for name, p in preds.items():
        x, y = lorenz(a, e, p); ax.plot(x, y, label=f"{name} (Gini {gini(a, e, p):.3f})")
    x, y = lorenz(a, e, a / e); ax.plot(x, y, "k:", label=f"oracle (Gini {gini(a, e, a / e):.3f})")
    ax.plot([0, 1], [0, 1], "grey", lw=0.8)
    ax.set_xlabel("cumulative exposure"); ax.set_ylabel("cumulative observed claims"); ax.legend(fontsize=8)
    ax.set_title("Lorenz curves (test)")
    return fig


def bootstrap(d, preds, n_boot=100, seed=42):
    """Bootstrap the test policies (models fixed): 95% intervals for Tweedie deviance and Gini, and paired differences vs the first model."""
    rng = np.random.default_rng(seed)
    a, e = d["ClaimAmount"].to_numpy(), d["Exposure"].to_numpy()
    y = a / e
    names = list(preds)
    out = {n: {"tw": [], "gini": []} for n in names}
    for _ in range(n_boot):
        i = rng.integers(0, len(d), len(d))
        for n in names:
            p = np.asarray(preds[n])[i]
            out[n]["tw"].append(mean_tweedie_deviance(y[i], p, sample_weight=e[i], power=P_TW))
            out[n]["gini"].append(gini(a[i], e[i], p))
    rows = {}
    for n in names:
        tw, g = np.array(out[n]["tw"]), np.array(out[n]["gini"])
        dtw = tw - np.array(out[names[0]]["tw"])
        rows[n] = {"Tweedie 95% CI": f"[{np.quantile(tw, .025):.4f}, {np.quantile(tw, .975):.4f}]",
                   "Gini 95% CI": f"[{np.quantile(g, .025):.4f}, {np.quantile(g, .975):.4f}]",
                   f"Δ Tweedie vs {names[0]}": f"{dtw.mean():+.4f} [{np.quantile(dtw, .025):+.4f}, {np.quantile(dtw, .975):+.4f}]"}
    return pd.DataFrame(rows).T
