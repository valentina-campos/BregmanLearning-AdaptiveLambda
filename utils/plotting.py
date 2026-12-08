"""
Plotting utilities for the BregmanLearning experiments with adaptive lambda
(signed-gap controller).

Every run is stored as three CSV files written during training:

    <run>.csv        one row per epoch      (train / val / test metrics)
    <run>_step.csv   one row every N steps  (train metrics only)
    <run>_test.csv   final summary          (best_in_tolerance / last_epoch)

Usage (from a notebook inside ``notebooks/``)::

    import sys, os
    sys.path.append(os.path.abspath('../'))
    import utils.plotting as up

    runs = [up.load_run(folder, 'LinBreg_run03', 'LinBreg', dt=1),
            up.load_run(folder, 'AdaBreg_run03', 'AdaBreg', dt=1)]
    up.plot_sparsity_step(runs, save_path='figures/B1b_sparsity_step')

All plotting functions take a LIST of runs, return ``(fig, ax)`` (or a dict
of them for the one-figure-per-optimizer functions) and, if a save path is
given, write ``<path>.png`` (300 dpi) and ``<path>.pdf``.
One figure = one plot = one file (only exception: G5, two stacked panels).
"""

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt


# =============================================================================
# Style
# =============================================================================
# Fixed colour per optimizer. The colour is chosen from the run *label*, so it
# does not depend on the order of the list passed to the plotting functions.
OPTIMIZER_COLORS = {
    'LinBreg': '#257de0',
    'AdaBreg': '#f47230',
}
FALLBACK_COLOR = '#555555'

# Three shades of each optimizer colour for the per-optimizer split plots
# (A1a / A2a): train = dark, validation = base colour, test = light.
OPTIMIZER_SHADES = {
    'LinBreg': {'train': '#1a5aa3', 'val': '#257de0', 'test': '#8cbcf0'},
    'AdaBreg': {'train': '#b8501c', 'val': '#f47230', 'test': '#f9b48f'},
}

# Line style per data split.
SPLIT_LINESTYLES = {'train': '-', 'val': '--', 'test': ':'}
SPLIT_NAMES = {'train': 'Train', 'val': 'Validation', 'test': 'Test'}

LINEWIDTH = 1.8
GRID_COLOR = '#dddddd'
REFERENCE_COLOR = '#333333'   # target lines, zero lines, tolerance lines
BAND_COLOR = '#9e9e9e'        # shaded +-zeta band
FIGSIZE = (6.4, 4.0)
DPI = 300

# Columns of the per-epoch CSV that are stringified lists: we drop them.
_LIST_COLUMNS = ['val_node_sparse', 'val_reg_vals']


# =============================================================================
# Data loading
# =============================================================================
@dataclass
class Run:
    """Container for one training run: its label, colour and 3 DataFrames."""
    name: str               # file prefix, e.g. 'AdaBreg_run03'
    label: str              # optimizer label, e.g. 'AdaBreg'
    color: str              # line colour
    epoch: pd.DataFrame     # <run>.csv
    step: pd.DataFrame      # <run>_step.csv
    test: pd.DataFrame      # <run>_test.csv
    dt: int = None          # λ-update interval Δt in steps (None = unknown)

    @property
    def display(self):
        """Text for legends, titles and tables, e.g. 'LinBreg Δt=50'."""
        return self.label if self.dt is None else f'{self.label} Δt={self.dt}'

    def __iter__(self):
        # Allows: epoch_df, step_df, test_df = load_run(...)
        return iter((self.epoch, self.step, self.test))


def optimizer_of(label):
    """Return the optimizer name ('LinBreg'/'AdaBreg') found in ``label``, or None."""
    for optimizer in OPTIMIZER_COLORS:
        if optimizer.lower() in label.lower():
            return optimizer
    return None


def optimizer_color(label):
    """Return the fixed colour of the optimizer mentioned in ``label``."""
    return OPTIMIZER_COLORS.get(optimizer_of(label), FALLBACK_COLOR)


def load_run(folder, run_name, label=None, color=None, dt=None):
    """
    Load the three CSV files of one run.

    Parameters
    ----------
    folder : str
        Directory that contains the CSV files.
    run_name : str
        File prefix, e.g. ``'AdaBreg_run03'``.
    label : str, optional
        Optimizer label (defaults to ``run_name``). It should contain the
        optimizer name ('LinBreg' / 'AdaBreg') so that the colour can be
        inferred. It is also the suffix of per-optimizer file names.
    color : str, optional
        Overrides the optimizer colour (useful to tell several seeds apart).
    dt : int, optional
        λ-update interval Δt in steps (e.g. 1 or 50). If given, legends and
        tables show 'LinBreg Δt=50' instead of 'LinBreg'.

    Returns
    -------
    Run
        Object with attributes ``epoch``, ``step`` and ``test`` (DataFrames).
        It can also be unpacked: ``epoch_df, step_df, test_df = load_run(...)``.
    """
    label = label if label is not None else run_name
    base = os.path.join(folder, run_name)

    epoch_df = pd.read_csv(base + '.csv')
    epoch_df = epoch_df.drop(columns=[c for c in _LIST_COLUMNS
                                      if c in epoch_df.columns])
    step_df = pd.read_csv(base + '_step.csv')
    test_df = pd.read_csv(base + '_test.csv')

    # Make sure the time axis is monotonically increasing.
    epoch_df = epoch_df.sort_values('epoch', ignore_index=True)
    step_df = step_df.sort_values('global_step', ignore_index=True)

    return Run(name=run_name, label=label,
               color=color or optimizer_color(label),
               epoch=epoch_df, step=step_df, test=test_df, dt=dt)


# =============================================================================
# Internal helpers (figure creation, styling, saving)
# =============================================================================
def _style_axes(ax):
    """Common style: no top/right spines, light gray grid behind the curves."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)


def _new_axes():
    """Create one figure with one axis and apply the common style."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _style_axes(ax)
    return fig, ax


def _x_values(df, axis):
    """X data and label for an 'epoch' or a 'step' plot."""
    if axis == 'epoch':
        return df['epoch'], 'Epoch'
    if axis == 'step':
        return df['global_step'] / 1e3, 'Step [×10³]'
    raise ValueError("axis must be 'epoch' or 'step'")


def _positive_only(y):
    """Replace values <= 0 by NaN so that a log axis does not break."""
    y = pd.Series(y, dtype=float)
    return y.where(y > 0, np.nan)


def save_figure(fig, save_path):
    """Save ``fig`` as ``<save_path>.png`` (300 dpi) and ``<save_path>.pdf``."""
    if save_path is None:
        return
    root, ext = os.path.splitext(save_path)
    if ext.lower() in ('.png', '.pdf'):
        save_path = root
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(save_path + '.png', dpi=DPI, bbox_inches='tight')
    fig.savefig(save_path + '.pdf', bbox_inches='tight')


def _finish(fig, ax, title, xlabel, ylabel, save_path, legend_loc='best'):
    """Titles, labels, legend, layout and saving: common to all plots."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc=legend_loc, frameon=False, fontsize='small')
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig, ax


def _draw_target_band(ax, target, zeta, scale=100.0):
    """Dotted line at s* and shaded band [s*-zeta, s*+zeta]."""
    if zeta is not None:
        ax.axhspan((target - zeta) * scale, (target + zeta) * scale,
                   color=BAND_COLOR, alpha=0.18, linewidth=0,
                   label=f'Tolerance band (±ζ, ζ = {zeta * scale:g}%)')
    ax.axhline(target * scale, color=REFERENCE_COLOR, linestyle=':',
               linewidth=1.2, label=f'Target s* = {target * scale:g}%')


def _draw_zero_band(ax, zeta, scale=100.0):
    """For deviation plots: shaded band [-zeta, +zeta] and dotted line at 0."""
    if zeta is not None:
        ax.axhspan(-zeta * scale, zeta * scale, color=BAND_COLOR, alpha=0.18,
                   linewidth=0, label=f'±ζ (ζ = {zeta * scale:g} pp)')
    ax.axhline(0, color=REFERENCE_COLOR, linestyle=':', linewidth=1.2,
               label='s(θ) = s*')


def _split_shades(run):
    """
    Colours for train / val / test of one run.

    If the run uses its optimizer's default colour, the fixed shades of
    OPTIMIZER_SHADES are used. Otherwise (custom ``color`` in load_run, or an
    unknown optimizer) the shades are derived from ``run.color``: mixed with
    black for train and with white for test.
    """
    optimizer = optimizer_of(run.label)
    if (optimizer in OPTIMIZER_SHADES
            and run.color.lower() == OPTIMIZER_COLORS[optimizer].lower()):
        return OPTIMIZER_SHADES[optimizer]
    base = np.array(mcolors.to_rgb(run.color))
    return {'train': mcolors.to_hex(base * 0.75),               # darker
            'val': run.color,
            'test': mcolors.to_hex(base + (1 - base) * 0.5)}    # lighter


def _safe_name(text):
    """Turn a run label into something usable in a file name."""
    return re.sub(r'[^A-Za-z0-9.-]+', '_', text).strip('_')


def _shared_ylim(runs, columns, scale, pad=0.03):
    """Common (ymin, ymax) over all runs and columns, with a small margin."""
    values = pd.concat([run.epoch[c] * scale for run in runs
                        for c in columns if c in run.epoch.columns])
    lo, hi = float(values.min()), float(values.max())
    margin = (hi - lo) * pad if hi > lo else 1.0
    return lo - margin, hi + margin


def _plot_splits_per_run(runs, metric, scale, what, ylabel, save_prefix,
                         ylim=None):
    """
    One figure PER RUN with its train / val / test curves of ``metric``
    (columns train_<metric>, val_<metric>, test_<metric> of the per-epoch CSV).

    Colour = shade of the optimizer colour, line style = split.
    All figures share the same y range (``ylim`` or computed from the data)
    so that they can be compared side by side.
    Files: <save_prefix>_<label>.png / .pdf. Returns {label: (fig, ax)}.
    """
    columns = [f'{split}_{metric}' for split in SPLIT_LINESTYLES]
    if ylim is None:
        ylim = _shared_ylim(runs, columns, scale)

    figures = {}
    for run in runs:
        fig, ax = _new_axes()
        x, xlabel = _x_values(run.epoch, 'epoch')
        shades = _split_shades(run)
        for split, ls in SPLIT_LINESTYLES.items():
            col = f'{split}_{metric}'
            if col not in run.epoch.columns:
                continue
            ax.plot(x, run.epoch[col] * scale, color=shades[split],
                    linestyle=ls, linewidth=LINEWIDTH,
                    label=SPLIT_NAMES[split])
        ax.set_ylim(*ylim)
        save_path = (None if save_prefix is None
                     else f'{save_prefix}_{_safe_name(run.label)}')
        figures[run.label] = _finish(fig, ax,
                                     f'{run.display} – {what} vs. epoch',
                                     xlabel, ylabel, save_path)
    return figures


def _plot_single(runs, source, y, scale=1.0, logy=False,
                 drawstyle='default', min_epoch=None, linestyle='-'):
    """
    One curve per run.

    ``source`` is 'epoch' or 'step' (which DataFrame and which x axis),
    ``y`` is a column name or a function ``df -> Series``.
    """
    fig, ax = _new_axes()
    xlabel = None
    for run in runs:
        df = run.epoch if source == 'epoch' else run.step
        if min_epoch is not None:
            df = df[df['epoch'] >= min_epoch]
        x, xlabel = _x_values(df, source)
        values = (y(df) if callable(y) else df[y]) * scale
        if logy:
            values = _positive_only(values).values
        ax.plot(x, values, color=run.color, linestyle=linestyle,
                linewidth=LINEWIDTH, drawstyle=drawstyle, label=run.display)
    if logy:
        ax.set_yscale('log')
    if xlabel is None:
        xlabel = 'Epoch' if source == 'epoch' else 'Step [×10³]'
    return fig, ax, xlabel


# =============================================================================
# A. Accuracy, loss and generalization
# =============================================================================
def plot_accuracy_epoch_per_optimizer(runs, save_prefix=None, ylim=None):
    """
    A1a: one figure per run with train / val / test accuracy vs epoch.
    ``save_prefix`` e.g. 'figures/A1a_accuracy_epoch' produces
    A1a_accuracy_epoch_LinBreg, A1a_accuracy_epoch_AdaBreg (.png/.pdf).
    All figures share the same y range (pass ``ylim`` to fix it manually).
    """
    return _plot_splits_per_run(runs, 'acc', 100.0, 'accuracy',
                                'Accuracy [%]', save_prefix, ylim)


def plot_val_accuracy_comparison(runs, save_path=None):
    """
    A1c: validation accuracy vs epoch of all runs in one plot, with a dot at
    each run's best-in-tolerance epoch (from <run>_test.csv).
    """
    fig, ax, xlabel = _plot_single(runs, 'epoch', 'val_acc', scale=100.0)
    for run in runs:
        best = run.test[run.test['model'] == 'best_in_tolerance']
        if best.empty:
            continue
        ep = int(best['epoch'].iloc[0])
        at_epoch = run.epoch[run.epoch['epoch'] == ep]
        if at_epoch.empty:
            continue
        ax.plot(ep, 100 * at_epoch['val_acc'].iloc[0], marker='o',
                markersize=7, color=run.color, markeredgecolor='white',
                markeredgewidth=1.0, linestyle='none', zorder=3,
                label=f'{run.display} best in tolerance (epoch {ep})')
    return _finish(fig, ax, 'Validation accuracy: comparison', xlabel,
                   'Validation accuracy [%]', save_path)


def plot_accuracy_step(runs, save_path=None):
    """A1b: train accuracy vs step."""
    fig, ax, xlabel = _plot_single(runs, 'step', 'train_acc', scale=100.0)
    return _finish(fig, ax, 'Train accuracy vs. step', xlabel,
                   'Train accuracy [%]', save_path)


def plot_loss_epoch_per_optimizer(runs, save_prefix=None, ylim=None):
    """
    A2a: one figure per run with train / val / test mean loss vs epoch,
    all with the same y range (A2a_loss_epoch_LinBreg, ..._AdaBreg).
    """
    return _plot_splits_per_run(runs, 'mean_loss', 1.0, 'mean loss',
                                'Mean loss', save_prefix, ylim)


def plot_loss_step(runs, save_path=None):
    """A2b: train mean loss vs step."""
    fig, ax, xlabel = _plot_single(runs, 'step', 'train_mean_loss')
    return _finish(fig, ax, 'Train mean loss vs. step', xlabel,
                   'Train mean loss', save_path)


def plot_generalization_gap(runs, save_path=None):
    """A3: train_acc - val_acc vs epoch, in percentage points."""
    fig, ax, xlabel = _plot_single(
        runs, 'epoch', lambda df: df['train_acc'] - df['val_acc'], scale=100.0)
    ax.axhline(0, color=REFERENCE_COLOR, linewidth=0.8)
    return _finish(fig, ax, 'Generalization gap (train − validation)',
                   xlabel, 'Train acc − Val acc [pp]', save_path)


# =============================================================================
# B. Overall sparsity and distance to the target
# =============================================================================
def plot_sparsity_epoch(runs, target=0.95, zeta=0.01, save_path=None):
    """B1a: overall network sparsity vs epoch with target line and +-zeta band."""
    fig, ax, xlabel = _plot_single(runs, 'epoch', 'val_net_sparse', scale=100.0)
    _draw_target_band(ax, target, zeta)
    return _finish(fig, ax, 'Overall sparsity vs. epoch', xlabel,
                   'Sparsity [%]', save_path)


def plot_sparsity_step(runs, target=0.95, zeta=0.01, save_path=None):
    """B1b: overall network sparsity vs step with target line and +-zeta band."""
    fig, ax, xlabel = _plot_single(runs, 'step', 'net_sparse', scale=100.0)
    _draw_target_band(ax, target, zeta)
    return _finish(fig, ax, 'Overall sparsity vs. step', xlabel,
                   'Sparsity [%]', save_path)


def plot_sparsity_deviation(runs, target=0.95, zeta=0.01, min_epoch=1,
                            save_path=None):
    """
    B2a: signed deviation s(theta) - s* vs step, in percentage points.
    Steps of epochs < ``min_epoch`` are skipped (initial transient).
    """
    fig, ax, xlabel = _plot_single(
        runs, 'step', lambda df: df['net_sparse'] - target,
        scale=100.0, min_epoch=min_epoch)
    _draw_zero_band(ax, zeta)
    return _finish(fig, ax, 'Signed sparsity deviation from target', xlabel,
                   's(θ) − s* [pp]', save_path)


def plot_sparsity_abs_error(runs, target=0.95, zeta=0.01, min_epoch=1,
                            save_path=None):
    """B2b: |s(theta) - s*| vs step, log y axis, with the tolerance zeta."""
    fig, ax, xlabel = _plot_single(
        runs, 'step', lambda df: (df['net_sparse'] - target).abs(),
        scale=100.0, logy=True, min_epoch=min_epoch)
    if zeta is not None:
        ax.axhline(zeta * 100, color=REFERENCE_COLOR, linestyle=':',
                   linewidth=1.2, label=f'Tolerance ζ = {zeta * 100:g} pp')
    return _finish(fig, ax, 'Absolute sparsity error', xlabel,
                   '|s(θ) − s*| [pp]', save_path)


# =============================================================================
# C. Regularization parameter lambda and crossings
# =============================================================================
def plot_lambda_epoch(runs, save_path=None):
    """C1a: lambda vs epoch (log y). lambda_conv == lambda_linear, so only one."""
    fig, ax, xlabel = _plot_single(runs, 'epoch', 'lambda_conv', logy=True)
    return _finish(fig, ax, 'Regularization parameter λ vs. epoch', xlabel,
                   'λ', save_path)


def plot_lambda_step(runs, save_path=None):
    """C1b: lambda vs step (log y)."""
    fig, ax, xlabel = _plot_single(runs, 'step', 'lambda_conv', logy=True)
    return _finish(fig, ax, 'Regularization parameter λ vs. step', xlabel,
                   'λ', save_path)


def plot_crossings(runs, save_path=None):
    """C2: cumulative number of target crossings vs step (step function)."""
    fig, ax, xlabel = _plot_single(runs, 'step', 'crossings', drawstyle='steps-post')
    ax.yaxis.get_major_locator().set_params(integer=True)
    return _finish(fig, ax, 'Cumulative target crossings', xlabel,
                   'Crossings', save_path)


# =============================================================================
# D. Per-layer-type sparsity
# =============================================================================
def plot_conv_sparsity_epoch(runs, save_path=None):
    """D1a: sparsity of the convolutional weights vs epoch."""
    fig, ax, xlabel = _plot_single(runs, 'epoch', 'val_conv_weight_sparse', scale=100.0)
    return _finish(fig, ax, 'Convolutional weight sparsity vs. epoch', xlabel,
                   'Conv sparsity [%]', save_path)


def plot_conv_sparsity_step(runs, save_path=None):
    """D1b: sparsity of the convolutional weights vs step."""
    fig, ax, xlabel = _plot_single(runs, 'step', 'conv_weight_sparse', scale=100.0)
    return _finish(fig, ax, 'Convolutional weight sparsity vs. step', xlabel,
                   'Conv sparsity [%]', save_path)


def plot_linear_sparsity_epoch(runs, save_path=None):
    """D2a: sparsity of the linear (fully connected) weights vs epoch."""
    fig, ax, xlabel = _plot_single(runs, 'epoch', 'val_linear_weight_sparse', scale=100.0)
    return _finish(fig, ax, 'Linear layer sparsity vs. epoch', xlabel,
                   'Linear sparsity [%]', save_path)


def plot_linear_sparsity_step(runs, save_path=None):
    """D2b: sparsity of the linear (fully connected) weights vs step."""
    fig, ax, xlabel = _plot_single(runs, 'step', 'linear_weight_sparse', scale=100.0)
    return _finish(fig, ax, 'Linear layer sparsity vs. step', xlabel,
                   'Linear sparsity [%]', save_path)


# =============================================================================
# E. Learning rate
# =============================================================================
def plot_learning_rate(runs, logy=True, save_path=None):
    """
    E1: learning rate vs epoch. Log y by default because LinBreg and AdaBreg
    use learning rates that differ by orders of magnitude.
    """
    fig, ax, xlabel = _plot_single(runs, 'epoch', 'lr', logy=logy)
    return _finish(fig, ax, 'Learning rate schedule', xlabel,
                   'Learning rate', save_path)


# =============================================================================
# F. Summary table
# =============================================================================
# Display names for the 'model' column of <run>_test.csv.
MODEL_NAMES = {
    'best_in_tolerance': 'Best (in tolerance)',
    'last_epoch': 'Last epoch',
}

# Number formatting of the table (used for PNG/PDF/LaTeX and notebook display).
PCT_DECIMALS = 2
LAMBDA_DECIMALS = 4

# Table rendering (matplotlib).
TABLE_FONTSIZE = 9
TABLE_HEADER_BG = '#eeeeee'
TABLE_HEAVY_RULE = 1.0      # \toprule / \bottomrule
TABLE_LIGHT_RULE = 0.5      # \midrule


def _as_bool(value):
    """Robust bool conversion (CSV values may be read as bool or as text)."""
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes')
    return bool(value)


def _prepare_save_base(save_path, extensions=('.csv', '.png', '.pdf', '.tex')):
    """Strip a known extension from ``save_path`` and create its folder."""
    root, ext = os.path.splitext(save_path)
    if ext.lower() in extensions:
        save_path = root
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    return save_path


def summary_table(runs, save_path=None, latex_label='tab:summary_run03'):
    """
    F1: one row per (run, model) with model in {best_in_tolerance, last_epoch}.

    Accuracies and sparsities in %. 'λ' and 'Crossings' are read from the
    per-epoch CSV at the epoch of that checkpoint (best epoch vs last epoch).

    Returns the table with numeric values (rounded). If ``save_path`` is given
    (path without extension), it writes:
        <save_path>.csv   numeric values
        <save_path>.png   rendered table, 300 dpi
        <save_path>.pdf   rendered table, vector
        <save_path>.tex   LaTeX table (booktabs), \\label{latex_label}
    """
    rows = []
    for run in runs:
        epoch_by_number = run.epoch.set_index('epoch')
        for _, r in run.test.iterrows():
            ep = int(r['epoch'])
            at_epoch = (epoch_by_number.loc[ep]
                        if ep in epoch_by_number.index
                        else run.epoch.iloc[-1])
            rows.append({
                'Optimizer': run.display,
                'Model': MODEL_NAMES.get(r['model'], r['model']),
                'Epoch': ep,
                'Train acc (%)': 100 * r['train_acc'],
                'Val acc (%)': 100 * r['val_acc'],
                'Test acc (%)': 100 * r['test_acc'],
                'Sparsity (%)': 100 * r['net_sparse'],
                'Conv sparsity (%)': 100 * r['conv_weight_sparse'],
                'Linear sparsity (%)': 100 * r['linear_weight_sparse'],
                'In tolerance': 'Yes' if _as_bool(r['in_tolerance']) else 'No',
                'λ': float(at_epoch['lambda_conv']),
                'Crossings': int(at_epoch['crossings']),
            })
    table = pd.DataFrame(rows)
    pct_cols = [c for c in table.columns if c.endswith('(%)')]
    table[pct_cols] = table[pct_cols].round(PCT_DECIMALS)
    table['λ'] = table['λ'].round(LAMBDA_DECIMALS)

    if save_path is not None:
        save_path = _prepare_save_base(save_path)
        table.to_csv(save_path + '.csv', index=False)
        formatted = format_summary_table(table)
        save_table_figure(formatted, save_path)
        save_table_latex(formatted, save_path + '.tex', label=latex_label)
    return table


def format_summary_table(table):
    """
    Return a copy of the table with every cell as a formatted string:
    percentages with 2 decimals, λ with 4 decimals, Epoch/Crossings as integers.
    Strings guarantee trailing zeros (e.g. '85.30', not '85.3').
    """
    out = table.copy()
    for col in out.columns:
        if col.endswith('(%)'):
            out[col] = out[col].map(lambda v: f'{v:.{PCT_DECIMALS}f}')
        elif col == 'λ':
            out[col] = out[col].map(lambda v: f'{v:.{LAMBDA_DECIMALS}f}')
        elif col in ('Epoch', 'Crossings'):
            out[col] = out[col].map(lambda v: f'{int(v):d}')
        else:
            out[col] = out[col].astype(str)
    return out


def _split_header(col):
    """
    Split a column name into two header lines to keep columns narrow:
    'Train acc (%)' -> ('Train acc', '(%)'), 'In tolerance' -> ('In', 'tolerance'),
    'Epoch' -> ('Epoch', '').
    """
    if col.endswith(' (%)'):
        return col[:-4], '(%)'
    if ' ' in col:
        first, second = col.rsplit(' ', 1)
        return first, second
    return col, ''


def save_table_figure(formatted, save_path, fontsize=TABLE_FONTSIZE):
    """
    Render a (string) DataFrame as a booktabs-style table with matplotlib and
    save it as <save_path>.png (300 dpi) and <save_path>.pdf.

    No axes, bold header on light gray, horizontal rules only:
    heavy rule above the header and below the last row, light rule below the
    header. Returns the figure.
    """
    headers = ['\n'.join(p for p in _split_header(c) if p)
               for c in formatted.columns]
    n_rows, n_cols = formatted.shape

    fig, ax = plt.subplots(figsize=(6.5, 0.3 * (n_rows + 2)))
    ax.axis('off')
    tbl = ax.table(cellText=formatted.values.tolist(), colLabels=headers,
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.auto_set_column_width(list(range(n_cols)))
    tbl.scale(1, 1.4)                      # more vertical padding per row

    # Cell borders are switched off. (A matplotlib cell with only some edges
    # visible does not fill its background, so the rules are drawn below as
    # separate lines instead of as cell edges.)
    cells = tbl.get_celld()
    for (row, _), cell in cells.items():
        if row == 0:                       # header: gray background, bold
            cell.visible_edges = 'closed'
            cell.set_facecolor(TABLE_HEADER_BG)
            cell.set_edgecolor(TABLE_HEADER_BG)
            cell.set_text_props(fontweight='bold')
            cell.set_height(cell.get_height() * 1.7)   # two-line header
        else:
            cell.visible_edges = 'open'    # no lines inside the body

    # Draw once so that the cells get their final positions, then add the
    # booktabs rules: \toprule, \midrule (below header), \bottomrule.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_axes = ax.transAxes.inverted()

    def extent(row, col):
        return cells[row, col].get_window_extent(renderer).transformed(to_axes)

    left, right = extent(0, 0).x0, extent(0, n_cols - 1).x1
    rules = [(extent(0, 0).y1, TABLE_HEAVY_RULE),        # \toprule
             (extent(0, 0).y0, TABLE_LIGHT_RULE),        # \midrule
             (extent(n_rows, 0).y0, TABLE_HEAVY_RULE)]   # \bottomrule
    for y, lw in rules:
        ax.plot([left, right], [y, y], transform=ax.transAxes, color='black',
                linewidth=lw, solid_capstyle='butt', clip_on=False)

    # Tight bounding box around the table itself (not the empty axes).
    bbox = (tbl.get_window_extent(renderer)
            .transformed(fig.dpi_scale_trans.inverted())
            .padded(0.03))
    fig.savefig(save_path + '.png', dpi=DPI, bbox_inches=bbox)
    fig.savefig(save_path + '.pdf', bbox_inches=bbox)
    return fig


def _latex_escape(text):
    """Escape LaTeX special characters and convert Greek letters to math."""
    replacements = {
        '\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
        '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
        'λ': r'$\lambda$', 'Δ': r'$\Delta$', 'ζ': r'$\zeta$', 'θ': r'$\theta$',
        '—': '---',
    }
    return ''.join(replacements.get(ch, ch) for ch in str(text))


def save_table_latex(formatted, path, caption='TODO: caption.',
                     label='tab:summary_run03'):
    """
    Write a (string) DataFrame as a LaTeX table using booktabs.
    Requires \\usepackage{booktabs} in the thesis preamble.
    """
    cols = list(formatted.columns)
    align = ''.join('l' if c in ('Optimizer', 'Model', 'Metric')
                    else 'c' if c == 'In tolerance'
                    else 'r' for c in cols)
    first, second = zip(*(_split_header(c) for c in cols))

    lines = [
        r'% Requires \usepackage{booktabs}',
        r'\begin{table}[htbp]',
        r'  \centering',
        r'  \small',
        r'  \setlength{\tabcolsep}{4pt}',
        rf'  \caption{{{caption}}}',
        rf'  \label{{{label}}}',
        r'  % If the table is wider than \textwidth, wrap the tabular in',
        r'  % \resizebox{\textwidth}{!}{ ... }',
        rf'  \begin{{tabular}}{{{align}}}',
        r'    \toprule',
        '    ' + ' & '.join(_latex_escape(h) for h in first) + r' \\',
    ]
    if any(second):
        lines.append('    ' + ' & '.join(_latex_escape(h) for h in second)
                     + r' \\')
    lines.append(r'    \midrule')
    for _, row in formatted.iterrows():
        lines.append('    ' + ' & '.join(_latex_escape(v) for v in row)
                     + r' \\')
    lines += [
        r'    \bottomrule',
        r'  \end{tabular}',
        r'\end{table}',
        '',
    ]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


# =============================================================================
# G. Δt comparison (λ updated every step vs every Δt steps)
# =============================================================================
# Colour = optimizer, shade = Δt (dark for Δt=1, base colour for Δt=50).
DT_COLORS = {
    'LinBreg': {1: '#1a5aa3', 50: '#257de0'},
    'AdaBreg': {1: '#b8501c', 50: '#f47230'},
}
DT_LINESTYLES = {1: '-', 50: '--'}
DT_FALLBACK_LINESTYLE = '-.'        # any other Δt value

# Columns of the step CSV and how they are aggregated by resample_step.
_STEP_MEAN_COLUMNS = ['train_mean_loss', 'train_acc']
_STEP_LAST_COLUMNS = ['epoch', 'net_sparse', 'conv_weight_sparse',
                      'linear_weight_sparse', 'lambda_conv', 'lambda_linear',
                      'crossings', 'lr']


def resample_step(df, every=50):
    """
    Bring step data to a coarser, common resolution of ``every`` steps.

    Rows are grouped into blocks ``block = ceil(global_step / every)``:
    - train_mean_loss, train_acc       -> mean over the block
      (they are averages over the logging window, so averaging is consistent)
    - sparsities, λ, crossings, lr, epoch -> last value of the block
      (they are states at a given step, so the last value is the state at
      the end of the block)
    - global_step = block * every

    Data that is already logged every ``every`` steps is returned unchanged.
    """
    block = np.ceil(df['global_step'] / every).astype(int).rename('block')
    agg = {c: 'mean' for c in _STEP_MEAN_COLUMNS if c in df.columns}
    agg.update({c: 'last' for c in _STEP_LAST_COLUMNS if c in df.columns})
    out = df.groupby(block).agg(agg)
    out['global_step'] = out.index * every
    columns = [c for c in df.columns if c in out.columns]
    return out.reset_index(drop=True)[columns]


def _dt_style(run):
    """(colour, linestyle) of a run in the Δt comparison figures."""
    optimizer = optimizer_of(run.label)
    color = DT_COLORS.get(optimizer, {}).get(run.dt, run.color)
    linestyle = DT_LINESTYLES.get(run.dt, DT_FALLBACK_LINESTYLE)
    return color, linestyle


def _dt_label(run):
    """Legend entry inside a per-optimizer figure: just 'Δt=1' / 'Δt=50'."""
    return f'Δt={run.dt}' if run.dt is not None else run.label


def _group_by_optimizer(runs):
    """{optimizer: [runs sorted by Δt]}, keeping the order of first appearance."""
    groups = {}
    for run in runs:
        groups.setdefault(optimizer_of(run.label) or run.label, []).append(run)
    for group in groups.values():
        group.sort(key=lambda r: (r.dt is None, r.dt or 0))
    return groups


def _step_curve(run, y, scale=1.0, every=50, min_epoch=None):
    """
    (x, y) of a step quantity, resampled to ``every`` steps (None = raw data).
    ``y`` is a column name or a function df -> Series.
    """
    df = resample_step(run.step, every) if every else run.step
    if min_epoch is not None:
        df = df[df['epoch'] >= min_epoch]
    values = y(df) if callable(y) else df[y]
    return df['global_step'] / 1e3, values * scale


def _epoch_curve(run, column, scale=1.0):
    """(x, y) of a per-epoch column."""
    return run.epoch['epoch'], run.epoch[column] * scale


def _plot_dt_comparison(runs, curves, what, xlabel, ylabel, save_prefix,
                        logy=False, drawstyle='default', decorate=None,
                        shared_ylim=False, ylim_include=()):
    """
    Engine of the G figures: ONE FIGURE PER OPTIMIZER comparing its Δt runs.

    ``curves(run)`` returns a list of ``(x, y, label, linestyle)``; if
    linestyle is None the Δt line style is used. Colour always = Δt shade.
    ``decorate(ax)`` adds reference lines/bands.
    ``shared_ylim=True`` gives all figures the same y range (computed from
    all curves of all optimizers plus the values in ``ylim_include``).
    Files: <save_prefix>_<Optimizer>.png/.pdf. Returns {optimizer: (fig, ax)}.
    """
    groups = _group_by_optimizer(runs)
    data = {opt: [(run, curves(run)) for run in group]
            for opt, group in groups.items()}

    ylim = None
    if shared_ylim:
        values = [np.asarray(y, dtype=float)
                  for items in data.values() for _, cs in items
                  for (_, y, _, _) in cs]
        values.append(np.asarray(ylim_include, dtype=float))
        values = np.concatenate(values)
        values = values[np.isfinite(values)]
        lo, hi = float(values.min()), float(values.max())
        margin = 0.03 * (hi - lo) if hi > lo else 1.0
        ylim = (lo - margin, hi + margin)

    figures = {}
    for opt, items in data.items():
        fig, ax = _new_axes()
        for run, cs in items:
            color, dt_linestyle = _dt_style(run)
            for x, y, label, linestyle in cs:
                if logy:
                    y = _positive_only(y).values
                ax.plot(x, y, color=color, linestyle=linestyle or dt_linestyle,
                        linewidth=LINEWIDTH, drawstyle=drawstyle, label=label)
        if decorate is not None:
            decorate(ax)
        if logy:
            ax.set_yscale('log')
        if ylim is not None:
            ax.set_ylim(*ylim)
        save_path = (None if save_prefix is None
                     else f'{save_prefix}_{_safe_name(opt)}')
        figures[opt] = _finish(fig, ax, f'{opt} – {what}', xlabel, ylabel,
                               save_path)
    return figures


def plot_dt_sparsity_deviation(runs, target=0.95, zeta=0.01, min_epoch=1,
                               every=50, save_prefix=None):
    """G1: signed deviation s(θ) − s* [pp] vs step (from epoch 1), same y range."""
    def curves(run):
        x, y = _step_curve(run, lambda df: df['net_sparse'] - target,
                           scale=100.0, every=every, min_epoch=min_epoch)
        return [(x, y, _dt_label(run), None)]
    include = () if zeta is None else (-zeta * 100, zeta * 100)
    return _plot_dt_comparison(
        runs, curves, 'signed sparsity deviation', 'Step [×10³]',
        's(θ) − s* [pp]', save_prefix,
        decorate=lambda ax: _draw_zero_band(ax, zeta),
        shared_ylim=True, ylim_include=include)


def plot_dt_lambda(runs, every=50, save_prefix=None):
    """G2: λ vs step, log y axis."""
    def curves(run):
        x, y = _step_curve(run, 'lambda_conv', every=every)
        return [(x, y, _dt_label(run), None)]
    return _plot_dt_comparison(runs, curves, 'regularization parameter λ',
                               'Step [×10³]', 'λ', save_prefix, logy=True)


def plot_dt_crossings(runs, every=50, save_prefix=None):
    """G3: cumulative target crossings vs step (step function)."""
    def curves(run):
        x, y = _step_curve(run, 'crossings', every=every)
        return [(x, y, _dt_label(run), None)]
    return _plot_dt_comparison(
        runs, curves, 'cumulative target crossings', 'Step [×10³]',
        'Crossings', save_prefix, drawstyle='steps-post',
        decorate=lambda ax: ax.yaxis.get_major_locator().set_params(
            integer=True))


def plot_dt_val_accuracy(runs, save_prefix=None):
    """G4: validation accuracy vs epoch."""
    def curves(run):
        x, y = _epoch_curve(run, 'val_acc', scale=100.0)
        return [(x, y, _dt_label(run), None)]
    return _plot_dt_comparison(runs, curves, 'validation accuracy', 'Epoch',
                               'Validation accuracy [%]', save_prefix)


def plot_dt_early_phase(runs, target=0.95, zeta=0.01, max_step=3000,
                        save_prefix=None):
    """
    G5: zoom on the first ``max_step`` steps with the FULL-resolution step
    data (no resampling). Two stacked panels sharing the x axis:
    top = overall sparsity with target line and ±ζ band, bottom = λ (log).
    λ of runs with Δt > 1 is drawn as a step function (it is constant between
    two updates); for Δt = 1 it is drawn as a normal line.
    Only multi-panel figure of the module.
    """
    figures = {}
    for opt, group in _group_by_optimizer(runs).items():
        fig, (ax_s, ax_l) = plt.subplots(2, 1, sharex=True,
                                         figsize=(FIGSIZE[0], 6.0))
        _style_axes(ax_s)
        _style_axes(ax_l)
        for run in group:
            color, linestyle = _dt_style(run)
            df = run.step[run.step['global_step'] <= max_step]
            x = df['global_step'] / 1e3
            ax_s.plot(x, df['net_sparse'] * 100, color=color,
                      linestyle=linestyle, linewidth=LINEWIDTH,
                      label=_dt_label(run))
            drawstyle = 'steps-post' if (run.dt or 1) > 1 else 'default'
            ax_l.plot(x, _positive_only(df['lambda_conv']).values,
                      color=color, linestyle=linestyle, linewidth=LINEWIDTH,
                      drawstyle=drawstyle, label=_dt_label(run))
        _draw_target_band(ax_s, target, zeta)
        ax_l.set_yscale('log')

        ax_s.set_title(f'{opt} – early phase (first {max_step} steps)')
        ax_s.set_ylabel('Sparsity [%]')
        ax_l.set_ylabel('λ')
        ax_l.set_xlabel('Step [×10³]')
        ax_s.legend(loc='best', frameon=False, fontsize='small')
        ax_l.legend(loc='best', frameon=False, fontsize='small')
        fig.tight_layout()
        if save_prefix is not None:
            save_figure(fig, f'{save_prefix}_{_safe_name(opt)}')
        figures[opt] = (fig, (ax_s, ax_l))
    return figures


def plot_dt_sparsity(runs, target=0.95, zeta=0.01, every=50, save_prefix=None):
    """G7: overall sparsity [%] vs step, dotted target line and ±ζ band."""
    def curves(run):
        x, y = _step_curve(run, 'net_sparse', scale=100.0, every=every)
        return [(x, y, _dt_label(run), None)]
    return _plot_dt_comparison(
        runs, curves, 'overall sparsity', 'Step [×10³]', 'Sparsity [%]',
        save_prefix, decorate=lambda ax: _draw_target_band(ax, target, zeta))


def plot_dt_train_accuracy(runs, save_prefix=None):
    """G8: training accuracy vs epoch."""
    def curves(run):
        x, y = _epoch_curve(run, 'train_acc', scale=100.0)
        return [(x, y, _dt_label(run), None)]
    return _plot_dt_comparison(runs, curves, 'training accuracy', 'Epoch',
                               'Train accuracy [%]', save_prefix)


def plot_dt_loss(runs, save_prefix=None):
    """
    G9: mean loss vs epoch, train (solid) and validation (dotted) together.
    Here Δt is told apart only by the colour shade.
    """
    def curves(run):
        label = _dt_label(run)
        x, y_train = _epoch_curve(run, 'train_mean_loss')
        _, y_val = _epoch_curve(run, 'val_mean_loss')
        return [(x, y_train, f'{label} – Train', '-'),
                (x, y_val, f'{label} – Validation', ':')]
    return _plot_dt_comparison(runs, curves, 'mean loss', 'Epoch',
                               'Mean loss', save_prefix)


def plot_dt_learning_rate(runs, save_prefix=None):
    """G10: learning rate vs epoch (Δt does not change the schedule)."""
    def curves(run):
        x, y = _epoch_curve(run, 'lr')
        return [(x, y, _dt_label(run), None)]
    return _plot_dt_comparison(runs, curves, 'learning rate schedule',
                               'Epoch', 'Learning rate', save_prefix)


# --- G6: Δt summary table ----------------------------------------------------
def _test_row(run, model):
    """Row of <run>_test.csv for ``model`` ('best_in_tolerance'/'last_epoch')."""
    rows = run.test[run.test['model'] == model]
    return None if rows.empty else rows.iloc[0]


def _dt_metrics(run, target, zeta):
    """All G6 metrics of one run, as {metric name: value}."""
    step = run.step
    inside = (step['net_sparse'] - target).abs() <= zeta
    first_step = (int(step.loc[inside, 'global_step'].iloc[0])
                  if inside.any() else np.nan)
    epochs_outside = int((~run.epoch['val_in_tolerance'].map(_as_bool)).sum())
    last = run.epoch.iloc[-1]
    best = _test_row(run, 'best_in_tolerance')
    final = _test_row(run, 'last_epoch')

    def pct(row, column):
        return np.nan if row is None else round(100 * row[column], PCT_DECIMALS)

    return {
        'First step within tolerance': first_step,
        'Epochs outside tolerance': epochs_outside,
        'Final sparsity (%)': round(100 * last['val_net_sparse'], PCT_DECIMALS),
        'Final λ': round(float(last['lambda_conv']), LAMBDA_DECIMALS),
        'Final crossings': int(last['crossings']),
        'Val acc best-in-tolerance (%)': pct(best, 'val_acc'),
        'Test acc best-in-tolerance (%)': pct(best, 'test_acc'),
        'Test acc last epoch (%)': pct(final, 'test_acc'),
        'Best epoch': np.nan if best is None else int(best['epoch']),
    }


def dt_summary_table(runs, target=0.95, zeta=0.01, save_path=None,
                     latex_label='tab:dt_comparison'):
    """
    G6: one column per run (e.g. 'LinBreg Δt=1', 'LinBreg Δt=50', ...) and
    one row per metric:

    - First step within tolerance: first logged global_step with
      |s(θ) − s*| <= ζ (step CSV at its own logging resolution)
    - Epochs outside tolerance: epochs with val_in_tolerance == False
    - Final sparsity (%), Final λ, Final crossings: last row of the epoch CSV
    - Val / Test acc best-in-tolerance (%), Test acc last epoch (%),
      Best epoch: from <run>_test.csv

    Returns the numeric table. With ``save_path`` it writes .csv, .png, .pdf
    and .tex (same style as F1).
    """
    columns = {}
    for group in _group_by_optimizer(runs).values():
        for run in group:
            columns[run.display] = pd.Series(_dt_metrics(run, target, zeta),
                                              dtype=object)
    table = pd.DataFrame(columns)
    table.index.name = 'Metric'
    table = table.reset_index()

    if save_path is not None:
        save_path = _prepare_save_base(save_path)
        table.to_csv(save_path + '.csv', index=False)
        formatted = format_dt_summary_table(table)
        save_table_figure(formatted, save_path)
        save_table_latex(formatted, save_path + '.tex', label=latex_label)
    return table


def _format_metric(metric, value):
    """Format one G6 cell according to its row (metric)."""
    if pd.isna(value):
        return '—'
    if metric.endswith('(%)'):
        return f'{value:.{PCT_DECIMALS}f}'
    if 'λ' in metric:
        return f'{value:.{LAMBDA_DECIMALS}f}'
    return f'{int(value):d}'


def format_dt_summary_table(table):
    """
    String version of the G6 table: the format depends on the ROW
    (percentages 2 decimals, λ 4 decimals, counts/steps/epochs integers,
    missing values '—').
    """
    out = table.copy().astype(object)
    for i, row in table.iterrows():
        for col in table.columns[1:]:
            out.at[i, col] = _format_metric(row['Metric'], row[col])
    return out
