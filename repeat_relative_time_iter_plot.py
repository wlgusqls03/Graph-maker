#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, re, csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter

"""
예시
SCF time 및 iter
python repeat_relative_time_iter_plot15.py   --root result_scf_fixed_test4 --phase scf  --stack_alpha 1.0 --debug_values --materials 'water_cluster' 'C60_dimer' 'MAPbI3' 'beta_carotene'  --precs neu --reference 'ISI_{0,5}'   --scale log --log_minor  --xlabel "order" --ylabel_time " SCF time (s) " --ylabel_iter " SCF iter "   --out result_scf_fixed_test4/neu_only_plot_revised3 --ymin 1 --ymax 1000 --figh 8 --figw 12 --line --line_layout split --title_size 20 --panel_title_size 15 --neu_order_only --tick_size 15 --xtick_rot 0 --plot time

fixed time 및 iter
python repeat_relative_time_iter_plot15.py   --root result_scf_fixed_test4 --phase fixed  --stack_precond  --stack_alpha 1.0 --debug_values --materials 'water_cluster' 'C60_dimer' 'MAPbI3' 'beta_carotene'   --precs neu --reference 'ISI_{0,5}'   --scale log --log_minor  --xlabel "order" --ylabel_time " Diagonalization time (s) " --ylabel_iter "Diagonalization iter"   --out result_scf_fixed_test4/neu_only_plot_revised3 --ymin 1 --ymax 200 --figh 8 --figw 12 --line --line_layout split --title_size 20 --panel_title_size 15 --neu_order_only --tick_size 15 --xtick_rot 0 --line_show_precond --plot iter

periter
python repeat_relative_time_iter_plot15.py   --root result_scf_fixed_test4 --phase fixed  --debug_values
--materials 'CsPbI3' 'MgO' 'Si_diamond' 'aspirin' 'C60'  --precs neu --reference ^CSI_{0,5}'   --scale log --log_minor  --xlabel "order" --ylabel "time per iter(s)"   --out result_scf_fixed_test4/neu_only_plot_revised3 --ymin 0.01 --ymax 50 --figh 8 --figw 12 --line --line_layout split --title_size 20 --panel_title_size 15 --neu_order_only --tick_size 15 --xtick_rot 0  --plot periter
"""

TITLE: Optional[str] = None

BAR_GAP = 2.0
BAR_WIDTH = 1.7
WSPACE = 0.00

_line_split_re = re.compile(r'\s*,\s*(?=(?:[^"]*"[^"]*")*[^"]*$)')
_kv_re = re.compile(r'^\s*([^=]+?)\s*=\s*(.*)\s*$')
_slug_re = re.compile(r"[^A-Za-z0-9_.-]+")
# ==== subscript helpers ====
_math_sub_any_re = re.compile(r"_\{([^}]+)\}")   # e.g., C_{60}_dimer
_math_sub_plain_any_re = re.compile(r"_(\d+)")   # e.g., C_60_dimer
_word_sub_re = re.compile(r'(?<!\$)([A-Za-z]+)(\d+)')  # e.g. MAPbI3, C60
_word_sub_re = re.compile(r'(?<!\$)([A-Za-z]+)(\d+)')
_cluster_suffix_re = re.compile(r"^(?P<base>.+)_(?P<count>\d+)$")

DEFAULT_CLUSTER_MAP: Dict[str, str] = {
    "water_cluster": "H2O",
    "C60": "C60",
}

def normalize_material_for_lookup(s: str) -> str:
    """CLI에서 들어온 수식 표기를 summary 파일의 material 키와 맞추기 위한 정규화.

    - C_{60}_2  → C60_2  (TeX 식만 풀고)
    - C60_2     → C60_2  (실제 키는 그대로 유지)
    """
    if not isinstance(s, str):
        s = str(s)
    s = _math_sub_any_re.sub(r"\1", s)
    return s

def slugify(s: str) -> str:
    return _slug_re.sub("-", str(s)).strip("-")

def _coerce_val(v: str):
    try:
        return json.loads(v)
    except Exception:
        return v.strip().strip('"')

def parse_summary_lines(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    if not path.exists():
        return rows
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        obj: Dict[str, object] = {}
        for chunk in _line_split_re.split(ln):
            m = _kv_re.match(chunk)
            if not m:
                continue
            obj[m.group(1).strip()] = _coerce_val(m.group(2).strip())
        if obj:
            rows.append(obj)
    return rows

def build_label_from_row(row: Dict) -> str:
    prec = row.get("preconditioner")
    if prec == "neumann":
        return f'neu_{{{row.get("order")}}}'
    if prec == "shift-and-invert":
        return f'ISI_{{{row.get("innerorder")},{row.get("pcg_number")}}}'
    if prec == "neu_ISI":
        return f'neu_ISI_({row.get("order")},{row.get("merge_iter")}),' \
               f'({row.get("innerorder")},{row.get("pcg_number")})'
    return str(prec)

def _as_int(x, default=10**9):
    try:
        return int(str(x))
    except Exception:
        return default

def label_sort_key(lbl: str):
    def _order_piece(token):
        try:
            return (0, int(str(token)))
        except Exception:
            return (1, str(token))

    if lbl.startswith("neu_ISI_(") and "),(" in lbl and lbl.endswith(")"):
        try:
            core = lbl[len("neu_ISI_("):-1]
            L, R = core.split("),(")
            o, m = [_as_int(t) for t in L.split(",")]
            i, p = [_as_int(t) for t in R.split(",")]
            return (0, _order_piece(o), _order_piece(m),
                    _order_piece(i), _order_piece(p), lbl)
        except Exception:
            return (0, (1, ""), (1, ""), (1, ""), (1, ""), lbl)
    if lbl.startswith("ISI_{") and lbl.endswith("}"):
        try:
            s = lbl[len("ISI_{"):-1]
            i, p = [_as_int(t) for t in s.split(",")]
            return (1, _order_piece(i), _order_piece(p), lbl)
        except Exception:
            return (1, (1, ""), (1, ""), lbl)
    if lbl.startswith("neu_{") and lbl.endswith("}"):
        try:
            token = lbl[len("neu_{"):-1]
            return (2, _order_piece(token), lbl)
        except Exception:
            return (2, (1, ""), lbl)
    return (3, (1, ""), lbl)

def pick_summary_file(root: Path, phase: str) -> Path:
    return root / ("calculation_summary_fixed.txt"
                   if phase == "fixed"
                   else "calculation_summary_scf.txt")

def filter_rows(rows: List[Dict], *, materials: Optional[Sequence[str]],
                vf: Optional[float]) -> List[Dict]:
    out: List[Dict] = []
    mats = set(materials) if materials else None
    for r in rows:
        if mats and r.get("material") not in mats:
            continue
        if vf is not None:
            try:
                rvf = float(r.get("virtual_factor"))
            except Exception:
                rvf = None
            if rvf is None or abs(rvf - vf) > 1e-12:
                continue
        out.append(r)
    return out

def _iter_key(rows: List[Dict]) -> str:
    return ("diag_iter_count"
            if any("diag_iter_count" in r for r in rows)
            else "scf_iter_count")

def collect_metric(rows: List[Dict], key: str,
                   reference_label: Optional[str]) -> Tuple[List[str], Dict[str, float], Optional[float]]:
    vals: Dict[str, float] = {}
    ref_value: Optional[float] = None
    for r in rows:
        lbl = build_label_from_row(r)
        v = r.get(key)
        if v is None:
            continue
        try:
            vals[lbl] = float(v)
        except Exception:
            continue
    labels_sorted = sorted(vals.keys(), key=label_sort_key)
    if reference_label is not None and reference_label in vals:
        ref_value = float(vals[reference_label])
    return labels_sorted, vals, ref_value

# ---------- transforms ----------
def _transform_for_mode(vals: List[Optional[float]], mode: str,
                        ref: Optional[float]) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for v in vals:
        if v is None:
            out.append(None)
            continue
        if mode == "relative":
            if ref in (None, 0):
                out.append(None)
            else:
                out.append(v / ref)
        elif mode == "log10":
            out.append(np.log10(v) if v > 0 else None)
        else:
            out.append(v)
    return out

def _display_labels(labels: List[str], *, neu_order_only: bool,
                    reference_label: Optional[str]) -> List[str]:
    out: List[str] = []
    for l in labels:
        if reference_label and l == reference_label:
            out.append("ISI")
            continue
        if neu_order_only and l.startswith("neu_{") and l.endswith("}"):
            out.append(l[len("neu_{"):-1])
            continue
        out.append(l)
    return out

def _pretty_material_base(s: str) -> str:
    if not isinstance(s, str):
        s = str(s)
    s = _math_sub_any_re.sub(r"$_{\1}$", s)
    s = _math_sub_plain_any_re.sub(r"$_{\1}$", s)
    s = re.sub(r'_(?!\{)', " ", s)
    s = _word_sub_re.sub(r'\1$_{\2}$', s)
    return (s[:1].upper() + s[1:]) if s else s

def _cluster_suffix(n: int) -> Optional[str]:
    names = {
        1: "monomer",
        2: "dimer",
        3: "trimer",
        4: "tetramer",
        5: "pentamer",
        6: "hexamer",
        7: "heptamer",
        8: "octamer",
        9: "nonamer",
        10: "decamer",
    }
    return names.get(n)

def pretty_material(s: str, *, use_cluster: bool = False,
                    cluster_map: Optional[Dict[str, str]] = None) -> str:
    if not use_cluster:
        return _pretty_material_base(s)

    if not isinstance(s, str):
        s = str(s)
    m = _cluster_suffix_re.match(s)
    if m:
        base = m.group("base")
        cnt = int(m.group("count")) if m.group("count") else 0
        formula = (cluster_map or {}).get(base, base)
        base_fmt = _pretty_material_base(formula)
        suffix = _cluster_suffix(cnt)
        if suffix:
            return f"{base_fmt} {suffix}"
        return f"({base_fmt})$_{{{cnt}}}$"
    return _pretty_material_base(s)

def _apply_log_minor(ax, enable: bool, alpha: float):
    if not enable or ax.get_yscale() != "log":
        return
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0,
                                          subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="minor", axis="y", linestyle="-",
            linewidth=0.4, alpha=alpha, color="#bbbbbb")

# ---------- naming helper ----------
def make_name(stub: str, *, phase: str, mats: List[str],
              precs: Sequence[str],
              reference: Optional[str], vf: Optional[float], mode: str,
              layout: str, ext: str = "png") -> str:
    mats_tag = slugify("-".join(mats) if mats else "ALL")
    precs_tag = slugify("-".join(precs) if precs else "ALL")
    ref_tag = slugify(reference if (reference is not None and str(reference).strip()) else "NONE")
    vf_tag = slugify(f"{vf}") if vf is not None else "auto"
    scale_tag = slugify(mode)
    return (
        f"{stub}__{phase}__mats-{mats_tag}__precs-{precs_tag}"
        f"__ref-{ref_tag}__vf-{vf_tag}__scale-{scale_tag}"
        f"__layout-{layout}.{ext}"
    )

def make_name_safe(stub: str, *, phase: str, mats: List[str],
                   precs: Sequence[str],
                   reference: Optional[str], vf: Optional[float], mode: str,
                   layout: str, ext: str = "png") -> str:
    try:
        return make_name(stub, phase=phase, mats=mats, precs=precs,
                         reference=reference, vf=vf, mode=mode,
                         layout=layout, ext=ext)
    except Exception as exc:
        mats_tag = slugify("-".join(mats) if mats else "ALL")
        layout_tag = slugify(layout)
        print(f"[WARN] make_name fallback because of error: {exc}")
        return f"{stub}__{phase}__mats-{mats_tag}__layout-{layout_tag}.{ext}"

# ---------- 공통 수집기 ----------
def _gather_series(by_mat: Dict[str, List[Dict]], materials: List[str], *,
                   plot_kind: str, reference: Optional[str],
                   time_key: str) -> Tuple[
                       List[str],
                       Dict[str, Dict[str, float]],
                       Dict[str, Optional[float]]
                   ]:
    labels_union: List[str] = []
    values_by_mat: Dict[str, Dict[str, float]] = {}
    ref_by_mat: Dict[str, Optional[float]] = {}

    for mat in materials:
        rows = by_mat.get(mat, [])
        itkey = _iter_key(rows)

        if plot_kind == "time":
            ls, mp, ref = collect_metric(rows, time_key, reference)
        elif plot_kind == "iter":
            ls, mp, ref = collect_metric(rows, itkey, reference)
        else:  # periter
            mp: Dict[str, float] = {}
            for r in rows:
                if time_key in r and itkey in r:
                    lbl = build_label_from_row(r)
                    try:
                        it = float(r[itkey])
                        tt = float(r[time_key])
                        if it > 0:
                            mp[lbl] = tt / it
                    except Exception:
                        pass
            ls = sorted(mp.keys(), key=label_sort_key)
            ref = mp.get(reference) if (reference and reference in mp) else None

        values_by_mat[mat] = mp
        ref_by_mat[mat] = ref
        labels_union.extend(ls)

    labels_union = sorted(sorted(set(labels_union)), key=label_sort_key)
    return labels_union, values_by_mat, ref_by_mat

# ---------- BAR: single material panel ----------
def _single_panel_bars(ax, labels: List[str], raw_vals: List[Optional[float]], *,
                       mode: str, y_minmax: Optional[Tuple[float, float]],
                       reference_value: Optional[float],
                       ylabel: Optional[str], hide_y_labels: bool,
                       hide_x_labels: bool,
                       neu_order_only: bool, log_minor: bool,
                       log_minor_alpha: float,
                       reference_label: Optional[str],
                       xtick_rot: float, tick_size: float,
                       y_label_size: float,
                       shares_raw: Optional[Dict[str, float]] = None,
                       stack_precond: bool = False,
                       stack_label_size: float = 7.5,
                       stack_pct_size: float = 7.0,
                       stack_text: str = "Preconditioning",
                       stack_color: str = "#000000",
                       stack_alpha: float = 0.45,
                       stack_pct_color: str = "#000000"):
    vals = _transform_for_mode(raw_vals, mode, reference_value)
    n = len(labels)
    x = np.arange(n) * BAR_GAP
    heights = [0.0 if v is None else float(v) for v in vals]
    bars = ax.bar(x, heights, width=BAR_WIDTH)

    finite = [(i, v) for i, v in enumerate(vals)
              if v is not None and np.isfinite(v)]
    if finite:
        vmin_i = min(finite, key=lambda t: t[1])[0]
        vmax_i = max(finite, key=lambda t: t[1])[0]
        for i, b in enumerate(bars):
            if i == vmin_i:
                b.set_color("#2ca02c")
            if i == vmax_i:
                b.set_color("#ff7f0e")

    if stack_precond and shares_raw:
        for i, b in enumerate(bars):
            lbl = labels[i]
            base_h = heights[i]
            share = shares_raw.get(lbl)
            if base_h is None or share is None:
                continue
            try:
                share = max(0.0, min(1.0, float(share)))
            except Exception:
                continue
            seg_h = base_h * share
            ax.bar(
                b.get_x() + b.get_width() / 2,
                seg_h,
                width=b.get_width() * 0.96,
                bottom=b.get_y(),
                color=stack_color,
                alpha=stack_alpha,
                edgecolor="none",
            )

    disp_labels = _display_labels(labels,
                                  neu_order_only=neu_order_only,
                                  reference_label=reference_label)
    ax.set_xticks(x)
    ax.set_xticklabels(disp_labels, rotation=xtick_rot, ha="right")
    ax.tick_params(axis="x", labelsize=tick_size, pad=2)
    if n:
        ax.set_xlim(x[0] - BAR_WIDTH, x[-1] + BAR_WIDTH)

    ax.set_yscale("log" if mode in ("relative", "log") else "linear")
    if y_minmax is not None and all(v is not None for v in y_minmax):
        ax.set_ylim(*y_minmax)

    if reference_value is not None:
        if mode == "relative":
            yref = 1.0
        elif mode == "log10":
            yref = np.log10(reference_value) if reference_value > 0 else None
        else:
            yref = reference_value
        if yref is not None and np.isfinite(yref):
            ax.axhline(yref, linestyle=(0, (5, 4)), linewidth=1.2)

    _apply_log_minor(ax, enable=log_minor, alpha=log_minor_alpha)

    if hide_y_labels:
        ax.tick_params(axis="y", which="both", labelleft=False)
        ax.set_ylabel("")
    else:
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=y_label_size)
    if hide_x_labels:
        ax.tick_params(axis="x", which="both", labelbottom=False)

# ---------- LINES: combined ----------
def _render_lines(ax, materials: List[str], by_mat: Dict[str, List[Dict]], *,
                  precs: Sequence[str], reference: Optional[str],
                  mode: str, y_minmax: Optional[Tuple[float, float]],
                  neu_order_only: bool, log_minor: bool,
                  log_minor_alpha: float,
                  xlabel: Optional[str], ylabel_text: Optional[str],
                  plot_kind: str, legend_size: float,
                  xtick_rot: float, tick_size: float,
                  line_show_precond: bool,
                  x_label_size: float,
                  y_label_size: float,
                  use_cluster: bool,
                  cluster_map: Optional[Dict[str, str]],
                  time_key: str):
    famset = set(precs or [])

    def family(lbl: str) -> str:
        if lbl.startswith("neu_ISI_"):
            return "neu_ISI"
        if lbl.startswith("ISI_{"):
            return "ISI"
        if lbl.startswith("neu_{"):
            return "neu"
        return "other"

    all_labels, values_by_mat, ref_by_mat = _gather_series(
        by_mat, materials,
        plot_kind=plot_kind, reference=reference,
        time_key=time_key,
    )
    labels = [l for l in all_labels if (family(l) in famset) or (not famset)]
    if not labels:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    x = np.arange(len(labels))
    disp_labels = _display_labels(labels,
                                  neu_order_only=neu_order_only,
                                  reference_label=reference)
    ax.set_xticks(x)
    ax.set_xticklabels(disp_labels, rotation=xtick_rot, ha="right")
    ax.tick_params(axis="x", labelsize=tick_size, pad=2)

    def gather_precond_series(mat: str) -> Tuple[List[Optional[float]], Optional[float]]:
        rows = by_mat.get(mat, [])
        ls2, mp2, ref2 = collect_metric(rows, "preconditioning_total",
                                        reference)
        mp2_full = {l: mp2.get(l) for l in labels}
        y_raw2 = [mp2_full.get(l) for l in labels]
        return y_raw2, ref2

    for mat in materials:
        raw_map = values_by_mat.get(mat, {})
        y_raw: List[Optional[float]] = [
            raw_map.get(l) if l in raw_map else None for l in labels
        ]
        y = _transform_for_mode(y_raw, mode, ref_by_mat.get(mat))
        y = [np.nan if (v is None or not np.isfinite(v))
             else float(v) for v in y]
        line, = ax.plot(
            x, y, marker="o",
            label=f"{pretty_material(mat, use_cluster=use_cluster, cluster_map=cluster_map)} (Davidson)"
        )

        if plot_kind == "time" and line_show_precond:
            y2_raw, ref2 = gather_precond_series(mat)
            y2 = _transform_for_mode(y2_raw, mode, ref2)
            y2 = [np.nan if (v is None or not np.isfinite(v))
                  else float(v) for v in y2]
            ax.plot(
                x, y2, marker="o", linestyle="-",
                label=f"{pretty_material(mat, use_cluster=use_cluster, cluster_map=cluster_map)} (Precond)"
            )

        ref_val = ref_by_mat.get(mat)
        if ref_val is not None and np.isfinite(ref_val):
            if mode == "relative":
                yref = 1.0
            elif mode == "log10":
                yref = np.log10(ref_val) if ref_val > 0 else None
            else:
                yref = ref_val
            if yref is not None and np.isfinite(yref):
                ax.axhline(
                    yref, linestyle=(0, (5, 4)), linewidth=1.2,
                    color=line.get_color(), alpha=0.9, zorder=0,
                )

    ax.set_yscale("log" if mode in ("relative", "log") else "linear")
    if y_minmax is not None and all(v is not None for v in y_minmax):
        ax.set_ylim(*y_minmax)
    if ylabel_text:
        ax.set_ylabel(ylabel_text, fontsize=y_label_size)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=x_label_size)
    leg = ax.legend(frameon=False, ncol=1)
    if leg:
        for txt in leg.get_texts():
            txt.set_fontsize(legend_size)
    _apply_log_minor(ax, enable=log_minor, alpha=log_minor_alpha)

# ---------- LINES: split ----------
def _render_split_lines(materials: List[str], by_mat: Dict[str, List[Dict]], *,
                        precs: Sequence[str], reference: Optional[str],
                        mode: str, y_minmax: Optional[Tuple[float, float]],
                        neu_order_only: bool, log_minor: bool,
                        log_minor_alpha: float,
                        xlabel: Optional[str], ylabel_text: Optional[str],
                        plot_kind: str, legend_size: float,
                        xtick_rot: float, tick_size: float,
                        line_show_precond: bool,
                        panel_title_size: float,
                        x_label_size: float,
                        y_label_size: float,
                        use_cluster: bool,
                        cluster_map: Optional[Dict[str, str]],
                        time_key: str):
    famset = set(precs or [])

    def family(lbl: str) -> str:
        if lbl.startswith("neu_ISI_"):
            return "neu_ISI"
        if lbl.startswith("ISI_{"):
            return "ISI"
        if lbl.startswith("neu_{"):
            return "neu"
        return "other"

    panes = len(materials)
    fig_w = max(3.0 * panes, 4.0)
    fig_h = 3.2
    fig, axes = plt.subplots(
        1, panes, figsize=(fig_w, fig_h),
        sharey=False, squeeze=False,
        gridspec_kw={"wspace": WSPACE},
    )
    axes = axes.ravel().tolist()

    for i, mat in enumerate(materials):
        ax = axes[i]
        all_labels, values_by_mat, ref_by_mat = _gather_series(
            by_mat, [mat],
            plot_kind=plot_kind, reference=reference,
            time_key=time_key,
        )
        labels = [l for l in all_labels if (family(l) in famset) or (not famset)]
        if not labels:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        x = np.arange(len(labels))
        disp_labels = _display_labels(labels,
                                      neu_order_only=neu_order_only,
                                      reference_label=reference)
        ax.set_xticks(x)
        ax.set_xticklabels(disp_labels, rotation=xtick_rot, ha="right")
        ax.tick_params(axis="x", labelsize=tick_size, pad=2)

        raw_map = values_by_mat.get(mat, {})
        y_raw: List[Optional[float]] = [
            raw_map.get(l) if l in raw_map else None for l in labels
        ]
        y = _transform_for_mode(y_raw, mode, ref_by_mat.get(mat))
        y = [np.nan if (v is None or not np.isfinite(v))
             else float(v) for v in y]
        line, = ax.plot(x, y, marker="o", label="Davidson")

        if plot_kind == "time" and line_show_precond:
            rows = by_mat.get(mat, [])
            ls2, mp2, ref2 = collect_metric(rows, "preconditioning_total",
                                            reference)
            mp2_full = {l: mp2.get(l) for l in labels}
            y2_raw = [mp2_full.get(l) for l in labels]
            y2 = _transform_for_mode(y2_raw, mode, ref2)
            y2 = [np.nan if (v is None or not np.isfinite(v))
                  else float(v) for v in y2]
            ax.plot(x, y2, marker="o", linestyle="--", label="Precond")

        ref_val = ref_by_mat.get(mat)
        if ref_val is not None and np.isfinite(ref_val):
            if mode == "relative":
                yref = 1.0
            elif mode == "log10":
                yref = np.log10(ref_val) if ref_val > 0 else None
            else:
                yref = ref_val
            if yref is not None and np.isfinite(yref):
                ax.axhline(
                    yref, linestyle=(0, (5, 4)), linewidth=1.2,
                    color=line.get_color(), alpha=0.9, zorder=0,
                )

        ax.set_yscale("log" if mode in ("relative", "log") else "linear")
        if y_minmax is not None and all(v is not None for v in y_minmax):
            ax.set_ylim(*y_minmax)
        if i == 0 and (ylabel_text):
            ax.set_ylabel(ylabel_text, fontsize=y_label_size)
        else:
            ax.tick_params(axis="y", which="both", labelleft=False)
            ax.set_ylabel("")
        ax.set_xlabel(xlabel or ("order" if neu_order_only else "preconditioners"),
                      fontsize=x_label_size)
        leg = ax.legend(frameon=False, ncol=1)
        if leg:
            for txt in leg.get_texts():
                txt.set_fontsize(legend_size)
        _apply_log_minor(ax, enable=log_minor, alpha=log_minor_alpha)
        ax.set_title(pretty_material(mat, use_cluster=use_cluster,
                                     cluster_map=cluster_map),
                     fontsize=panel_title_size)

    return fig, axes

# ---------- API ----------
def build_relative_figures(root_dir: str | Path, *,
                           phase: str = "fixed",
                           virtual_factor: Optional[float] = None,
                           materials: Optional[Sequence[str]] = None,
                           mats: Optional[Sequence[str]] = None,
                           precs: Sequence[str] = ("neu", "ISI", "neu_ISI"),
                           reference: Optional[str] = "ISI_{0,5}",
                           y_minmax: Tuple[float, float] | None = None,
                           out: Optional[str | Path] = None,
                           line: bool = False,
                           scale: str = "auto",
                           title: Optional[str] = None,
                           figw: Optional[float] = None,
                           figh: Optional[float] = None,
                           plot: str = "both",
                           xlabel: Optional[str] = None,
                           ylabel: Optional[str] = None,
                           ylabel_time: Optional[str] = None,
                           ylabel_iter: Optional[str] = None,
                           neu_order_only: bool = False,
                           log_minor: bool = False,
                           log_minor_alpha: float = 0.75,
                           stack_precond: bool = False,
                           stack_label_size: float = 7.5,
                           stack_pct_size: float = 0,
                           stack_color: str = "#000000",
                           stack_alpha: float = 1,
                           stack_pct_color: str = "#000000",
                           bottom_margin: float = 0.18,
                           xlabel_y: float = 0.02,
                           stack_text: str = "Preconditioning",
                           debug_values: bool = False,
                           # FONT HYPERPARAMS
                           title_size: float = 15.0,
                           panel_title_size: float = 20.0,
                           label_size: float = 10.0,
                           tick_size: float = 15.0,
                           legend_size: float = 11.0,
                           xtick_rot: float = 0.0,
                           x_label_size: float = 15.0,
                           y_label_size: float = 15.0,
                           # LAYOUT/LINE OPTIONS
                           bar_layout: str = "split",
                           line_layout: str = "combined",
                           line_show_precond: bool = True,
                           cluster_map: Optional[Dict[str, str]] = None,
                           # Backward-compat shim: accept --cluster payload directly
                           cluster: Optional[Sequence[str]] = None
                           ) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:

    plt.rcParams.update({
        "axes.titlesize": panel_title_size,
        "axes.labelsize": label_size,
        "xtick.labelsize": tick_size,
        "ytick.labelsize": tick_size,
        "legend.fontsize": legend_size,
    })

    if materials is None and mats is not None:
        materials = list(mats)

    materials_norm = [normalize_material_for_lookup(m)
                      for m in materials] if materials else None
    root = Path(root_dir)
    out = Path(out) if out is not None else root
    out.mkdir(parents=True, exist_ok=True)
    rows = filter_rows(
        parse_summary_lines(pick_summary_file(root, phase)),
        materials=materials_norm, vf=virtual_factor,
    )

    by_mat: Dict[str, List[Dict]] = {}
    for r in rows:
        by_mat.setdefault(r.get("material"), []).append(r)
    mat_list = list(materials_norm) if materials_norm else sorted(by_mat.keys())

    reference = None if (reference is None or str(reference).strip() == "") else reference
    if scale == "auto":
        mode = "relative" if reference is not None else "absolute"
    else:
        mode = scale

    # 여기서 phase에 따라 사용할 time 컬럼 선택
    time_key = "gospel_total" if phase == "scf" else "davidson_total"

    if cluster_map is None and cluster is not None:
        temp_map = DEFAULT_CLUSTER_MAP.copy()
        temp_map.update(parse_cluster_args(cluster))
        cluster_map = temp_map

    use_cluster = bool(cluster_map)

    # optional debug dump
    if debug_values and mat_list:
        for kind in ("time", "iter", "periter"):
            labels_u, vals_by_m, ref_by_m = _gather_series(
                by_mat, mat_list, plot_kind=kind,
                reference=reference, time_key=time_key,
            )
            with (out / f"debug_{kind}.csv").open(
                "w", newline="", encoding="utf-8"
            ) as f:
                w = csv.writer(f)
                w.writerow(["material", "label", "value", "ref"])
                for mat in mat_list:
                    refv = ref_by_m.get(mat)
                    for l in labels_u:
                        v = vals_by_m.get(mat, {}).get(l)
                        if v is not None:
                            w.writerow([mat, l, v, refv])

    # ----- BAR RENDERERS (both layouts) -----
    def render_bars_for_metric(plot_kind: str,
                               ylabel_text: Optional[str],
                               name_stub: str) -> Optional[Path]:
        if bar_layout == "combined":
            all_labels, values_by_mat, ref_by_mat = _gather_series(
                by_mat, mat_list, plot_kind=plot_kind,
                reference=reference, time_key=time_key,
            )
            labels = [l for l in all_labels]
            if not labels:
                return None
            fig_w_ = figw or 10.0
            fig_h_ = figh or 5.0
            fig, ax = plt.subplots(figsize=(fig_w_, fig_h_))

            x = np.arange(len(labels)) * (BAR_GAP + BAR_WIDTH)
            M = max(1, len(mat_list))
            width = BAR_WIDTH / M
            for mi, mat in enumerate(mat_list):
                raw_map = values_by_mat.get(mat, {})
                raw_vals = [raw_map.get(l) for l in labels]
                ref_val = ref_by_mat.get(mat)
                vals = _transform_for_mode(raw_vals, mode, ref_val)
                heights = [0.0 if v is None else float(v) for v in vals]
                xi = x + (mi - (M - 1) / 2) * width
                bars = ax.bar(
                    xi, heights, width=width,
                    label=pretty_material(mat, use_cluster=use_cluster,
                                          cluster_map=cluster_map),
                )

                if stack_precond and plot_kind == "time":
                    rows_mat = by_mat.get(mat, [])
                    map_prec = {
                        build_label_from_row(r): float(r["preconditioning_total"])
                        for r in rows_mat
                        if "preconditioning_total" in r and "davidson_total" in r
                    }
                    map_total = {
                        build_label_from_row(r): float(r["davidson_total"])
                        for r in rows_mat
                        if "davidson_total" in r
                    }
                    for i, b in enumerate(bars):
                        l = labels[i]
                        tot = map_total.get(l)
                        pre = map_prec.get(l)
                        if tot and tot > 0 and pre is not None:
                            share = max(0.0, min(1.0, pre / tot))
                            ax.bar(
                                b.get_x(), heights[i] * share,
                                width=width * 0.96,
                                bottom=0.0,
                                color=stack_color,
                                alpha=stack_alpha,
                                edgecolor="none",
                            )

            disp = _display_labels(labels,
                                   neu_order_only=neu_order_only,
                                   reference_label=reference)
            ax.set_xticks(x)
            ax.set_xticklabels(disp, rotation=xtick_rot, ha="right")
            ax.tick_params(axis="x", labelsize=tick_size, pad=2)
            ax.set_yscale("log" if mode in ("relative", "log") else "linear")
            if y_minmax is not None and all(v is not None for v in y_minmax):
                ax.set_ylim(*y_minmax)
            if ylabel_text:
                ax.set_ylabel(ylabel_text)
            ax.set_xlabel(xlabel or ("order" if neu_order_only else "preconditioners"))
            leg = ax.legend(frameon=False, ncol=1)
            if leg:
                for txt in leg.get_texts():
                    txt.set_fontsize(legend_size)
            if TITLE or title:
                ax.set_title(TITLE or title, fontsize=title_size)
            fig.subplots_adjust(bottom=bottom_margin)

            name = make_name_safe(
                name_stub, phase=phase, mats=mat_list, precs=precs,
                reference=reference, vf=virtual_factor,
                mode=mode, layout="combined",
            )
            fig.savefig(out / name, bbox_inches="tight", dpi=300)
            plt.close(fig)
            return out / name

        # split bars
        panes_ = len(mat_list)
        if panes_ == 0:
            return None
        fig_w2 = figw or (3.0 * max(1, panes_))
        fig_h2 = figh or 3.0
        fig, axes = plt.subplots(
            1, panes_, figsize=(fig_w2, fig_h2),
            sharey=False, squeeze=False,
            gridspec_kw={"wspace": WSPACE},
        )
        axes = axes.ravel().tolist()

        for idx, mat in enumerate(mat_list):
            all_labels, vals_by_m, ref_by_m = _gather_series(
                by_mat, [mat],
                plot_kind=plot_kind, reference=reference,
                time_key=time_key,
            )
            labels = [l for l in all_labels]
            raw_map = vals_by_m.get(mat, {})
            raw_vals = [raw_map.get(l) for l in labels]
            ref_val = ref_by_m.get(mat)

            shares_raw: Dict[str, float] = {}
            if stack_precond and plot_kind == "time":
                mat_rows = by_mat.get(mat, [])
                map_prec = {
                    build_label_from_row(r): float(r["preconditioning_total"])
                    for r in mat_rows
                    if "preconditioning_total" in r and "davidson_total" in r
                }
                map_total = {
                    build_label_from_row(r): float(r["davidson_total"])
                    for r in mat_rows
                    if "davidson_total" in r
                }
                for l in labels:
                    t = map_total.get(l)
                    p = map_prec.get(l)
                    if t and t > 0 and p is not None:
                        shares_raw[l] = max(0.0, min(1.0, p / t))

            ax = axes[idx]
            _single_panel_bars(
                ax, labels, raw_vals,
                mode=mode, y_minmax=y_minmax,
                reference_value=ref_val,
                ylabel=(ylabel_text or ylabel) if idx == 0 else None,
                hide_y_labels=(idx > 0), hide_x_labels=False,
                neu_order_only=neu_order_only,
                log_minor=log_minor, log_minor_alpha=log_minor_alpha,
                reference_label=reference,
                xtick_rot=xtick_rot, tick_size=tick_size,
                y_label_size=y_label_size,
                shares_raw=shares_raw if shares_raw else None,
                stack_precond=(stack_precond and plot_kind == "time"),
                stack_label_size=stack_label_size,
                stack_pct_size=stack_pct_size,
                stack_text=(stack_text or "").replace("\\n", "\n"),
                stack_color=stack_color,
                stack_alpha=stack_alpha,
                stack_pct_color=stack_pct_color,
            )
            axes[idx].set_title(
                pretty_material(mat, use_cluster=use_cluster,
                                cluster_map=cluster_map),
                fontsize=panel_title_size,
            )

        if TITLE or title:
            fig.suptitle(TITLE or title, fontsize=title_size)
        fig.supxlabel(
            xlabel or ("order" if neu_order_only else "preconditioners"),
            y=0.02, fontsize=x_label_size,
        )
        fig.subplots_adjust(bottom=bottom_margin)
        name = make_name_safe(
            name_stub, phase=phase, mats=mat_list, precs=precs,
            reference=reference, vf=virtual_factor,
            mode=mode, layout="split",
        )
        fig.savefig(out / name, bbox_inches="tight", dpi=300)
        plt.close(fig)
        return out / name

    # ----- LINE RENDERERS (combined/split) -----
    def render_lines_for_metric(plot_kind: str,
                                ylabel_text: Optional[str],
                                name_stub: str) -> Optional[Path]:
        if not mat_list:
            return None
        if line_layout == "combined":
            fig_w3 = figw or 12.0
            fig_h3 = figh or 5.0
            fig, ax = plt.subplots(figsize=(fig_w3, fig_h3))
            _render_lines(
                ax, mat_list, by_mat,
                precs=precs, reference=reference,
                mode=mode, y_minmax=y_minmax,
                neu_order_only=neu_order_only,
                log_minor=log_minor,
                log_minor_alpha=log_minor_alpha,
                xlabel=xlabel or ("order" if neu_order_only else "preconditioners"),
                ylabel_text=ylabel_text or ylabel,
                plot_kind=plot_kind, legend_size=legend_size,
                xtick_rot=xtick_rot, tick_size=tick_size,
                line_show_precond=(line_show_precond and plot_kind == "time"),
                x_label_size=x_label_size,
                y_label_size=y_label_size,
                use_cluster=use_cluster,
                cluster_map=cluster_map,
                time_key=time_key,
            )
            if TITLE or title:
                ax.set_title(TITLE or title, fontsize=title_size)
            fig.subplots_adjust(bottom=bottom_margin)
            name = make_name_safe(
                name_stub, phase=phase, mats=mat_list, precs=precs,
                reference=reference, vf=virtual_factor,
                mode=mode, layout="combined",
            )
            fig.savefig(out / name, bbox_inches="tight", dpi=300)
            plt.close(fig)
            return out / name

        # split layout
        fig, axes = _render_split_lines(
            mat_list, by_mat,
            precs=precs, reference=reference,
            mode=mode, y_minmax=y_minmax,
            neu_order_only=neu_order_only,
            log_minor=log_minor,
            log_minor_alpha=log_minor_alpha,
            x_label_size=x_label_size,
            y_label_size=y_label_size,
            xlabel=xlabel or ("order" if neu_order_only else "preconditioners"),
            ylabel_text=ylabel_text or ylabel,
            plot_kind=plot_kind, legend_size=legend_size,
            xtick_rot=xtick_rot, tick_size=tick_size,
            line_show_precond=(line_show_precond and plot_kind == "time"),
            panel_title_size=panel_title_size,
            use_cluster=use_cluster,
            cluster_map=cluster_map,
            time_key=time_key,
        )
        if TITLE or title:
            fig.suptitle(TITLE or title, fontsize=title_size)
        fig.subplots_adjust(bottom=bottom_margin)
        name = make_name_safe(
            name_stub, phase=phase, mats=mat_list, precs=precs,
            reference=reference, vf=virtual_factor,
            mode=mode, layout="split",
        )
        fig.savefig(out / name, bbox_inches="tight", dpi=300)
        plt.close(fig)
        return out / name

    want_time = plot in ("both", "all", "time")
    want_iter = plot in ("both", "all", "iter")
    want_per = plot in ("all", "periter")

    out_time: Optional[Path] = None
    out_iter: Optional[Path] = None
    out_per: Optional[Path] = None

    if not line:
        if want_time:
            out_time = render_bars_for_metric("time",
                                              ylabel_time or ylabel,
                                              "bars_time")
        if want_iter:
            out_iter = render_bars_for_metric("iter",
                                              ylabel_iter or ylabel,
                                              "bars_iters")
        if want_per:
            out_per = render_bars_for_metric("periter",
                                             ylabel_time or ylabel,
                                             "bars_periter")
    else:
        if want_time:
            out_time = render_lines_for_metric("time",
                                               ylabel_time or ylabel,
                                               "lines_time")
        if want_iter:
            out_iter = render_lines_for_metric("iter",
                                               ylabel_iter or ylabel,
                                               "lines_iters")
        if want_per:
            out_per = render_lines_for_metric("periter",
                                              ylabel_time or ylabel,
                                              "lines_periter")

    return out_time, out_iter, out_per

def parse_cluster_args(cluster_args: Optional[Sequence[str]]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not cluster_args:
        return mapping
    for entry in cluster_args:
        if not entry:
            continue
        if "=" in entry:
            k, v = entry.split("=", 1)
        else:
            k, v = entry, entry
        k = k.strip()
        v = v.strip()
        if k:
            mapping[k] = v
    return mapping

def main():
    ap = argparse.ArgumentParser(
        description="Relative/Absolute/Per-iter plotter for SCF/FIXED summaries"
    )
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--phase", choices=["fixed", "scf"], default="fixed")
    ap.add_argument("--virtual_factor", type=float, default=None)
    ap.add_argument("--materials", nargs="*", default=None)
    ap.add_argument("--precs", nargs="*", default=["neu", "ISI", "neu_ISI"])
    ap.add_argument("--reference", type=str, default="ISI_{0,5}")
    ap.add_argument("--scale", choices=["auto", "relative", "absolute", "log", "log10"],
                    default="auto")
    ap.add_argument("--line", action="store_true")
    ap.add_argument("--ymin", type=float, default=None)
    ap.add_argument("--ymax", type=float, default=None)
    ap.add_argument("--title", type=str, default=None)
    ap.add_argument("--figw", type=float, default=None)
    ap.add_argument("--figh", type=float, default=None)
    ap.add_argument("--plot", choices=["both", "time", "iter", "periter", "all"],
                    default="both")
    ap.add_argument("--xlabel", type=str, default=None)
    ap.add_argument("--ylabel", type=str, default=None)
    ap.add_argument("--ylabel_time", type=str, default=None)
    ap.add_argument("--ylabel_iter", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--neu_order_only", action="store_true")
    ap.add_argument("--log_minor", action="store_true")
    ap.add_argument("--log_minor_alpha", type=float, default=0.5)
    ap.add_argument("--stack_precond", action="store_true")
    ap.add_argument("--stack_label_size", type=float, default=0)
    ap.add_argument("--stack_pct_size", type=float, default=0)
    ap.add_argument("--stack_text", type=str, default="")
    ap.add_argument("--stack_color", type=str, default="#000000")
    ap.add_argument("--stack_alpha", type=float, default=0.45)
    ap.add_argument("--stack_pct_color", type=str, default="#000000")
    ap.add_argument("--bottom_margin", type=float, default=0.18)
    ap.add_argument("--xlabel_y", type=float, default=0.02)
    ap.add_argument("--debug_values", action="store_true")
    # FONT/STYLE
    ap.add_argument("--title_size", type=float, default=20.0)
    ap.add_argument("--panel_title_size", type=float, default=20.0)
    ap.add_argument("--label_size", type=float, default=14.0)
    ap.add_argument("--tick_size", type=float, default=14.0)
    ap.add_argument("--legend_size", type=float, default=10.0)
    ap.add_argument("--xtick_rot", type=float, default=0.0)
    # LAYOUT/LINE
    ap.add_argument("--bar_layout", choices=["split", "combined"], default="split")
    ap.add_argument("--line_layout", choices=["combined", "split"], default="combined")
    ap.add_argument("--line_show_precond", action="store_true")
    ap.add_argument("--x_label_size", type=float, default=17.0)
    ap.add_argument("--y_label_size", type=float, default=17.0)
    ap.add_argument(
        "--cluster", nargs="*", default=None,
        help=(
            "Enable cluster label formatting. Provide optional base=formula mappings, "
            "e.g., water_cluster=H2O"
        ),
    )

    args = ap.parse_args()
    y_mm = ((args.ymin, args.ymax)
            if (args.ymin is not None and args.ymax is not None)
            else None)

    cluster_map: Optional[Dict[str, str]] = None
    if args.cluster is not None:
        cluster_map = DEFAULT_CLUSTER_MAP.copy()
        cluster_map.update(parse_cluster_args(args.cluster))

    build_relative_figures(
        root_dir=args.root, phase=args.phase,
        virtual_factor=args.virtual_factor,
        materials=args.materials, precs=args.precs,
        reference=args.reference,
        y_minmax=y_mm, out=args.out, line=args.line,
        scale=args.scale, title=args.title,
        figw=args.figw, figh=args.figh, plot=args.plot,
        xlabel=args.xlabel, ylabel=args.ylabel,
        ylabel_time=args.ylabel_time, ylabel_iter=args.ylabel_iter,
        neu_order_only=args.neu_order_only,
        log_minor=args.log_minor, log_minor_alpha=args.log_minor_alpha,
        stack_precond=args.stack_precond,
        stack_label_size=args.stack_label_size,
        stack_pct_size=args.stack_pct_size,
        stack_text=args.stack_text,
        stack_color=args.stack_color,
        stack_alpha=args.stack_alpha,
        stack_pct_color=args.stack_pct_color,
        bottom_margin=args.bottom_margin,
        xlabel_y=args.xlabel_y,
        debug_values=args.debug_values,
        title_size=args.title_size,
        panel_title_size=args.panel_title_size,
        label_size=args.label_size,
        tick_size=args.tick_size,
        legend_size=args.legend_size,
        xtick_rot=args.xtick_rot,
        bar_layout=args.bar_layout,
        line_layout=args.line_layout,
        line_show_precond=args.line_show_precond,
        x_label_size=args.x_label_size,
        y_label_size=args.y_label_size,
        cluster_map=cluster_map,
    )

if __name__ == "__main__":
    main()
