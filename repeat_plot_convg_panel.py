# file: repeat_plot_convg_panel.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
Residual/Eigenvalue panel plotter (material-wise)
- GRID 모드(--combine_materials): [rows=labels, cols=materials]
- 행 제목(좌측 큰 글씨), 세로/가로 완전 밀착, 축 연결 지원

추가사항
- neu_ISI 행 헤더: "order = X\nmerge iter = Y"
- 세부 폰트/물질별 num_eig 기능 포함

예시
python repeat_plot_convg_panel9.py   --root result_scf_fixed_test4/history   --out result_scf_fixed_test4/panel_test3   --phase fixed --label_dir median   --combine_materials --materials 'water_cluster' 'C60_dimer' 'MAPbI3' 'beta_carotene'   --select_label "ISI_{0,5}" "neu_{2}" "neu_{6}" "neu_{10}"   --mode eig --xmax 35 --xtick 5 --ylim 1e-9   --share both --tight_rows --tight_cols --connect_panels --connect_cols --row_headers --row_header_rot 0 --font 2 --cluster

python repeat_plot_convg_panel9.py   --root result_scf_fixed_test4/history   --out result_scf_fixed_test4/panel_test3   --phase fixed --label_dir median   --combine_materials --materials 'water_cluster' 'C60_dimer' 'MAPbI3' 'beta_carotene'   --select_label "neu_{0}" "neu_{2}" "neu_{4}" "neu_{6}" "neu_{8}" "neu_{10}" "neu_{res}"   --mode eig --xmax 35 --xtick 5 --ylim 1e-12   --share both --tight_rows --tight_cols --connect_panels --connect_cols --row_headers --row_header_rot 0 --font 2 --cluster
"""

import argparse, hashlib, re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
import torch

# =====================[ 사용자 지정: 물질별 num_eig ]=====================
# 아래 값들은 필요 시 수동 설정용입니다. nelec 기반 자동 계산이 우선 사용되며,
# 자동 계산 실패 시에만 이 값이 fallback 으로 적용됩니다.
# MAPbI3_num_eig = 640          # 예: 16
# C60_4_num_eig = 480       # 예: 24
# water_cluster_128_num_eig = 512   # 예: 12
# water_cluster_108_num_eig = 432
# beta_carotene_num_eig = 108   # 예: 20
# CsPbI3_num_eig = 468   # 예: 20
# B12_num_eig = 250   # 예: 20
# Si_diamond_num_eig = 576 
# MgO_num_eig = 1024
DERIVED_NUM_EIG: Dict[str, Optional[int]] = {}

NELEC_RE = re.compile(r"^\*?\s*nelec\s*:\s*([0-9.+-eE]+)")

def _ceil_half(nelec: float) -> int:
    from math import ceil
    return int(ceil(nelec / 2.0))

def derive_num_eig_from_logs(root_logs: Optional[Path]) -> Dict[str, Optional[int]]:
    if not root_logs:
        return {}
    derived: Dict[str, Optional[int]] = {}
    try:
        for mat_dir in root_logs.iterdir():
            if not mat_dir.is_dir():
                continue
            first_log = next(mat_dir.rglob("scf.log"), None)
            if not first_log:
                continue
            try:
                with first_log.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        m = NELEC_RE.search(line)
                        if m:
                            try:
                                val = float(m.group(1))
                                derived[mat_dir.name] = _ceil_half(val)
                            except Exception:
                                pass
                            break
            except Exception:
                continue
    except Exception:
        return derived
    return derived


def _collect_num_eig_from_globals() -> Dict[str, Optional[int]]:
    out: Dict[str, Optional[int]] = {}
    g = globals()
    for k, v in list(g.items()):
        if k.endswith("_num_eig"):
            out[k[:-len("_num_eig")]] = v
    return out

MATERIAL_NUM_EIG: Dict[str, Optional[int]] = _collect_num_eig_from_globals()

def get_num_eig_for_material(material: str, args: argparse.Namespace) -> Optional[int]:
    v = DERIVED_NUM_EIG.get(material)
    if v is None:
        v = MATERIAL_NUM_EIG.get(material)
    return v if v is not None else args.num_eig
# =======================================================================

# -------------- path/labels --------------
_slug_re = re.compile(r"[^A-Za-z0-9_.-]+")
def slugify(s: str) -> str: return _slug_re.sub("-", s).strip("-")

# === subscript helpers (C_{60}_dimer / C_60 / C60, MAPbI3 지원) ===
# --- [추가] 클러스터 표기 인식 및 이름 매핑 ---
_OLIGOMER_NAME = {
    1: "monomer", 2: "dimer", 3: "trimer", 4: "tetramer", 5: "pentamer",
    6: "hexamer", 7: "heptamer", 8: "octamer", 9: "nonamer", 10: "decamer",
}
_WATER_CLUS_RE = re.compile(
    r'^(?:water(?:_cluste?er|_cluster)?|h2o)[_\-]?\{?(\d+)\}?(?:\.xyz)?$', re.IGNORECASE
)
_C60_CLUS_RE = re.compile(
    r'^(?:C[_\s]?60)[_\-]?\{?(\d+)\}?(?:\.xyz)?$', re.IGNORECASE
)

_MATH_SUB_ANY_RE       = re.compile(r"_\{([^}]+)\}")   # e.g., C_{60}_dimer → 60
_MATH_SUB_PLAIN_ANY_RE = re.compile(r"_(\d+)")         # e.g., C_60_dimer  → 60
_WORD_PLUS_DIGIT_RE    = re.compile(r'(?<!\$)([A-Za-z]+)(\d+)')  # e.g., MAPbI3, C60

@dataclass
class HistoryItem:
    filepath: Path
    label: str
    material: str
    tokens: Dict[str, str]

def _parts_to_tokens(parts: Iterable[str]) -> Dict[str, str]:
    tok: Dict[str, str] = {}
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            tok[k] = v
    return tok

def _extract_material_and_tokens(p: Path, root: Path) -> tuple[str, Dict[str, str]]:
    parts = p.parts
    mat = None
    for i, part in enumerate(parts):
        if part.startswith("phase="):
            if i - 1 >= 0:
                mat = parts[i - 1]
            break
    if mat is None:
        try:
            mat = p.relative_to(root).parts[0]
        except Exception:
            mat = parts[-1]
    try:
        sub_parts = p.relative_to(root).parts
    except Exception:
        sub_parts = parts
    return mat, _parts_to_tokens(sub_parts)

def _normalize_label(tokens: Dict[str, str]) -> str:
    prec = tokens.get("prec") or tokens.get("precond") or "unknown"
    if prec == "merge" or prec == "neu_ISI":
        outer = tokens.get("outerorder"); miter = tokens.get("merge_iter")
        inner_order = tokens.get("innerorder"); pcg = tokens.get("pcg")
        return f"neu_ISI_({outer},{miter}),({inner_order},{pcg})"
    if prec == "shift-and-invert" or prec.lower() == "isi":
        inner_order = tokens.get("innerorder") or tokens.get("order"); pcg = tokens.get("pcg")
        return f"ISI_{{{inner_order},{pcg}}}"
    if prec == "neumann":
        outer = tokens.get("outerorder") or tokens.get("order")
        return f"neu_{{{outer}}}"
    return prec

def find_history_files(root: Path, *, phase: str, label_dir: str) -> List[HistoryItem]:
    items: List[HistoryItem] = []
    for p in root.rglob("history.pt"):
        if not any(f"phase={phase}" in str(parent) for parent in p.parents): continue
        if not any(parent.name == label_dir for parent in p.parents): continue
        mat, tokens = _extract_material_and_tokens(p, root)
        if tokens.get("prec") == "merge": tokens["prec"] = "neu_ISI"
        label = _normalize_label(tokens)
        items.append(HistoryItem(filepath=p, label=label, material=mat, tokens=tokens))
    return items

# -------------- tensors --------------
def _to_2d_tensor(x) -> torch.Tensor:
    """
    history.pt 안의 eig/res 를 2D Tensor 로 통일한다.
    - Tensor       → (1, N) 또는 (M, N) 그대로
    - [Tensor,...] → stack 해서 (M, N)
    - 숫자/배열    → (1, N) 또는 (M, N)
    """
    # 이미 Tensor인 경우
    if isinstance(x, torch.Tensor):
        if x.ndim == 0:
            return x.view(1, 1)
        if x.ndim == 1:
            return x.view(1, -1)
        return x  # 2D 이상이면 그대로 사용

    # 리스트/튜플: list of Tensors / list of arrays / list of numbers 등
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return torch.empty((0, 0), dtype=torch.float64)

        # [Tensor, Tensor, ...] 인 경우
        if all(isinstance(e, torch.Tensor) for e in x):
            stacked = torch.stack([e.reshape(-1) for e in x], dim=0)
            return stacked.to(torch.float64)

        # 그 외 숫자/배열 섞인 리스트
        rows = [np.asarray(e, dtype=np.float64).ravel() for e in x]
        arr = np.stack(rows, axis=0)  # (M, N)
        return torch.from_numpy(arr)

    # 나머지: 바로 넘파이로 변환
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return torch.from_numpy(arr)

def _safe_load_history(fp: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    loaded = torch.load(fp, map_location="cpu")
    if isinstance(loaded, (list, tuple)) and len(loaded) >= 2:
        eig, res = loaded[0], loaded[1]
    elif isinstance(loaded, dict):
        eig, res = loaded.get("eig"), loaded.get("res")
    else:
        raise ValueError(f"Unsupported history format: {fp}")
    eig = _to_2d_tensor(eig).to(torch.float64)
    res = _to_2d_tensor(res).to(torch.float64)
    return eig, res

# -------------- plot helpers --------------
PARAM_KEYS_FOR_LEGEND = ["scell", "spacing", "vf", "diag_tol", "lock", "fill"]
PARAM_KEYS_FOR_LEGEND = ["scell", "spacing", "vf", "diag_tol", "lock", "fill"]


# ===== supercell helpers: material 별 최대 supercell 만 사용 =====
def _parse_supercell_str(s: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """
    '2x2x1', '2,2,1', '[2, 2, 1]' 처럼 들어온 문자열에서 (2,2,1) 튜플 뽑기.
    실패하면 None 반환.
    """
    if not s:
        return None
    nums = re.findall(r"\d+", str(s))
    if len(nums) != 3:
        return None
    try:
        return tuple(int(x) for x in nums)  # type: ignore[return-value]
    except ValueError:
        return None


def _supercell_rank(sc: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
    """
    비교용 key. 우선 volume(a*b*c) 크게, 그다음 a,b,c 큰 걸 선택.
    """
    a, b, c = sc
    return (a * b * c, a, b, c)


def _max_supercell_by_material(items: Sequence[HistoryItem]) -> Dict[str, Tuple[int, int, int]]:
    """
    각 material 에 대해 가장 큰 supercell 하나만 뽑기.
    """
    best: Dict[str, Tuple[int, int, int]] = {}
    for it in items:
        sc = _parse_supercell_str(it.tokens.get("scell"))
        if sc is None:
            continue
        cur = best.get(it.material)
        if cur is None or _supercell_rank(sc) > _supercell_rank(cur):
            best[it.material] = sc
    return best


def _filter_items_max_supercell(
    items: Sequence[HistoryItem],
    best_sc: Dict[str, Tuple[int, int, int]],
) -> List[HistoryItem]:
    """
    best_sc[material] 와 supercell 이 같은 history 만 남기기.
    (scell 정보가 없는 history 는 그대로 유지)
    """
    out: List[HistoryItem] = []
    for it in items:
        target = best_sc.get(it.material)
        if target is None:
            # 이 material 은 supercell 정보가 없거나 하나뿐 → 전부 사용
            out.append(it)
            continue
        sc = _parse_supercell_str(it.tokens.get("scell"))
        if sc == target:
            out.append(it)
    return out

def _common_params(items: Sequence[HistoryItem], keys: Sequence[str]) -> List[str]:
    lines: List[str] = []
    if not items: return lines
    for k in keys:
        vals = {it.tokens.get(k) for it in items if k in it.tokens}
        if len(vals) == 1:
            v = list(vals)[0]
            if v is not None:
                lines.append(f"{k} = {v}")
    return lines

def _panel_note(ax: plt.Axes, text: str, *, fontsize: float = 11.0, alpha: float = 0.9) -> None:
    ax.text(0.98, 0.98, text, transform=ax.transAxes, ha="center", va="top", fontsize=fontsize, alpha=alpha)

def _format_panel_note(lbl: str) -> str:
    """why: neu_ISI는 가독성 위해 'order/merge iter'만 표기."""
    if lbl.startswith("ISI_{") and lbl.endswith("}"):
        return "ISI"
    if lbl.startswith("neu_{") and lbl.endswith("}"):
        order_text = lbl[len("neu_{"):-1]   # ← 들여쓰기 수정
        return f"Neumann({order_text})"
    m = re.fullmatch(r"neu_ISI_\(([^,]+),([^)\s]+)\),\(([^,]+),([^)\s]+)\)", lbl)
    if m:
        outer, merge_iter, _inner, _pcg = m.groups()
        return f"Neumann({outer})\nmerge iter = {merge_iter}"
    return lbl

def _plot_panel(ax: plt.Axes, items: Sequence[HistoryItem], *, mode: str,
                num_eig: Optional[int], xmin: Optional[float], xmax: Optional[float],
                ymin: Optional[float], ymax: Optional[float]) -> None:
    from matplotlib.ticker import LogLocator
    for it in items:
        eig, res = _safe_load_history(it.filepath)
        if num_eig: eig = eig[:, :num_eig]; res = res[:, :num_eig]
        ref = eig[-1]
        eig_err = (eig - ref).abs().detach().cpu().numpy().T
        res_np = res.detach().cpu().numpy().T
        arr = res_np if mode == "residual" else eig_err
        x = np.arange(1, arr.shape[1] + 1)
        for series in arr:
            ax.plot(x, series, color="k", lw=1.2, alpha=0.75)
    ax.set_yscale("log"); ax.grid(True, which="both", ls="-", alpha=0.2)
    # 10^3 간격으로 주요 눈금을 두어 시인성을 높인다.
    ax.yaxis.set_major_locator(LogLocator(base=1000.0))
    if ymin is not None: ax.set_ylim(bottom=ymin)
    if ymax is not None: ax.set_ylim(top=ymax)
    if xmin is not None or xmax is not None: ax.set_xlim(left=xmin, right=xmax)

def _apply_shared_labels(fig: plt.Figure, axes: List[plt.Axes], *, mode: str, share: str, ncols: int, font_axis: float, ylabel_x: float, ylabel_pad: float) -> None:
    if not axes: return
    ylabel = "Residual Norm" if mode == "residual" else "Error (Hartree)"

    def _apply_ylabel(ax: plt.Axes, text: str) -> None:
        ax.set_ylabel(text, fontsize=font_axis)
        ax.yaxis.set_label_coords(ylabel_x, 0.5)
        ax.yaxis.labelpad = ylabel_pad

    if share in ("y", "both"):
        for i, ax in enumerate(axes):
            if i % ncols == 0:
                _apply_ylabel(ax, ylabel)

            else: ax.set_ylabel("")
    else:
        for ax in axes:
            _apply_ylabel(ax, ylabel)

    if share in ("x", "both"):
        for ax in axes[-ncols:]:
            ax.set_xlabel("Iteration", fontsize=font_axis)
    else:
        for ax in axes:
            ax.set_xlabel("Iteration", fontsize=font_axis)

def _order_labels(keys: Sequence[str], patterns: Sequence[str], use_regex: bool) -> List[str]:
    keys_list = list(keys); keys_set = set(keys_list); ordered: List[str] = []
    if not patterns: return keys_list
    if not use_regex:
        for pat in patterns:
            if pat in keys_set and pat not in ordered: ordered.append(pat)
        for k in keys_list:
            if k not in ordered: ordered.append(k)
        return ordered
    remaining = set(keys_list); compiled = [re.compile(p) for p in patterns]
    for rgx in compiled:
        for k in keys_list:
            if k in remaining and rgx.fullmatch(k):
                ordered.append(k); remaining.remove(k)
    for k in keys_list:
        if k in remaining: ordered.append(k)
    return ordered

def _draw_separators_with_ticks(axes: Sequence[plt.Axes], *, tick_frac: float = 0.03,
                                lw: float = 1.0, ticks: Optional[np.ndarray] = None) -> None:
    if not axes: return
    for ax in axes[1:]:
        ax.plot([0, 1], [1, 1], transform=ax.transAxes, color="k", lw=lw)
        xmin, xmax = ax.get_xlim()
        tt = (ticks if ticks is not None else ax.get_xticks())
        for t in tt:
            if xmin <= t <= xmax and xmax != xmin:
                u = (t - xmin) / (xmax - xmin)
                ax.plot([u, u], [1, 1 - tick_frac], transform=ax.transAxes,
                        color="k", lw=max(0.8, lw - 0.2))
        ax.tick_params(top=True, labeltop=False)

def _connect_vertical_axes(axes: Sequence[plt.Axes]) -> None:
    if not axes: return
    for i, ax in enumerate(axes[:-1]):
        ax.tick_params(labelbottom=False)
        ax.spines["bottom"].set_visible(False)
        axes[i + 1].spines["top"].set_visible(False)

def _connect_horizontal_axes(axes: Sequence[plt.Axes], *, hide_mid_ylabel: bool) -> None:
    if not axes: return
    for i, ax in enumerate(axes[:-1]):
        ax.spines["right"].set_visible(False)
        nxt = axes[i + 1]
        nxt.spines["left"].set_visible(True)
    for ax in axes[1:]:
        ax.tick_params(left=True, labelleft=False)
    if hide_mid_ylabel:
        for ax in axes[1:-1]:
            ax.set_ylabel("")

# -------------- unify (identical xticks) --------------
def _get_global_x_extent_from_lines(axes: Sequence[plt.Axes]) -> Optional[Tuple[float, float]]:
    xmins: List[float] = []; xmaxs: List[float] = []
    for ax in axes:
        for ln in ax.get_lines():
            xd = ln.get_xdata()
            if xd is None or len(xd) == 0: continue
            xmins.append(np.nanmin(xd)); xmaxs.append(np.nanmax(xd))
    if not xmaxs: return None
    return float(np.nanmin(xmins)), float(np.nanmax(xmaxs))

def _unify_axes_limits(
    axes: Sequence[plt.Axes],
    *,
    xmin: Optional[float],
    xmax: Optional[float],
    ymin: Optional[float],
    ymax: Optional[float],
    xtick: Optional[float] = None,
) -> Optional[np.ndarray]:
    ext = _get_global_x_extent_from_lines(axes)
    gmin, gmax = ext if ext is not None else (None, None)
    left = xmin if xmin is not None else gmin
    right = xmax if xmax is not None else gmax
    bottom = ymin if ymin is not None else min(ax.get_ylim()[0] for ax in axes)
    top    = ymax if ymax is not None else max(ax.get_ylim()[1] for ax in axes)

    common_ticks: Optional[np.ndarray] = None
    if xtick is not None and (left is not None) and (right is not None):
        start = np.ceil((left - 1e-12)/xtick)*xtick
        common_ticks = np.arange(start, right + 1e-12, xtick)

    for ax in axes:
        if (left is not None) or (right is not None):
            ax.set_xlim(left=left, right=right)
        ax.set_ylim(bottom=bottom, top=top)

    if common_ticks is not None:
        locator = FixedLocator(common_ticks)
        for ax in axes:
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_minor_formatter(NullFormatter())

    return common_ticks

# -------------- CLI --------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Material-wise residual/eig panel plotter")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--phase", type=str, default="fixed", choices=["fixed", "scf"])
    p.add_argument("--label_dir", type=str, default="median")
    p.add_argument("--root_logs", type=Path, default=None, help="SCF 로그 루트 (nelec 기반 num_eig 자동 계산)")
    p.add_argument("--mode", choices=["residual", "eig"], default="residual")
    p.add_argument("--num_eig", type=int, default=None)

    p.add_argument("--materials", nargs="*", default=[])
    p.add_argument("--select_label", nargs="*", default=[])
    p.add_argument("--regex", action="store_true")

    p.add_argument("--layout", choices=["v", "h"], default="v")
    p.add_argument("--share", choices=["none", "x", "y", "both"], default="x")

    p.add_argument("--xmax", type=float, default=None)
    p.add_argument("--xmin", type=float, default=None)
    p.add_argument("--xtick", type=float, default=None)
    p.add_argument("--ymin", type=float, default=None)
    p.add_argument("--ymax", type=float, default=None)
    p.add_argument("--ylim", type=float, default=None)

    # Base + detailed font
    p.add_argument("--font", type=int, default=13)
    p.add_argument("--font_title", type=float, default=None)
    p.add_argument("--font_axis", type=float, default=None)
    p.add_argument("--font_tick", type=float, default=None)
    p.add_argument("--font_row_header", type=float, default=None)
    p.add_argument("--font_cell", type=float, default=None)

    p.add_argument("--panel_w", type=float, default=4.5)
    p.add_argument("--panel_h", type=float, default=2.9)
    p.add_argument("--legend_w", type=float, default=1.8)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--title_pad", type=float, default=0.06)
    p.add_argument("--ylabel_x", type=float, default= -0.2)   # y-label x 위치(axes 좌표). 더 큰 값(예: -0.04) = 플롯 쪽으로 이동
    p.add_argument("--ylabel_pad", type=float, default= -0.5)    # y-label pad(포인트). 음수면 플롯 쪽으로 가까이
    p.add_argument("--connect_panels", action="store_true")
    p.add_argument("--legend", action="store_true")

    # GRID
    p.add_argument("--combine_materials", action="store_true")
    p.add_argument("--tight_rows", action="store_true")
    p.add_argument("--tight_cols", action="store_true")
    p.add_argument("--connect_cols", action="store_true")
    p.add_argument("--row_headers", action="store_true", default=True)
    p.add_argument("--row_header_scale", type=float, default=1.5)  # 맨 왼쪽 ISI, Neumann() 의 위치, 작을수록 y 축에 붙음
    p.add_argument("--row_header_pad", type=float, default=0.15)
    p.add_argument("--row_header_rot", type=float, default=90.0)

    p.add_argument("--list", action="store_true")
    p.add_argument("--cluster", action="store_true", help="Cluster notation for water/C60")
    return p.parse_args()

# -------------- grouping --------------
def _filter_by_labels(items: Sequence[HistoryItem], patterns: Sequence[str], use_regex: bool) -> List[HistoryItem]:
    if not patterns: return list(items)
    out: List[HistoryItem] = []
    for it in items:
        for pat in patterns:
            if use_regex:
                if re.fullmatch(pat, it.label): out.append(it); break
            else:
                if it.label == pat: out.append(it); break
    return out

def _group_by_material(items: Sequence[HistoryItem]) -> Dict[str, List[HistoryItem]]:
    by: Dict[str, List[HistoryItem]] = {}
    for it in items: by.setdefault(it.material, []).append(it)
    return by

def _group_by_label(items: Sequence[HistoryItem]) -> Dict[str, List[HistoryItem]]:
    by: Dict[str, List[HistoryItem]] = {}
    for it in items: by.setdefault(it.label, []).append(it)
    return by

def _material_common_legend_lines(items: Sequence[HistoryItem]) -> List[str]:
    return _common_params(items, PARAM_KEYS_FOR_LEGEND)

def _build_save_name(material: str, mode: str, labels: Sequence[str]) -> str:
    pieces = [material, f"__panel_{mode}"] + [slugify(l) for l in labels]
    return "__".join(pieces) + ".png"

def _build_save_name_grid(materials: Sequence[str], mode: str, labels: Sequence[str]) -> str:
    mtag = "__".join([slugify(m) for m in materials]) or "ALL"
    ltag = "__".join([slugify(l) for l in labels]) or "ALL"
    name = f"GRID__{mtag}__panel_{mode}__{ltag}.png"
    if len(name) > 200:
        digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:10]
        name = f"GRID__{mtag}__panel_{mode}__{digest}.png"
    return name

def pretty_material(s: str, *, cluster: bool = False) -> str:
    """
    표시용 material 문자열 포매팅.
    - cluster=False: 기존 규칙 그대로.
    - cluster=True:
      * water_cluster_{N}.xyz → (H2O)_N
      * C60_{N}.xyz → ≤10: C60 monomer…decamer / ≥11: (C60)_N
    """
    if not isinstance(s, str):
        s = str(s)
    s_noext = re.sub(r'\.xyz$', '', s, flags=re.IGNORECASE)

    if cluster:
        m = _WATER_CLUS_RE.fullmatch(s_noext)
        if m:
            n = int(m.group(1))
            return f"(H$_{{2}}$O)$_{{{n}}}$"
        m = _C60_CLUS_RE.fullmatch(s_noext)
        if m:
            n = int(m.group(1))
            if n <= 10:
                return f"C$_{{60}}$ {_OLIGOMER_NAME.get(n, f'{n}-mer')}"
            return f"(C$_{{60}}$)$_{{{n}}}$"

    # --- 기존 일반 규칙 ---
    s_fmt = _MATH_SUB_ANY_RE.sub(r"$_{\1}$", s_noext)
    s_fmt = _MATH_SUB_PLAIN_ANY_RE.sub(r"$_{\1}$", s_fmt)
    s_fmt = re.sub(r'_(?!\{)', " ", s_fmt)
    s_fmt = _WORD_PLUS_DIGIT_RE.sub(r'\1$_{\2}$', s_fmt)
    return (s_fmt[:1].upper() + s_fmt[1:]) if s_fmt else s_fmt

def _resolve_labels_for_grid(all_items: Sequence[HistoryItem], patterns: Sequence[str], use_regex: bool) -> List[str]:
    existing = sorted({it.label for it in all_items})
    if not patterns: return existing
    if not use_regex:
        es = set(existing); return [p for p in patterns if p in es]
    out: List[str] = []
    for pat in patterns:
        rgx = re.compile(pat)
        for lab in existing:
            if rgx.fullmatch(lab) and lab not in out: out.append(lab)
    return out

# -------------- main --------------
def main():
    args = parse_args()
    if getattr(args, "ylim", None) is not None: args.ymin = args.ylim
    global DERIVED_NUM_EIG
    DERIVED_NUM_EIG = derive_num_eig_from_logs(args.root_logs)

    font_title = args.font_title if args.font_title is not None else args.font * 1.10
    font_axis  = args.font_axis  if args.font_axis  is not None else args.font * 1.00
    font_tick  = args.font_tick  if args.font_tick  is not None else args.font * 0.90
    font_row_header = args.font_row_header if args.font_row_header is not None else args.font * 1.25
    font_cell = args.font_cell if args.font_cell is not None else args.font * 0.80

    root: Path = args.root; out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    all_items = find_history_files(root, phase=args.phase, label_dir=args.label_dir)

    if args.list:
        for it in all_items:
            print(f"{it.material:>14s}  {it.label:<20s}  {it.filepath}")
        return

    if args.materials:
        all_items = [it for it in all_items if it.material in set(args.materials)]

    # [ADD] material 별 최대 supercell 만 남기기
    best_sc = _max_supercell_by_material(all_items)
    all_items = _filter_items_max_supercell(all_items, best_sc)

    by_mat = _group_by_material(all_items)

    if not by_mat:
        print("[WARN] No history files found. Check --root/--phase/--label_dir.")
        return

    # --- GRID 모드 ---
    if args.combine_materials:
        mats_order = args.materials if args.materials else sorted(by_mat.keys())
        ordered_labels = _resolve_labels_for_grid(all_items, args.select_label, args.regex)
        if not ordered_labels: ordered_labels = sorted({it.label for it in all_items})

        nrows, ncols = len(ordered_labels), len(mats_order)
        base_left = 0.18 if (args.share in ("y", "both")) else 0.12
        left_margin = base_left + (args.row_header_pad if args.row_headers else 0.0)

        gridspec_kw = dict(
            wspace=0.0 if args.tight_cols else 0.30,
            hspace=0.0 if (args.tight_rows or args.connect_panels) else 0.35,
            top=0.96, bottom=0.10, left=left_margin, right=1.00
        )
        fig_w = args.panel_w * max(1, ncols) + args.legend_w
        fig_h = args.panel_h * max(1, nrows) + 2.0

        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_w, fig_h),
                                 dpi=args.dpi, sharex=(args.share in ("x","both")),
                                 sharey=(args.share in ("y","both")), gridspec_kw=gridspec_kw)
        axes = np.atleast_2d(axes)

        for r, lbl in enumerate(ordered_labels):
            for c, mat in enumerate(mats_order):
                ax = axes[r, c]
                items_m = by_mat.get(mat, [])
                panel_items = [it for it in items_m if it.label == lbl]
                if panel_items:
                    _plot_panel(ax, panel_items, mode=args.mode,
                                num_eig=get_num_eig_for_material(mat, args),
                                xmin=args.xmin, xmax=args.xmax, ymin=args.ymin, ymax=args.ymax)
                ax.tick_params(labelsize=font_tick)

        for c, mat in enumerate(mats_order):
            axes[0, c].set_title(pretty_material(mat, cluster=args.cluster), fontsize=font_title)

        common_ticks = _unify_axes_limits(
            [ax for ax in axes.ravel()],
            xmin=args.xmin, xmax=args.xmax, ymin=args.ymin, ymax=args.ymax, xtick=args.xtick
        )

        if args.connect_panels and nrows > 1:
            for c in range(ncols):
                col_axes = [axes[r, c] for r in range(nrows)]
                _connect_vertical_axes(col_axes)
                _draw_separators_with_ticks(col_axes, ticks=common_ticks)
        if args.connect_cols and ncols > 1:
            for r in range(nrows):
                row_axes = [axes[r, c] for c in range(ncols)]
                _connect_horizontal_axes(row_axes, hide_mid_ylabel=(args.share in ("y","both")))

        _apply_shared_labels(fig, [ax for ax in axes.ravel()], mode=args.mode, share=args.share, ncols=ncols, font_axis=font_axis, ylabel_x=args.ylabel_x, ylabel_pad=args.ylabel_pad)

        if args.row_headers:
            for r, lbl in enumerate(ordered_labels):
                bb = axes[r, 0].get_position()
                ymid = (bb.y0 + bb.y1) / 2.0
                fig.text(gridspec_kw["left"] - args.row_header_pad, ymid,
                         _format_panel_note(lbl), rotation=args.row_header_rot,
                         ha="center", va="center", fontsize=font_row_header)

        title_x = (gridspec_kw.get("left", 0.12) + gridspec_kw.get("right", 1.00)) / 2.0
#        fig.suptitle(f"{pretty_material(mat, cluster=args.cluster)} — {'Residual' if args.mode=='residual' else 'Eigenvalue'} panel",
#             fontsize=font_title, x=title_x, y=0.995)

        fig.suptitle(f"",       # no title
                     fontsize=font_title, x=title_x, y=0.995)

        save_name = _build_save_name_grid(mats_order, args.mode, ordered_labels)
        save_path = out_dir / save_name
        fig.savefig(save_path, bbox_inches="tight"); plt.close(fig)
        print(f"[SAVE] {save_path}")
        return

    # --- 단일 material 모드 ---
    for mat, items_m in by_mat.items():
        selected = _filter_by_labels(items_m, args.select_label, args.regex)
        if not selected:
            print(f"[SKIP] {mat}: no history matched your selection. Use --list to inspect labels.")
            continue

        by_label = _group_by_label(selected)
        ordered_labels = _order_labels(list(by_label.keys()), args.select_label, args.regex)
        panels = [by_label[lbl] for lbl in ordered_labels]

        n = len(panels)
        if args.layout == "v":
            gridspec_kw = dict(hspace=0.0 if args.connect_panels else 0.35,
                               top=0.96 if args.connect_panels else 0.92,
                               bottom=0.09 if args.connect_panels else 0.12,
                               left=0.18, right=1.00)
            fig_w = args.panel_w + args.legend_w; fig_h = args.panel_h * n + 2
            nrows, ncols = n, 1
        else:
            gridspec_kw = dict(wspace=0.30, top=0.88, bottom=0.15, left=0.12, right=1.00)
            fig_w = args.panel_w * n + args.legend_w; fig_h = args.panel_h + 2
            nrows, ncols = 1, n

        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_w, fig_h), dpi=args.dpi,
                                 sharex=(args.share in ("x","both")),
                                 sharey=(args.share in ("y","both")), gridspec_kw=gridspec_kw)
        axes = np.atleast_1d(axes).ravel().tolist()

        for ax, lbl, panel_items in zip(axes, ordered_labels, panels):
            _panel_note(ax, _format_panel_note(lbl), fontsize=font_cell)
            _plot_panel(ax, panel_items, mode=args.mode,
                        num_eig=get_num_eig_for_material(mat, args),
                        xmin=args.xmin, xmax=args.xmax, ymin=args.ymin, ymax=args.ymax)
            ax.tick_params(labelsize=font_tick)

        if args.layout == "v" and args.connect_panels:
            _connect_vertical_axes(axes)

        _unify_axes_limits(axes, xmin=args.xmin, xmax=args.xmax,
                           ymin=args.ymin, ymax=args.ymax, xtick=args.xtick)
        if args.layout == "v" and args.connect_panels:
            _draw_separators_with_ticks(axes)

        _apply_shared_labels(fig, axes, mode=args.mode, share=args.share, ncols=ncols, font_axis=font_axis, ylabel_x=args.ylabel_x, ylabel_pad=args.ylabel_pad)

        legend_lines = _material_common_legend_lines(selected)
        if args.legend and legend_lines:
            handles = [Line2D([], [], linestyle="", linewidth=0)] * len(legend_lines)
            axes[-1].legend(handles, legend_lines, loc="upper left", bbox_to_anchor=(1.02, 1.00),
                            borderaxespad=0.0, title="Params", framealpha=0.9,
                            fontsize=font_cell, title_fontsize=font_cell)

        title_x = (gridspec_kw.get("left", 0.18) + gridspec_kw.get("right", 1.00)) / 2.0

        fig.suptitle(
            f"{pretty_material(mat, cluster=args.cluster)} — "
            f"{'Residual' if args.mode=='residual' else 'Eigenvalue'} panel",
    fontsize=font_title, x=title_x, y=0.995
)

#        fig.suptitle(f"{pretty_material(mat)} — {'Residual' if args.mode=='residual' else 'Eigenvalue'} panel",
#                     fontsize=font_title, x=title_x, y=0.995)

        save_name = _build_save_name(mat, args.mode, ordered_labels)
        save_path = out_dir / save_name
        fig.savefig(save_path, bbox_inches="tight"); plt.close(fig)
        print(f"[SAVE] {save_path}")

if __name__ == "__main__":
    main()
