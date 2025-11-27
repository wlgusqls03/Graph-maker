# file: repeat_scf_tol_grid.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, csv, json, re, math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
"""
examples
python repeat_scf_tolerence.py   --root result_scf_fixed_test4/logs --out result_scf_fixed_test4/out/tol_summary.csv   --plot-materials "water_cluster C60_dimer MAPbI3 beta_carotene"   --x-prec 'neu_{2}' 'neu_{6}' 'neu_{10}' 'ISI_{0,5}'   --yscale log10 --sharex-grid --ygrid   --xmin 0 --xmax 37 --xstep 5   --panel-w 3.5 --panel-h 3.2   --row-header-font 15 --row-header-pad 0.06 --left-margin 0.35
"""
# ---------- Regex ----------
RE_ARGS_LINE = re.compile(r"^args=\s*Namespace\(", re.IGNORECASE)
def RE_FIELD_STR(name: str) -> re.Pattern: return re.compile(r"\b"+re.escape(name)+r"\s*=\s*'([^']*)'")
def RE_FIELD_INT_QUOTED(name: str) -> re.Pattern: return re.compile(r"\b"+re.escape(name)+r"\s*=\s*'?(?P<v>-?\d+)'?")
RE_SUPERCELL = re.compile(r"\bsupercell\s*=\s*\[([^\]]+)\]")

# 핵심: 숫자만 정확히 캡처(문장 끝 마침표 제외), 과학표기(e-05)와 실수 모두 허용
RE_CONVG_TOL = re.compile(
    r"Diagonalization\s+convg_tol\s+is\s+set\s+to\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE
)
# [추가] 클러스터 표기용 헬퍼들 (H2O, C60 계열)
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

# TeX 형식/숫자 밑첨자용
_MATH_SUB_ANY_RE        = re.compile(r"_\{([^}]+)\}")   # C_{60}_4 → 60
_MATH_SUB_PLAIN_ANY_RE  = re.compile(r"_(\d+)")         # C_60_4   → 60
_WORD_PLUS_DIGIT_RE     = re.compile(r'(?<!\$)([A-Za-z]+)(\d+)')  # MAPbI3, C60 → 밑첨자

# ---------- Model ----------
@dataclass
class TolSummary:
    material: str
    prec: str
    scf_iter: int
    supercell: Optional[str]
    log_path: str
    scf_step_tols: List[float]

# ---------- IO / parse ----------
def _safe_int(v: Optional[str]) -> Optional[int]:
    try: return int(v) if v is not None else None
    except: return None

def display_material(name: str, *, cluster: bool = False) -> str:
    """
    material 표시용 문자열.

    - cluster=False:
        · C_{60}_4, C_60_4, C60_4, MAPbI3 등 → 밑첨자 처리
        · '_' 는 공백으로
    - cluster=True:
        · water_cluster_128 / H2O_128 → (H2O)_128
        · C60_4 → C60 tetramer 등 클러스터 표기
    """
    if not isinstance(name, str):
        name = str(name)

    base = name
    # 확장자 제거
    for ext in (".xyz", ".cif", ".sdf"):
        if base.endswith(ext):
            base = base[:-len(ext)]
            break

    # ----- cluster 표기 -----
    if cluster:
        m = _WATER_CLUS_RE.fullmatch(base)
        if m:
            n = int(m.group(1))
            return f"(H$_{{2}}$O)$_{{{n}}}$"

        m = _C60_CLUS_RE.fullmatch(base)
        if m:
            n = int(m.group(1))
            if n <= 10:
                # monomer / dimer / ...
                return f"C$_{{60}}$ {_OLIGOMER_NAME.get(n, f'{n}-mer')}"
            # 11개 이상이면 (C60)_n
            return f"(C$_{{60}}$)$_{{{n}}}$"

    # ----- 일반 수식 포매팅 -----
    # 1) C_{60}_4 → C$_{60}$ 4
    s = _MATH_SUB_ANY_RE.sub(r"$_{\1}$", base)
    # 2) C_60_4 → C$_{60}$ 4
    s = _MATH_SUB_PLAIN_ANY_RE.sub(r"$_{\1}$", s)
    # 3) 수식이 아닌 '_'만 공백으로
    s = re.sub(r"_(?!\{)", " ", s)
    # 4) MAPbI3, C60 같은 '단어+숫자' → 밑첨자
    s = _WORD_PLUS_DIGIT_RE.sub(r"\1$_{\2}$", s)

    # 첫 글자 대문자
    return (s[:1].upper() + s[1:]) if s else s

def find_scf_logs(root: Path) -> List[Path]:
    return [p for p in root.rglob("scf.log") if p.is_file()]

def parse_args_header(log_path: Path, debug: bool=False) -> Dict[str, Any]:
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        head = f.read(10_240)
    args_line = None
    for line in head.splitlines():
        if RE_ARGS_LINE.search(line): args_line = line.strip(); break
    if not args_line: return {}
    get  = lambda n: (RE_FIELD_STR(n).search(args_line) or {}).group(1) if RE_FIELD_STR(n).search(args_line) else None
    geti = lambda n: _safe_int((RE_FIELD_INT_QUOTED(n).search(args_line) or {}).group("v")) if RE_FIELD_INT_QUOTED(n).search(args_line) else None

    filepath    = get("filepath")
    precond_raw = (get("precond") or "").lower().strip()
    if precond_raw in {"shift-and-invert","shift_and_invert","isi"}: precond_raw="shift-and-invert"
    elif precond_raw in {"neumann","neu"}: precond_raw="neumann"
    elif precond_raw in {"merge","neu_isi"}: precond_raw="merge"
    innerorder = geti("innerorder")

    # outerorder 는 정수일 수도 있고 "res" 같은 문자열일 수도 있음
    outer_raw = get("outerorder")
    if outer_raw is not None:
        try:
            outerorder = int(outer_raw)
        except ValueError:
            outerorder = outer_raw   # 예: "res"
    else:
        outerorder = None

    merge_iter = geti("merge_iter"); pcg_iter = geti("pcg_iter") or geti("pcg")
    supercell=None
    m_sc = RE_SUPERCELL.search(args_line)
    if m_sc: supercell = "[" + ",".join(s.strip() for s in m_sc.group(1).split(",")) + "]"

    material=None
    if filepath:
        material = Path(filepath).name
        for ext in (".xyz",".cif",".sdf"):
            if material.endswith(ext): material = material[:-len(ext)]; break

    meta = dict(material=material, precond_raw=precond_raw, innerorder=innerorder,
                outerorder=outerorder, merge_iter=merge_iter, pcg_iter=pcg_iter, supercell=supercell)

    if not precond_raw or precond_raw not in {"neumann","shift-and-invert","merge"}:
        m = re.search(r"[\\/](?:prec|precond)=([^/\\]+)", str(log_path))
        if m:
            v = m.group(1).lower()
            if v in {"neumann","neu"}: meta["precond_raw"]="neumann"
            elif v in {"shift-and-invert","shift_and_invert","isi"}: meta["precond_raw"]="shift-and-invert"
            elif v in {"neu_isi","merge"}: meta["precond_raw"]="merge"
    if debug: print(f"[debug][header] {log_path}: {meta}")
    return meta

def build_prec_label(meta: Dict[str, Any]) -> str:
    pre = meta.get("precond_raw"); i=meta.get("innerorder"); o=meta.get("outerorder")
    mi=meta.get("merge_iter"); p=meta.get("pcg_iter")
    if pre == "merge": return f"neu_ISI_{{{o if o is not None else '?'},{mi if mi is not None else '?'}}}_{{{i if i is not None else '?'},{p if p is not None else '?' }}}"
    if pre == "shift-and-invert": return f"ISI_{{{i if i is not None else '?'},{p if p is not None else '?' }}}"
    return f"neu_{{{o if o is not None else '?' }}}"

def parse_convgtol_series(log_path: Path, debug: bool=False) -> List[float]:
    vals: List[float] = []
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = RE_CONVG_TOL.search(line)
            if not m: continue
            val_str = m.group(1).strip().rstrip(" .;")  # 끝 마침표 등 방지
            try:
                vals.append(float(val_str))
            except ValueError:
                if debug:
                    print(f"[warn][tol] parse fail: '{val_str}' in {log_path}")
    return vals

def parse_single_log(log_path: Path, debug: bool=False) -> Optional[TolSummary]:
    meta = parse_args_header(log_path, debug=debug)
    if not meta: return None
    toler = parse_convgtol_series(log_path, debug=debug)
    material = meta.get("material") or Path(log_path).parent.name
    prec = build_prec_label(meta)
    if debug: print(f"[debug] {log_path}: tol_n={len(toler)} -> {prec}")
    return TolSummary(material=material, prec=prec, scf_iter=len(toler),
                      supercell=meta.get("supercell"), log_path=str(log_path),
                      scf_step_tols=toler)

def write_csv(rows: List[TolSummary], out_csv: Path, include_steps: bool) -> None:
    fields = ["material","prec","scf_iter","supercell","log_path"]
    if include_steps: fields.append("scf_step_tols")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            d = asdict(r)
            if include_steps: d["scf_step_tols"] = json.dumps(d["scf_step_tols"])
            else: d.pop("scf_step_tols", None)
            w.writerow({k: d.get(k) for k in fields})
def _parse_supercell_tuple(sc: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """'[2,2,1]' 같은 supercell 문자열을 (2,2,1) 튜플로 변환."""
    if not sc:
        return None
    m = re.match(r"\[\s*([^\]]+)\]", sc)
    if not m:
        return None
    parts = [p.strip() for p in m.group(1).split(",")]
    if len(parts) < 3:
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except Exception:
        return None

def _supercell_volume(t: Optional[Tuple[int,int,int]]) -> int:
    """supercell 부피(a*b*c). 정보 없으면 -1."""
    if t is None:
        return -1
    a, b, c = t
    return a * b * c

def _best_supercell_per_material(rows: List[TolSummary]) -> Dict[str, Optional[str]]:
    """각 material 별로 가장 큰 supercell 문자열을 고른다."""
    best: Dict[str, Tuple[int, Optional[str]]] = {}
    for r in rows:
        key = r.material
        vol = _supercell_volume(_parse_supercell_tuple(r.supercell))
        cur = best.get(key)
        if cur is None or vol > cur[0]:
            best[key] = (vol, r.supercell)
    return {mat: sc for mat, (vol, sc) in best.items()}

def _filter_rows_max_supercell(rows: List[TolSummary]) -> List[TolSummary]:
    """
    각 material 에 대해 가장 큰 supercell 을 가진 row 만 남긴다.
    해당 material 에 supercell 정보가 전혀 없으면 그대로 모두 유지.
    """
    best = _best_supercell_per_material(rows)
    out: List[TolSummary] = []
    for r in rows:
        best_sc = best.get(r.material)
        if best_sc is None or r.supercell == best_sc:
            out.append(r)
    return out

# ---------- Utils ----------
def parse_prec_label_for_row(prec: str) -> Tuple[str, Optional[int]]:
    """
    행 헤더용 라벨 생성.
    - ISI_{...}        → "ISI"
    - neu_{order}      → "Neumann(order)"
    - neu_ISI_{o,mi}_{i,p} → "Neumann(o)\nmerge iter = mi"
    """
    # ISI: 그냥 "ISI"
    m = re.match(r"^ISI_\{\s*[^,}]+\s*,\s*[^}]+\s*\}$", prec)
    if m:
        return ("ISI", None)

    # 순수 Neumann
    m = re.match(r"^neu_\{\s*([^}]+)\s*\}$", prec)
    if m:
        try:
            o = int(m.group(1))
        except Exception:
            o = m.group(1)
        return (f"Neumann({o})", None)

    # merge Neumann-ISI
    m = re.match(
        r"^neu_ISI_\{\s*([^,}]+)\s*,\s*([^}]+)\s*\}_\{\s*([^,}]+)\s*,\s*([^}]+)\s*\}$",
        prec,
    )
    if m:
        o, mi = m.group(1), m.group(2)
        try:
            mi_int = int(mi)
        except Exception:
            mi_int = None
        return (f"Neumann({o})\nmerge iter = {mi}", mi_int)

    return (prec, None)

def _prec_sort_key(prec: str) -> Tuple[int,int,int,int]:
    def pi(s: str) -> int:
        try: return int(s)
        except: return 10**9
    if prec.startswith("neu_ISI_"):
        m = re.match(r"neu_ISI_\{\s*([^,}]+)\s*,\s*([^}]+)\s*\}_\{\s*([^,}]+)\s*,\s*([^}]+)\s*\}$", prec)
        if m: return (2, pi(m.group(1)), pi(m.group(2)), pi(m.group(3))*1000+pi(m.group(4)))
        return (2,10**9,10**9,10**9)
    if prec.startswith("ISI_"):
        m = re.match(r"ISI_\{\s*([^,}]+)\s*,\s*([^}]+)\s*\}$", prec)
        if m: return (1, pi(m.group(1)), pi(m.group(2)), 0)
        return (1,10**9,10**9,0)
    if prec.startswith("neu_"):
        m = re.match(r"neu_\{\s*([^}]+)\s*\}$", prec)
        if m: return (0, pi(m.group(1)),0,0)
        return (0,10**9,0,0)
    return (9,10**9,10**9,10**9)

def _transform(vals: List[float], yscale: str) -> List[float]:
    if yscale == "log10":
        out=[]
        for v in vals:
            if v<=0: raise ValueError("log10은 양수만 허용")
            out.append(math.log10(v))
        return out
    return vals

# ---------- Plot ----------
def plot_scf_tol_grid(
    rows_all: List[TolSummary], materials: List[str], prec_rows: List[str],
    *, yscale: str, ymin: Optional[float], ymax: Optional[float], ygrid: bool,
    xlabel: str, ylabel: str, suptitle: str,
    tick_font: int, label_font: int, title_font: int, suptitle_font: int,
    panel_w: float, panel_h: float, sharex_grid: bool, out_dir: Path,
    xmin: Optional[float]=None, xmax: Optional[float]=None,
    xstep: Optional[float]=None, ystep: Optional[float]=None,
    xpad: float=0.5, ypad: float=0.4, tickpad: float=3.0, xlabelpad: float=4.0,
    left_margin: float = 0.34, row_header_pad: float = 0.06, row_header_rot: float = 0.0,
    ytitle_x: float = 0.06, row_header_font: Optional[float] = None,
    show_global_xlabel: bool = False,
    cluster: bool = False,     # ← 여기 추가
) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from matplotlib.ticker import ScalarFormatter
    mpl.rcParams["lines.marker"] = "o"; mpl.rcParams["lines.markersize"] = 3.5

    grouped: Dict[Tuple[str,str], List[List[float]]] = defaultdict(list)
    for r in rows_all:
        if r.scf_step_tols:
            grouped[(r.material, r.prec)].append([float(v) for v in r.scf_step_tols])

    row_labels: List[str] = []; _row_merge: List[Optional[int]] = []
    for p in prec_rows:
        lab, mi = parse_prec_label_for_row(p)
        row_labels.append(lab); _row_merge.append(mi)

    R, C = len(prec_rows), len(materials)
    W, H = panel_w * C, panel_h * R
    fig, axes = plt.subplots(R, C, figsize=(W, H),
                             sharex=sharex_grid, sharey=True,
                             gridspec_kw={"wspace": 0, "hspace": 0},
                             constrained_layout=False)

    L, Rm, T, B = (left_margin, 0.995, 0.92, 0.12)
    fig.subplots_adjust(left=L, right=Rm, top=T, bottom=B, wspace=0, hspace=0)

    if R == 1 and C == 1: axes = [[axes]]
    elif R == 1:          axes = [list(axes)]
    elif C == 1:          axes = [[ax] for ax in axes]

    max_len = 0
    if sharex_grid:
        for seqs in grouped.values():
            for it in seqs: max_len = max(max_len, len(it))

    for ri, prec in enumerate(prec_rows):
        for ci, mat in enumerate(materials):
            ax = axes[ri][ci]
            runs = grouped.get((mat, prec), [])
            if not runs:
                ax.set_axis_off(); continue
            for tol in runs:
                xs = list(range(len(tol)))
                ax.plot(xs, _transform([float(v) for v in tol], yscale),
                        linewidth=0.9, marker="o", markersize=3.5, markeredgewidth=0.8)
            # left axis style
            if ygrid: ax.yaxis.grid(True, which="both", alpha=0.25)
            ax.tick_params(axis="both", labelsize=tick_font, pad=2)

            if (ymin is not None) or (ymax is not None):
                lo, hi = ax.get_ylim()
                ax.set_ylim(ymin if ymin is not None else lo, ymax if ymax is not None else hi)
            if (ymin is not None) and (ymax is not None):
                ax.set_ylim(ymin - ypad, ymax + ypad)
            if ystep is not None:
                y0 = ymin if ymin is not None else ax.get_ybound()[0]
                y1 = ymax if ymax is not None else ax.get_ybound()[1]
                yticks = np.arange(y0, y1 + 0.5*ystep, ystep)
                ax.set_yticks(yticks)

            if xstep is not None:
                x0 = xmin if xmin is not None else ax.get_xbound()[0]
                x1 = xmax if xmax is not None else ax.get_xbound()[1]

                # [수정] xmin==0 인 경우 첫 tick 은 0 대신 xstep(예: 5)부터 시작
                if xmin is not None and xmin == 0:
                    start = xstep
                else:
                    start = x0 if xmin is not None else 0

                xticks = np.arange(
                    start,
                    (xmax if xmax is not None else x1) + 0.5 * xstep,
                    xstep,
                )
                ax.set_xticks(xticks)
                if ri != R-1:
                    ax.set_xticklabels([])


            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.tick_params(direction="out", length=3, pad=tickpad, right=False, top=False)
            ax.tick_params(labelleft=(ci==0), labelbottom=(ri==R-1))
            if ri == 0:
                ax.set_title(display_material(mat, cluster=cluster),
                             fontsize=title_font, pad=2)

            if ri == R-1: ax.set_xlabel(xlabel, fontsize=label_font, labelpad=xlabelpad)

    # row headers in figure coords (Neumann(2), ISI, ...)
    rh_font = row_header_font if row_header_font is not None else label_font
    for ri in range(R):
        bb = axes[ri][0].get_position()
        ymid = (bb.y0 + bb.y1) / 2.0
        fig.text(
            L - row_header_pad, ymid, row_labels[ri],
            ha="center", va="center", fontsize=rh_font, rotation=row_header_rot,
        )

    # [수정] 각 행의 첫 번째 패널에 y-label 붙이기
    ylabel_text = ylabel if yscale != "log10" else f"log10({ylabel})"
    for ri in range(R):
        ax0 = axes[ri][0]          # 해당 행의 맨 왼쪽 패널
        ax0.set_ylabel(ylabel_text, fontsize=label_font)
        # ytitle-x 를 axes 좌표계에서 x 위치로 사용 (0~1, 0보다 작으면 축 밖 왼쪽)
        ax0.yaxis.set_label_coords(ytitle_x, 0.5)

    AX_CENTER_X = (L + Rm) / 2.0
    fig.text(AX_CENTER_X, T + 0.03, suptitle,
             ha="center", va="bottom", fontsize=suptitle_font)

    out_dir.mkdir(parents=True, exist_ok=True)
    joined_m = "+".join(materials); joined_p = "+".join(prec_rows)
    out_path = out_dir / f"TOL__{joined_p}__{joined_m}.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight"); print(f"[ok] tol grid saved: {out_path}")
    return out_path

# ---------- CLI ----------
def _parse_materials(s: Optional[str]) -> List[str]:
    if not s: return []
    return [tok for tok in re.split(r"[,\s]+", s.strip()) if tok]

def main():
    ap = argparse.ArgumentParser(description="SCF diagonalization convergence tolerance grid")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--plot-dir", type=Path, default=None)
    ap.add_argument("--show-steps", action="store_true")

    ap.add_argument("--plot-material", type=str, default=None)
    ap.add_argument("--plot-materials", type=str, default=None)
    ap.add_argument("--x-prec", nargs="+", default=None)
    ap.add_argument("--sharex-grid", action="store_true")

    ap.add_argument("--yscale", choices=["absolute","log","log10"], default="absolute")
    ap.add_argument("--ymin", type=float, default=None)
    ap.add_argument("--ymax", type=float, default=None)
    ap.add_argument("--xmin", type=float, default=None)
    ap.add_argument("--xmax", type=float, default=None)
    ap.add_argument("--xstep", type=float, default=None)
    ap.add_argument("--ystep", type=float, default=None)
    ap.add_argument("--ygrid", action="store_true")

    ap.add_argument(
        "--cluster",
        action="store_true",
        help="물/탄소 클러스터를 (H2O)_N, C60 dimer/tetramer 등 클러스터 표기로 표시합니다."
    )


    ap.add_argument("--xlabel", default="SCF iteration")
    ap.add_argument("--ylabel", default="Tolerance")
    ap.add_argument("--title", default="Diagonalization Convergence Tolerance")
    ap.add_argument("--tick_font", type=int, default=15)
    ap.add_argument("--label_font", type=int, default=15)
    ap.add_argument("--title_font", type=int, default=18)
    ap.add_argument("--suptitle_font", type=int, default=20)

    ap.add_argument(
        "--panel-w", type=float, default=3.0,
        help="각 패널(서브플롯)의 가로 길이 [inch]. 값이 커질수록 한 칸이 더 넓어집니다."
    )
    ap.add_argument(
        "--panel-h", type=float, default=3.0,
        help="각 패널(서브플롯)의 세로 길이 [inch]. 값이 커질수록 한 칸이 더 높아집니다."
    )
    ap.add_argument(
        "--xpad", type=float, default=0.5,
        help="x축 데이터 범위 양 끝에서 추가로 띄울 여백 크기. xmin/xmax 지정 시 좌우를 얼마나 더 열어둘지 결정합니다."
    )
    ap.add_argument(
        "--ypad", type=float, default=0.4,
        help="y축 데이터 범위 양 끝에서 추가로 띄울 여백 크기. ymin/ymax 지정 시 위아래를 얼마나 더 열어둘지 결정합니다."
    )
    ap.add_argument(
        "--tickpad", type=float, default=3.0,
        help="축과 눈금 라벨 사이의 간격 [pt]. 값이 크면 숫자 라벨이 축에서 더 멀어집니다."
    )
    ap.add_argument(
        "--xlabelpad", type=float, default=4.0,
        help="x축 라벨과 x축 사이의 간격 [pt]. 아래쪽 축 라벨을 얼마나 떨어뜨릴지 조절합니다."
    )
    ap.add_argument(
        "--left-margin", type=float, default=0.4,
        help="전체 figure 왼쪽 여백 (figure 좌표, 0~1). 값이 크면 왼쪽 여백이 넓어져 y축/행 제목에 더 많은 공간을 줍니다."
    )
    ap.add_argument(
        "--row-header-pad", type=float, default=0.1,
        help="행 제목(row header)을 플롯에서 얼마나 떨어뜨릴지 (figure 좌표). 값이 커지면 행 제목이 더 왼쪽으로 이동합니다."
    )
    ap.add_argument(
        "--row-header-rot", type=float, default=0.0,
        help="행 제목(row header)의 회전 각도 [deg]. 0=가로, 90=세로 방향 텍스트."
    )
    ap.add_argument(
        "--row-header-font", type=float, default=None,
        help="행 제목(row header)의 폰트 크기. 지정하지 않으면 --label_font 값을 그대로 사용합니다."
    )
    ap.add_argument(
        "--ytitle-x", type=float, default= -0.2,
        help="공통 y축 라벨의 x 위치 (figure 좌표, 0~1). 0에 가까울수록 그림의 더 왼쪽에 표시됩니다."
    )
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    plot_dir = args.plot_dir if args.plot_dir else args.out.parent

    logs = find_scf_logs(args.root)
    rows: List[TolSummary] = []
    for lp in logs:
        try:
            r = parse_single_log(lp, debug=args.debug)
            if r: rows.append(r)
        except Exception as e:
            print(f"[error] {lp}: {e}")
    rows.sort(key=lambda r: (r.material, _prec_sort_key(r.prec)))
    write_csv(rows, args.out, include_steps=args.show_steps)
    print(f"[ok] wrote CSV: {args.out} ({len(rows)} rows)")
    rows_plot = _filter_rows_max_supercell(rows)

    materials = _parse_materials(args.plot_materials) if args.plot_materials else ([args.plot_material] if args.plot_material else [])
    if not materials:
        print("[warn] no materials specified; nothing to plot"); return

    if args.x_prec: prec_rows = args.x_prec
    else:
        prec_set = set(r.prec for r in rows if r.material == materials[0])
        for m in materials[1:]:
            prec_set &= set(r.prec for r in rows if r.material == m)
        prec_rows = sorted(list(prec_set), key=_prec_sort_key)

    plot_scf_tol_grid(
        rows_plot, materials, prec_rows,
        yscale=args.yscale, ymin=args.ymin, ymax=args.ymax, ygrid=args.ygrid,
        xlabel=args.xlabel, ylabel=args.ylabel, suptitle=args.title,
        tick_font=args.tick_font, label_font=args.label_font,
        title_font=args.title_font, suptitle_font=args.suptitle_font,
        panel_w=args.panel_w, panel_h=args.panel_h,
        sharex_grid=args.sharex_grid, out_dir=plot_dir,
        xmin=args.xmin, xmax=args.xmax, xstep=args.xstep, ystep=args.ystep,
        xpad=args.xpad, ypad=args.ypad, tickpad=args.tickpad,
        xlabelpad=args.xlabelpad,
        left_margin=args.left_margin,
        row_header_pad=args.row_header_pad,
        row_header_rot=args.row_header_rot,
        ytitle_x=args.ytitle_x,
        row_header_font=args.row_header_font,
        cluster=args.cluster,      # ← 추가
    )

if __name__ == "__main__":
    main()

