# file: repeat_scf_diag_plot12.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, csv, json, math, re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from collections import defaultdict, Counter
from matplotlib.ticker import NullFormatter
"""
사용 예시
python repeat_scf_diag_plot14.py \
  --root result_scf_fixed_test4/logs --out ./out/summary.csv \
  --plot-materials "water_cluster C60_dimer MAPbI3 beta_carotene" \
  --panel-kind scf_detail --plot-mode all --sharex-grid --ygrid \
  --ymin 0 --ymax 11 --ystep 2 --xmin 0 --xmax 37 --xstep 5 \
  --x-prec 'neu_{2}' 'neu_{6}' 'neu_{10}' 'ISI_{0,5}' \
  --title "SCF diagonalization iter" \
  --panel-w 3.5 --panel-h 3.2 --wspace 0 --hspace 0 \
  --label_font 14 --tick_font 12 --title_font 14 --suptitle_font 18 \
  --row-header-font 15 --row-header-pad 0.045 --left-margin 0.32 --ytitle-x 0.055

 python repeat_scf_diag_plot14.py   --root result_scf_fixed_test4/logs   --out ./result_scf_fixed_test4/scf_diag_iter_test2/summary.csv   --plot-materials "CsPbI3 MgO Si_diamond aspirin C60"   --panel-kind summary --plot-mode neu --neu_order_only   --right-axis none --ygrid --yscale absolute --ymin 1 --ymax 300  --xlabel order --ylabel "SCF diagonalization iter"   --panel-w 3.2 --panel-h 2.8 --wspace 0.00 --hspace 0.0   --tick_font 13 --label_font 15 --title_font 15 --suptitle_font 20   --title "SCF diagonalization iter" --ref-prec "ISI_{0,5}"

Grid 형태
python repeat_scf_diag_plot14.py \
  --root result_scf_fixed_test4/logs \
  --out ./result_scf_fixed_test4/scf_diag_iter_test/summary.csv \
  --plot-materials "water_cluster C60_dimer MAPbI3 beta_carotene" \
  --panel-kind scf_detail --sharex-grid --ygrid \
  --ymin 0 --ymax 11 --ystep 2 \
  --xmin 0 --xmax 32 --xstep 5 \
  --title "SCF diagonalization iter" \
  --panel-w 3.5 --panel-h 3.2 --wspace 0 --hspace 0 \
  --xlabel "SCF iteration" --tick_font 15 --label_font 15 \
  --suptitle_font 20 --title_font 15 --row-header-font 15 --left-margin 0.25
# (선택) 행 순서를 고정하고 싶으면 공통으로 존재하는 프리컨디셔너 라벨을 직접 지정
# --x-prec neu_{2} neu_{6} neu_{10} ISI_{0,5}

python repeat_scf_diag_plot14.py   --root result_scf_fixed_test4/logs   --out ./result_scf_fixed_test4/scf_diag_iter_test2/summary.csv   --plot-materials "water_cluster C60_dimer MAPbI3 beta_carotene"   --panel-kind scf_detail --sharex-grid --ygrid   --ymin 0 --ymax 11 --ystep 2   --xmin 0 --xmax 32 --xstep 5   --title "SCF diagonalization iter"   --panel-w 3.5 --panel-h 3.2 --wspace 0 --hspace 0   --xlabel "SCF iteration" --tick_font 15 --label_font 15   --suptitle_font 20 --title_font 15 --row-header-font 15 --left-margin 0.4 --x-prec 'neu_{2}' 'neu_{6}' 'neu_{10}' 'ISI_{0,5}

Total 그림 그리기 
python repeat_scf_diag_plot14.py \
  --root result_scf_fixed_test4/logs \
  --out ./result_scf_fixed_test4/scf_diag_iter_test/summary.csv \
  --plot-material MAPbI3 \
  --panel-kind summary --plot-mode neu \
  --yscale absolute --ygrid \
  --title "SCF diagonalization iter" \
  --xlabel "Preconditioner" --ylabel "Total diagonalization iter" \
  --panel-w 8 --panel-h 3 --wspace 0 --hspace 0 \
  --tick_font 12 --label_font 14 --title_font 14 --suptitle_font 18
# 다른 모드 예시: --plot-mode neu_ISI  또는  --plot-mode all
# (선택) x축 순서를 강제하려면: --x-prec neu_{0} neu_{2} neu_{4} neu_{6} neu_{8} neu_{10}

"""
# ===== Regex =====
RE_ARGS_LINE = re.compile(r"^args=\s*Namespace\(", re.IGNORECASE)
def RE_FIELD_STR(name: str) -> re.Pattern: return re.compile(r"\b"+re.escape(name)+r"\s*=\s*'([^']*)'")
def RE_FIELD_INT_QUOTED(name: str) -> re.Pattern: return re.compile(r"\b"+re.escape(name)+r"\s*=\s*'?(?P<v>-?\d+)'?")
RE_SUPERCELL = re.compile(r"\bsupercell\s*=\s*\[([^\]]+)\]")

RE_BLOCK_CONVERGED = re.compile(
    r"Block Davidson .*converged.*iter\s*=\s*(\d+)\s*/\s*(\d+)",
    re.IGNORECASE,
)

# did not converge 는 iter= 이 없는 로그도 있어서 그냥 존재 여부만 본다
RE_BLOCK_DIDNT = re.compile(
    r"Block Davidson .*did not converge",
    re.IGNORECASE,
)
# SCF cycle boundary & order 추출
RE_SCF_START = re.compile(r"\[ SCF CYCLE\s+(\d+) \]", re.IGNORECASE)
RE_SCF_END   = re.compile(r"\[ END CYCLE\s+(\d+) \]", re.IGNORECASE)
RE_USING_ORDER = re.compile(r"using order\s*=\s*(\d+)", re.IGNORECASE)
# ==== subscript helpers (C_{60}_dimer / C_60_dimer / C60, MAPbI3 등 지원) ====
_MATH_SUB_ANY_RE        = re.compile(r"_\{([^}]+)\}")   # 입력: C_{60}_dimer → lookup용 C60_dimer
_MATH_SUB_PLAIN_ANY_RE  = re.compile(r"_(\d+)")         # 입력: C_60_dimer  → lookup용 C60_dimer
_WORD_PLUS_DIGIT_RE     = re.compile(r'(?<!\$)([A-Za-z]+)(\d+)')  # 표시용: MAPbI3, C60 → 밑첨자

def normalize_material_for_lookup(s: str) -> str:
    """--plot-material(s) 입력을 데이터 키로 정규화.

    - C_{60}_2  → C60_2  (TeX 부분만 풀기)
    - C60_2     → C60_2  (원래 키는 그대로 유지)
    """
    if not isinstance(s, str):
        s = str(s)
    s = _MATH_SUB_ANY_RE.sub(r"\1", s)   # _{60} → 60
    # _MATH_SUB_PLAIN_ANY_RE 는 여기서는 쓰지 않는다
    return s

# ===== Model =====
@dataclass
class LogSummary:
    material: str
    prec: str
    scf_iter: int
    total_diag_iter: int
    innerorder: Optional[int]
    outerorder: Optional[int]
    pcg_iter: Optional[int]
    merge_iter: Optional[int]
    supercell: Optional[str]
    log_path: str
    scf_step_iters: List[int]
    res_order_counts: Optional[List[Dict[int, int]]] = None
    scf_converged: Optional[List[bool]] = None

def _parse_supercell_vec(s: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """'[4,3,3]' → (4,3,3); 잘못된 형식이면 None."""
    if not s:
        return None
    try:
        nums = [int(x.strip()) for x in s.strip("[]").split(",") if x.strip()]
        if len(nums) != 3:
            return None
        return nums[0], nums[1], nums[2]
    except Exception:
        return None

def _supercell_size(sc: Optional[str]) -> int:
    """supercell 부피(곱)를 기준으로 크기 비교."""
    vec = _parse_supercell_vec(sc)
    if not vec:
        return 0
    a, b, c = vec
    return a * b * c

def filter_rows_max_supercell(rows: List[LogSummary]) -> List[LogSummary]:
    """각 material 에 대해 supercell 부피가 최대인 row들만 남김."""
    best: Dict[str, int] = {}
    for r in rows:
        size = _supercell_size(r.supercell)
        cur = best.get(r.material)
        if cur is None or size > cur:
            best[r.material] = size

    out: List[LogSummary] = []
    for r in rows:
        if _supercell_size(r.supercell) == best.get(r.material, 0):
            out.append(r)
    return out

# ===== Parse =====
def _safe_int(v: Optional[str]) -> Optional[int]:
    try: return int(v) if v is not None else None
    except: return None

def display_material(name: str) -> str:
    """
    화면 표기용: _{...}/_123는 수식 밑첨자로, 나머지 '_'는 공백,
    '단어+숫자'(MAPbI3, C60 등)도 밑첨자로 렌더링.
    """
    if not isinstance(name, str):
        name = str(name)
    # 1) _{...}, _123 → 수식 밑첨자
    s = _MATH_SUB_ANY_RE.sub(r"$_{\1}$", name)
    s = _MATH_SUB_PLAIN_ANY_RE.sub(r"$_{\1}$", s)
    # 2) 수식이 아닌 '_'만 공백 처리 (수식 내부 '_{' 는 보존)
    s = re.sub(r'_(?!\{)', " ", s)
    # 3) MAPbI3 / C60 같은 '단어+숫자' 꼴을 밑첨자로 (이미 $...$면 건드리지 않음)
    s = _WORD_PLUS_DIGIT_RE.sub(r'\1$_{\2}$', s)
    # 4) 첫 글자 대문자
    return (s[:1].upper() + s[1:]) if s else s
# ----- cluster display helpers -----
_CLUSTER_TRAILING_INT_RE = re.compile(r".*_(\d+)$")

C60_CLUSTER_NAME = {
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

def _cluster_size_from_material(name: str) -> Optional[int]:
    m = _CLUSTER_TRAILING_INT_RE.match(name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None

def cluster_display_material(name: str) -> str:
    """
    --cluster 옵션 사용 시 물 클러스터 / C60_n 을 클러스터 표기법으로 표시.
    - water_cluster_N → (H2O)_N
    - C60_N: 1~10은 monomer/dimer/.../decamer, 그 이상은 (C60)_N
    """
    if not isinstance(name, str):
        name = str(name)
    n = _cluster_size_from_material(name)
    if n is None:
        return display_material(name)

    base = name
    # 물 클러스터
    if base.startswith("water_cluster"):
        return f"(H$_2$O)$_{{{n}}}$"

    # C60 클러스터
    if base.startswith("C60_"):
        word = C60_CLUSTER_NAME.get(n)
        if word is not None:
            return f"C$_{{60}}$ {word}"
        return f"(C$_{{60}}$)$_{{{n}}}$"

    # 나머지는 기본 표시
    return display_material(name)

def find_scf_logs(root: Path) -> List[Path]:
    return [p for p in root.rglob("scf.log") if p.is_file()]

def parse_args_header(log_path: Path, debug: bool=False) -> Dict[str, Any]:
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        head = f.read(10_240)
    args_line = None
    for line in head.splitlines():
        if RE_ARGS_LINE.search(line):
            args_line = line.strip(); break
    if not args_line: return {}

    get  = lambda n: (RE_FIELD_STR(n).search(args_line) or {}).group(1) if RE_FIELD_STR(n).search(args_line) else None
    geti = lambda n: _safe_int((RE_FIELD_INT_QUOTED(n).search(args_line) or {}).group("v")) if RE_FIELD_INT_QUOTED(n).search(args_line) else None

    filepath    = get("filepath")
    precond_raw = (get("precond") or "").lower().strip()
    if precond_raw in {"shift-and-invert","shift_and_invert","isi"}: precond_raw="shift-and-invert"
    elif precond_raw in {"neumann","neu"}: precond_raw="neumann"
    elif precond_raw in {"merge","neu_isi"}: precond_raw="merge"

    innerorder = geti("innerorder"); outerorder = geti("outerorder")
    outerorder_int = geti("outerorder")
    outerorder_str = get("outerorder")
    if outerorder_str == "res":
        outerorder = "res"              # 문자열 그대로 보존
    elif outerorder_int is not None:
        outerorder = outerorder_int     # 숫자는 int
    else:
        outerorder = outerorder_str     # 혹시 모를 다른 문자열은 그냥 둠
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
    pre = meta.get("precond_raw")
    i = meta.get("innerorder"); o = meta.get("outerorder")
    mi = meta.get("merge_iter"); p = meta.get("pcg_iter")
    if pre == "merge": return f"neu_ISI_{{{o if o is not None else '?'},{mi if mi is not None else '?'}}}_{{{i if i is not None else '?'},{p if p is not None else '?' }}}"
    if pre == "shift-and-invert": return f"ISI_{{{i if i is not None else '?'},{p if p is not None else '?' }}}"
    return f"neu_{{{o if o is not None else '?' }}}"

def parse_block_iters(log_path: Path) -> Tuple[List[int], List[Dict[int, int]], List[bool]]:
    """
    반환:
      - iters: SCF cycle별 diag iter(초기 1 빼고)
      - order_counts: outerorder=res 일 때 각 cycle별 order별 등장 횟수
      - converged: Block Davidson 수렴 여부(미수렴 표시용)
    """
    iters: List[int] = []
    order_counts: List[Dict[int, int]] = []
    converged: List[bool] = []

    in_cycle = False
    cur_iter: Optional[int] = None
    cur_order_counter: Counter[int] = Counter()
    cur_converged = False
    cur_didnt = False

    def flush_cycle():
        nonlocal cur_iter, cur_order_counter, cur_converged, cur_didnt, in_cycle
        if not in_cycle:
            return
        # 정보가 전혀 없는 cycle 은 무시 (0 찍히는 가시밭 방지)
        if cur_iter is None and not cur_didnt and not cur_order_counter:
            in_cycle = False
            cur_iter = None
            cur_order_counter = Counter()
            cur_converged = False
            cur_didnt = False
            return

        if cur_iter is None:
            if cur_didnt:
                cur_iter = 10
            elif cur_order_counter:
                cur_iter = sum(cur_order_counter.values())
            else:
                cur_iter = 0
        iters.append(cur_iter)
        order_counts.append(dict(cur_order_counter))
        converged.append(bool(cur_converged and not cur_didnt))
        in_cycle = False
        cur_iter = None
        cur_order_counter = Counter()
        cur_converged = False
        cur_didnt = False

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if RE_SCF_START.search(line):
                flush_cycle()
                in_cycle = True
                cur_iter = None
                cur_order_counter = Counter()
                cur_converged = False
                cur_didnt = False
                continue

            if in_cycle and RE_SCF_END.search(line):
                flush_cycle()
                continue

            if not in_cycle:
                in_cycle = True

            m = RE_BLOCK_CONVERGED.search(line)
            if m:
                raw = int(m.group(1))
                used = max(0, raw - 1)
                cur_iter = used
                cur_converged = True
                continue

            if RE_BLOCK_DIDNT.search(line):
                cur_didnt = True
                continue

            m = RE_USING_ORDER.search(line)
            if m and "max residual norm" in line:
                try:
                    o = int(m.group(1))
                    cur_order_counter[o] += 1
                except Exception:
                    pass

        flush_cycle()

    return iters, order_counts, converged

def parse_single_log(log_path: Path, debug: bool=False) -> Optional[LogSummary]:
    meta = parse_args_header(log_path, debug=debug)
    its, order_counts, converged_flags = parse_block_iters(log_path)
    if not meta: return None
    material = meta.get("material") or Path(log_path).parent.name
    prec = build_prec_label(meta)
    if debug: print(f"[debug][prec] {log_path}: -> {prec}, iters={its}")
    return LogSummary(material=material, prec=prec, scf_iter=len(its), total_diag_iter=sum(its),
                      innerorder=meta.get("innerorder"), outerorder=meta.get("outerorder"),
                      pcg_iter=meta.get("pcg_iter"), merge_iter=meta.get("merge_iter"),
                      supercell=meta.get("supercell"), log_path=str(log_path), scf_step_iters=its,
                      res_order_counts=order_counts, scf_converged=converged_flags)

def write_csv(rows: List[LogSummary], out_csv: Path, include_steps: bool) -> None:
    fields = ["material","prec","scf_iter","total_diag_iter","innerorder","outerorder","pcg_iter","merge_iter","supercell","log_path"]
    if include_steps: fields.append("scf_step_iters")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            d = asdict(r)
            if include_steps: d["scf_step_iters"] = json.dumps(d["scf_step_iters"])
            else: d.pop("scf_step_iters", None)
            w.writerow({k: d.get(k) for k in fields})

# ===== Utils =====
def parse_prec_label_for_row(prec: str) -> Tuple[str, Optional[int]]:
    # ISI: 행 라벨은 그냥 "ISI"
    m = re.match(r"^ISI_\{\s*[^,}]+\s*,\s*[^}]+\s*\}$", prec)
    if m:
        return ("ISI", None)

    # 순수 Neumann: neu_{order} → "Neumann(order)"
    m = re.match(r"^neu_\{\s*([^}]+)\s*\}$", prec)
    if m:
        order_text = m.group(1).strip()
        return (f"Neumann({order_text})", None)

    # merge Neumann-ISI: neu_ISI_{outer,merge}_{inner,pcg}
    m = re.match(
        r"^neu_ISI_\{\s*([^,}]+)\s*,\s*([^}]+)\s*\}_\{\s*([^,}]+)\s*,\s*([^}]+)\s*\}$",
        prec,
    )
    if m:
        outer, merge_iter = m.group(1).strip(), m.group(2).strip()
        try:
            mi_int = int(merge_iter)
        except Exception:
            mi_int = None
        return (f"Neumann({outer})\nmerge iter = {merge_iter}", mi_int)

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

def _filter_rows(rows: List[LogSummary], material: str, mode: str) -> List[LogSummary]:
    sub = [r for r in rows if r.material == material]
    if mode == "neu": sub = [r for r in sub if r.prec.startswith("neu_{") and not r.prec.startswith("neu_ISI_")]
    elif mode == "neu_ISI": sub = [r for r in sub if r.prec.startswith("neu_ISI_")]
    sub.sort(key=lambda r: _prec_sort_key(r.prec))
    return sub

def _find_ref(rows: List[LogSummary], material: str, ref_prec: Optional[str]) -> Tuple[Optional[float], Optional[int]]:
    if not ref_prec: return (None,None)
    for r in rows:
        if r.material == material and r.prec == ref_prec:
            return float(r.total_diag_iter), int(r.scf_iter)
    return (None,None)

def _transform(vals: List[float], yscale: str, ref_val: Optional[float]) -> List[float]:
    if yscale == "relative":
        if not ref_val or ref_val <= 0: raise ValueError("relative에는 유효한 --ref-prec 필요")
        return [v/ref_val for v in vals]
    if yscale == "log10":
        out=[]
        for v in vals:
            if v<=0: raise ValueError("log10은 양수만 허용")
            out.append(math.log10(v))
        return out
    return vals

def _apply_left(ax, yscale: str, ygrid: bool, ymin: Optional[float], ymax: Optional[float], tick_font: int):
    if yscale == "log": ax.set_yscale("log")
    if ygrid: ax.yaxis.grid(True, which="both", alpha=0.25)
    ax.tick_params(axis="both", labelsize=tick_font, pad=2)
    if ymin is not None or ymax is not None:
        lo, hi = ax.get_ylim()
        ax.set_ylim(ymin if ymin is not None else lo, ymax if ymax is not None else hi)

def _extract_neu_order(prec: str) -> Optional[int]:
    m = re.match(r"neu_\{\s*([^}]+)\s*\}$", prec);
    if not m: return None
    try: return int(m.group(1))
    except: return None

# ===== Summary (stub to keep file complete) =====
# file: repeat_scf_diag_plot12.py  (기존 스텁 교체)
def plot_panels_horizontal(
    rows, materials, plot_mode, out_dir,
    yscale, ref_prec,
    xlabel, ylabel, suptitle,
    tick_font, label_font, title_font, suptitle_font,
    xrot, panel_w, panel_h,
    legend, ref_alpha, ref_lw,
    ymin, ymax, ygrid,
    neu_order_only, margins,
    x_prec, ylabel_right,
    ymin_right, ymax_right,
    color_left, color_right,
    right_axis, wspace, hspace,
    title_pad, use_cluster: bool = False,
):
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from matplotlib.ticker import NullFormatter
    from pathlib import Path
    import re

    NEU_ONLY_RE = re.compile(r"^neu_\{\s*[^}]+\s*\}$")

    def _mode_ok(prec: str) -> bool:
        # why: 사용자가 --neu_order_only 주면 항상 neu_{N}만
        if neu_order_only:
            return bool(NEU_ONLY_RE.match(prec))
        if plot_mode == "neu":
            return bool(NEU_ONLY_RE.match(prec))
        if plot_mode == "neu_ISI":
            return prec.startswith("neu_ISI_")
        return True

    # --- x축 프리컨디셔너 목록 ---
    if x_prec:
        prec_list = [p for p in x_prec if _mode_ok(p)]
    else:
        common = None
        for m in materials:
            ps = {r.prec for r in rows if r.material == m and _mode_ok(r.prec)}
            common = ps if common is None else (common & ps)
        prec_list = sorted(list(common or []), key=_prec_sort_key)

    # 방어: 최종적으로도 neu만 남기기
    if neu_order_only:
        prec_list = [p for p in prec_list if NEU_ONLY_RE.match(p)]
    if not prec_list:
        raise ValueError("x축 프리컨디셔너가 없습니다. --x-prec 를 확인하세요.")

    # 데이터 집계
    by_mp = defaultdict(list)
    for r in rows:
        if r.material in materials and r.prec in prec_list and _mode_ok(r.prec):
            by_mp[(r.material, r.prec)].append(r)

    # --- Figure: 간격 0으로 밀착 + 겹침 방지 ---
    C = len(materials)
    fig, axes = plt.subplots(
        1, C, figsize=(panel_w * C, panel_h),
        squeeze=False, sharey=True,
        gridspec_kw={"wspace": 0.0, "hspace": 0.0}
    )
    # 제목/라벨 여백만 최소 확보
    fig.subplots_adjust(left=0.08, right=0.995, top=0.83, bottom=0.24, wspace=0.0, hspace=0.0)
    # 위 suptitle 대신(조금 더 위에 배치):
    fig.text(0.5, 1.0, suptitle, ha="center", va="top", fontsize=suptitle_font)  # why: subplot 영역 밖 고정

    # 표시용 x라벨 변환: neu_{N} -> N
    def _disp(lbl: str) -> str:
        if neu_order_only:
            m = re.match(r"^neu_\{\s*([^}]+)\s*\}$", lbl)
            if m:
                return m.group(1)     # 2, 4, 6, res 등 그대로 표시
        return lbl
    xs = np.arange(len(prec_list))
    for ci, mat in enumerate(materials):
        ax = axes[0][ci]
        ax.set_axisbelow(True)

        # 평균값 시리즈
        totals, scfs = [], []
        for p in prec_list:
            rs = by_mp.get((mat, p), [])
            tvals = [float(r.total_diag_iter) for r in rs]
            svals = [int(r.scf_iter) for r in rs]
            totals.append(np.mean(tvals) if tvals else np.nan)
            scfs.append(np.mean(svals) if svals else np.nan)

        ref_val, _ = _find_ref(rows, mat, ref_prec)
        y_vals = _transform(totals, yscale, ref_val)
        ax.plot(xs, y_vals, marker="o", linewidth=1.2, color=color_left)

        # 그리드: x-major / y-major(+minor)
        ax.xaxis.grid(True, which="major", alpha=0.25)
        if ygrid:
            ax.yaxis.grid(True, which="major", alpha=0.25)
            ax.yaxis.grid(True, which="minor", alpha=0.12)

        if yscale == "log":
            ax.set_yscale("log")

        if ymin is not None or ymax is not None:
            lo, hi = ax.get_ylim()
            ax.set_ylim(ymin if ymin is not None else lo, ymax if ymax is not None else hi)

        if ref_prec and ref_val is not None and np.isfinite(ref_val):
            try:
                refy = _transform([ref_val], yscale, ref_val)[0]
                ax.axhline(refy, linestyle="--", linewidth=1.0, alpha=ref_alpha, color=color_left)
            except Exception:
                pass

        # x축 눈금/라벨
        ax.set_xticks(xs)
        ax.set_xticklabels([_disp(p) for p in prec_list], rotation=xrot, ha="right", fontsize=tick_font)
        ax.set_xlabel(xlabel if not neu_order_only else "order", fontsize=label_font)

        # y축: 첫 패널만 라벨/틱 표시
        from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter, ScalarFormatter
        # y축: 첫 패널만 숫자/라벨 표시, 나머지는 완전 숨김
        # y축: 첫 패널만 라벨/틱 표시, 나머지는 라벨만 숨김(포매터는 건드리지 않음)
        if ci == 0:
            ax.set_ylabel(ylabel if yscale != "log10" else f"log10({ylabel})", fontsize=label_font)
            ax.tick_params(axis="y", which="both", labelleft=True)
        else:
            ax.tick_params(axis="y", which="both", labelleft=False)
        # !!! 공유축이므로 포매터(NullFormatter) 절대 설정하지 말 것
        # 패널 타이틀 (cluster 옵션 반영)
        title_str = cluster_display_material(mat) if use_cluster else display_material(mat)
        ax.set_title(title_str, fontsize=title_font, pad=max(0.5, float(title_pad) * 0.4))
        ax.tick_params(axis="both", labelsize=tick_font)

        # 우측 보조축은 옵션이 none이 아니면만
        if right_axis in {"last", "each"}:
            draw_right = (right_axis == "each") or (right_axis == "last" and ci == C - 1)
            if draw_right:
                axr = ax.twinx()
                axr.plot(xs, scfs, linewidth=1.0, alpha=0.9, color=color_right)
                axr.set_ylabel(ylabel_right, fontsize=label_font, color=color_right)
                if ymin_right is not None or ymax_right is not None:
                    lo, hi = axr.get_ylim()
                    axr.set_ylim(ymin_right if ymin_right is not None else lo,
                                 ymax_right if ymax_right is not None else hi)
                axr.tick_params(axis="y", labelsize=tick_font, colors=color_right)
    left_ax = axes[0][0]
    if yscale == "log":
        # major tick: 10^k, minor tick: 숨김
        left_ax.yaxis.set_major_locator(LogLocator(base=10.0))
        left_ax.yaxis.set_major_formatter(LogFormatterMathtext())  # → 10^{k}
        left_ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        left_ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_dir) / f"summary__{'+' .join(materials)}.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"[ok] summary saved: {out_path}")
    return out_path

# ===== SCF-detail Grid =====
def plot_scf_detail_grid(
    rows_all: List[LogSummary], materials: List[str], prec_rows: List[str],
    yscale: str, ymin: Optional[float], ymax: Optional[float], ygrid: bool,
    xlabel: str, ylabel: str, suptitle: str,
    tick_font: int, label_font: int, title_font: int, suptitle_font: int,
    panel_w: float, panel_h: float, wspace: float, hspace: float,
    margins: Tuple[float,float,float,float], sharex_grid: bool,
    out_dir: Path,
    xmin: Optional[float]=None, xmax: Optional[float]=None,
    xstep: Optional[float]=None, ystep: Optional[float]=None,
    xpad: float=0.5, ypad: float=0.4,  tickpad: float=3.0, xlabelpad: float=4.0,
    *,
    left_margin: float = 0.34,
    row_header_pad: float = 0.06,
    row_header_rot: float = 0.0,
    ytitle_x: float = 0.06,
    row_header_font: Optional[float] = None,  # NEW: 행 라벨 전용 폰트\
    show_global_xlabel: bool = False,
    use_cluster: bool = False,
    yticks: Optional[List[float]] = None,
    legend_detail: bool = False,
) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams["lines.marker"] = "o"
    mpl.rcParams["lines.markersize"] = 3.5
    import numpy as np
    from matplotlib.ticker import ScalarFormatter

    if show_global_xlabel:
        fig.text(AX_CENTER_X, B - 0.05, xlabel, ha="center", va="top", fontsize=label_font)

    grouped: Dict[Tuple[str,str], List[LogSummary]] = defaultdict(list)
    for r in rows_all:
        grouped[(r.material, r.prec)].append(r)

    row_labels: List[str] = []
    row_merge: List[Optional[int]] = []
    for p in prec_rows:
        lab, mi = parse_prec_label_for_row(p)
        row_labels.append(lab)
        row_merge.append(mi)

    R, C = len(prec_rows), len(materials)
    W, H = panel_w * C, panel_h * R + 0.5 

    fig, axes = plt.subplots(
            R, C, figsize=(W, H),
            sharex=sharex_grid, sharey=True,
            gridspec_kw={"wspace": 0, "hspace": 0},
            constrained_layout=False
    )

    L, Rm, T, B = (left_margin, 0.995, 0.75, 0.12)
    fig.subplots_adjust(left=L, right=Rm, top=T, bottom=B, wspace=0, hspace=0)

    if R == 1 and C == 1: axes = [[axes]]
    elif R == 1:          axes = [list(axes)]
    elif C == 1:          axes = [[ax] for ax in axes]

    max_len = 0
    if sharex_grid:
        for seqs in grouped.values():
            for r in seqs:
                max_len = max(max_len, len(r.scf_step_iters))

    def _prec_is_res(p: str) -> bool:
        return bool(re.match(r"neu_\{\s*res\s*\}$", p))

    def _collect_order_keys_all(grouped_runs: Dict[Tuple[str, str], List[LogSummary]]) -> List[int]:
        keys = set()
        for rs in grouped_runs.values():
            for rr in rs:
                if rr.res_order_counts:
                    for c in rr.res_order_counts:
                        keys.update(c.keys())
        return sorted(keys)

    def _transform_safe(vals: List[Optional[float]]) -> List[float]:
        out=[]
        for v in vals:
            if v is None:
                out.append(float("nan")); continue
            try:
                out.append(_transform([float(v)], yscale, None)[0])
            except Exception:
                out.append(float("nan"))
        return out

    global_order_keys = _collect_order_keys_all(grouped)
    legend_handles_global: Dict[str, Any] = {}

    for ri, prec in enumerate(prec_rows):
        for ci, mat in enumerate(materials):
            ax = axes[ri][ci]
            runs = grouped.get((mat, prec), [])
            if not runs:
                ax.set_axis_off(); continue

            is_res = _prec_is_res(prec)
            order_keys = global_order_keys if is_res else []
            color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
            total_color = color_cycle[0] if color_cycle else "C0"

            for rr in runs:
                iters = rr.scf_step_iters
                conv_flags = rr.scf_converged or [True] * len(iters)
                xs = list(range(len(iters)))
                ys_total = _transform([float(v) for v in iters], yscale, None)
                ax.plot(xs, ys_total, linewidth=0.9, color=total_color, marker=None)
                xs_conv = [x for x, ok in zip(xs, conv_flags) if ok]
                ys_conv = [y for y, ok in zip(ys_total, conv_flags) if ok]
                xs_fail = [x for x, ok in zip(xs, conv_flags) if not ok]
                ys_fail = [y for y, ok in zip(ys_total, conv_flags) if not ok]
                if xs_conv:
                    ax.scatter(xs_conv, ys_conv, color=total_color, s=14, zorder=3)
                if xs_fail:
                    ax.scatter(xs_fail, ys_fail, color="red", s=18, zorder=3)

                if is_res and rr.res_order_counts:
                    for idx, ok in enumerate(order_keys):
                        vals = []
                        for oc in rr.res_order_counts:
                            vals.append(oc.get(ok, 0))
                        ys = _transform_safe([float(v) for v in vals])
                        cidx = (idx + 1) % len(color_cycle) if color_cycle else idx + 1
                        clr = "purple" if ok == 10 else (color_cycle[cidx] if color_cycle else f"C{cidx}")
                        ax.plot(xs, ys, linewidth=0.8, marker="o", markersize=3.2,
                                markeredgewidth=0.8, color=clr)
                        if legend_detail:
                            key = f"order = {ok}"
                            if key not in legend_handles_global:
                                legend_handles_global[key] = plt.Line2D([0], [0], color=clr, marker="o", linewidth=0.8)
            if legend_detail:
                handles = []
                labels = []
                # total
                handles.append(plt.Line2D([0], [0], color=total_color, marker="o", linewidth=0.9))
                labels.append("total")
                for idx, ok in enumerate(order_keys):
                    cidx = (idx + 1) % len(color_cycle) if color_cycle else idx + 1
                    clr = "purple" if ok == 10 else (color_cycle[cidx] if color_cycle else f"C{cidx}")
                    handles.append(plt.Line2D([0], [0], color=clr, marker="o", linewidth=0.8))
                    labels.append(str(ok))
                leg_font = max(8, tick_font * 0.75)
                ax.legend(
                    handles, labels,
                    fontsize=leg_font, loc="upper right",
                    frameon=False, handlelength=1.8, handletextpad=0.4, labelspacing=0.2,
                    borderaxespad=0.3,
                )

            _apply_left(ax, yscale, ygrid, ymin, ymax, tick_font)
            ax.yaxis.grid(True, which="major", alpha=0.25)

            if (ymin is not None) and (ymax is not None):
                ax.set_ylim(ymin - ypad, ymax + ypad)
            if yticks is not None:
                ax.set_yticks(yticks)
            elif ystep is not None:
                y0, y1 = (ymin if ymin is not None else ax.get_ybound()[0],
                          ymax if ymax is not None else ax.get_ybound()[1])
                yticks = np.arange(y0, y1 + 0.5 * ystep, ystep)
                ax.set_yticks(yticks)

            if (xmin is not None) and (xmax is not None):
                ax.set_xlim(xmin - xpad, xmax + xpad)
            elif sharex_grid and max_len > 0:
                ax.set_xlim(0, max_len - 1)

            if xstep is not None:
                x0 = xmin if xmin is not None else ax.get_xbound()[0]
                x1 = xmax if xmax is not None else ax.get_xbound()[1]
                xticks = np.arange(x0 if xmin is not None else 0, (xmax if xmax is not None else x1) + 0.5 * xstep, xstep)
                ax.set_xticks(xticks)
                if ri != R - 1: ax.set_xticklabels([])

            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))

            mi = row_merge[ri]
            if mi is not None and (ymin is None or ymin <= mi) and (ymax is None or mi <= ymax):
                ax.axhline(mi, linestyle="--", linewidth=1.0, alpha=0.6)

            ax.tick_params(direction="out", length=3, pad=tickpad, right=False, top=False)
            ax.tick_params(labelleft=(ci == 0), labelbottom=(ri == R - 1))
            if ri == 0:
                title_str = cluster_display_material(mat) if use_cluster else display_material(mat)
                ax.set_title(title_str, fontsize=title_font, pad=5)

            if ri == R - 1:
                ax.set_xlabel(xlabel, fontsize=label_font, labelpad=xlabelpad)

    # === 행 라벨 (Neumann(2), ISI 등) : figure 좌표 ===
    rh_font = row_header_font if row_header_font is not None else label_font
    for ri in range(R):
        bb = axes[ri][0].get_position()
        ymid = (bb.y0 + bb.y1) / 2.0
        fig.text(
            L - row_header_pad,
            ymid,
            row_labels[ri],
            ha="center",          # 행 텍스트를 가운데 정렬
            va="center",
            fontsize=rh_font,
            rotation=row_header_rot,
        )

    # === 각 행의 첫 번째 패널에 y-label 붙이기 ===
    ylabel_text = ylabel if yscale != "log10" else f"log10({ylabel})"
    for ri in range(R):
        ax0 = axes[ri][0]        # 해당 행의 맨 왼쪽 패널
        ax0.set_ylabel(ylabel_text, fontsize=label_font)
        # ytitle-x 를 축 좌표계에서 x 위치로 사용 (0~1, 음수면 더 왼쪽)
        ax0.yaxis.set_label_coords(ytitle_x, 0.5)

    AX_CENTER_X = (L + Rm) / 2.0
    fig.text(
        AX_CENTER_X, 0.77,      # 타이틀과 물질들 사이 간격 조절
        suptitle,
        ha="center", va="bottom", fontsize=suptitle_font,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    joined_m = "+".join(materials); joined_p = "+".join(prec_rows)
    out_path = out_dir / f"{joined_p}__{joined_m}__scf_detail_grid.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"[ok] scf_detail grid saved: {out_path}")
    return out_path

# ===== Main =====
def _parse_materials(s: Optional[str]) -> List[str]:
    if not s: return []
    return [tok for tok in re.split(r"[,\s]+", s.strip()) if tok]

def main():
    ap=argparse.ArgumentParser(description="SCF Block Davidson summary & SCF-detail plots")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--plot-dir", type=Path, default=None)
    ap.add_argument("--show-steps", action="store_true")
    ap.add_argument("--strict", action="store_true")

    ap.add_argument("--plot-material", type=str, default=None)
    ap.add_argument("--plot-materials", type=str, default=None)

    ap.add_argument("--panel-kind", choices=["summary","scf_detail"], default="summary")
    ap.add_argument("--plot-mode", choices=["neu","neu_ISI","all"], default="all")
    ap.add_argument("--x-prec", nargs="+", default=None)
    ap.add_argument("--sharex-grid", action="store_true")

    ap.add_argument("--yscale", choices=["absolute","log","log10","relative"], default="absolute")
    ap.add_argument("--ref-prec", type=str, default=None)
    ap.add_argument("--ymin", type=float, default=None)
    ap.add_argument("--ymax", type=float, default=None)
    ap.add_argument("--ymin_right", type=float, default=None)
    ap.add_argument("--ymax_right", type=float, default=None)
    ap.add_argument("--ygrid", action="store_true")
    ap.add_argument("--xmin", type=float, default=None)
    ap.add_argument("--xmax", type=float, default=None)
    ap.add_argument("--xstep", type=float, default=None)
    ap.add_argument("--ystep", type=float, default=None)
    ap.add_argument("--yticks", nargs="+", type=float, default=None)

    ap.add_argument("--xlabel", default="Preconditioner")
    ap.add_argument("--ylabel", default="Total diagonalization iter")
    ap.add_argument("--ylabel_right", default="SCF count")
    ap.add_argument("--title", default="SCF diagonalization iter")

    ap.add_argument("--tick_font", type=int, default=11)
    ap.add_argument("--label_font", type=int, default=13)
    ap.add_argument("--title_font", type=int, default=13)
    ap.add_argument("--suptitle_font", type=int, default=16)
    ap.add_argument("--xrot", type=float, default=0.0)

    ap.add_argument("--panel-w", type=float, default=3.0)
    ap.add_argument("--panel-h", type=float, default=3.0)
    ap.add_argument("--wspace", type=float, default=0.0)
    ap.add_argument("--hspace", type=float, default=0.0)

    ap.add_argument("--xpad", type=float, default=0.5, help="x-limit padding when xmin/xmax are set")
    ap.add_argument("--ypad", type=float, default=0.4, help="y-limit padding when ymin/ymax are set")
    ap.add_argument("--tickpad", type=float, default=3.0)
    ap.add_argument("--xlabelpad", type=float, default=4.0)

    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--legend-detail", action="store_true")
    ap.add_argument("--ref-alpha", type=float, default=0.7)
    ap.add_argument("--ref-lw", type=float, default=1.2)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--neu_order_only", action="store_true")
    ap.add_argument("--color-left", default="C0")
    ap.add_argument("--color-right", default="C1")
    ap.add_argument("--right-axis", choices=["last","each","none"], default="none")
    ap.add_argument("--title-pad", type=float, default=3.0)

    # 행 라벨/여백 제어
    ap.add_argument("--left-margin", type=float, default=0.34)
    ap.add_argument("--row-header-pad", type=float, default=0.12)
    ap.add_argument("--row-header-rot", type=float, default=0.0)
    ap.add_argument("--row-header-font", type=float, default=None)  # NEW
    ap.add_argument("--ytitle-x", type=float, default=-0.2)
    ap.add_argument("--show-global-xlabel", action="store_true")
    ap.add_argument(
        "--cluster",
        action="store_true",
        help="물 클러스터 / C60_n 등의 material 을 클러스터 표기법으로 (H2O)_n, C60 dimer 등으로 표시합니다.",
    )
    args=ap.parse_args()
    plot_dir = args.plot_dir if args.plot_dir else args.out.parent

    logs=find_scf_logs(args.root)
    rows: List[LogSummary]=[]
    for lp in logs:
        try:
            r=parse_single_log(lp, debug=args.debug)
            if r: rows.append(r)
        except Exception as e:
            print(f"[error] {lp}: {e}")
            if args.strict: raise
    rows.sort(key=lambda r:(r.material,_prec_sort_key(r.prec)))
    write_csv(rows, args.out, include_steps=args.show_steps)
    print(f"[ok] wrote CSV: {args.out} ({len(rows)} rows)")
    rows_plot = filter_rows_max_supercell(rows)
    materials = _parse_materials(args.plot_materials) if args.plot_materials else ([args.plot_material] if args.plot_material else [])
    if not materials: print("[warn] no materials specified; nothing to plot"); return

    # [ADD] 입력 표기를 데이터 키로 정규화 (예: C_{60}_dimer → C60_dimer, MAPbI_{3} → MAPbI3)
    materials = [normalize_material_for_lookup(m) for m in materials]
    if args.panel_kind=="summary":
        plot_panels_horizontal(
            rows_plot, materials, args.plot_mode, plot_dir,
            args.yscale, args.ref_prec,
            args.xlabel, args.ylabel, args.title,
            args.tick_font, args.label_font, args.title_font, args.suptitle_font,
            args.xrot, args.panel_w, args.panel_h,
            args.legend, args.ref_alpha, args.ref_lw,
            args.ymin, args.ymax, args.ygrid,
            args.neu_order_only, (0,0,0,0),
            args.x_prec, args.ylabel_right,
            args.ymin_right, args.ymax_right,
            args.color_left, args.color_right,
            args.right_axis, args.wspace, args.hspace,
            args.title_pad,
            use_cluster=args.cluster,
        )
    else:
        if args.x_prec: prec_rows=args.x_prec
        else:
            prec_set=set(r.prec for r in rows if r.material==materials[0])
            for m in materials[1:]:
                prec_set &= set(r.prec for r in rows if r.material==m)
            prec_rows=sorted(list(prec_set), key=_prec_sort_key)
        plot_scf_detail_grid(
            rows_plot, materials, prec_rows,
            yscale=args.yscale, ymin=args.ymin, ymax=args.ymax, ygrid=args.ygrid,
            xlabel="SCF iteration", ylabel="Per Diag Iter", suptitle=args.title,
            tick_font=args.tick_font, label_font=args.label_font, title_font=args.title_font, suptitle_font=args.suptitle_font,
            panel_w=args.panel_w, panel_h=args.panel_h, wspace=args.wspace, hspace=args.hspace,
            margins=(0,0,0,0), sharex_grid=args.sharex_grid, out_dir=plot_dir,
            xmin=args.xmin, xmax=args.xmax, xstep=args.xstep, ystep=args.ystep,
            xpad=args.xpad, ypad=args.ypad, tickpad=args.tickpad, xlabelpad=args.xlabelpad,
            left_margin=args.left_margin, row_header_pad=args.row_header_pad,
            row_header_rot=args.row_header_rot, ytitle_x=args.ytitle_x,
            row_header_font=args.row_header_font, show_global_xlabel=args.show_global_xlabel,
            use_cluster=args.cluster, yticks=args.yticks, legend_detail=args.legend_detail,
        )

if __name__ == "__main__":
    main()
