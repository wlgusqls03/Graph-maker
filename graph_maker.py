#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Graph-maker 통합 런처
- 기존 repeat_* / plot_convg_history.py 실행을 한 곳에서 관리.
- subcommand 로 각 스크립트에 인자를 그대로 포워딩하거나, config/bundle 로 한 번에 여러 그래프 생성.
- cluster 표기(--cluster) 역시 해당 스크립트에 그대로 전달된다.

빠른 사용 예시
  1) 지원 목록 확인:       python graph_maker.py list
  2) 단일 실행(패널):      python graph_maker.py panel -- --root result_test/history --out_dir result_test/panel --mode residual --combine_materials --materials water_cluster_128 C60_4
  3) 단일 실행(시간/iter): python graph_maker.py relative -- --root result_test --phase fixed --materials water_cluster_128 --plot time --out result_test/neu_only_plot --cluster
  4) 설정 파일 일괄 실행:  python graph_maker.py config -c my_tasks.json
  5) material 번들 실행:   python graph_maker.py bundle --materials water_cluster_128 C60_4 --out-base result_test/auto_bundle --cluster
    모든 코드를 실행한다.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

# repo 최상단 기준으로 대상 스크립트 경로를 보관한다.
BASE_DIR = Path(__file__).resolve().parent


@dataclass
class ScriptTarget:
    name: str
    filename: str
    description: str

    @property
    def path(self) -> Path:
        return BASE_DIR / self.filename

    def build_cmd(self, forwarded_args: Sequence[str]) -> List[str]:
        """원본 스크립트 실행 커맨드를 만든다."""
        return [sys.executable, str(self.path), *forwarded_args]


# 실행 가능한 작업 목록을 정의한다.
SCRIPT_TARGETS: Dict[str, ScriptTarget] = {
    "panel": ScriptTarget(
        "panel",
        "repeat_plot_convg_panel.py",
        "Residual/Eigenvalue panel grid (repeat_plot_convg_panel.py)",
    ),
    "relative": ScriptTarget(
        "relative",
        "repeat_relative_time_iter_plot.py",
        "시간/반복/퍼이터 그래프 (repeat_relative_time_iter_plot.py)",
    ),
    "scf_diag": ScriptTarget(
        "scf_diag",
        "repeat_scf_diag_plot.py",
        "SCF 대각화 반복/합계 그래프 (repeat_scf_diag_plot.py)",
    ),
    "scf_tol": ScriptTarget(
        "scf_tol",
        "repeat_scf_tolerence.py",
        "SCF tolerance 추이 그래프 (repeat_scf_tolerence.py)",
    ),
    "history": ScriptTarget(
        "history",
        "plot_convg_history.py",
        "단일 history.pt residual/eig 그래프 (plot_convg_history.py)",
    ),
}

# ---- bundle 기본 세팅 (필요 시 여기서 하드코딩 값만 고치면 된다) ----
DEFAULT_ROOT_HISTORY = BASE_DIR / "result_test" / "history"
DEFAULT_ROOT_LOGS = BASE_DIR / "result_test" / "logs"
DEFAULT_ROOT_SUMMARY = BASE_DIR / "result_test"
DEFAULT_OUT_BASE = BASE_DIR / "result_test" / "auto_bundle"

# 공통으로 사용할 선택 라벨(필요하면 여기만 수정)
ORDER_LABELS = ["neu_{2}", "neu_{6}", "neu_{res}", "ISI_{0,5}"]

# 공통 스타일/스케일 등은 아래 딕셔너리에서 직접 수정 가능
BUNDLE_PANEL_SETTINGS = dict(
    phase="fixed",  # 사용할 phase 이름. 값 변경 시 해당 phase 설정이 적용됨.
    label_dir="median",  # 레이블을 찾을 디렉터리 명. 변경 시 다른 통계(예: average) 폴더로 이동.
    num_eig=None,  # eigenvalue 개수 제한. 값↑ -> 더 많은 eigenvalue, None 은 제한 없음.
    layout="v",  # v(세로) / h(가로) 패널 배치. v→세로 확장, h→가로 확장.
    share="both",  # 축 공유 옵션(none/x/y/both). 공유 폭↑ → 축 간격 줄어듦.
    xmax=35.0,  # x축 최대. 값↑ -> 더 긴 구간 표시, ↓ -> 앞부분만 확대.
    xtick=5.0,  # x축 눈금 간격. 값↑ -> 눈금 줄어듦, ↓ -> 눈금 촘촘.
    ymin=1e-12,  # y축 최소. 값↓ -> 더 작은 residual/eig 표시, ↑ -> 하단 잘림.
    ymax=1e2,  # y축 최대. 값↑ -> 큰 값까지 표시, ↓ -> 상단 잘림.
    panel_w=4.4,  # 개별 패널 너비. 값↑ -> 가로로 넓어짐, ↓ -> 좁아짐.
    panel_h=3.6,  # 개별 패널 높이. 값↑ -> 세로로 길어짐, ↓ -> 낮아짐.
    font=18,  # 기본 폰트 크기. 값↑ -> 전체 텍스트 커짐.
    font_row_header=20,  # 행 헤더 폰트 크기. 값↑ -> 헤더만 더 크게.
    ylabel_x=-0.22,  # y라벨 x 위치. 값↑(0에 근접) -> 라벨이 그래프 쪽으로 이동, ↓ -> 더 왼쪽.
    ylabel_pad=12.0,  # y라벨과 축 사이 여백. 값↑ -> 라벨이 멀어짐.
    combine_materials=True,  # 여러 material을 한 패널에 합치는지 여부. False 시 분리.
    tight_rows=True,  # 행 간 여백 최소화. False 시 행 사이가 넓어짐.
    tight_cols=True,  # 열 간 여백 최소화. False 시 열 사이가 넓어짐.
    connect_panels=True,  # 패널 간 연결선 표시. False 시 패널 간 분리감.
    connect_cols=True,  # 열 단위 연결선 표시. False 시 열 구분선 제거.
    row_headers=True,  # 행 헤더 표시 여부. False 시 헤더 비표시.
    select_label=ORDER_LABELS,  # 사용할 order 라벨 목록. 변경 시 표시되는 order가 바뀜.
    title_pad=0.1,  # 패널 제목과 그래프 사이 여백. 값↑ -> 제목이 위로 올라감.
    row_header_pad=0.12,  # 행 헤더와 그래프 사이 여백. 값↑ -> 헤더가 왼쪽으로 멀어짐.
    row_header_rot=0.0,  # 행 헤더 회전 각도. 값↑ -> 더 기울어짐.
)

BUNDLE_RELATIVE_SETTINGS = dict(
    phase="fixed",  # 사용할 phase. 다른 phase를 쓰면 해당 데이터 범위/라벨로 변경.
    precs=["neu"],  # x축에 포함할 preconditioner prefix. 값에 ISI 추가 시 ISI도 x축에 노출.
    reference="ISI_{0,5}",  # 기준선으로 쓸 ref 이름. 다른 값 입력 시 기준선 대상 변경.
    scale="log",  # y스케일(log/linear). log→변화량 비교 용이, linear→절대값 강조.
    log_minor=True,  # 로그 스케일 보조 눈금 표시. False 시 눈금 단순화.
    neu_order_only=True,  # neu_* 만 순서대로 정렬. False 시 다른 prec도 섞여 표시.
    line=True,  # 선 그래프 표시 여부. False 시 선 그래프 미표시.
    line_layout="split",  # 선 그래프 배치(split/stack 등). split↑ -> 자료가 패널별 분리.
    bar_layout="split",  # 막대 그래프 배치. split→자료 분리, stack→겹쳐 비교.
    line_show_precond=True,  # (기본) 선 그래프에서 preconditioner별 분리 표시. False 시 단순 선. (phase/plot에 따라 아래서 강제 조정)
    figw=15,  # 전체 그림 너비. 값↑ -> 가로 공간 넓어짐.
    figh=9,  # 전체 그림 높이. 값↑ -> 세로 공간 넓어짐.
    tick_size=16,  # 눈금 폰트 크기. 값↑ -> 눈금이 크게 표시.
    xtick_rot=0,  # x축 눈금 회전 각. 값↑ -> 글자가 더 기울어짐.
    title_size=22,  # 전체 타이틀 폰트 크기. 값↑ -> 제목 강조.
    panel_title_size=18,  # 패널 제목 폰트 크기. 값↑ -> 각 패널 제목 강조.
    xlabel="order",  # x축 라벨 텍스트.
    ylabel_time="Time (s)",  # 시간 그래프 y라벨 텍스트.
    ylabel_iter="Iter count",  # 반복 횟수 그래프 y라벨 텍스트.
    ylabel="Time / Iter",  # periter 그래프 y라벨 텍스트.
)
# phase별 y축 범위: time/iter/periter
RELATIVE_PHASE_PLOTS = {"fixed": ("time", "iter", "periter"), "scf": ("time", "iter")}
RELATIVE_PHASE_PLOT_LIST = [
    ("fixed", "time"),
    ("fixed", "iter"),
    ("fixed", "periter"),
    ("scf", "time"),
    ("scf", "iter"),
]
# y축 범위/스케일/라벨 오버라이드
RELATIVE_Y_RANGE = {
    "fixed": dict(time=(1.0, 500.0), iter=(0.0, 200.0), periter=(0.01, 10.0)),
    "scf": dict(time=(1.0, 500.0), iter=(0.0, 100.0)),
}
RELATIVE_LABELS = {
    ("fixed", "time"): {"ylabel_time": "Diagonalization Time (s)"},
    ("fixed", "iter"): {"ylabel_iter": "Diagonalization Iter"},
    ("fixed", "periter"): {"ylabel": "Time per iter (s)"},
    ("scf", "time"): {"ylabel_time": "SCF Time (s)"},
    ("scf", "iter"): {"ylabel_iter": "SCF Iter"},
}
RELATIVE_SCALE = {
    ("fixed", "time"): "log",
    ("fixed", "iter"): "absolute",
    ("fixed", "periter"): "log",
    ("scf", "time"): "log",
    ("scf", "iter"): "absolute",
}
# precond line 표시 여부: diagonalization time만 True, 나머지는 False
RELATIVE_SHOW_PRECOND = {
    ("fixed", "time"): True,
}

BUNDLE_SCF_DIAG_SUMMARY_SETTINGS = dict(
    panel_kind="summary",  # summary 모드 선택. 다른 값(scg_detail 등) 사용 시 출력 형태 변경.
    plot_mode="neu",  # neu/isi 등 어떤 prec을 기준으로 요약할지. 변경 시 대상 데이터 바뀜.
    yscale="log",  # y축 스케일. log→비율 비교, linear→절대값 비교.
    ygrid=True,  # y축 격자선 표시. False 시 그리드 제거.
    ymin=10.0,  # y축 최소. 값↓ -> 더 작은 iter 수 표시, ↑ -> 하단 잘림.
    ymax=1000.0,  # y축 최대. 값↑ -> 큰 iter까지 표시, ↓ -> 상단 잘림.
    xlabel="order",  # x축 라벨 텍스트.
    ylabel="SCF diagonalization iter",  # y축 라벨 텍스트.
    tick_font=13,  # 눈금 폰트 크기. 값↑ -> 눈금 강조.
    label_font=17,  # 라벨 폰트 크기. 값↑ -> 라벨 강조.
    title_font=17,  # 패널 제목 폰트 크기. 값↑ -> 제목 강조.
    suptitle_font=20,  # 전체 제목 폰트 크기. 값↑ -> 상단 제목 강조.
    panel_w=3.8,  # 패널 너비. 값↑ -> 가로로 넓어짐.
    panel_h=3.2,  # 패널 높이. 값↑ -> 세로로 길어짐.
    wspace=0.12,  # 패널 사이 가로 여백. 값↑ -> 열 간격 넓어짐.
    hspace=0.02,  # 패널 사이 세로 여백. 값↑ -> 행 간격 넓어짐.
    neu_order_only=True,  # neu order만 x축에 사용. False 시 다른 prec 혼합.
    ref_prec="ISI_{0,5}",  # 기준선으로 사용할 prec. 변경 시 비교 기준 변경.
    x_prec=None,  # 기본: 모든 공통 order 사용 (CLI로 지정 시 override)
    title="SCF diagonalization iter",  # 전체 제목 텍스트.
)

BUNDLE_SCF_DIAG_DETAIL_SETTINGS = dict(
    panel_kind="scf_detail",  # 세부 SCF iteration 플롯 모드.
    yscale="absolute",  # y축 스케일 절대값. log 등으로 바꾸면 로그 축 사용.
    ygrid=True,  # y축 격자 표시. False 시 제거.
    ymin=-1.0,  # y축 최소. 0 이하를 포함시켜 order=0도 보이게.
    ymax=11.0,  # y축 최대. 값↑ -> 더 큰 값 포함, ↓ -> 상단 잘림.
    yticks=[0, 5, 10],  # y축 눈금 목록
    xmin=0,  # x축 최소(iter 시작). 값↑ -> 앞부분 자름.
    xmax=35,  # x축 최대(iter 끝). 값↑ -> 더 긴 구간, ↓ -> 앞부분 확대.
    xstep=10,  # x축 눈금 간격. 값↑ -> 눈금 간격 넓어짐.
    xlabel="SCF iteration",  # x축 라벨 텍스트.
    tick_font=16,  # 눈금 폰트 크기. 값↑ -> 눈금 강조.
    label_font=17,  # 라벨 폰트 크기.
    title_font=17,  # 패널 제목 폰트 크기.
    suptitle_font=20,  # 전체 제목 폰트 크기.
    panel_w=4.0,  # 패널 너비. 값↑ -> 가로로 넓어짐.
    panel_h=3.6,  # 패널 높이. 값↑ -> 세로로 길어짐.
    wspace=0.12,  # 열 간 여백. 값↑ -> 패널 사이 가로 공간 넓어짐.
    hspace=0.07,  # 행 간 여백. 값↑ -> 세로 공간 넓어짐.
    left_margin=0.50,  # 왼쪽 여백. 값↑ -> 전체 그림이 오른쪽으로 이동.
    row_header_pad=0.09,  # 행 헤더와 그래프 사이 여백. 값↑ -> 헤더가 왼쪽으로 멀어짐.
    ytitle_x=-0.12,  # y라벨 x위치. 값↑ -> 그래프 쪽으로 이동.
    x_prec=ORDER_LABELS,  # x축 order 순서 정의. (CLI로 덮어쓸 수 있음)
    title="Per SCF iteration diagonalization",  # 전체 제목 텍스트.
    legend_detail=False,  # SCF detail 범례 표시 여부 (CLI/옵션으로 변경 가능)
)

BUNDLE_TOL_SETTINGS = dict(
    yscale="log10",  # y축 로그10 스케일. linear로 변경 시 선형 축.
    xmin=0,  # x축 최소(iter 시작). 값↑ -> 앞부분 자름.
    xmax=37,  # x축 최대(iter 끝). 값↑ -> 더 긴 구간, ↓ -> 앞부분 확대.
    xstep=10,  # x축 눈금 간격. 값↑ -> 눈금 간격 넓어짐.
    panel_w=3.8,  # 패널 너비. 값↑ -> 가로로 넓어짐.
    panel_h=3.4,  # 패널 높이. 값↑ -> 세로로 길어짐.
    row_header_font=16,  # 행 헤더 폰트 크기. 값↑ -> 헤더 강조.
    row_header_pad=0.12,  # 행 헤더와 그래프 사이 여백. 값↑ -> 헤더가 왼쪽으로 멀어짐.
    left_margin=0.5,  # 왼쪽 여백. 값↑ -> 그림 전체가 오른쪽으로 이동.
    x_prec=ORDER_LABELS,  # x축 order 순서 정의. (CLI로 덮어쓸 수 있음)
    row_header_rot=0.0,  # 행 헤더 회전 각도. 값↑ -> 더 기울어짐.
)

def normalize_arg_list(raw: Sequence[str] | str) -> List[str]:
    """문자열/리스트로 들어온 인자를 쉘 규칙으로 쪼개어 리스트로 통일한다."""
    if isinstance(raw, str):
        return shlex.split(raw)
    return list(raw)


def run_command(cmd: List[str], *, dry_run: bool) -> int:
    """실행 커맨드를 표시하고 옵션에 따라 실제로 실행한다."""
    quoted = " ".join(shlex.quote(c) for c in cmd)
    print(f"[run] {quoted}")
    if dry_run:
        return 0
    completed = subprocess.run(cmd, cwd=BASE_DIR)
    return completed.returncode


def run_single(target_key: str, forwarded: Sequence[str], *, dry_run: bool = False) -> int:
    """단일 subcommand 실행."""
    target = SCRIPT_TARGETS[target_key]
    if not target.path.exists():
        raise FileNotFoundError(f"스크립트가 없습니다: {target.path}")
    cmd = target.build_cmd(forwarded)
    return run_command(cmd, dry_run=dry_run)


def run_from_config(config_path: Path, *, stop_on_error: bool, dry_run: bool) -> int:
    """config JSON 파일을 읽어 여러 작업을 순차 실행한다."""
    data: Dict[str, Any] = json.loads(config_path.read_text())
    tasks = data.get("tasks") or []
    if not isinstance(tasks, list):
        raise ValueError("config 형식이 잘못되었습니다: tasks 항목이 리스트가 아닙니다.")

    for idx, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            raise ValueError(f"task #{idx} 형식 오류: dict 가 필요합니다.")
        ttype = task.get("type")
        if ttype not in SCRIPT_TARGETS:
            raise ValueError(f"task #{idx} type이 잘못되었습니다: {ttype}")
        args_raw = task.get("args", [])
        forwarded = normalize_arg_list(args_raw)
        print(f"[task {idx}/{len(tasks)}] {ttype} args={forwarded}")
        code = run_single(ttype, forwarded, dry_run=dry_run)
        if code != 0 and stop_on_error:
            print(f"[error] task {idx} 실패 (code={code}), 이후 작업 중단")
            return code
    return 0


def _ensure_out_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix:  # 파일 경로라면 상위 폴더만 생성
        return
    p.mkdir(parents=True, exist_ok=True)


def _join_materials(materials: Iterable[str]) -> str:
    return " ".join(materials)


def _next_out_base(prefix: str = "graph_test") -> Path:
    """
    graph_test_01, graph_test_02 ... 처럼 자동 증가 이름을 선택.
    """
    i = 1
    while True:
        candidate = BASE_DIR / f"{prefix}_{i:02d}"
        if not candidate.exists():
            return candidate
        i += 1


def build_bundle_tasks(
    materials: Sequence[str],
    *,
    root_history: Path,
    root_logs: Path,
    root_summary: Path,
    out_base: Path,
    use_cluster: bool,
    do_relative: bool = True,
    do_panel: bool = True,
    do_scf: bool = True,
    do_tol: bool = True,
    orders_panel: Optional[Sequence[str]] = None,
    orders_scf_detail: Optional[Sequence[str]] = None,
    orders_scf_summary: Optional[Sequence[str]] = None,
    orders_tol: Optional[Sequence[str]] = None,
    legend_detail: bool = False,
    detail_tick_font: Optional[float] = None,
    detail_label_font: Optional[float] = None,
    detail_title_font: Optional[float] = None,
    detail_suptitle_font: Optional[float] = None,
    detail_ytitle_x: Optional[float] = None,
) -> List[List[str]]:
    """
    주어진 materials 에 대해 time/iter/periter, residual/eig panel,
    SCF diagonalization summary/detail, tolerance 를 한 번에 그리는 커맨드 목록을 만든다.
    하드코딩된 기본값은 상단 BUNDLE_* 딕셔너리에서 수정 가능.
    """
    cmds: List[List[str]] = []
    mats_joined = list(materials)
    mats_for_cli = _join_materials(mats_joined)
    cluster_flag_rel = ["--cluster"] if use_cluster else []
    cluster_flag_panel = ["--cluster"] if use_cluster else []
    cluster_flag_diag = ["--cluster"] if use_cluster else []
    cluster_flag_tol = ["--cluster"] if use_cluster else []
    scf_diag_key_map = {
        "panel_kind": "panel-kind",
        "plot_mode": "plot-mode",
        "x_prec": "x-prec",
        "sharex_grid": "sharex-grid",
        "ref_prec": "ref-prec",
        "right_axis": "right-axis",
        "left_margin": "left-margin",
        "row_header_pad": "row-header-pad",
        "row_header_rot": "row-header-rot",
        "row_header_font": "row-header-font",
        "ytitle_x": "ytitle-x",
        "show_global_xlabel": "show-global-xlabel",
        "panel_w": "panel-w",
        "panel_h": "panel-h",
        "title_pad": "title-pad",
        "ref_alpha": "ref-alpha",
        "ref_lw": "ref-lw",
        "color_left": "color-left",
        "color_right": "color-right",
        "legend_detail": "legend-detail",
    }

    # 1) 시간 / iter / periter 그래프
    if do_relative:
        for phase, plot_kind in RELATIVE_PHASE_PLOT_LIST:
            out_dir = out_base / "relative" / plot_kind
            _ensure_out_dir(out_dir)
            args = [
                "--root",
                str(root_summary),
                    "--phase",
                    phase,
                    "--materials",
                    *mats_joined,
                    "--plot",
                    plot_kind,
                    "--out",
                str(out_dir),
            ]
            for key, val in BUNDLE_RELATIVE_SETTINGS.items():
                if key in {"phase", "line_show_precond"}:
                    continue
                cli_key = "--" + key
                if isinstance(val, bool):
                    if val:
                        args.append(cli_key)
                elif isinstance(val, (list, tuple)):
                    args.append(cli_key)
                    args.extend(str(v) for v in val)
                else:
                    args.extend([cli_key, str(val)])
            # phase/plot_kind 별 라벨 오버라이드
            lbl_override = RELATIVE_LABELS.get((phase, plot_kind), {})
            for lk, lv in lbl_override.items():
                args.extend(["--" + lk, lv])
            # phase/plot_kind 별 scale 오버라이드
            sc_override = RELATIVE_SCALE.get((phase, plot_kind))
            if sc_override:
                args.extend(["--scale", sc_override])
            # precond line 표시 여부(phase,plot 별)
            if RELATIVE_SHOW_PRECOND.get((phase, plot_kind), False):
                args.append("--line_show_precond")
            # y축 범위 개별 적용
            ranges = RELATIVE_Y_RANGE.get(phase, {})
            if plot_kind in ranges:
                ymin, ymax = ranges[plot_kind]
                args.extend(["--ymin", str(ymin), "--ymax", str(ymax)])
            cmd = SCRIPT_TARGETS["relative"].build_cmd([*args, *cluster_flag_rel])
            cmds.append(cmd)

    # 2) residual / eig panel
    if do_panel:
        for mode in ("residual", "eig"):
            out_dir = out_base / "panel" / mode
            _ensure_out_dir(out_dir)
            args = [
                "--root",
                str(root_history),
                "--root_logs",
                str(root_logs),
                "--out_dir",
                str(out_dir),
                "--mode",
                mode,
                "--materials",
                *mats_joined,
            ]
            for key, val in BUNDLE_PANEL_SETTINGS.items():
                cli_key = "--" + key
                if isinstance(val, bool):
                    if val:
                        args.append(cli_key)
                elif isinstance(val, (list, tuple)):
                    args.append(cli_key)
                    args.extend(str(v) for v in val)
                elif val is not None:
                    args.extend([cli_key, str(val)])
            cmd = SCRIPT_TARGETS["panel"].build_cmd([*args, *cluster_flag_panel])
            cmds.append(cmd)

    # 3) SCF diagonalization summary
    if do_scf:
        diag_out_csv = out_base / "scf_diag" / "summary.csv"
        _ensure_out_dir(diag_out_csv)
        args_summary = [
            "--root",
            str(root_logs),
            "--out",
            str(diag_out_csv),
            "--plot-materials",
            mats_for_cli,
        ]
        summary_settings = dict(BUNDLE_SCF_DIAG_SUMMARY_SETTINGS)
        if orders_scf_summary is not None:
            # 'all' → x_prec None (공통 교집합 자동)
            if len(orders_scf_summary) == 1 and str(orders_scf_summary[0]).lower() == "all":
                summary_settings["x_prec"] = None
            else:
                summary_settings["x_prec"] = list(orders_scf_summary)
        for key, val in summary_settings.items():
            cli_key = "--" + scf_diag_key_map.get(key, key)
            if isinstance(val, bool):
                if val:
                    args_summary.append(cli_key)
            elif isinstance(val, (list, tuple)):
                args_summary.append(cli_key)
                args_summary.extend(str(v) for v in val)
            elif val is not None:
                args_summary.extend([cli_key, str(val)])
        cmd = SCRIPT_TARGETS["scf_diag"].build_cmd([*args_summary, *cluster_flag_diag])
        cmds.append(cmd)

    # 4) SCF diagonalization detail(per iter)
    if do_scf:
        detail_out_csv = out_base / "scf_diag" / "detail.csv"
        plot_dir = out_base / "scf_diag" / "detail"
        _ensure_out_dir(detail_out_csv)
        _ensure_out_dir(plot_dir)
        args_detail = [
            "--root",
            str(root_logs),
            "--out",
            str(detail_out_csv),
            "--plot-dir",
            str(plot_dir),
            "--plot-materials",
            mats_for_cli,
        ]
        detail_settings = dict(BUNDLE_SCF_DIAG_DETAIL_SETTINGS)
        if legend_detail:
            detail_settings["legend_detail"] = True
        if orders_scf_detail is not None:
            detail_settings["x_prec"] = list(orders_scf_detail)
        if detail_tick_font is not None:
            detail_settings["tick_font"] = detail_tick_font
        if detail_label_font is not None:
            detail_settings["label_font"] = detail_label_font
        if detail_title_font is not None:
            detail_settings["title_font"] = detail_title_font
        if detail_suptitle_font is not None:
            detail_settings["suptitle_font"] = detail_suptitle_font
        if detail_ytitle_x is not None:
            detail_settings["ytitle_x"] = detail_ytitle_x
        for key, val in detail_settings.items():
            cli_key = "--" + scf_diag_key_map.get(key, key)
            if isinstance(val, bool):
                if val:
                    args_detail.append(cli_key)
            elif isinstance(val, (list, tuple)):
                args_detail.append(cli_key)
                args_detail.extend(str(v) for v in val)
            elif val is not None:
                args_detail.extend([cli_key, str(val)])
        cmd = SCRIPT_TARGETS["scf_diag"].build_cmd([*args_detail, *cluster_flag_diag])
        cmds.append(cmd)

    # 5) tolerance plot (log10, 지정 order만)
    if do_tol:
        tol_out_csv = out_base / "tol_plot" / "tol_summary.csv"
        _ensure_out_dir(tol_out_csv)
        args_tol = [
            "--root",
            str(root_logs),
            "--out",
            str(tol_out_csv),
            "--plot-materials",
            mats_for_cli,
            "--ygrid",
            "--sharex-grid",
        ]
        tol_settings = dict(BUNDLE_TOL_SETTINGS)
        if orders_tol is not None:
            tol_settings["x_prec"] = list(orders_tol)
        for key, val in tol_settings.items():
            cli_key = "--" + key.replace("_", "-")
            if isinstance(val, bool):
                if val:
                    args_tol.append(cli_key)
            elif isinstance(val, (list, tuple)):
                args_tol.append(cli_key)
                args_tol.extend(str(v) for v in val)
            elif val is not None:
                args_tol.extend([cli_key, str(val)])
        cmd = SCRIPT_TARGETS["scf_tol"].build_cmd([*args_tol, *cluster_flag_tol])
        cmds.append(cmd)

    return cmds


def build_parser() -> argparse.ArgumentParser:
    """argparse 설정을 생성한다."""
    parser = argparse.ArgumentParser(
        description="Graph-maker 통합 런처 (repeat_* 스크립트 공용 실행기)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 리스트 출력 전용
    list_parser = sub.add_parser("list", help="지원되는 subcommand 목록을 출력")
    list_parser.set_defaults(func=cmd_list)

    # 각 스크립트 포워딩용 subcommand
    for key, target in SCRIPT_TARGETS.items():
        p = sub.add_parser(
            key,
            help=target.description,
            description=f"{target.description}\n"
            "원본 스크립트에 넘길 인자는 -- 뒤에 입력하거나 그냥 바로 나열하세요.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        p.add_argument(
            "script_args",
            nargs=argparse.REMAINDER,
            help="원본 스크립트로 그대로 전달할 인자 목록",
        )
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="커맨드만 출력하고 실행하지 않음",
        )
        p.set_defaults(func=cmd_forward, target_key=key)

    # config 실행용
    cfg = sub.add_parser(
        "config",
        help="JSON 설정 파일에 정의된 여러 작업을 순차 실행",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
        # noqa: E117
    cfg.add_argument(
        "-c",
        "--config",
        required=True,
        type=Path,
        help='{"tasks":[{"type":"panel","args":"--root ..."}]} 형태의 JSON 파일 경로',
    )
    cfg.add_argument(
        "--continue-on-error",
        action="store_true",
        help="실패해도 나머지 작업을 계속 실행",
    )
    cfg.add_argument(
        "--dry-run",
        action="store_true",
        help="커맨드만 출력하고 실행하지 않음",
    )
    cfg.set_defaults(func=cmd_config)

    # material 번들 실행용
    bundle = sub.add_parser(
        "bundle",
        help="--materials 로 지정한 대상에 대해 time/iter/periter + panel(res/eig) + scf_diag(summary/detail) + tolerance 를 한 번에 실행",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    bundle.add_argument("--materials", nargs="+", required=True)
    bundle.add_argument("--root-history", type=Path, default=DEFAULT_ROOT_HISTORY)
    bundle.add_argument("--root-logs", type=Path, default=DEFAULT_ROOT_LOGS)
    bundle.add_argument("--root-summary", type=Path, default=DEFAULT_ROOT_SUMMARY)
    bundle.add_argument("--out-base", type=Path, default=None, help="출력 루트 (미지정 시 자동 증가 이름 생성)")
    bundle.add_argument("--out-prefix", type=str, default="graph_test", help="--out-base 를 자동 생성할 때 사용할 접두사")
    bundle.add_argument("--auto-out", action="store_true", help="--out-base 가 없으면 graph_test_01, _02 ... 자동 생성")
    bundle.add_argument("--no-relative", dest="do_relative", action="store_false", help="time/iter/periter 그래프 생략")
    bundle.add_argument("--no-panel", dest="do_panel", action="store_false", help="residual/eig 패널 생략")
    bundle.add_argument("--no-scf", dest="do_scf", action="store_false", help="SCF diag summary/detail 생략")
    bundle.add_argument("--no-tol", dest="do_tol", action="store_false", help="tolerance 생략")
    bundle.add_argument(
        "--orders-panel",
        nargs="+",
        default=None,
        help="panel(res/eig) 에 사용할 order 목록 (미지정 시 기본 ORDER_LABELS)",
    )
    bundle.add_argument(
        "--orders-scf-detail",
        nargs="+",
        default=None,
        help="SCF detail grid에 사용할 order 목록 (미지정 시 기본 ORDER_LABELS)",
    )
    bundle.add_argument(
        "--orders-scf-summary",
        nargs="+",
        default=None,
        help="SCF summary x축 order 목록. 'all' 하나만 주면 모든 공통 order 사용",
    )
    bundle.add_argument(
        "--orders-tol",
        nargs="+",
        default=None,
        help="tolerance 플롯 order 목록 (미지정 시 기본 ORDER_LABELS)",
    )
    bundle.add_argument(
        "--legend-detail",
        action="store_true",
        help="SCF detail grid 범례 표시",
    )
    bundle.add_argument("--detail-tick-font", type=float, default=None, help="SCF detail tick 폰트 override")
    bundle.add_argument("--detail-label-font", type=float, default=None, help="SCF detail label 폰트 override")
    bundle.add_argument("--detail-title-font", type=float, default=None, help="SCF detail title 폰트 override")
    bundle.add_argument("--detail-suptitle-font", type=float, default=None, help="SCF detail suptitle 폰트 override")
    bundle.add_argument("--detail-ytitle-x", type=float, default=None, help="SCF detail ytitle_x override")
    bundle.set_defaults(do_relative=True, do_panel=True, do_scf=True, do_tol=True)
    bundle.add_argument(
        "--cluster",
        action="store_true",
        help="클러스터 표기(물, C60 등)를 panel/relative/scf_diag 에 동일하게 적용",
    )
    bundle.add_argument(
        "--dry-run",
        action="store_true",
        help="커맨드만 출력하고 실행하지 않음",
    )
    bundle.set_defaults(func=cmd_bundle)

    return parser


def cmd_list(args: argparse.Namespace) -> int:
    """지원되는 작업 목록을 출력한다."""
    print("사용 가능한 subcommand:")
    for key, target in SCRIPT_TARGETS.items():
        status = "OK" if target.path.exists() else "MISSING"
        print(f"  - {key:9s} ({status}) : {target.path}")
    return 0


def cmd_forward(args: argparse.Namespace) -> int:
    """단일 포워딩 subcommand 핸들러."""
    forwarded = args.script_args or []
    # argparse.REMAINDER 는 선행 '--' 를 포함하지 않는다.
    return run_single(args.target_key, forwarded, dry_run=args.dry_run)


def cmd_config(args: argparse.Namespace) -> int:
    """config 실행 subcommand 핸들러."""
    return run_from_config(
        args.config,
        stop_on_error=not args.continue_on_error,
        dry_run=args.dry_run,
    )


def cmd_bundle(args: argparse.Namespace) -> int:
    """materials 번들 실행 핸들러."""
    out_base = args.out_base
    if out_base is None:
        out_base = _next_out_base(args.out_prefix)
    out_base = out_base.resolve()

    cmds = build_bundle_tasks(
        args.materials,
        root_history=args.root_history,
        root_logs=args.root_logs,
        root_summary=args.root_summary,
        out_base=out_base,
        use_cluster=args.cluster,
        do_relative=args.do_relative,
        do_panel=args.do_panel,
        do_scf=args.do_scf,
        do_tol=args.do_tol,
        orders_panel=args.orders_panel,
        orders_scf_detail=args.orders_scf_detail,
        orders_scf_summary=args.orders_scf_summary,
        orders_tol=args.orders_tol,
        legend_detail=args.legend_detail,
        detail_tick_font=args.detail_tick_font,
        detail_label_font=args.detail_label_font,
        detail_title_font=args.detail_title_font,
        detail_suptitle_font=args.detail_suptitle_font,
        detail_ytitle_x=args.detail_ytitle_x,
    )
    ret = 0
    for i, cmd in enumerate(cmds, start=1):
        print(f"[bundle {i}/{len(cmds)}]")
        ret = run_command(cmd, dry_run=args.dry_run)
        if ret != 0:
            print(f"[bundle] 실패 code={ret}")
            break
    return ret


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(argv)
    return parsed.func(parsed)


if __name__ == "__main__":
    raise SystemExit(main())
