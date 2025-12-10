# Graph-maker
Neumann Preconditioner 의 반복 계산 코드(repeat_test.py)를 이용하여 제작한 결과들의 그래프 형성 코드 

## 필요 라이브러리
- Python 3.x
- PyTorch (`torch`)
- NumPy (`numpy`)
- Matplotlib (`matplotlib`)
각 스크립트는 표준 라이브러리만 추가로 사용합니다. CUDA 설치 여부는 그래프 생성과 무관합니다.

## 결과 예시 폴더
- `graph_examples/`: 최신 `graph_maker.py bundle` 실행 결과 예시(전체 파이프라인 한 번에 실행). tol/scf_diag summary/detail 등이 포함됩니다.
- `results_examples/`: 이전에 생성한 예시 결과 모음(여러 재료 조합의 summary/detail/tolerance 그래프).

## 개별 스크립트 사용법
### 1) plot_convg_history.py — 단일 history.pt에서 residual/eigval 그래프
```bash
python plot_convg_history.py \
  --filepath result_test/history/phase=fixed/median/your_case/history.pt \
  --plot residual \
  --convg_tol 1e-7 \
  --title "Residual history" \
  --save result_test/panel/sample_residual.png
```
- `--plot eigval` 로 eigenvalue error 플롯, `--ref_filepath` 로 기준 eig history 지정 가능.

### 2) repeat_plot_convg_panel.py — residual/eig 패널(grid) 플롯
```bash
python repeat_plot_convg_panel.py \
  --root result_test/history \
  --out_dir result_test/panel \
  --phase fixed --label_dir median \
  --combine_materials --materials water_cluster_128 C60_4 MAPbI3 B12 \
  --select_label "ISI_{0,5}" "neu_{2}" "neu_{6}" "neu_{10}" \
  --mode eig --xmax 35 --xtick 5 --ylim 1e-12 \
  --share both --tight_rows --tight_cols --connect_panels --connect_cols \
  --row_headers --row_header_rot 0 --font 13 \
  --cluster
```
- `--mode residual` 로 residual 패널, `--cluster` 로 클러스터 표기(H2O, C60_n)를 활성화.
- 여백/폰트/축 스케일은 CLI 옵션으로 모두 조정 가능.

### 3) repeat_relative_time_iter_plot.py — 시간/iter/periter 막대/라인 플롯
```bash
# time
python repeat_relative_time_iter_plot.py \
  --root result_test --phase fixed \
  --materials water_cluster_128 C60_4 \
  --precs neu --reference "ISI_{0,5}" \
  --scale log --log_minor \
  --xlabel "order" --ylabel_time "Diagonalization time (s)" \
  --out result_test/neu_only_plot/time \
  --ymin 1 --ymax 200 --figw 12 --figh 8 \
  --line --line_layout split --neu_order_only --tick_size 15 --xtick_rot 0 \
  --cluster

# iter
python repeat_relative_time_iter_plot.py \
  --root result_test --phase fixed \
  --materials water_cluster_128 C60_4 \
  --plot iter --out result_test/neu_only_plot/iter \
  --line --line_layout split --neu_order_only --log_minor --cluster

# per-iter
python repeat_relative_time_iter_plot.py \
  --root result_test --phase fixed \
  --materials water_cluster_128 C60_4 \
  --plot periter --out result_test/neu_only_plot/periter \
  --scale log --log_minor --neu_order_only --line --cluster
```
- `--plot both` 또는 `--plot all` 로 다중 지표를 한 번에 그릴 수 있습니다.
- `--cluster` 인자를 넘기면 물/C60 계열 표기가 (H2O)_n, C60 dimer 등으로 변환됩니다.

### 4) repeat_scf_diag_plot.py — SCF 대각화 총 iter / per-iter grid
```bash
# summary (total diag iter)
python repeat_scf_diag_plot.py \
  --root result_test/logs \
  --out result_test/scf_diag_iter_test/summary.csv \
  --plot-materials "water_cluster_128 C60_4 MAPbI3 B12" \
  --panel-kind summary --plot-mode neu \
  --yscale absolute --ygrid \
  --xlabel "Preconditioner" --ylabel "Total diagonalization iter" \
  --panel-w 3.2 --panel-h 2.8 --wspace 0.0 --hspace 0.0 \
  --tick_font 13 --label_font 15 --title_font 15 --suptitle_font 20 \
  --ref-prec "ISI_{0,5}" --neu_order_only --cluster

# per-iter grid (scf_detail)
python repeat_scf_diag_plot.py \
  --root result_test/logs \
  --out result_test/scf_diag_iter_test/detail.csv \
  --plot-dir result_test/scf_diag_iter_test/detail \
  --plot-materials "water_cluster_128 C60_4 MAPbI3 B12" \
  --panel-kind scf_detail --sharex-grid --ygrid \
  --ymin 0 --ymax 11 --ystep 2 \
  --xmin 0 --xmax 32 --xstep 5 \
  --panel-w 3.5 --panel-h 3.2 --wspace 0 --hspace 0 \
  --tick_font 15 --label_font 15 --suptitle_font 20 \
  --left-margin 0.35 --row-header-pad 0.06 --cluster
```
- `--cluster` 지원으로 재료명을 클러스터 표기로 변경 가능.
- summary/detail 모드 모두 `--plot-materials` 또는 `--plot-material` 로 대상을 지정합니다.

### 5) repeat_scf_tolerence.py — SCF iteration별 diag_tol 추이
```bash
python repeat_scf_tolerence.py \
  --root result_test/logs \
  --out result_test/tol_plot/tol_summary.csv \
  --plot-materials "water_cluster_128 C60_4 MAPbI3 B12" \
  --x-prec 'neu_{2}' 'neu_{6}' 'neu_{10}' 'ISI_{0,5}' \
  --yscale log10 --sharex-grid --ygrid \
  --xmin 0 --xmax 37 --xstep 5 \
  --panel-w 3.5 --panel-h 3.2 \
  --row-header-font 15 --row-header-pad 0.06 --left-margin 0.35 \
  --cluster
```

## graph_maker.py — 통합 런처
모든 스크립트를 하나의 진입점에서 실행합니다. cluster 옵션도 그대로 전달됩니다. `graph_examples/`는 아래 번들 예시 커맨드로 생성한 최신 결과입니다.
- 지원 목록 보기: `python graph_maker.py list`
- 단일 스크립트 실행: `python graph_maker.py panel -- --root result_test/history --out_dir result_test/panel --mode residual --cluster`
  - `--` 이후 인자는 원본 스크립트에 그대로 포워딩되므로 repeat_* 의 모든 옵션(여백, pad, scale, cluster 등)을 동일하게 사용할 수 있습니다.
- JSON 일괄 실행:
```json
{
  "tasks": [
    {"type": "relative", "args": "--root result_test --phase fixed --plot time --materials water_cluster_128 --out result_test/neu_only_plot --cluster"},
    {"type": "scf_diag", "args": ["--root","result_test/logs","--out","result_test/scf_diag_iter_test/summary.csv","--plot-materials","water_cluster_128 C60_4","--panel-kind","summary","--cluster"]}
  ]
}
```
`python graph_maker.py config -c my_tasks.json`
- material 번들 실행(시간/iter/periter + residual/eig 패널 + SCF diag summary/detail + tolerance 한 번에):
```bash
python graph_maker.py bundle \
  --materials water_cluster_128 C60_4 \
  --root-history result_test/history \
  --root-logs result_test/logs \
  --root-summary result_test \
  --out-base ./graph_examples \
  --cluster
```
  - 번들에서 사용되는 x/y 스케일, 여백(wspace/hspace/left-margin), 라벨, phase 등은 `graph_maker.py` 상단의 `BUNDLE_*_SETTINGS` 딕셔너리를 직접 수정해 하드코딩할 수 있습니다.
  - `--dry-run` 으로 실행 커맨드만 확인할 수 있습니다.

## 참고
- repeat_* 스크립트는 현재 잘 동작 중이며, graph_maker는 모든 인자를 그대로 전달하므로 기존 사용법을 그대로 적용할 수 있습니다.
- 그래프 겹침/여백 조정은 각 스크립트의 pad/space 옵션(`--wspace`, `--hspace`, `--left-margin`, `--title_pad`, `--ylabel_pad` 등)과 번들 설정 딕셔너리를 통해 제어하세요.
