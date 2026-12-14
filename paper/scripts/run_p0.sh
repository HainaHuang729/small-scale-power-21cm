#!/usr/bin/env bash
# Run from the repository root on a compute node with one allocated GPU.
set -euo pipefail
out=${1:?Provide an empty output directory}
device=${2:-cuda}
mkdir -p "$out"
if [[ -n "$(ls -A "$out")" ]]; then
    echo "Choose an empty directory to preserve previous draws." >&2
    exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scripts=paper/scripts
smc() {
    python "$scripts/resample.py" --device "$device" --out "$out/$1" --seed "$2" --n "$3" --sweeps "$4" "${@:5}"
}
replicas() {
    python "$scripts/stationary.py" --device "$device" --out "$out/$1" --seed "$2" \
        --starts "$out/${3}1" "$out/${3}2" "${@:4}"
}
arm() {
    python "$scripts/bt3_bridge.py" --device "$device" --out "$out/$1" --seed "$2" --upper "$3" "${@:4}"
}
PRD_OUTPUT="$out" python "$scripts/p0_controls.py"
smc m1 6121211 1024 24
smc m2 6121222 2048 40
replicas pt 6121300 m --keys D0 D1_pl_1 D1_bt10_0 D1_pl_0 D1_bt10_1 D1_bt3_0 D1_bt3_1
long=(--walkers 5 --warm 4800 --thin 10)
replicas ptlong 6121500 m "${long[@]}" --steps 60000 --keys D1_pl_1 D1_bt10_0 D1_pl_0 D1_bt10_1
replicas ptlong 6121500 m "${long[@]}" --steps 72000 --keys D1_bt3_0
replicas ptlong 6121500 m "${long[@]}" --steps 84000 --keys D1_bt3_1
python "$scripts/p0_release.py" "$out" matched --out "$out/p0_matched.json"
python "$scripts/p0_sensitivity.py" "$out" --device "$device" --out "$out/p0_sensitivity.json"

horizon=(rt_5_0p5 bt_20_3p0)
smc h1 6121401 1024 24 --keys "${horizon[@]}" bt3
smc h2 6121402 1024 24 --keys "${horizon[@]}" bt3
replicas ptlong 6121600 h "${long[@]}" --steps 72000 --keys "${horizon[@]}"
# The training chain supplies proposal parameters only. Recompute all scores.
replicas exchange 6122200 h "${long[@]}" --steps 36000 --keys "${horizon[@]}" --refresh "$out/ptlong"
replicas exchange_v4 6122300 h "${long[@]}" --steps 36000 --keys "${horizon[@]}" --refresh "$out/ptlong" --width 0
python "$scripts/p0_release.py" "$out" horizons --out "$out/p0_horizons.json"

arm brfull 6121800 4
arm brmid 6121820 2
arm dense_tail 6122100 .968 --dense --steps 48000
arm oldfull 6122120 4 --width 0
arm oldmid 6122130 2 --width 0
arm oldtail 6122110 .968 --dense --steps 48000 --width 0
python "$scripts/tail_results.py" "$out" --tail dense_tail --out "$out/p0_tail_projected.json"
python "$scripts/tail_results.py" "$out" --prefix old --out "$out/p0_tail_v4.json"
python "$scripts/paired_tail.py" "$out" --device "$device" --out "$out/p0_paired_tail.json"
