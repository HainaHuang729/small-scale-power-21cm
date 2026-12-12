#!/usr/bin/env bash
# Execute on an allocated GPU node. Only the compact phase pairs enter inference.
set -euo pipefail
p0=${1:?Path to the P0 runs}
out=${2:?New directory for ordered runs}
device=${3:-cuda}
mkdir -p "$out"
if [[ -n "$(ls -A "$out")" ]]; then
    echo "Use an empty directory to preserve previous draws." >&2
    exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pairs=paper/inputs/native_pairs.npz
fit() {
    python paper/scripts/native_inference.py "$p0" "$pairs" "$out/$1" "$2" --device "$device" "${@:3}"
}
weights() {
    python paper/scripts/noise_reweight.py "$pairs" "$out/$1" "$out/$2" "$3" --device "$device"
}
for i in 1 2 0 3 4 5; do
    fit centroids "$i"
    weights centroids weights "$i"
done
for i in 1 2; do
    fit check0 "$i" --draw 0 --seed 6122900
done
# Preserve the failed centroid and its weight estimates separately.
fit restart 5 --bank "$out/centroids" --seed 6123000 --steps 72000
weights restart reweighted 5
# Repeat the exact diagonal trials that failed numerical gates in the released pilot.
draws=(0 4 16 15 29)
for i in 1 2 3 4; do
    fit repair "$i" --draw "${draws[$i]}" --bank "$out/centroids" --seed 6123100 --steps 48000
done
for draw in 4 6 9 11 21; do
    fit "fix$draw" 5 --draw "$draw" --bank "$out/restart" --seed "$((6123200+draw))" --steps 48000
done
# All five first attempts failed mixing despite agreement on the slope sign.
for draw in 4 6 9 11 21; do
    fit "retrain$draw" 5 --draw "$draw" --bank "$out/fix$draw" --seed "$((6123300+draw))" --steps 72000
done
