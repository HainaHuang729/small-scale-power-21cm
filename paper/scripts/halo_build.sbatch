#!/usr/bin/env bash
#SBATCH --job-name=ssp21-icu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:08:00
#SBATCH --output=icu-%j.log
set -euo pipefail
src=${ICU_SRC:-"$HOME/ICU"}
dest="$PWD/icu_build"
mkdir -p "$dest"
cd "$src"
sha256sum Makefile src/{config,cosmology,io,zoomin,engine_cpu,main}.cpp include/icu/*.hpp > "$dest/sources.sha256"
make cpu BUILD_DIR="$dest" FFTW_INC="${FFTW_INC:-$HOME/ps_gpu_fulltest_20261118/include}" FFTW_LIB="${FFTW_LIB:-$src/build/fftw_link}"
"$dest/icu" --help 2>&1 | grep -- --white-noise
sha256sum "$dest/icu"
