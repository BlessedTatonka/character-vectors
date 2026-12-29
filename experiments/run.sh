#!/bin/bash
# The whole study from the repository root. Needs a CUDA GPU and about 20 GB of disk. Finished parts are skipped,
# so move results/ aside first if everything has to be computed again.
set -eu
export TRANSFORMERS_VERBOSITY=error OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8
PY=${PY:-python}; X=experiments/pairs.py; Y=experiments/extra.py; Z=experiments/stack.py; ENC="LaBSE e5-small MiniLM BGE-M3 e5-base"
DEV="turkic_cyr turkic_lat romance"; TEST="finno italy indic west_slavic baltic"
$PY $X fetch
for e in $ENC; do [ -f results/vec/$e.npz ] || $PY $X encode $e; done
for g in $DEV; do $PY $X dev $g; done
[ -f results/chosen.json ] || $PY $X choose
for g in $DEV; do $PY $Z dev $g; done
[ -f results/stack/chosen.json ] || $PY $Z choose
for g in $TEST $DEV; do $PY $X run $g; done
for g in $TEST; do $PY $Z run $g; done
for e in $ENC; do [ -f results/poolvec/$e.npz ] || $PY $Y poolvec $e; done
[ -f results/items/pool.npz ] || $PY $Y pool
[ -f results/items/pool-lir.npz ] || $PY experiments/pool_lir.py
for s in dims corpus; do [ -f results/items/$s.npz ] || $PY $Y $s; done
for g in $TEST; do $PY experiments/weights.py $g; done
$PY experiments/weights.py merge
$PY experiments/example.py
for f in report summary article_numbers; do $PY experiments/$f.py; done
$PY tables.py
