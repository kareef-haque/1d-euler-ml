#!/bin/bash
# Transport scheme with attention (ARCH=attn, default) or the CNN (ARCH=trans) on strong shocks, one GPU on Rivanna:
# train, then lts_check (scores + plots). Submit from the repo root:
#     sbatch --export=ALL,QUICK=1 slurm/train_trans_strong_gpu.slurm          # FIRST: tiny run (minutes), checks the pipeline
#     sbatch slurm/train_trans_strong_gpu.slurm                               # arm suite, seeds 0 1 2
#     sbatch --export=ALL,SEEDS=0 slurm/train_trans_strong_gpu.slurm          # one seed
#     sbatch --export=ALL,ARCH=trans slurm/train_trans_strong_gpu.slurm       # the CNN; finished trainings are only scored and plotted
#     sbatch --export=ALL,ARMS="suite both" slurm/train_trans_strong_gpu.slurm
#     sbatch --export=ALL,SCHEDULE=4000:1e-3:50:4 slurm/train_trans_strong_gpu.slurm    # steps:lr:nx:nt,...
# Arms (training data):
#     suite = randomized versions of the 8 strong-suite problems
#     both  = half standard, half generic strong problems: the data of the wave attention runs, for a like-for-like comparison
# lts_check then scores each model on the test set and the 8 exact suite problems, next to HLLC-1, the classical LTS scheme
# and the models in COMPARE (files that do not exist are left out). Plot labels are <kind><position in the model list>.
# A resubmit skips runs whose lts_check.txt exists, and only scores and plots runs whose result.json exists (training done).
# An interrupted training restarts from its first step. A crashed run is logged and the next one still runs; the job exits 1 if any crashed.
# Output: OUT/cfl<C>_<arm>_s<seed>/ (log.jsonl, model_best.pt, model_final.pt, result.json, lts_check.txt,
#         strong_cfl<C>_rho.png, strong_cfl<C>_p.png), strong-<job>.out
#SBATCH -A sds_baek_energetic           # <- your allocation
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-12:00:00                    # trans took 0.44 h per seed on Rivanna; attn not measured
#SBATCH -J strong
#SBATCH -o strong-%j.out
#SBATCH -e strong-%j.err

ARCH=${ARCH:-attn}
ARMS=${ARMS:-suite}
SEEDS=${SEEDS:-"0 1 2"}
CFL=${CFL:-4}
OUT=${OUT:-runs_${ARCH}_strong}
DATA=${DATA:-generated_wave}
LTS_DATA=${LTS_DATA:-generated_lts}
COMPARE=${COMPARE:-runs_trans_strong/cfl4_suite_s0/model_final.pt runs_wave/cfl4_einfeldt_s0/model_final.pt}
SCHEDULE=${SCHEDULE:-10000:1e-3:50:4,10000:3e-4:100:8,10000:1e-4:200:16}
TRAIN_EXTRA="--schedule $SCHEDULE --batch_size 128 --eval_every 1000"
CHECK_EXTRA=""
cd "$SLURM_SUBMIT_DIR"
[ -f train_wave.py ] && [ -f euler1d/neural/pair_norm.py ] || { echo "ERROR: submit from the repo root, with euler1d/neural/pair_norm.py copied over"; exit 1; }
[[ "$ARCH" =~ ^(trans|attn)$ ]] || { echo "ERROR: ARCH $ARCH is not trans or attn"; exit 1; }
for A in $ARMS; do
    [[ "$A" =~ ^(suite|both)$ ]] || { echo "ERROR: arm $A is not suite or both"; exit 1; }
done
if [ "${QUICK:-0}" = "1" ]; then
    TRAIN_EXTRA="--schedule 20:1e-3:50:4,10:3e-4:100:8 --batch_size 32 --n_train 64 --n_eval 20 --eval_every 10"
    CHECK_EXTRA="--n 10 --nx 50"
    OUT=${OUT}_quick; DATA=${DATA}_quick; LTS_DATA=${LTS_DATA}_quick
fi

module purge
module load apptainer pytorch
SIF=${SIF:-$CONTAINERDIR/pytorch-2.13.0.sif}
[ -f "$SIF" ] || { echo "ERROR: container $SIF not found. Available:"; ls "$CONTAINERDIR" | grep -i torch; exit 1; }
PY="apptainer exec --nv $SIF python -u"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "arch: $ARCH   arms: $ARMS   seeds: $SEEDS   cfl: $CFL   out: $OUT   data: $DATA $LTS_DATA   node: $(hostname)"
echo "train: $TRAIN_EXTRA"
$PY -c "import numpy, scipy, matplotlib" 2>/dev/null || apptainer exec --nv $SIF pip install --user numpy scipy matplotlib
$PY -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || { echo "ERROR: torch cannot see the GPU"; exit 1; }

FAILED=""
for A in $ARMS; do
    for S in $SEEDS; do
        RUN=$OUT/cfl${CFL}_${A}_s$S
        if [ -f "$RUN/lts_check.txt" ]; then echo "skip $RUN (lts_check.txt exists)"; continue; fi
        echo "================ $ARCH $A seed $S: start $(date) ================"
        if [ -f "$RUN/result.json" ]; then
            echo "already trained, scoring and plotting only"
        else
            rm -f "$RUN/log.jsonl" "$RUN/model_best.pt"      # left by an interrupted run
            $PY train_wave.py --out $RUN --arch $ARCH --train_on $A --cfl $CFL --seed $S \
                --data_dir $DATA --device cuda --threads $SLURM_CPUS_PER_TASK $TRAIN_EXTRA \
                || { echo "TRAINING FAILED"; FAILED="$FAILED $A/s$S"; continue; }
        fi
        MODELS=$RUN/model_final.pt
        for M in $COMPARE; do
            if [ -f "$M" ] && [ "$M" != "$RUN/model_final.pt" ]; then MODELS=$MODELS,$M; fi
        done
        $PY lts_check.py --cfls $CFL --speeds einfeldt --model $MODELS --data_dir $LTS_DATA \
            --plot $RUN/strong --skip multi $CHECK_EXTRA > $RUN/lts_check.tmp \
        && mv $RUN/lts_check.tmp $RUN/lts_check.txt && cat $RUN/lts_check.txt
        rc=$?
        echo "================ $ARCH $A seed $S: exit $rc $(date) ================"
        ls -l $RUN/strong_*.png
        [ $rc -eq 0 ] || FAILED="$FAILED $A/s$S"
    done
done

# LTS error / model error, > 1: the model wins; med = median over problems; neg = problems with rho or p <= 0, of n_eval
echo "================ summary (vs classical LTS, 50 steps; h12 = first 12 steps) ================"
$PY - "$OUT" <<'PYEOF'
import glob, json, os, sys
print(f"{'run':20s} {'set':8s} {'ratio':>9s} {'med':>9s} {'win':>5s} {'h12':>9s} {'win':>5s} {'neg':>4s} {'bad':>4s} {'skip':>5s} {'hours':>6s}")
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*', 'result.json'))):
    r = json.load(open(f))
    for k, s in r['final'].items():
        print(f"{os.path.basename(os.path.dirname(f)):20s} {k:8s} {s['ratio_cls']:9.4f} {s['med_cls']:9.4f} {100 * s['win_cls']:4.0f}% "
              f"{s['ratio_h']:9.4f} {100 * s['win_h']:4.0f}% {s['n_neg']:4d} {s['n_bad']:4d} {r['skipped']:5d} {r['time'] / 3600:6.2f}")
PYEOF
[ -z "$FAILED" ] || { echo "CRASHED runs:$FAILED"; exit 1; }
