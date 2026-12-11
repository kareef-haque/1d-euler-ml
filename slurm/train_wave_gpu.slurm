#!/bin/bash
# Wave-token models on one GPU on Rivanna: train, then lts_check. Submit from the repo root:
#     sbatch slurm/train_wave_gpu.slurm      # default: stage 6 (exact core + superbee bands + wave attention), CFL 4, seeds 0 1 2
#     sbatch --export=ALL,ARCH=wave slurm/train_wave_gpu.slurm               # v1: wave attention on HLLC / einfeldt waves
#     sbatch --export=ALL,ARCH=recon slurm/train_wave_gpu.slurm               # learned sub-cell slopes (euler1d/neural/recon.py)
#     sbatch --export=ALL,ARCH=recon_waves slurm/train_wave_gpu.slurm         # slopes + wave attention on the half-cell waves
#     sbatch -t 0-08:00:00 --export=ALL,ARCH=wave2 slurm/train_wave_gpu.slurm   # stage 6: wave attention on the exact core
#     sbatch -t 0-08:00:00 --export=ALL,ARCH=wave2,BANDS=superbee slurm/train_wave_gpu.slurm   # ... with classical bands
#                                        # (laptop CPU: ~1.4-1.5x the per-step cost of ARCH=wave, so > 5 h for 3 seeds)
#     sbatch --export=ALL,ARCH=band slurm/train_wave_gpu.slurm                # learned limiter on the exact-core LTS bands (stage 5;
#                                                                             #   always exact speeds, ARMS only names the run)
#     sbatch --export=ALL,SEEDS=0 slurm/train_wave_gpu.slurm                  # one seed
#     sbatch --export=ALL,ARMS="einfeldt davis" slurm/train_wave_gpu.slurm    # wave speed estimates to train with
#     sbatch --export=ALL,CFL=2 slurm/train_wave_gpu.slurm                    # another CFL (data and runs are per CFL)
#     sbatch --export=ALL,SCHEDULE=4000:1e-3:50:4,4000:3e-4:100:8 slurm/train_wave_gpu.slurm
#     sbatch --export=ALL,MULTI=1 slurm/train_wave_gpu.slurm                  # also the multi-discontinuity suite (see below)
#     sbatch --export=ALL,DEVICE=cpu slurm/train_wave_gpu.slurm               # float64 CPU (compare speed with the GPU)
#     sbatch --export=ALL,QUICK=1 slurm/train_wave_gpu.slurm                  # tiny schedule (minutes): checks the pipeline
# Each (arm, seed) trains in its own python process, then lts_check.py scores model_final.pt at that CFL on the test
# set (100 problems, nx 200) and the 8-problem strong suite, next to HLLC-1 with substeps and the classical LTS scheme.
# A crashed run is logged and the next one still runs; the job exits 1 if any crashed. A run whose lts_check.txt exists
# is skipped, so a resubmit continues where it stopped.
# Before the first run, on a login node:
#     sinfo -p gpu -o "%N %G %t"          # GPU types and which nodes are idle/mix
#     ls $CONTAINERDIR | grep -i torch    # container versions; put one in SIF below
# Datasets (exact Riemann solutions, CPU) are generated on the first run into DATA / LTS_DATA and reused after that.
# MULTI=1 builds a fine-grid HLLC-WENO5Z reference once (~2.4 h on a laptop CPU, then cached in LTS_DATA).
# The code is float64 and loops in python over attention offsets and deposit cells per step, so a GPU may not beat
# the CPU by much at these sizes; DEVICE=cpu runs on the CPU cores of the same node for a comparison.
# Output: OUT/cfl<C>_<arm>_s<seed>/ (log.jsonl, model_best.pt, model_final.pt, result.json, lts_check.txt,
#         strong_cfl<C>_rho.png, strong_cfl<C>_p.png: strong suite at the final time), wave-<job>.out
#SBATCH -A sds_baek_energetic           # <- your allocation (or sbatch -A <alloc>, which overrides this line)
#SBATCH -p gpu
#SBATCH --gres=gpu:1                     # any GPU; gpu:a100:1 for an A100 (float64 is slow on consumer GPUs)
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-08:00:00                    # v1 (ARCH=wave), RTX A6000: ~1.05 h per seed (0.34 / 0.67 / 1.64 s per step in
#                                        #   stages 1-3) + ~1 min lts_check; wave2 ~1.4-1.5x that per step (laptop CPU)
#SBATCH -J wave
#SBATCH -o wave-%j.out
#SBATCH -e wave-%j.err

# Defaults (edit here when submitting the file without --export): stage 6, wave attention on the exact core with
# classical superbee bands underneath. ARCH=wave is the v1 baseline; BANDS= (empty) gives the first-order exact core.
ARCH=${ARCH:-wave2}
BANDS=${BANDS-superbee}
[ "$ARCH" = wave2 ] && ARMS=${ARMS:-exact}
ARMS=${ARMS:-einfeldt}
SEEDS=${SEEDS:-"0 1 2"}
CFL=${CFL:-4}
OUT=${OUT:-runs_wave}
DATA=${DATA:-generated_wave}
LTS_DATA=${LTS_DATA:-generated_lts}
DEVICE=${DEVICE:-cuda}
cd "$SLURM_SUBMIT_DIR"
[ -f train_wave.py ] && [ -f lts_check.py ]      || { echo "ERROR: submit from the repo root (no train_wave.py in $PWD)"; exit 1; }
for A in $ARMS; do
    [[ "$A" =~ ^(einfeldt|davis|exact)$ ]]      || { echo "ERROR: arm $A is not einfeldt, davis or exact"; exit 1; }
done
case $ARCH in
    wave) ARCH_ARGS="--arch wave"; TAG="" ;;
    wave2) ARCH_ARGS="--arch wave${BANDS:+ --bands $BANDS}"; TAG="wave2_${BANDS:+${BANDS}_}"
           CHECK_ARCH="--speeds davis,einfeldt,exact --bands minmod,mc,superbee" ;;
    band) ARCH_ARGS="--arch band"; TAG="band_"; CHECK_ARCH="--bands minmod,mc,superbee,thetas --speeds davis,einfeldt,exact" ;;
    recon) ARCH_ARGS="--arch recon"; TAG="recon_" ;;
    recon_waves) ARCH_ARGS="--arch recon --waves 1"; TAG="reconw_" ;;
    *) echo "ERROR: ARCH $ARCH is not wave, wave2, recon, recon_waves or band"; exit 1 ;;
esac

module purge
module load apptainer pytorch
SIF=${SIF:-$CONTAINERDIR/pytorch-2.13.0.sif}     # <- version used on Rivanna 2026-10-31 (or sbatch --export=ALL,SIF=...)
[ -f "$SIF" ] || { echo "ERROR: container $SIF not found. Available:"; ls "$CONTAINERDIR" | grep -i torch; exit 1; }

nvidia-smi --query-gpu=name,memory.total --format=csv
echo "arch: $ARCH   arms: $ARMS   seeds: $SEEDS   cfl: $CFL   device: $DEVICE   out: $OUT   data: $DATA $LTS_DATA   quick: ${QUICK:-0}   multi: ${MULTI:-0}"
echo "container: $SIF   node: $(hostname)   schedule: ${SCHEDULE:-default}"

# numpy, scipy (exact Riemann solver), matplotlib (strong-suite plots); installed to ~/.local once if missing
apptainer exec --nv $SIF python -c "import numpy, scipy, matplotlib" 2>/dev/null \
    || apptainer exec --nv $SIF pip install --user numpy scipy matplotlib
if [ "$DEVICE" = "cuda" ]; then
    apptainer exec --nv $SIF python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
        || { echo "ERROR: torch cannot see the GPU"; exit 1; }
fi

if [ "${QUICK:-0}" = "1" ]; then
    TRAIN_EXTRA="--schedule 20:1e-3:50:4,10:3e-4:100:8 --n_train 64 --n_eval 20 --eval_every 10"
    CHECK_EXTRA="--n 10 --nx 50"
    OUT=${OUT}_quick
    DATA=${DATA}_quick
    LTS_DATA=${LTS_DATA}_quick
else
    TRAIN_EXTRA=${SCHEDULE:+--schedule $SCHEDULE}
    CHECK_EXTRA=""
fi
[ "${MULTI:-0}" = "1" ] && SKIP="" || SKIP="--skip multi"

FAILED=""
for A in $ARMS; do
    for S in $SEEDS; do
        RUN=$OUT/cfl${CFL}_${TAG}${A}_s$S
        if [ -f "$RUN/lts_check.txt" ]; then echo "skip $RUN (lts_check.txt exists)"; continue; fi
        echo "================ $A seed $S: start $(date) ================"
        apptainer exec --nv $SIF python -u train_wave.py --out $RUN --cfl $CFL --speeds $A --seed $S $ARCH_ARGS \
            --data_dir $DATA --device $DEVICE --threads $SLURM_CPUS_PER_TASK $TRAIN_EXTRA \
        && MODELS=$RUN/model_final.pt$([ -f $RUN/model_best.pt ] && echo ,$RUN/model_best.pt) \
        && apptainer exec --nv $SIF python -u lts_check.py --cfls $CFL --speeds davis,einfeldt \
            --model $MODELS --limiters minmod,mc,superbee --data_dir $LTS_DATA --plot $RUN/strong $SKIP $CHECK_EXTRA $CHECK_ARCH > $RUN/lts_check.tmp \
        && mv $RUN/lts_check.tmp $RUN/lts_check.txt && cat $RUN/lts_check.txt
        rc=$?
        echo "================ $A seed $S: exit $rc $(date) ================"
        [ $rc -eq 0 ] || FAILED="$FAILED $A/s$S"
    done
done

# one table over everything in OUT (reads the result.json files); cls > 1: the model beats the classical LTS;
# cls2 (recon / band runs): ratio vs the classical second-order LTS (recon: half-cell; band: bands) with the init limiter
echo "================ summary ================"
apptainer exec --nv $SIF python - "$OUT" <<'EOF'
import glob, json, os, sys
rows = sorted(glob.glob(os.path.join(sys.argv[1], '*', 'result.json')))
c2 = lambda d: f"{d['ratio_cls2']:8.3f}" if 'ratio_cls2' in d else f"{'-':>8s}"
print(f"{'run':28s} {'std/cls':>8s} {'win':>5s} {'std/cls2':>8s} {'std/HLLC':>8s} {'strong/cls':>10s} {'win':>5s} {'str/cls2':>8s} {'bad':>4s} {'skip':>5s} {'hours':>6s}")
for f in rows:
    r = json.load(open(f))
    s, g = r['final']['std'], r['final']['strong']
    print(f"{os.path.basename(os.path.dirname(f)):28s} {s['ratio_cls']:8.3f} {100 * s['win_cls']:4.0f}% {c2(s)} {s['ratio_hllc']:8.3f} "
          f"{g['ratio_cls']:10.3f} {100 * g['win_cls']:4.0f}% {c2(g)} {s['n_bad'] + g['n_bad']:4d} {r['skipped']:5d} {r['time'] / 3600:6.2f}")
EOF
[ -z "$FAILED" ] || { echo "CRASHED runs:$FAILED"; exit 1; }
