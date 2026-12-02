#!/bin/bash
# IBS 클러스터 EgoDex 사전학습 sbatch 스크립트 (2 노드 × 4 H100 DDP)
#
# pretrain.py 가 SLURM_PROCID / LOCAL_ID / NTASKS 를 보고 DDP 자동 초기화
# (torchrun 불필요). MODEL 에 따라 모델별 인자를 자동 분기.
#
# 본 학습 (50 epoch):
#   sbatch --partition=AIP_long --time=3-12:00:00 \
#          --export=ALL,MODEL=two-stream,EPOCHS=50,USE_SCRATCH=0 \
#          scripts/cluster/pretrain.sbatch
#
# Sanity (2 노드 8 GPU, 1 epoch):
#   sbatch --nodes=2 --ntasks-per-node=4 --time=00:30:00 \
#          --export=MODEL=two-stream,EPOCHS=1 scripts/cluster/pretrain.sbatch
#
# 모니터링: `squeue --me`, `tail -f /proj/external_group/mrg/logs/pretrain_*.out`
# 청구 기록 (필수): docs/cluster_sessions.md 진행 중 표에 즉시 기록.

#SBATCH --job-name=aavrl_pretrain
#SBATCH --partition=AIP
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=23:30:00
#SBATCH --output=/proj/external_group/mrg/logs/pretrain_%x_%j.out
#SBATCH --error=/proj/external_group/mrg/logs/pretrain_%x_%j.err

# NOTE: --gres=gpu:4 대신 --gpus-per-task=1을 쓰면 NCCL의
# nvmlDeviceGetHandleByPciBusId()가 실패함 (CUDA_VISIBLE_DEVICES 제한 때문에
# NCCL이 GPU topology 탐색 시 non-visible PCI ID를 참조). --gres 사용 필수.

set -euo pipefail

# ── 경로 ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT="/proj/home/mrg/bys724/action-agnostic-visual-rl"
DATA_ROOT="/proj/external_group/mrg/datasets/egodex/frames"
CHECKPOINT_ROOT="/proj/external_group/mrg/checkpoints"
LOG_DIR="/proj/external_group/mrg/logs"
CONDA_ENV="/proj/external_group/mrg/conda_envs/aavrl-train"

mkdir -p "$CHECKPOINT_ROOT" "$LOG_DIR"

# ── 사용자 override 가능 변수 (sbatch --export=...) ──────────────────────────
MODEL="${MODEL:-two-stream}"
# parvo = 논문 핵심 모델명 (현재 구현 = code two-stream-v15b). MODEL flag/ckpt만 rename
# (코드 식별자 two_stream_v15b 등 rename은 별도 단계). parvo → 내부 v15b로 정규화, ckpt만 parvo/.
PARVO_CKPT=""
# parvo = Paper 2 = no-Sobel(RGB) 기본 (NO_SOBEL로 override 가능).
if [ "$MODEL" = "parvo" ]; then MODEL="two-stream-v15b"; PARVO_CKPT="parvo"; NO_SOBEL="${NO_SOBEL:-1}"; fi
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-64}"
LR="${LR:-2e-4}"   # 8 GPU global batch 512 ~ sqrt(4) * 1e-4 (square-root scaling)
SPLITS="${SPLITS:-part1,part2,part3,part4,part5}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
# CHECKPOINT_SUFFIX: sanity 잡처럼 독립 체크포인트 디렉토리가 필요할 때 설정
# (기본값 비어있음 → 본 학습은 $CHECKPOINT_ROOT/${MODEL}/에 공유)
CHECKPOINT_SUFFIX="${CHECKPOINT_SUFFIX:-}"
CKPT_DIR="$CHECKPOINT_ROOT/${PARVO_CKPT:-${MODEL//-/_}}${CHECKPOINT_SUFFIX:+_$CHECKPOINT_SUFFIX}"

# ── 분산 환경 정보 ───────────────────────────────────────────────────────────
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [pretrain] $*"; }

log "=== Pretrain job start ==="
log "Job: ${SLURM_JOB_ID:-N/A}"
log "Partition: ${SLURM_JOB_PARTITION:-N/A}"
log "Nodes: ${SLURM_JOB_NUM_NODES:-1} ($(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null | tr '\n' ' '))"
log "Tasks per node: ${SLURM_NTASKS_PER_NODE:-1}, total tasks: ${SLURM_NTASKS:-1}"
log "GPUs per task: ${SLURM_GPUS_ON_NODE:-?}, CPUs per task: ${SLURM_CPUS_PER_TASK:-?}"
log "Model: $MODEL, epochs: $EPOCHS, per-GPU batch: $BATCH_SIZE_PER_GPU, lr: $LR"
log "Splits: $SPLITS"

# ── conda 환경 (각 task가 활성화) ────────────────────────────────────────────
module load miniforge3/24.11.3-2
source /opt/ibs_lib/apps/miniforge3/24.11.3-2/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
log "Conda env: $CONDA_PREFIX"
python --version

# ── Stage 4.5: scratch 가용성 확인 (GPU 노드에서만 의미 있음) ────────────────
# 모든 task가 출력하면 노이즈 → rank 0(SLURM_PROCID=0 또는 미설정)만
if [ "${SLURM_PROCID:-0}" = "0" ]; then
    log "── scratch availability check ──"
    if [ -d /scratch ]; then
        log "  /scratch exists. df:"
        df -h /scratch 2>&1 | sed 's/^/    /' | while read l; do log "$l"; done
        log "  ls /scratch:"
        ls -la /scratch 2>&1 | head -5 | sed 's/^/    /' | while read l; do log "$l"; done
    else
        log "  /scratch does NOT exist on this node"
    fi
    log "──────────────────────────────────"
fi

# ── NCCL + DDP 환경 ──────────────────────────────────────────────────────────
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-^lo,docker}
# MASTER_PORT: 잡마다 고유 포트로 충돌 방지 (동일 노드에 여러 DDP 잡 시)
export MASTER_PORT=${MASTER_PORT:-$((29500 + SLURM_JOB_ID % 1000))}

# ── Scratch stage-in (선택적) ────────────────────────────────────────────────
# USE_SCRATCH=1로 설정하면 /proj에서 /scratch로 데이터 복사 후 학습.
# GPU 학습은 random small file read → local NVMe가 GPFS보다 유리.
# 각 노드별로 독립 복사 필요 (node-local storage).
# 복사 완료 후 DATA_ROOT를 scratch 경로로 교체.
#
# scratch 용량: 7 TB (Stage 4.5 확인). EgoDex frames ~1.25 TB → 충분.
# 복사 속도: GPFS read 16 GB/s → scratch write 2 GB/s 병목 → ~10분.
#
# Usage: sbatch --export=ALL,...,USE_SCRATCH=1 scripts/cluster/pretrain.sbatch
USE_SCRATCH="${USE_SCRATCH:-0}"
# /scratch/tmp는 노드마다 유무가 다름(g012 없음, 09-30 확인) → 없으면 /tmp(노드 로컬 7 TB 디스크)
SCRATCH_BASE="/scratch/tmp"; [ -w "$SCRATCH_BASE" ] || SCRATCH_BASE="/tmp"
SCRATCH_DIR="$SCRATCH_BASE/$USER/$SLURM_JOB_ID"

if [ "$USE_SCRATCH" = "1" ]; then
    SCRATCH_DATA="$SCRATCH_DIR/egodex_frames"
    mkdir -p "$SCRATCH_DATA"
    trap 'rm -rf "$SCRATCH_DIR"' EXIT  # node-local 복사본(~100 GB급) 잡 종료 시 정리

    # 모든 task 중 rank 0만 stage-in. 나머지는 대기.
    # 멀티노드에서는 각 노드의 rank 0 (SLURM_LOCALID=0)이 각각 복사.
    if [ "${SLURM_LOCALID:-0}" = "0" ]; then
        log "── Scratch stage-in start ──"
        log "  src: $DATA_ROOT → dst: $SCRATCH_DATA"
        STAGE_IN_START=$(date +%s)

        # 프레임만 복사 (raw mp4, zips는 불필요). 구조 = split/task/video/frame_*.jpg (part1 ≈ 1,300만 파일)
        # → 순차 cp는 GPFS 메타데이터 왕복이 병목이라 video 디렉터리 단위로 STAGE_IN_JOBS개 병렬 복사.
        for SPLIT in $(echo "$SPLITS" | tr ',' ' ') test; do
            SRC="$DATA_ROOT/$SPLIT"
            if [ -d "$SRC" ]; then
                log "  copying $SPLIT (parallel ${STAGE_IN_JOBS:-32}) ..."
                (cd "$SRC" && find . -mindepth 2 -maxdepth 2 -type d -print0 \
                    | xargs -0 -P "${STAGE_IN_JOBS:-32}" -I{} sh -c 'mkdir -p "$0/$(dirname "$1")" && cp -a "$1" "$0/$1"' "$SCRATCH_DATA/$SPLIT" {}) 2>&1 || {
                    log "  WARNING: cp failed for $SPLIT, falling back to GPFS"
                    USE_SCRATCH=0
                    break
                }
            fi
        done

        STAGE_IN_END=$(date +%s)
        STAGE_IN_SEC=$((STAGE_IN_END - STAGE_IN_START))
        log "  Stage-in done: ${STAGE_IN_SEC}s ($(awk -v t=$STAGE_IN_SEC 'BEGIN{printf "%.1f", t/60}') min)"
        log "── Scratch stage-in complete ──"
    fi

    # 모든 rank가 stage-in 끝날 때까지 대기
    srun --ntasks-per-node=1 --nodes=$SLURM_JOB_NUM_NODES true 2>/dev/null || true
    sleep 5  # 파일시스템 sync 여유

    if [ "$USE_SCRATCH" = "1" ]; then
        DATA_ROOT="$SCRATCH_DATA"
        log "Using scratch data: $DATA_ROOT"
        log "── Scratch 이점 분석 ──"
        log "  GPFS baseline throughput (BF16 sanity, batch 4): 62.2 samples/sec (1 GPU)"
        log "  본 학습 1 epoch 완료 후 samples_per_sec를 확인하여 GPFS 대비 비교."
        log "  TensorBoard perf/samples_per_sec 또는 로그의 [Time] Throughput 참조."
        log "────────────────────────"
    fi

    # 체크포인트는 /proj(CKPT_DIR)에 직접 저장 — scratch 유실 위험 없음.
    # scratch는 데이터 읽기 전용으로만 사용.
fi

# ── Model-specific arguments ────────────────────────────────────────────────
# Two-Stream: M/P mask ratios + max-gap 60 (our long-range temporal choice)
# V-JEPA:     max-gap 16 (matches original 16-frame clip receptive field);
#             mask/dual-mask config is set inside VJEPAModel defaults.
if [ "$MODEL" = "two-stream" ]; then
    MODEL_ARGS=(
        --depth 12 --num-stages 2
        --mask-ratio 0.3 --mask-ratio-p 0.5
        --max-gap 60 --sample-dist triangular --sample-center 30
    )
elif [ "$MODEL" = "two-stream-v9" ]; then
    # v9: v4/v6 구조 + P decoder target = frame_t (MAE 방식) + P mask 0.75
    # 설계 근거:
    # - v8 L_P + EMA teacher 접근 폐기 (static salience collapse 확정)
    # - residual target 시도 → P encoder collapse 관찰 (cos_intra_p=1.000, std_p=0.028)
    #   decoder가 "0 출력" trivial minimum으로 빠져 encoder 학습 정지
    # - MAE 방식(frame_t 복원) 회귀: P가 semantic 학습을 강제로 하게 됨 (MAE 검증된 방식)
    # - Motion 활용은 M decoder에서 CLS exchange로 P semantic 활용 (P→M 방향)
    # - CLS exchange 양방향 유지: M stream이 L_M 위해 P semantic 적극 활용, P는 frame_t
    #   복원만 책임지므로 M 정보 선택적 활용
    # - P mask 0.75 (MAE 표준), M mask 0.3 유지
    # V9_P_TARGET 환경변수로 P decoder target 오버라이드 (current/future/residual)
    # - current (기본): frame_t 복원 (MAE 방식)
    # - future: frame_{t+k} 복원 (v4 base와 동일, mask 0.75로 aggressive masking)
    # - residual: collapse 확인됨 (사용 지양)
    MODEL_ARGS=(
        --depth 12 --num-stages 2
        --use-ape --rotation-aug
        --mask-ratio 0.3 --mask-ratio-p 0.75
        --v9-p-target "${V9_P_TARGET:-current}" --v9-loss-weight-p 1.0
        --max-gap 60 --sample-dist triangular --sample-center 30
    )
    CKPT_DIR="$CHECKPOINT_ROOT/two_stream_v9${CHECKPOINT_SUFFIX:+_$CHECKPOINT_SUFFIX}"
elif [ "$MODEL" = "two-stream-v10" ]; then
    # v10: v6 base (APE + rotation aug + P target=frame_{t+k} full RGB)
    #      + mask_p 0.5 → 0.75 (MAE-style P mask)
    # 설계 근거:
    # - v6 ep8 concat R²=0.259 챔피언. P target/loss/encoder 구조 유지
    # - v9 resnorm에서 M/P 역할 분화 가치 확인했으나 residual+patch-norm은 P degrade
    # - v6에서 P만 MAE-style로 난이도 상향해 역할 분화 강화 (M=appearance 유지, P=semantic 예측)
    # V10_LOSS_WEIGHT_P 환경변수로 loss weight 오버라이드 (sanity 결과 반영용)
    MODEL_ARGS=(
        --depth 12 --num-stages 2
        --use-ape --rotation-aug
        --mask-ratio 0.5 --mask-ratio-p 0.75
        --v9-p-target future --v9-loss-weight-p "${V10_LOSS_WEIGHT_P:-1.0}"
        --max-gap 60 --sample-dist triangular --sample-center 30
    )
    CKPT_DIR="$CHECKPOINT_ROOT/two_stream_v10${CHECKPOINT_SUFFIX:+_$CHECKPOINT_SUFFIX}"
elif [ "$MODEL" = "two-stream-v11" ]; then
    # v11: Motion-Guided Attention Routing + Dual-Target Reconstruction
    # 설계 근거:
    # - v7~v10 "P stream 내부 강화"가 모두 collapse. 발상 전환
    # - M이 P를 semantic operator로 조작 (Q/K from M, V from P)
    # - Dual-target (L_t + L_tk)로 Phase 1 self-attn이 collapse anchor
    # - CLS exchange 제거 — M/P independence 유지
    # - M/P depth 비대칭: P=12 (semantic backbone), M=6 (motion sensor)
    #   · M은 P 조작 효과성으로만 학습됨 (aux loss 없음)
    #   · V11_M_DEPTH 환경변수로 M depth 조정 (4까지 낮출 수 있음)
    # - v9/v10의 --v9-p-target, --v9-loss-weight-p는 v11에선 무시됨 (hardcoded)
    # V11_ROUTING_MODE: v_from_p (기본, novelty) | v_from_m (ablation, 표준 cross-attn)
    MODEL_ARGS=(
        --depth 12
        --v11-m-depth "${V11_M_DEPTH:-6}"
        --v11-routing-mode "${V11_ROUTING_MODE:-v_from_p}"
        --rotation-aug
        --mask-ratio 0.3 --mask-ratio-p 0.75
        --max-gap 60 --sample-dist triangular --sample-center 30
    )
    CKPT_DIR="$CHECKPOINT_ROOT/two_stream_v11${CHECKPOINT_SUFFIX:+_$CHECKPOINT_SUFFIX}"
elif [ "$MODEL" = "two-stream-v15" ] || [ "$MODEL" = "two-stream-v15b" ]; then
    # v15 final: predictor-only V-JEPA + V-JEPA-M (Option B) + L_compose + 3-frame triple training
    # v15b: 동일 아키텍처 (student-anchor catalyst fix 반영) + collapse 방지 재학습 레시피
    #       (① recon-first hard-gate V15_GATE_EPOCHS, ② EMA init 0.996).
    # 환경변수:
    #   V11_M_DEPTH (default 6), V11_ROUTING_MODE (default v_from_p)
    #   MASK_P (default 0.75)
    #   V15_LAMBDA_PRED (default 1.0), V15_LAMBDA_M_JEPA (default 1.0), V15_LAMBDA_COMPOSE (default 1.0)
    #   V15_MASK_M_JEPA (default 0.5)
    #   V15_COMP_MODE (default linear_residual; sanity=linear_residual, 본=mlp)
    #   V15_COMP_HIDDEN (default 비어있음 → embed_dim)
    #   V15_EMA_INIT (default v15=0.999 / v15b=0.996), V15_EMA_FINAL (default 0.9999)
    #   V15_GATE_EPOCHS (default 0 = no-op; v15b 권장 본학습 10, sanity 0)
    #   V15_LAMBDA_PRED_WARMUP_START + V15_LAMBDA_PRED_WARMUP_EPOCHS
    #   V15_LAMBDA_M_JEPA_WARMUP_START + V15_LAMBDA_M_JEPA_WARMUP_EPOCHS
    #   V15_LAMBDA_COMPOSE_WARMUP_START + V15_LAMBDA_COMPOSE_WARMUP_EPOCHS
    #   MAX_GAP=30, SAMPLE_CENTER=15 (각 구간 1~30 frame, triangular center=15)
    # v15b는 EMA init을 0.996으로 (recipe ②). 명시 override 없으면 모델별 default.
    if [ "$MODEL" = "two-stream-v15b" ]; then
        _EMA_INIT_DEFAULT="0.996"
    else
        _EMA_INIT_DEFAULT="0.999"
    fi
    MODEL_ARGS=(
        --depth 12
        --v11-m-depth "${V11_M_DEPTH:-6}"
        --v11-routing-mode "${V11_ROUTING_MODE:-v_from_p}"
        --rotation-aug
        --mask-ratio-p "${MASK_P:-0.75}"
        --max-gap "${MAX_GAP:-30}" --sample-dist "${SAMPLE_DIST:-triangular}" --sample-center "${SAMPLE_CENTER:-15}"
        --v15-lambda-pred "${V15_LAMBDA_PRED:-1.0}"
        --v15-lambda-m-jepa "${V15_LAMBDA_M_JEPA:-1.0}"
        --v15-lambda-compose "${V15_LAMBDA_COMPOSE:-1.0}"
        --v15-mask-ratio-m-jepa "${V15_MASK_M_JEPA:-0.5}"
        --v15-composition-mode "${V15_COMP_MODE:-linear_residual}"
        --v15-ema-momentum-init "${V15_EMA_INIT:-$_EMA_INIT_DEFAULT}"
        --v15-ema-momentum-final "${V15_EMA_FINAL:-0.9999}"
        --v15-lambda-gate-epochs "${V15_GATE_EPOCHS:-0}"
    )
    [ "${NO_SOBEL:-0}" = "1" ] && MODEL_ARGS+=(--no-sobel)  # Parvo/Paper 2: P=RGB(3ch), M=ΔL(1ch)
    [ "${PAIR_MODE:-0}" = "1" ] && MODEL_ARGS+=(--pair-mode)  # 2-frame, no compose
    [ -n "${V15_LAMBDA_VAR:-}" ] && MODEL_ARGS+=(--v15-lambda-var "${V15_LAMBDA_VAR}")  # Run A: VICReg variance reg
    [ "${V15_TARGET_LN:-0}" = "1" ] && MODEL_ARGS+=(--v15-target-ln)  # Run A: target LayerNorm
    [ "${V15_MASKED_ANCHOR:-0}" = "1" ] && MODEL_ARGS+=(--v15-masked-anchor)  # Run B: masked anchor
    [ "${V15_NO_MOTION:-0}" = "1" ] && MODEL_ARGS+=(--v15-no-motion)  # §11 no-M ablation: P=two-frame MAE only
    [ "${V15_PIXEL_PRED:-0}" = "1" ] && MODEL_ARGS+=(--v15-pixel-pred)  # §9 motion-cond pixel MAE
    [ "${V15_ROUTING_SOURCE:-m}" = "p" ] && MODEL_ARGS+=(--v15-routing-source p)  # SiamMAE-analog 대조군(RGB-routed)
    # CoMP-MAE (code v16): 대칭 cross-recon. no-Sobel·pair·routing=m 전제 (NO_SOBEL=1 PAIR_MODE=1 함께).
    [ "${V15_COMP_MAE:-0}" = "1" ] && MODEL_ARGS+=(--v15-comp-mae)
    # S-full 안정화: QK-LayerNorm (fulldata_scaling_plan §4-b)
    [ "${QK_NORM:-0}" = "1" ] && MODEL_ARGS+=(--qk-norm)
    # RoPE 판 R (rope_encoder_plan.md): 위치 = 전부 2D RoPE (comp_mae 전용)
    [ "${ROPE:-0}" = "1" ] && MODEL_ARGS+=(--rope)
    [ -n "${ROPE_THETA:-}" ] && MODEL_ARGS+=(--rope-theta "$ROPE_THETA")
    [ -n "${ROPE_SCOPE:-}" ] && MODEL_ARGS+=(--rope-scope "$ROPE_SCOPE")
    [ -n "${V15_LAMBDA_M_RECON:-}" ] && MODEL_ARGS+=(--v15-lambda-m-recon "$V15_LAMBDA_M_RECON")
    [ -n "${V15_MASK_RATIO_M_RECON:-}" ] && MODEL_ARGS+=(--v15-mask-ratio-m-recon "$V15_MASK_RATIO_M_RECON")
    [ -n "${V15_M_RECON_ITERS:-}" ] && MODEL_ARGS+=(--v15-m-recon-iters "$V15_M_RECON_ITERS")
    [ -n "${V15_M_RECON_FLOOR:-}" ] && MODEL_ARGS+=(--v15-m-recon-floor "$V15_M_RECON_FLOOR")
    [ -n "${V15_M_RECON_SCALE:-}" ] && MODEL_ARGS+=(--v15-m-recon-scale "$V15_M_RECON_SCALE")
    [ -n "${V15_CASEA_WEIGHT:-}" ] && MODEL_ARGS+=(--v15-caseA-weight "$V15_CASEA_WEIGHT")
    [ -n "${V15_CASEA_PROB:-}" ] && MODEL_ARGS+=(--v15-caseA-prob "$V15_CASEA_PROB")
    # STEP 1 스칼펠 (factorization_crossover_plan §4.1 #1): M-recon V 소유 m(기존)|p(V_P 스칼펠)
    [ -n "${V15_M_RECON_V_SOURCE:-}" ] && MODEL_ARGS+=(--v15-m-recon-v-source "$V15_M_RECON_V_SOURCE")
    # §4.1 선결: 0 = joint rotation만 (교차회전 ΔL 아티팩트 방지). 미설정 시 기존 default 0.1
    [ -n "${V15_INDEP_ROT_PROB:-}" ] && MODEL_ARGS+=(--v15-independent-rotation-prob "$V15_INDEP_ROT_PROB")
    [ -n "${V15_LAMBDA_RECON:-}" ] && MODEL_ARGS+=(--v15-lambda-recon "$V15_LAMBDA_RECON")  # §9 복구 가중치
    # refinement_floor_plan §3: 프레임 쌍 독립 밝기 증강 (C1 base, comp_mae 전용)
    [ "${BRIGHT_AUG:-0}" = "1" ] && MODEL_ARGS+=(--bright-aug)
    [ -n "${BRIGHT_GAIN_RANGE:-}" ] && MODEL_ARGS+=(--bright-gain-range $BRIGHT_GAIN_RANGE)  # "0.8 1.2"
    [ -n "${BRIGHT_RAMP_PROB:-}" ] && MODEL_ARGS+=(--bright-ramp-prob "$BRIGHT_RAMP_PROB")
    [ -n "${BRIGHT_RAMP_AMP:-}" ] && MODEL_ARGS+=(--bright-ramp-amp "$BRIGHT_RAMP_AMP")
    [ -n "${M_NOISE_MAX:-}" ] && MODEL_ARGS+=(--m-noise-max "$M_NOISE_MAX")  # §10 M 입력 센서 노이즈
    [ -n "${BRIGHT_TARGET:-}" ] && MODEL_ARGS+=(--bright-target "$BRIGHT_TARGET")  # §10 clean | aug
    [ -n "${BRIGHT_SCENE_GAIN:-}" ] && MODEL_ARGS+=(--bright-scene-gain-range $BRIGHT_SCENE_GAIN)  # §10 "0.73 1.37"
    [ -n "${M_NOISE_KINDS:-}" ] && MODEL_ARGS+=(--m-noise-kinds $M_NOISE_KINDS)  # E1 "gaussian shot read jpeg"
    [ -n "${M_NOISE_JPEG_Q:-}" ] && MODEL_ARGS+=(--m-noise-jpeg-quality $M_NOISE_JPEG_Q)  # E1 "85 95"
    [ -n "${EMBED_DIM:-}" ] && MODEL_ARGS+=(--embed-dim "$EMBED_DIM")  # ViT-S=384 (size 분기)
    [ -n "${NUM_HEADS:-}" ] && MODEL_ARGS+=(--num-heads "$NUM_HEADS")  # ViT-S=6
    [ -n "${INIT_FROM:-}" ] && MODEL_ARGS+=(--init-from "$INIT_FROM")  # 가중치만 init (ep8 등)
    [ -n "${M_EMBED_DIM:-}" ] && MODEL_ARGS+=(--m-embed-dim "$M_EMBED_DIM")  # alpha §4-c 작은 M 폭
    [ "${M_ONLY:-0}" = "1" ] && MODEL_ARGS+=(--m-only)  # alpha §4-c: P 동결 · M-recon 만
    if [ -n "${V15_COMP_HIDDEN:-}" ]; then
        MODEL_ARGS+=(--v15-composition-hidden-dim "${V15_COMP_HIDDEN}")
    fi
    if [ -n "${V15_LAMBDA_PRED_WARMUP_START:-}" ]; then
        MODEL_ARGS+=(
            --v15-lambda-pred-warmup-start "${V15_LAMBDA_PRED_WARMUP_START}"
            --v15-lambda-pred-warmup-epochs "${V15_LAMBDA_PRED_WARMUP_EPOCHS:-10}"
        )
    fi
    if [ -n "${V15_LAMBDA_M_JEPA_WARMUP_START:-}" ]; then
        MODEL_ARGS+=(
            --v15-lambda-m-jepa-warmup-start "${V15_LAMBDA_M_JEPA_WARMUP_START}"
            --v15-lambda-m-jepa-warmup-epochs "${V15_LAMBDA_M_JEPA_WARMUP_EPOCHS:-10}"
        )
    fi
    if [ -n "${V15_LAMBDA_COMPOSE_WARMUP_START:-}" ]; then
        MODEL_ARGS+=(
            --v15-lambda-compose-warmup-start "${V15_LAMBDA_COMPOSE_WARMUP_START}"
            --v15-lambda-compose-warmup-epochs "${V15_LAMBDA_COMPOSE_WARMUP_EPOCHS:-10}"
        )
    fi
    CKPT_DIR="$CHECKPOINT_ROOT/${PARVO_CKPT:-${MODEL//-/_}}${CHECKPOINT_SUFFIX:+_$CHECKPOINT_SUFFIX}"
elif [ "$MODEL" = "videomae" ]; then
    # mask-ratio 0.5: 2-frame에 공식 0.75 과도 (V-JEPA 실패 사례 참조)
    MODEL_ARGS=(
        --depth 12
        --mask-ratio 0.5
        --max-gap 60 --sample-dist triangular --sample-center 30
    )
elif [ "$MODEL" = "siammae" ]; then
    # SiamMAE baseline (asymmetric 95% + cross-self decoder). size = small(ViT-S)/base(ViT-B).
    # 2-frame pair 샘플링 (다른 baseline과 parity 위해 MAX_GAP env override 권장).
    MODEL_ARGS=(
        --siammae-size "${SIAMMAE_SIZE:-base}"
        --max-gap "${MAX_GAP:-30}" --sample-dist triangular --sample-center "${SAMPLE_CENTER:-15}"
    )
else
    echo "Unknown MODEL=$MODEL" >&2
    exit 1
fi

log "Model args: ${MODEL_ARGS[*]}"

# ── MODEL alias 해석 ────────────────────────────────────────────────────────
# scripts/pretrain.py의 --model choices = two-stream / two-stream-v11 / two-stream-v15(b) / videomae / siammae.
# v9/v10은 --model two-stream + 추가 args(--v9-p-target 등) 조합이므로 여기서 번역.
# v11/v15(b)는 별도 모델 클래스 → MODEL 그대로 전달.
if [ "$MODEL" = "two-stream-v9" ] || [ "$MODEL" = "two-stream-v10" ]; then
    MODEL_NAME_FOR_PY="two-stream"
else
    MODEL_NAME_FOR_PY="$MODEL"
fi

# sanity 잡: 비디오 수 제한 (MAX_VIDEOS 설정 시). 본 학습은 미설정 → 전체.
[ -n "${MAX_VIDEOS:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --max-videos $MAX_VIDEOS"
# 명시 resume (auto-detect glob 우회 — 특정 ckpt에서 재개 시. 예: spike 이전 epoch)
[ -n "${RESUME:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --resume $RESUME"
# 주기 체크포인트 간격 (미지정 = pretrain.py 자동 epochs//12). 예비 관문 에폭(ep10 · ep30)을 남길 때 SAVE_INTERVAL=10
[ -n "${SAVE_INTERVAL:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --save-interval $SAVE_INTERVAL"
# spike-guard: grad-norm > k×EMA step skip (S-full 말단 저LR spike 사고 대응)
[ -n "${SPIKE_GUARD_K:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --spike-guard-k $SPIKE_GUARD_K"
# AdamW 안정화 (S-full spike 대응 권장: BETA2=0.95, EPS=1e-6)
[ -n "${ADAM_BETA2:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --adam-beta2 $ADAM_BETA2"
[ -n "${ADAM_EPS:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --adam-eps $ADAM_EPS"

# alpha §4-h: TRAIN_DATA=libero (+ SAMPLE_DIST=uniform MAX_GAP=20) → LIBERO 시연 쌍 학습 · eval 은 EgoDex test (망각 감시)
# ── srun으로 task 분산 실행 ──────────────────────────────────────────────────
# CRITICAL: srun이 새 shell을 띄우면서 PATH 전파 안 됨 → 절대 경로 사용.
srun --kill-on-bad-exit=1 --export=ALL \
    "$CONDA_PREFIX/bin/python" -u "$PROJECT_ROOT/scripts/pretrain.py" \
    --model "$MODEL_NAME_FOR_PY" \
    --train-data "${TRAIN_DATA:-egodex}" \
    --egodex-root "$DATA_ROOT" \
    --egodex-splits "$SPLITS" \
    ${LIBERO_SUITES:+--libero-suites "$LIBERO_SUITES"} \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE_PER_GPU" \
    --lr "$LR" \
    --num-workers "${NUM_WORKERS:-8}" \
    "${MODEL_ARGS[@]}" \
    --checkpoint-dir "$CKPT_DIR" \
    --eval-interval 5 \
    $EXTRA_ARGS

log "=== Pretrain job end ==="
