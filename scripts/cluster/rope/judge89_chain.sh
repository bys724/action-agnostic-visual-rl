#!/bin/bash
# RoPE §8-9 판정 측정 나머지 칸 (docs/rope_encoder_plan.md §8-9 · Vault 12-05 · 측정 전 ⚠ = docs/VAULT_SYNC_TODO.md 최상단).
#   RoPE-DN 만 잰다 — C1-DN 은 기존 값 재사용(PE 판 = pc_pe_fdn_* · 원판 = rj_fdn_*).
#   건강 관문 4 칸(m_act_pos · m_id_pos · pt_id · pt_act_pos) × seed 3 × {PE 판 = 가드 · 원판 = 보고(m_act_pos 칸에 shift 8/16/32)}
#   분포 밖 4 벤치 attentive(p_t_m · CALVIN gap30 교차 폴더 · LIBERO gap20) × seed 3 × {PE 판 · 원판} = 보고
#   최소 잡(pc_pe_RDN_m_act_pos_s0 · 복원 · position)은 따로 끝남 → 제외. 다 끝나면 judge89_summary.py.
# 사용(고정 사본 · 둘 중 하나):
#   cp scripts/cluster/rope/judge89_chain.sh /proj/external_group/mrg/logs/rope_judge89_chain.sh
#   ① Slurm CPU 감시 잡: sbatch -p core_m --qos=core_m -n1 -c2 --mem=8G --time=1-00:00:00 --job-name=r9w_chain \
#        --output=/proj/external_group/mrg/logs/rope_judge89_chain_%j.out --chdir=$PWD /proj/external_group/mrg/logs/rope_judge89_chain.sh
#   ② 로그인 노드(12-05 실제 사용 — core_m 이 노드 예약으로 시작 안 됨): (setsid nohup bash /proj/external_group/mrg/logs/rope_judge89_chain.sh \
#        > /proj/external_group/mrg/logs/rope_judge89_chain.log 2>&1 < /dev/null &)
set -uo pipefail
cd /proj/home/mrg/bys724/action-agnostic-visual-rl
L=/proj/external_group/mrg/logs; PY=/proj/external_group/mrg/conda_envs/aavrl-train/bin/python
PART=${PART:-mig-1g.10gb}; MAXQ=${MAXQ:-8}; SEEDS=${SEEDS:-"0 1 2"}
CK=/proj/external_group/mrg/checkpoints/two_stream_v15b_rope_T1th100DN/20261204_171836/checkpoint_epoch0010.pt
LB=scripts/cluster/probe_action_libero.sbatch; CB=scripts/cluster/probe_action_calvin.sbatch
unset ROPE_THETA ROPE_SCOPE   # θ · scope 는 ckpt 기록에서 (로그 'rope_theta=100 (ckpt)' 로 확인)
IDS=()

throttle() { while [ "$(squeue -h -u "$USER" -o %j | grep -c '^r9_')" -ge "$MAXQ" ]; do sleep 60; done; }
sub() {   # sub <cell name> <sbatch script> [env ...] — 콤마 값은 env 로만
  local n=$1 script=$2; shift 2; throttle
  local id=$(env "$@" sbatch --parsable -p "$PART" --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=03:00:00 \
             --job-name="r9_$n" --output="$L/r9_${n}_%j.out" --export=ALL "$script")
  [ -n "$id" ] || { echo "sbatch failed for $n"; exit 1; }   # 빈 ID → squeue 전체 큐 → 무한 대기
  echo "$n $id $(date +%H:%M)"; IDS+=("$id")
}

for s in $SEEDS; do
  for pre in pc_pe rj; do
    C="ENCODER=parvo CHECKPOINT=$CK PROBE_SEED=$s READOUT=attentive PROBE_PE=$([[ $pre == pc_pe ]] && echo 1 || echo 0)"
    for cell in m_act_pos m_id_pos pt_id pt_act_pos; do
      n=${pre}_RDN_${cell}_s$s
      [[ $n == pc_pe_RDN_m_act_pos_s0 ]] && continue   # 최소 잡 45360006
      mode=$([[ $cell == m_* ]] && echo m_only || echo p_t_only)
      tgt=$([[ $cell == *act* ]] && echo action || echo identity)
      pc=$([[ $cell == *_pos ]] && echo concat || echo none)
      ex=(); [[ $pre$cell == rjm_act_pos ]] && ex=("EVAL_PERTURB=shift:8,16,32")
      sub $n $LB $C TASK_SUITE=libero_object GAPS=20 PARVO_MODE=$mode TARGET=$tgt POSCTRL=$pc SUFFIX=$n "${ex[@]}"
    done
    n=${pre}_RDN_ood_calvin_attn_s$s
    sub $n $CB $C PARVO_MODE=p_t_m CROSS_FOLDER=1 MAX_EPISODES=200 GAPS=30 SUFFIX=$n
    for su in spatial object goal; do
      n=${pre}_RDN_ood_${su}_attn_s$s
      sub $n $LB $C PARVO_MODE=p_t_m TASK_SUITE=libero_$su GAPS=20 TARGET=action POSCTRL=none SUFFIX=$n
    done
  done
done

echo "제출 끝 ${#IDS[@]} 잡 $(date) · 완료 대기"
J=$(IFS=,; echo "${IDS[*]}")
while squeue -h -j "$J" 2>/dev/null | grep -q .; do sleep 120; done
sacct -j "$J" -X --format=JobID,JobName%34,State,Elapsed | grep -v COMPLETED
miss=$(grep -L "rope_theta=100 (ckpt)" $L/r9_*_RDN_*.out)
[ -z "$miss" ] && echo "θ 확인: 모든 r9 RDN 로그 = rope_theta=100 (ckpt)" || echo "⚠ θ 100 (ckpt) 없는 로그: $miss"
$PY scripts/cluster/rope/judge89_summary.py > $L/rope_judge89_summary.log 2>&1
echo "summary exit $? → paper_artifacts/rope_judge/judge89.md · 로그 $L/rope_judge89_summary.log $(date)"
