#!/bin/bash
# §8-8 본학습 (docs/rope_encoder_plan.md §8-8 · Vault 12-02) — 전체 RoPE 판을 ep4 에서 50 ep 까지 잇는 학습 잡 하나를 감시한다.
#   ① 재개 확인: Model args 에서 --rope · --rope-theta 를 뺀 것 = C1(40275371) Model args · --rope-theta $THETA 있음 · --rope-scope 없음
#      · 헤더 = epochs 50 · 256/GPU · lr 2.8e-4 · "starting from epoch 5" → 하나라도 다르면 scancel
#      (재개는 θ 를 ckpt 와 대조하지 않고 기본값이 10000 — θ 를 빠뜨리면 θ 100 가중치를 10000 주파수로 잇게 됨)
#   ② §7-3 취소 조건: ep10 학습 손실 > 2 × C1 ep10 → scancel 후 종료 · ep5~ep10 손실 · 배치 최대 손실을 보고용으로 출력
#   ③ 예비 관문 ep10 · ep30 (gate_chain.sh · STEP 1 same-probe 8 칸 · 공학 단계 수치 · 판정 아님)
# 사용(Slurm 감시 잡 · 학습이 시작되면 시작 · 고정 사본으로 실행):
#   sbatch -p core_m --qos=core_m -n1 -c2 --mem=8G --time=2-12:00:00 --dependency=after:<train> --job-name=watch_<run> \
#          --output=<logs>/rope_main_watch_<run>_%j.out --wrap "bash <logs>/rope_main_chain.sh <train> <run> <theta>"
set -uo pipefail
cd /proj/home/mrg/bys724/action-agnostic-visual-rl
TRAIN=$1; RUN=$2; THETA=$3; L=/proj/external_group/mrg/logs
LOG=$L/pretrain_rope_${RUN}_${TRAIN}.out
alive() { squeue -h -j "$TRAIN" 2>/dev/null | grep -q .; }
unset ROPE_THETA   # 관문 probe 는 ckpt 에 기록된 θ 를 읽는다(재개 뒤 저장분은 기록 있음)

# ① 재개 · 인자 확인 (노드 복사 뒤 python 이 재개 로그를 찍을 때까지 대기)
C1=$(grep -a -m1 "Model args:" $L/pretrain_refine_comp_s_bright_40275371.out | sed 's/.*Model args: //')
while ! grep -aq "^Training for" "$LOG" 2>/dev/null; do alive || { echo "train $TRAIN ended before training start"; exit 1; }; sleep 120; done
RAW=$(grep -a -m1 "Model args:" "$LOG" | sed 's/.*Model args: //')
GOT=$(echo "$RAW" | sed -E 's/ --rope-theta [0-9.e+-]+//; s/ --rope( |$)/\1/')
HDR=$(grep -a -m1 "Model: " "$LOG"); START=$(grep -a -m1 "^Training for" "$LOG")
ok=1
[ "$GOT" == "$C1" ] || { echo "args mismatch vs C1:"; diff <(echo "$C1" | tr ' ' '\n') <(echo "$GOT" | tr ' ' '\n'); ok=0; }
echo "$RAW" | grep -Eq -- "--rope( |$)" || { echo "--rope missing"; ok=0; }
echo "$RAW" | grep -q -- "--rope-scope" && { echo "unexpected --rope-scope (본학습 = 전체 RoPE)"; ok=0; }
echo "$RAW" | grep -Eq -- "--rope-theta $THETA( |$)" || { echo "--rope-theta $THETA missing"; ok=0; }
echo "$HDR" | grep -q "epochs: 50, per-GPU batch: 256, lr: 2.8e-4" || { echo "header mismatch: $HDR"; ok=0; }
echo "$START" | grep -q "starting from epoch 5)" || { echo "resume mismatch: $START"; ok=0; }
[ $ok == 1 ] || { scancel "$TRAIN"; echo "cancelled $TRAIN (recipe/resume mismatch)"; exit 1; }
echo "args OK $(date) · $HDR · $START · $(grep -a -m1 'Resumed from epoch' "$LOG")"

# ② ep10 취소 조건 (C1 ep10 손실의 2 배)
C1E10=$(grep -a -m1 "^Epoch 10: Loss" $L/pretrain_refine_comp_s_bright_40275371.out | awk '{print $5}' | tr -d ,)
while ! grep -aq "^Epoch 10: Loss" "$LOG"; do alive || { echo "train $TRAIN ended before ep10"; exit 1; }; sleep 300; done
grep -aE "^Epoch ([5-9]|10): Loss" "$LOG"
awk '/^Epoch 10: Loss/{exit} /Batch [0-9]+\/[0-9]+, Loss:/{split($0,a,"Loss: "); v=a[2]+0; if(v>m){m=v;l=$0}} END{print "ep5-10 max batch:", l}' "$LOG" | cut -c1-200
E10=$(grep -a -m1 "^Epoch 10: Loss" "$LOG" | awk '{print $5}' | tr -d ,)
if awk -v a="$E10" -v b="$C1E10" 'BEGIN{exit !(a > 2*b)}'; then
  scancel "$TRAIN"; echo "CANCEL: ep10 loss $E10 > 2 x C1 ep10 $C1E10 (§7-3) — 멈추고 보고"; exit 1
fi
echo "ep10 loss $E10 ≤ 2 x C1 ep10 $C1E10 — 계속"

# ③ 예비 관문 ep10 · ep30 (학습은 계속 돈다)
for EP in 10 30; do
  bash scripts/cluster/rope/gate_chain.sh "$TRAIN" "$RUN" "$EP"
  grep -al "rope_theta=$THETA (ckpt)" $L/probe_libero_rope_${RUN}_ep${EP}_*.out 2>/dev/null | wc -l | xargs echo "ep$EP probe logs with rope_theta=$THETA (ckpt) (기대 8):"
done
echo "chain done $(date)"
