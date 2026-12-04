# IBS Cluster Session Log

IBS olaf 클러스터에서 사용한 모든 자원 기록. **비용 청구 대조용**.

> **중요**: 새 잡 제출 시 즉시 "진행 중" 표에 기록, 종료 시 "완료" 표로 이동.
> 저장소 과금은 다운로드/생성 시점부터 시작 (지속적). Claude/사용자 모두
> 이 문서를 작업 흐름의 일부로 유지해야 함 (CLAUDE.md "클러스터 세션 로깅" 참조).

> **월별 archive 정책**: 매월 말 직전 월 entries는 `docs/archive/cluster_sessions_YYYY-MM.md`로 분리. 누적 사용량 표만 main에 유지.

---

## 공식 단가 (2025년 초고성능컴퓨팅자원 이용료, VAT 별도)

출처: [`docs/초고성능컴퓨팅자원 이용료 안내.pdf`](초고성능컴퓨팅자원%20이용료%20안내.pdf)

| 자원 | 파티션 | 단위 | 단가 (원) |
|------|--------|------|----------|
| 데이터분석시스템 (H100) | `AIP`, `AIP_long` | **GPU·일** | **61,000** |
| AIP MIG 1g.10gb (1/7 성능) | `mig-1g.10gb` | GPU·일 | 8,700 |
| AIP MIG 3g.40gb (1/2 성능) | `mig-3g.40gb` | GPU·일 | 30,500 |
| 초고성능 클러스터 (CPU) | `normal_cpu`, `long_cpu`, `large_cpu`, `core_s` | **노드·일** | **7,000** |
| 고성능 GPU (V100) | `normal`, `long` | GPU·일 | 8,000 |
| 본원 공동활용 (CPU) | `HQcomp2`, `HQmem` | 50코어·일 | 14,000 |
| 병렬파일 (`/proj`, `/mnt/lustre`) | — | **10TB·월** | **13,000** |
| 장기파일 보관 (테이프) | — | 10TB·월 | 3,000 |

**할증**: 긴급 1.5배 / 전용 = 단가 × 점유자원 × 일수 × 1.5

**로그인 노드**: 미과금 추정. 단, 로그인 노드에서 `/proj`에 쓰는 즉시 저장소 과금 대상.

---

## 청구 단위: 월 누적 후 일 단위 올림 (CEIL)

**잡 단위 ceil이 아니라, 한 달 동안 사용한 모든 잡의 자원·시간을 누적해서 월말에 일 단위로 올림.**

```
월간_GPU·초_누적 = Σ (n_gpus_i × elapsed_seconds_i)
청구일수         = ceil(월간_GPU·초_누적 / 86400)
월_청구액        = 단가(원/GPU·일) × 청구일수
```

CPU도 동일: `청구일수 = ceil(월간 노드·초 누적 / 86400)` × 7,000원/노드·일.

### 시나리오 (8 H100 학습 위주)

| 월 사용 패턴 | GPU·시간 합 | 청구일수 | 월 청구액 (H100) |
|-------------|-----------|---------|------------------|
| 1 GPU × 1h sanity 30회 | 30 | 2일 | 122,000 |
| 8 GPU × 72h (정확히 3일) | 576 | 24일 | 1,464,000 |
| 8 GPU × 73h (3일 1시간) | 584 | **25일** | 1,525,000 |
| 8 GPU × 144h (6일) | 1152 | 48일 | 2,928,000 |

### 핵심 함의

1. **GPU sanity test 자유** — 짧은 잡 누적은 거의 무손실
2. **월말 ceil 손실은 1회만** — 최대 ≈ (사용 자원 수)일 분량
3. **잡 길이 24h 강박 불필요** — 월 누적 ceil이라 1시간 차이가 1일 청구 차이
4. **월 경계 주의** — 두 달에 걸치면 각각 ceil 손실 발생
5. **CPU 비용은 사실상 무시 가능** — 1 노드 × 24h = 7,000원

### 전략

- 빠른 디버그 사이클은 GPU sanity도 자유
- 본 학습은 한 달 안에 묶기
- `--time` 안전 마진만 (정확히 72:00:00 불필요)

### 불확실 사항 (필요 시 운영팀 확인)

- mrg 그룹 단위 vs 사용자 개별 합산
- GPU 종류별 개별 합산 여부 (단가 다르므로 분리 추정)
- 월 마감 기준

---

## 저장소 (mrg 그룹 할당)

**현재 할당: 50 TB (`/proj/external_group/mrg/`, 2026-04-14 증설).** 이 범위 내 사용은 추적 불필요.

| 신청일 | 증설량 (TB) | 누적 (TB) | 사유 |
|--------|------------|-----------|------|
| 초기 | +10 | 10 | 그룹 기본 할당 |
| 2026-04-14 | +40 | 50 | EgoDex/DROID + Ego4D 등 추가 |

참고 단가: 추가 10 TB·월 = 13,000원 (VAT 별도)

---

## 진행 중 세션 (sbatch / salloc)

### 2026-12-05 RoPE §8-9 판정 측정 — RoPE-DN 대 C1-DN (Vault 12-05 · 사용자 확정 · 정본 `docs/rope_encoder_plan.md` §8-9 · 측정 전 ⚠ = `VAULT_SYNC_TODO.md` 최상단)

RoPE-DN = `…/two_stream_v15b_rope_T1th100DN/20261204_171836/checkpoint_epoch0010.pt`(θ = ckpt 기록 · `ROPE_THETA` 미설정). C1-DN 쪽은 기존 값 재사용(복원 = `recon/C1DN.npz` · 등변성 = `position_fdn.json` · 건강 관문 PE = `pc_pe_fdn_*` · 원판 = `rj_fdn_*`). 최소 잡 4 개 먼저 → θ · 재현 확인 → 나머지.

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 45360006 | mig-1g ×1 · CPU 4 · 48G | 03:00:00 | 건강 관문 PE 칸 `pc_pe_RDN_m_act_pos_s0`(`PROBE_PE=1` · m_only · action · concat · libero_object gap 20) | ✅ 00:45–00:52 · 7m08s · 로그 `rope_theta=100 (ckpt)` · `rope_scope=all` · summary.json 정상 경로 |
| 45360007 | mig-1g ×1 · CPU 16 · 32G | 01:30:00 | 복원 평가 RoPE-DN `recon_eval.py` → `recon/RDN.{npz,json}`(자 1 판정 4 칸 + 보고 12 칸) | ✅ 00:46–00:51 · 5m45s · θ 100 (ckpt) · scope all |
| 45360008 | 같음 | 01:30:00 | 복원 평가 C1-DN 재측정 → `recon/C1DN_repro.*` — ⚠ⓐ 표본 · 마스크 재현 실측(정본 `C1DN.npz` 와 대조 · 정본 교체 아님) | ✅ 5m45s · **0 단계 `C1DN.npz` 와 비트 동일**(실수 배열 156/156 · 키 169 같음) |
| 45360009 | mig-1g ×1 · CPU 4 · 48G | 03:00:00 | `rope_position.py` 전체(토큰 등변성 = 자 2 · 위치 선형 판독 = 보고 행) → `position_RDN.json` | ✅ 00:46–00:47 · 1m21s · θ 100 (ckpt) |

(같은 시각 `--wrap` 인자 따옴표 실수로 3 잡이 sbatch 단계에서 거부됨 · 잡 ID 없음 · 비용 0)

최소 잡 확인 뒤 나머지 = Slurm CPU 감시 잡 하나가 동시 8 개 상한으로 47 칸 제출 → 다 끝나면 `judge89_summary.py` → `paper_artifacts/rope_judge/judge89.{md,json}`.

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 45360084 | core_m CPU 2c · 8G | 1-00:00:00 | 감시 잡 = 고정 사본 `…/logs/rope_judge89_chain.sh`(= `scripts/cluster/rope/judge89_chain.sh`) — RoPE-DN 건강 관문 4 칸(m_act_pos · m_id_pos · pt_id · pt_act_pos) × seed 3 × {PE 판 · 원판(m_act_pos 에 shift 8/16/32)} + 분포 밖 4 벤치 attentive × seed 3 × {PE · 원판} = 47 칸(mig-1g × 1 · CPU 4 · 48G · 3 h 각 · 잡 이름 `r9_*`) · 끝에 θ 로그 검사 + 집계 · 로그 `…/logs/rope_judge89_chain_45360084.out` | ❌ 00:55 scancel(의도) · 시작 전(core_m 노드 예약 사유로 대기 · 비용 0) |
| (로그인 노드 체인) | olaf1 `setsid nohup` · PID 3272919 | — | 같은 고정 사본 `…/logs/rope_judge89_chain.sh` 를 §3 · §7-2 체인과 같은 방식으로 실행(동시 8 상한 · 47 칸 · 끝에 θ 검사 + `judge89_summary.py`) · 로그 `…/logs/rope_judge89_chain.log` · 첫 8 칸 `45360130`–`137` 00:56 제출 즉시 실행 | ✅ 00:56–01:37 · 47 칸 전부 COMPLETED(`45360130`–`45361951`) · θ 검사 = 모든 r9 RDN 로그 `rope_theta=100 (ckpt)` · 집계 exit 0 → `paper_artifacts/rope_judge/judge89.{md,json}` |

**§8-9 측정 합계** = 51 잡(최소 4 + 체인 47) 전부 COMPLETED · 00:45–01:35 · **MIG-1g 4.85 h** · 결과 = 읽는 법 표 4 번 줄(가드 통과 · 등변성 높음 · 복원 못 가름) · 상세 `VAULT_SYNC_TODO.md` 최상단 "🟣 §8-9 판정 결과".

중간 점검(01:09 · 서브에이전트 · 읽기 전용 · 끝난 14 칸) [확정]: 전 칸 θ 100 (ckpt) · scope all · ckpt 경로 · 칸 이름과 설정(suite · mode · target · 위치 대조 · attentive · seed · PE 플래그 = summary `probe_pos_embed`) 일치 · 결과 폴더 중복 0 · Traceback · NaN 0 · rj m_act_pos 에 shift 8/16/32 있음 · CALVIN 교차 폴더 쌍 수 = C1-DN 짝과 같음 → 파이프라인 오류 없음. 점검 스크립트 `/tmp/claude-47203/s/495766204693/scratchpad/check_r9.py`.

### ▶▶▶ 인계 (2026-12-02 09:40) — 다음 세션은 여기부터 (사용자 부재 · 이 세션 종료)

- **상태**: RoPE §8-8 **본학습 실행 중**(Vault 12-02 · 사용자 확정 · 정본 = `docs/rope_encoder_plan.md` §8-8 · dev 지시 = `docs/VAULT_SYNC_TODO.md` 최상단 "🔴 Vault 지시 (2026-12-02)"). 판 = **전체 RoPE · θ 100**(`T1th100` ep4 에서 이어 50 ep) → 그 뒤 DN 10 ep → **멈춤**(판정 자는 Vault 가 DN 결과 전에 등록 · 판정 격자 돌리지 않음).
- **돌아가는 잡 = 아래 두 개뿐 · 로그인 노드 체인 없음(띄우지 말 것)**:

  | 잡 ID | 자원 | `--time` | 무엇 | 상태 |
  |---|---|---|---|---|
  | 45061887 | AIP 1×4 H100 · CPU 16/task | 2-00:00:00 | **T1th100 이어 학습 ep5→50** — `env -u ROPE_SCOPE ROPE_THETA=100 ARM=R RECIPE=c1 SUFFIX=T1th100 BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1 SAVE_INTERVAL=10 bash scripts/cluster/rope/submit.sh --nodes=1 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=16 --time=2-00:00:00` · 자동 재개 = `two_stream_v15b_rope_T1th100/20261125_*/latest.pt`(ep4) · 체크포인트 ep10·20·30·40·50 · 추정 46 ep × 34 분 + 복사 78 분 ≈ 27.4 h ≈ **110 GPU·h** · 로그 `…/logs/pretrain_rope_T1th100_45061887.out` | ✅ COMPLETED 12-02 14:07 – 12-03 17:13 (1-03:06:06 × 4 H100 = **108.4 GPU·h**) · olaf-g012 · 노드 복사 80 분 · 재개 확인 ✅(θ 100 · epoch 5) · ep37 0.0103 → ep49 · ep50 0.0100 · `checkpoint_epoch0050.pt` 17:08 · ep5 첫 ≈ 300 배치 손실 급등(0.0225 → 0.189 → 회복 · 보고 행) |
  | 45061888 | core_m CPU 2c · 8G · `after:45061887` | 2-12:00:00 | 감시 잡 = 고정 사본 `…/logs/rope_main_chain.sh`(= `scripts/cluster/rope/main_chain.sh`) — ① 인자 · 재개 확인(C1 인자 + `--rope --rope-theta 100` · `--rope-scope` 없음 · `starting from epoch 5`) 틀리면 scancel ② ep10 손실 > 2 × C1 ep10(0.0169) 이면 scancel(§7-3) · ep5~10 손실 · 배치 최대 출력 ③ ep10 · ep30 예비 관문(`gate_chain.sh` · STEP 1 same-probe 8 칸 · mig-1g) · 로그 `…/logs/rope_main_watch_T1th100_45061888.out` | ✅ COMPLETED 12-02 14:07 – 12-03 06:12 (16:05:07 · CPU) · `args OK` · ep10 0.0164 ≤ 2 × 0.0169 → 계속 · 관문 ep10 `45129904–11` · ep30 `45152080–88`(mig-1g × 8 각 · 4–11 분 · 합 ≈ 1.0 MIG-1g·h) 셋 다 PASS — ep10 M motion Δ +0.301 · M id 잔여 +0.266 · P id 1.000 / ep30 +0.293 · +0.180 · 1.000 · 로그 8/8 θ 100 |

  제출 전 시험 [확정]: 감시 스크립트의 ①② 를 실제 로그 6 개에 적용(가짜 scancel) — T1 원 로그(재개 1) · M 전용 로그(scope m) · θ 10000 로그 → 모두 취소 · 정상 판(재개 5 · θ 100) → 통과 · ep10 0.0300 → 계속 · 0.0400 → 취소. `pretrain.sbatch` 에 `SAVE_INTERVAL` env 한 줄 추가(미지정 = 기존과 같음).
- **새 세션 시작 절차**: ① `git fetch && git merge --ff-only origin/main`(새 Vault 지시가 있으면 그것이 우선) ② `ps -eo pid,etime,cmd | grep [c]laude` 로 이 저장소에 다른 세션이 없는지 ③ `squeue -u $USER` · `sacct -j 45061887,45061888 -X -o JobID,JobName,State,Start,End,Elapsed` ④ `tail -30 /proj/external_group/mrg/logs/rope_main_watch_T1th100_45061888.out`.
- **상태별 할 일**:
  - 감시 로그에 `args OK` → STATUS "열린 것" RoPE 블록에 "재개 확인(θ 100 · 전체 · epoch 5)" 한 줄(Vault 지시 dev 다음 1).
  - `cancelled … (recipe/resume mismatch)` → 원인(로그 diff) 확인 · 고쳐서 재제출 전 사용자 확인.
  - `CANCEL: ep10 loss …` → §7-3 취소 조건 · 멈추고 Vault 보고(재제출 금지).
  - `ep10 loss … — 계속` → ep5~ep10 손실 곡선 급등 유무를 **보고 행**으로(Vault 지시 dev 다음 2 · 같은 판정 없음) · 학습 로그에서 에폭별 `Epoch N: Loss` 와 배치 최대값 확인.
  - 관문 결과 = 감시 로그의 `gate_summary.py` 표(ep10 · ep30) → STATUS 에 공학 단계 수치로 기입(판정 아님 · `rope_theta=100 (ckpt)` 로그 8/8 확인).
  - 학습 끝(ep50) → `sacct` 로 GPU·h 기입 → **DN 10 ep 제출**(아래) · 예산 상한 ≈ 200 GPU·h(누적 ≈ 61 + 이 학습 ≈ 110 + DN ≈ 28) — 넘을 것으로 보이면 멈추고 보고.
  - 타임아웃으로 끝나면(ep < 50) → 같은 명령 재제출(자동 재개 = `latest.pt` · θ 100 명시 필수) + 감시 잡 재제출은 ①의 "starting from epoch 5" 조건을 그 재개 에폭으로 바꿔야 함.
- **▶ 12-05 (2): Vault §8-9 판정 등록 → 측정 완료(51 잡 · MIG-1g 4.85 h) → 읽는 법 표 4 번 줄 → dev 멈춤 · 잡 0. 다음 = Vault(SC 대체 후보 통보 · 해상도 복원 보고 행 처분). 위 "2026-12-05 RoPE §8-9 판정 측정" 절.**
- **▶ 12-05: DN 완료(12-04 23:00 · 27.7 GPU·h · 확인 항목 전부 OK) → 이 저장소 잡 0 · 멈춤. RoPE 누적 ≈ 197.3 GPU·h. 다음 = Vault 가 C1-DN 대비 판정 자 등록(§8-7) — 그 전 DN 판 측정 금지.**
- **▶ 12-03: DN 제출 완료 = `45181480`(`afterok:45061887` · 아래 "2026-12-03 RoPE §8-8 DN 단계" 절 · sanity `45175828` 통과)**. DN 이 시작되면 할 일 = 로그 `…/logs/pretrain_rope_T1th100DN_45181480.out` 에서 Model args 에 `--rope --rope-theta 100` · init 경로 `…/20261202_152837/checkpoint_epoch0050.pt` · `init loaded: missing=0 unexpected=0` · `Training for 10 epochs (starting from epoch 1)` 확인 → 끝나면 `sacct` 로 GPU·h 기입 · **결과 열지 않고 멈춤**. 본학습이 실패·타임아웃으로 끝나면 DN 은 `DependencyNeverSatisfied` 로 남음 → `scancel 45181480` 후 본학습 재개를 먼저.
- **DN 단계(원 메모 · 위에서 처리됨)**: C1-DN 과 같은 10 ep 노이즈 제거·밝기 보존 이어 학습(`submit.sh` 의 `RECIPE=dn` 인자 · LR 2.8e-5) — ⚠ `submit.sh` 의 dn 분기가 `INIT_FROM` 을 C1-DN ckpt 로 **덮어씀** → 이 판의 ep50 ckpt 로 주려면 그 한 줄을 `INIT_FROM="${INIT_FROM:-…}"` 로 바꾸거나 직접 env 로 sbatch · `ROPE_THETA=100` 명시 · SUFFIX 새로(예 `T1th100DN`) · `--init-from` 이 RoPE ckpt 를 키 누락 없이 읽는지 로그 확인 · DN 결과는 **열지 않고 멈춤**(Vault 가 판정 자 등록 뒤).
- 하지 않는 것(Vault 지시): M 쪽만 판 추가 학습 · θ 10000 병행 · 구조 변경(CLS · 디코더) · 2 단계 재판정 · 판정 자 등록 전 DN 판 측정.

### 2026-12-03 RoPE §8-8 DN 단계 — 본학습 ep50 위 노이즈 제거 10 ep (사용자 12-03 "학습 끝나면 DN 제출까지")

`submit.sh` dn 분기: `INIT_FROM` 을 env 로 덮어쓸 수 있게 한 줄 변경(미지정 = 기존 C1-DN ckpt · R0 재현 동일).

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 45175828 | mig-1g ×1 · CPU 8 · 48G | 00:50:00 | **sanity DN** — `env -u ROPE_SCOPE ROPE_THETA=100 ARM=R RECIPE=dn SUFFIX=sanity_T1DN INIT_FROM=<T1th100 ep30> EPOCHS=2 MAX_VIDEOS=200 BATCH_SIZE_PER_GPU=16 NUM_WORKERS=6` · 확인 = Model args = R0 인자 + `--rope-theta 100` · init 경로만 다름 · `init loaded: missing=0 unexpected=0` · NaN 0 · ep2 손실 크기 | ✅ COMPLETED 10:28–10:40 · 11m23s ≈ 0.19 MIG-1g·h · Model args = R0 인자 + `--rope-theta 100` · init 경로만 다름(diff 확인) · init missing 0 / unexpected 0 · NaN 0 · 손실 ep1 0.0139 → ep2 **0.0095**(첫 배치 0.037: L_mA 0.017 · L_mB 0.012 = 노이즈 · 밝기 타깃 새로 봄 → 끝 L_mA 0.0000 · L_mB 0.0017) · 처리량 68.7–70.4 samp/s |
| 45181480 | AIP 1×4 H100 · CPU 16/task · `afterok:45061887` | 2-00:00:00 | **DN 본학습** — `env -u ROPE_SCOPE ROPE_THETA=100 ARM=R RECIPE=dn SUFFIX=T1th100DN INIT_FROM=…/two_stream_v15b_rope_T1th100/20261202_152837/checkpoint_epoch0050.pt EPOCHS=10 BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1 bash scripts/cluster/rope/submit.sh --nodes=1 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=16 --time=2-00:00:00 --dependency=afterok:45061887` · = R0 명령 + θ 100 · init 만 교체 · 추정 ≈ 7 h ≈ 28 GPU·h(R0 실측) · 체크포인트 `two_stream_v15b_rope_T1th100DN/` · **결과는 열지 않음**(Vault 판정 자 등록 전) | ✅ COMPLETED 12-04 16:04 – 23:00 (06:55:34 × 4 H100 = **27.7 GPU·h**) · 노드 복사 73 분 · 학습 5:38 · Model args = R0 인자 + `--rope-theta 100` · init = 본학습 ep50 · missing 0 / unexpected 0 · `starting from epoch 1` · NaN 0 · 손실 ep1 0.0114 → ep10 0.0105(eval 0.0137) · ≈ 2,290 samp/s · ckpt `two_stream_v15b_rope_T1th100DN/20261204_171836/checkpoint_epoch0010.pt` · **결과 열지 않음** |

### 2026-11-26 RoPE §8 1 단계 — M 전용 판 (`--rope-scope m` · Vault 11-26 (2) 승인 · `docs/rope_encoder_plan.md` §8-5 · 구현 안 1)

**구현**: `--rope-scope all|m`(기본 all) · `ROPE_SCOPE` env → `pretrain.sbatch` · 평가 로더가 키로 자동 감지(`pos_embed_m` 없음 ∧ `pos_embed_p` 있음 = m). 점검 스크립트 · 로그 = `/proj/external_group/mrg/logs/rope_scope_check/`(로그인 노드는 다른 세션이 cgroup 3.1 GB 사용 중이라 OOM → 계산 노드).

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 44623117 | mig-1g ×1 · CPU 8 · 24G | 00:30:00 | CPU 점검: 수정 전 코드 사본(HEAD `2edbff8`) 대 수정 후 — C1-DN · R0 · T1th100 의 P · M 토큰 + 학습 forward 손실 16 개 / scope m: 버려지는 키 · P 토큰 · RoPE 가 들어가는 자리 · gradient 못 받는 파라미터 집합 | ✅ 1m28s · **플래그 off 비트 동일**(세 ckpt · 토큰 · 손실 16 개 전부) · scope m: 버려지는 키 = `pos_embed_m` 하나 · P 토큰 = C1-DN 비트 동일 · RoPE 자리 = M 인코더 · P 복원 routing 만 · gradient 없는 파라미터 집합 = APE 판과 같음 · **원점 이동 불변 점검 실패**(M 토큰 차 0.27) → 아래 잡으로 원인 분리 |
| 44623127 | 같음 | 00:20:00 | 위 실패 원인 분리: scope m 대 scope all M 토큰 · 주의 점수 수준 원점 이동 | ✅ 4 s · scope m M 토큰 = scope all **비트 동일** · 패치↔패치 주의 점수 불변(1.7e-5) · **CLS↔패치 점수는 변함**(CLS 는 RoPE 미적용 = 11-23 기존 설계) → 실패는 M 전용 구현이 아니라 RoPE 판 공통(R0 · T1 포함)의 성질 · 원점 이동 시 M 토큰 변화 크기도 scope all 과 같음 |
| 44623129 | mig-1g ×2(2 노드 · 실수) | 00:50:00 | sanity 제출에 `--nodes=1 --ntasks-per-node=1` 누락 → 2 노드로 잡힘 | ❌ 27 s 뒤 scancel(의도) · ≈ 0.015 MIG-1g·h |
| 44623131 | mig-1g ×1 · CPU 6 · 48G | 00:50:00 | **sanity M 전용** — `ROPE_SCOPE=m ARM=R SUFFIX=sanity_M EPOCHS=2 MAX_VIDEOS=200 BATCH_SIZE_PER_GPU=16 NUM_WORKERS=6`(11-23 sanity R0 `44466134` 와 같은 설정 + scope · θ 10000 · C1-DN 이어 학습 레시피) · 확인 = Model args 에 `--rope --rope-scope m` · init 로그 버려진 키 = `pos_embed_m` 하나 · NaN 0 · ep2 손실이 sanity R0(0.018) · A(0.011) 범위 · 처리량 | ✅ COMPLETED 10:32–10:41 · 9m14s ≈ 0.15 MIG-1g·h · init missing 0 / unexpected = `pos_embed_m` 하나 · NaN 0 · MaxRSS 14 GB · 첫 손실 0.086(sanity R0 0.122) → ep2 끝 **0.0158**(R0 0.018 · A 0.011): L_t 0.0040 · L_pred 0.0042 · L_mB 0.0037 · 처리량 74.9–75.3 samp/s(R0 68.6–70.0) |
| 44623194 | AIP 1×4 H100 · CPU 16/task | 05:00:00 | **M 전용 θ 100** 처음부터 4 ep — `ROPE_SCOPE=m ROPE_THETA=100 ARM=R RECIPE=c1 SUFFIX=M1th100 BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1 bash scripts/cluster/rope/submit.sh --nodes=1 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=16 --time=05:00:00`(= T1 `44562828` 명령 + scope) · CHECKPOINT_SUFFIX `rope_M1th100` · 코드 = 커밋 `84727db` · 체인 로그 `…/logs/rope_scope_chain_M1th100.log` | ⏳ 11-26 10:48 제출 · 대기(AIP 4-GPU 대기열 · T1 선례 = 판당 ≈ 3.6 h × 4 = 14.3 GPU·h) |
| 44623195 | 같음 | 05:00:00 | **M 전용 θ 10000** — 위와 같되 `ROPE_THETA` 없음(기본 10000) · SUFFIX `M1th10000` · 체인 로그 `…/logs/rope_scope_chain_M1th10000.log` | ⏳ 11-26 10:48 제출 · 대기 |

**체인**(olaf1 · `setsid nohup` · 고정 사본 `…/logs/rope_scope_chain.sh` = `scripts/cluster/rope/scope_chain.sh` · 판당 하나): ① Model args 에서 `--rope · --rope-scope m · --rope-theta` 를 뺀 것 = C1 `40275371` 인자 · 헤더(epochs 50 · 256/GPU · lr 2.8e-4) → 다르면 scancel ② `checkpoint_epoch0004.pt` 생기면 120 s 뒤 scancel ③ 복원 평가 `recon_eval.py`(→ `paper_artifacts/rope_judge/recon/M1th*.{npz,json}`) + 토큰 등변성 `rope_position.py --only equiv`(→ `position_M1th*.json`) · mig-1g ×1 각 1 잡 · 평가 로그의 θ · scope 가 기대와 다르면 "결과 무효"로 중단 ④ 두 판 산출물이 다 있으면 `recon_summary.py --arms M1th100 M1th10000 T1th100 T1th10000 C1ep4 --pair M1th100 T1th100 --pair M1th10000 T1th10000 --pair M1th100 M1th10000 --out recon_stage1` → `recon/recon_stage1.md`(로그 `…/logs/rope_scope_stage1_summary.log`). **읽기 규칙 = 못 본 장면 4 칸(Vault 11-26 (2))** — `recon_summary.py` 를 결과 전에 그 규칙으로 고침 · 0 단계 데이터 역적용 = θ 두 판 2/4 → 못 가름(Vault 기록과 일치) · 0 단계 표 `recon_summary.md` 는 옛 16 칸 규칙의 기록이라 덮어쓰지 않음.

### 2026-11-26 RoPE §8 0 단계 — 복원 평가 (Vault 11-26 · 학습 0 · `docs/rope_encoder_plan.md` §8 · 사용자 부재 중 자율 진행 지시)

| JobID | 무엇 | 파티션 · 자원 | 제출 | 상태 |
|---|---|---|---|---|
| 44618965 | 최소 칸: A0 ep10 복원 평가 + 학습 forward 대조(`--check`) → `paper_artifacts/rope_judge/recon/A0.{npz,json}` | mig-1g.10gb · 1 | 11-26 02:58 | ✅ 4 분 51 초 |
| 44618971–75 | 복원 평가: T1th100 ep4(θ 100) · T1th10000 ep4 · R0 ep10 · C1-DN ep10 · C1 ep4 → `recon/<판>.{npz,json}` | mig-1g.10gb · 1 × 5 | 11-26 03:03 | ✅ 각 ≤ 3 분 |
| 44618976–77 | 마스크 잡음 바닥: T1 두 판 EgoDex 만 마스크 seed 1 → `recon/<판>_ms1.*` | mig-1g.10gb · 1 × 2 | 11-26 03:03 | ✅ 각 ≤ 3 분 |
| 44618978–80 | 토큰 등변성(`rope_position.py --only equiv`): T1th100 · T1th10000 · C1 ep4 → `position_<판>.json` | mig-1g.10gb · 1 × 3 | 11-26 03:03 | ✅ 각 ≤ 3 분 |

합계 11 잡 · 전부 COMPLETED · MIG-1g 0.4 h. 결과 = `docs/VAULT_SYNC_TODO.md` "🟣 §8 0 단계 결과" · **다음 세션: Vault 확인(읽기 규칙 · M 전용 판 구현 안 1 · 1 단계 두 판) 뒤에만 코드 · 잡.** 주의: T1 · R0 체크포인트는 θ 기록이 없어 `ROPE_THETA` 필수(이번 잡 로그에서 100 / 10000 확인).

### (지난 인계) 2026-11-26 낮 — §8 1 단계 · 끝남(12-02 Vault 처분)

- **상태**: RoPE §8 **1 단계 실행 중** — M 전용 RoPE 판(θ 100 `44623194` · θ 10000 `44623195`) AIP 1×4 대기 · 체인 2 개가 olaf1 에서 감시(`pgrep -af rope_scope_chain`). 구현 · 점검 · sanity 는 위 "RoPE §8 1 단계" 절.
- **잡이 끝나면(체인이 자동으로)**: ep4 자동 중지 → 복원 평가 + 토큰 등변성 → 두 판 다 끝나면 `paper_artifacts/rope_judge/recon/recon_stage1.md`. **dev 가 할 일**: ① 체인 로그 끝(`chain done` · `EVAL THETA/SCOPE MISMATCH` 없음) 확인 ② `sacct` 로 두 학습 잡 시간 기입(완료 표) ③ **2 단계 읽기** = 표의 세 쌍(같은 θ 의 M 전용 대 전부-RoPE 두 쌍 · M 전용 두 판의 θ) → 못 가르면 기본값(M 전용 · θ 100) → 고른 판 하나를 `docs/VAULT_SYNC_TODO.md` 최상단 → **멈춤**(본학습 제출은 Vault 등록 뒤 · §8-7).
- **체인이 죽었으면**(olaf1 재부팅 등): `bash /proj/external_group/mrg/logs/rope_scope_chain.sh <잡 ID> <M1th100|M1th10000> <θ>` 를 `setsid nohup` 으로 다시 — 학습 잡이 살아 있으면 그대로 이어 감시. 학습이 ep4 를 넘겨 계속 돌고 있으면 scancel(예산) 후 ep4 로 ③ 부터 수동.
- **보고할 사실(판정 아님)**: RoPE 판은 CLS 토큰이 RoPE 를 받지 않아 CLS↔패치 주의 경로로 절대 위치가 샐 수 있음(패치↔패치는 불변 1.7e-5 · R0 · T1 · M 전용 공통 · 11-23 설계) — `VAULT_SYNC_TODO.md` 에 기입.
- **예산(§8 상한 ≈ 195 GPU·h)**: R0 28.1 + A0 24.0 + T1 28.7 = 80.8 + 이번 두 판 추정 28.6 = ≈ 109.4 GPU·h.
- **대기 현황(11-26 11:47 확인)**: 두 잡 PENDING(사유 Priority) · Slurm 시작 추정이 11-27 22:23 ↔ 11-28 11:46 사이에서 흔들림 · 학습은 시작 뒤 판당 ≈ 3.6 h. **대기 잡에 hold/release · 파티션 이동 금지**(자원 요청이 부풂 · 1×4 구성은 T1 과 짝이라 바꾸지 않음). `squeue` 의 `ipl_*` 잡은 다른 저장소(imitation-policy-lab) 세션 것 — 건드리지 않음.
- **▶ 11-30 03:30 θ 100 판 재제출(사용자 "추천대로") — 지금 돌아가는 것은 이 두 잡뿐**: 제출 전 시험 = 고친 검사 블록을 지난 두 판의 실제 로그에 적용 → θ 100 · θ 10000 통과 · 반례 둘(θ 100 로그를 10000 으로 · scope 없는 T1 로그) 불통과. 고정 사본 `…/logs/rope_scope_chain.sh` 갱신(저장소 사본과 동일 확인). **로그인 노드 체인 없음 · 띄우지 말 것.** 끝나면 감시 잡이 `paper_artifacts/rope_judge/recon/recon_stage1.md` 까지 만듦 → dev = 아래 "2 단계 읽기 절차".

  | 잡 ID | 자원 | --time | 무엇 | 결과 |
  |---|---|---|---|---|
  | 44912803 | AIP 1×4 H100 · CPU 16/task | 05:00:00 | M 전용 RoPE θ 100 판 재제출 — 명령은 `44623194` 와 같음(`ROPE_THETA=100 ROPE_SCOPE=m ARM=R RECIPE=c1 SUFFIX=M1th100 BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1` · SubmitLine 동일 확인) · CHECKPOINT_SUFFIX `rope_M1th100`(기존 폴더 없음 = 처음부터) | ✅ 12-02 03:43:50 – 07:06:20 · 3:22:30 × 4 = **13.5 GPU·h** · ep4 에서 의도된 scancel · NaN 0 · ⚠ ep4 초반 손실 급등(배치 10~ · 최대 0.164 · 에폭 끝 0.028 로 회복) → ep4 평균 0.0397(ep3 0.0327 · θ 10000 판 0.0284) |
  | 44912804 | core_m CPU 2c · 8G · `after:44912803` | 1-00:00:00 | 감시 잡(수정한 스크립트) — 인자 확인 → ep4 중지 → 복원 평가 · 토큰 등변성 → 두 판 집계 · 로그 `…/logs/rope_scope_watch_M1th100_44912804.out` | ✅ 12-02 03:44:13 – 07:14:36 · 3:30:23(CPU) · 인자 검사 통과 → ep4 중지 → 평가 = 복원 `45058868`(mig-1g · 5m12s) · 토큰 등변성 `45058869`(mig-1g · 1m09s) COMPLETED · 로그 `rope_theta=100 (ckpt)` · `rope_scope=m` · `chain done` · 불일치 경고 없음 → `recon_stage1.md` |

- **🔴 11-30 03:26 점검 — θ 10000 판 완료 · θ 100 판은 감시 스크립트 버그로 잘못 취소됨 · 재제출은 사용자 확인 대기**
  - **θ 10000 (`44623195`)**: 11-28 20:51:48 – 11-29 00:15:58 · 3:24:10 × 4 = **13.6 GPU·h** · ep4 에서 의도된 scancel · ep4 손실 0.0284(T1 θ 10000 0.0277) · NaN 0 · 인자 = C1 + `--rope --rope-scope m` 확인. 평가 = 복원 `44863265`(5m04s) · 토큰 등변성 `44863266`(1m06s) COMPLETED · 로그에 `rope_theta=10000 (ckpt)` · `rope_scope=m` → `paper_artifacts/rope_judge/recon/M1th10000.{json,npz}` · `position_M1th10000.json`. 감시 잡 `44854272` COMPLETED(core_m 2c · 3:30:07).
  - **θ 100 (`44623194`)**: 11-28 19:30:28 – 20:51:17 · 1:20:49 × 4 = **5.4 GPU·h 낭비** · 데이터 복사(79 분) 직후 첫 에폭 전에 감시가 "recipe mismatch" 로 scancel. **학습 인자는 정상**이었음(`--rope --rope-theta 100 --rope-scope m` · rope 인자를 빼면 C1 인자와 일치) — 스크립트 검사가 `--rope --rope-scope m` 을 **붙은 문자열**로 찾아서, θ 를 지정하면 사이에 `--rope-theta 100` 이 끼는 경우를 유효하지 않다고 판정(11-26 작성 · sanity 는 θ 미지정 판만 거쳐 미검출). 감시 잡 `44854271` FAILED(exit 1 = 스크립트의 취소 경로 · 1:21:06). **수정**: `scripts/cluster/rope/scope_chain.sh` 가 `--rope` 와 `--rope-scope m` 을 따로 확인 · 두 판의 실제 인자 줄로 통과 확인(T1 인자는 기대대로 불통과). `…/logs/rope_scope_chain.sh` 고정 사본은 재제출 때 다시 복사할 것.
  - **🔴 11-28 판단 정정 — "로그인 노드 체인이 죽었다"는 오판**: 11-26 에 띄운 원 체인은 죽지 않았음 — `…/logs/rope_scope_chain_M1th*.log` 에 11-28 20:51 · 22:09 · 11-29 00:16~00:21 기록이 남음(11-28 01:39 에 olaf1 사본은 종료했으므로 olaf1 것이 아님). 즉 **다른 로그인 노드에서 살아 있었고** olaf1 `pgrep` 에 안 보였을 뿐(11-28 "같은 노드" 근거로 쓴 `/tmp` 흔적은 체인을 띄운 세션 `cd58bcbf` 것이 아니라 다른 세션 것 — 그 세션 폴더는 olaf1 에 없었음). 결과: θ 10000 판에서 원 체인과 Slurm 감시 잡이 **둘 다** 평가를 제출 → 중복 2 잡(`44863267` 4m43s · `44863268` 45s · 같은 파일에 같은 내용 덮어씀 · 결과 영향 없음 · 약 0.09 MIG-1g·h). θ 100 판은 둘 다 같은 버그로 취소 판정. 지금 남은 체인 없음(둘 다 종료 기록).
  - **(완료 · 위 11-30 03:30 항목) 다음(사용자 확인 뒤)**: θ 100 판 재제출 = 같은 명령(`ROPE_SCOPE=m ARM=R RECIPE=c1 SUFFIX=M1th100 ROPE_THETA=100 BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1 bash scripts/cluster/rope/submit.sh --parsable --nodes=1 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=16 --time=05:00:00`) + 수정한 스크립트를 고정 사본으로 복사 + Slurm 감시 잡 **하나만**(로그인 노드 체인 띄우지 말 것). 기존 `two_stream_v15b_rope_M1th100` 체크포인트 폴더는 에폭 0 에서 끊겨 비어 있을 것 — 재제출 전 `latest.pt` 유무 확인(있으면 auto-resume 대상). θ 100 판이 끝나면 감시 잡이 `recon_stage1.md` 까지 만듦(θ 10000 산출물은 이미 있음).
  - **예산(§8 상한 ≈ 195 GPU·h)**: 80.8 + 13.6 + 5.4 = **99.8 GPU·h** · θ 100 재제출 추정 +14.3 → ≈ 114.

- **🔴 11-28 01:40 감시 방식 교체(사용자 승인) — 로그인 노드 체인 폐지 → Slurm 감시 잡**: 같은 고정 사본(`…/logs/rope_scope_chain.sh` · 내용 불변)을 CPU 잡으로 제출 · `--dependency=after:<학습 잡>`(학습이 **시작되면** 시작) · VSCode · SSH · 로그인 노드와 무관. 로그인 노드 체인 2 개(PID 2052243 · 2052244)는 종료함 — **다시 띄우지 말 것**(평가 잡 중복 제출). 아래 "체인이 죽었으면" 항목은 이 줄로 대체: 확인 = `squeue -u $USER`(`watch_M1th*` · 대기 사유 Dependency 가 정상) · 로그 = `…/logs/rope_scope_watch_M1th{100,10000}_<잡 ID>.out` · 감시 잡이 실패했으면 `sacct -j 44854271,44854272` 로 사유 확인 뒤 같은 명령으로 재제출(`sbatch -p core_m --qos=core_m -n1 -c2 --mem=8G --time=1-00:00:00 [--dependency=after:<학습 잡>] --wrap "bash …/logs/rope_scope_chain.sh <학습 잡> <M1th100|M1th10000> <θ>"` · 학습이 이미 돌고 있으면 dependency 없이).

  | 잡 ID | 자원 | --time | 무엇 | 결과 |
  |---|---|---|---|---|
  | 44854268 (+ 내부 44854269) | core_s CPU 1c | 00:05:00 | 계산 노드에서 `sbatch` · `scancel` · `squeue` · `sacct` 가 되는지 시험(core 파티션은 `--qos=core_s|core_m` 필수 — 없으면 Invalid qos) | ✅ 6 s · 내부 잡 제출 → 취소 성공 · GPFS · python 경로 · 저장소 쓰기 확인 |
  | 44854271 | core_m CPU 2c · 8G · `after:44623194` | 1-00:00:00 | θ 100 판 감시(인자 확인 → ep4 중지 → 복원 평가 · 토큰 등변성 제출 → 집계) | ⏳ 11-28 01:39 제출 · 대기(Dependency) |
  | 44854272 | 같음 · `after:44623195` | 1-00:00:00 | θ 10000 판 감시 | ⏳ 11-28 01:39 제출 · 대기(Dependency) |
- **11-28 01:17 확인**: 두 잡 여전히 PENDING(Priority) · Slurm 시작 추정 11-30 23:24(11-26 추정보다 ≈ 3 일 밀림) · **감시 체인 2 개가 죽어 있었음**(olaf1 재부팅 없음 · 로그 0 바이트 = 스크립트 자체 종료 아님 · 원인 미상) → 위 절차대로 `setsid nohup` 재시작(PID 2052243 · 2052244). 다음 세션도 `pgrep -af rope_scope_chain.sh` 먼저.
  - **원인 조사(11-28)**: 죽은 구간 = 11-27 09:23(살아 있음 · 이전 세션 pgrep) ~ 11-28 01:16. 배제 [확정]: 다른 노드 착시(이전 세션도 olaf1 — `/run/user` 소켓 · `/tmp` scratchpad) · 메모리 초과(dmesg 에 내 uid 없음 · 사용자 cgroup oom_kill 0) · 재부팅 · 다른 Claude 세션의 kill 명령(대화 기록에 없음) · 스크립트 자체 종료(모든 종료 경로가 로그를 남김) · logind 일괄 종료 정책(KillUserProcesses=no · 옛 세션 scope 는 abandoned 로 남음). 남은 것 [추정]: 이전 SSH 세션이 11-28 01:16 에 끊길 때 같이 정리됨(이전 VSCode 서버가 01:16:26 에 SIGPIPE 로 종료 · 그 세션 scope 가 통째로 사라짐) — 죽는 순간의 기록은 없음. 스크립트가 대기 중 로그를 안 남겨 죽은 시각을 못 좁힘.
- **새 세션 시작 절차**: ① `git fetch && git merge --ff-only origin/main`(새 Vault 지시가 있으면 그것이 우선) ② `ps -eo pid,etime,cmd | grep [c]laude` · `readlink /proc/<pid>/cwd` 로 이 저장소에 다른 세션이 없는지 ③ `squeue -u $USER` · `sacct -j 44623194,44623195 -X -o JobID,JobName,State,Start,End,Elapsed` ④ `pgrep -af rope_scope_chain.sh` · `tail /proj/external_group/mrg/logs/rope_scope_chain_M1th{100,10000}.log`.
- **상태별로 할 일**:
  - 둘 다 PENDING/RUNNING → 할 일 없음(보고만).
  - 체인 로그에 `cancelled … (recipe mismatch)` → 그 판은 무효 · 로그의 diff 를 보고 원인 보고(재제출은 사용자 확인 뒤).
  - 한 판만 끝남 → 그 판 체인은 `other arm not finished — summary skipped` 로 끝남(정상) · 나머지 판 대기.
  - 두 판 다 끝났는데 `recon_stage1.md` 가 없음 → 수동 집계: `/proj/external_group/mrg/conda_envs/aavrl-train/bin/python scripts/cluster/rope/recon_summary.py --arms M1th100 M1th10000 T1th100 T1th10000 C1ep4 --pair M1th100 T1th100 --pair M1th10000 T1th10000 --pair M1th100 M1th10000 --out recon_stage1`(`python` 은 PATH 에 없음 · 로그인 노드에서 돌아감 · 필요한 입력 = `paper_artifacts/rope_judge/recon/M1th*.npz` · `position_M1th*.json`).
- **2 단계 읽기 절차(표가 생긴 뒤 · 규칙 = `docs/rope_encoder_plan.md` §8-5 · 고치지 말 것)**:
  1. 유효성: 두 `rc_M1th*` 로그에 `[parvo] rope_theta=<100|10000> (ckpt)` · `rope_scope=m` · 학습 로그 ep4 손실이 T1(0.0272 · 0.0277) 근처 · NaN 0.
  2. 표의 세 쌍마다 맨 아래 "**읽기 =**" 줄을 그대로 옮김(스크립트가 4 칸 규칙 + 기준 5 % + 토큰 등변성 M 대조까지 적용): ⓐ M1th100 대 T1th100 · ⓑ M1th10000 대 T1th10000 = **자리**(M 전용 대 전부) · ⓒ M1th100 대 M1th10000 = **θ**.
  3. 고르기: 자리 = ⓐⓑ 가 같은 쪽이면 그쪽 · 엇갈리거나 "못 가름"이면 기본값 **M 전용** / θ = ⓒ 가 가르면 그 θ · 못 가르면 기본값 **100**. ⓐⓑ 가 서로 반대 판을 고르는 경우는 규칙에 없음 → 고르지 말고 문제로 보고.
  4. 기록: 고른 판 하나 + 세 쌍 읽기 + 신뢰도 태그(표현 학습 판당 1 회 · 4 ep · "본학습에 올릴 판 고르기" 한정)를 `docs/VAULT_SYNC_TODO.md` 최상단에 · `docs/STATUS.md`(최신 갱신 줄 · "열린 것" RoPE 블록 · "돌아가는 잡" 표 · 결정 이력) · 이 파일의 두 잡 행을 `sacct` 값으로(GPU·h = 4 × 경과 시간) · `recon_stage1.{md,json}` · `M1th*.json` · `position_M1th*.json` 커밋(`M1th*.npz` 는 `.gitignore` 대상 — 0 단계처럼 강제 커밋할지는 그때 판단) → push → **멈춤**. 본학습 제출 · 판독기 값으로 판 고르기 · 0 단계 θ 재판정은 하지 않음.

### (지난 인계) 2026-11-26 아침

- **상태**: RoPE §8 판 선택 단계의 **0 단계(학습 0) 완료 · 지시대로 멈춤** · 잡 0 · 체인 0 · HEAD = origin/main. 원격에 0 단계 뒤의 새 Vault 지시 없음(11-26 아침 fetch 확인).
- **다음에 할 수 있는 일 = 없음(Vault 확인 대기)**. Vault 가 정할 것 = `docs/VAULT_SYNC_TODO.md` 최상단 "🟣 §8 0 단계 결과": ① 2 단계 읽기 규칙(dev 추천 = 판정 칸을 못 본 장면 4 칸으로 · 1 단계 결과 전 고정) ② M 전용 판 구현 안(dev 추천 = 안 1 · 같은 문서 "🟡 dev 확인 보고" ⓑ 표) ③ 1 단계 두 판(M 전용 × θ 100 / 10000 · 4 ep · ≈ 28.6 GPU·h) 제출. **확인 전 코드 · 잡 금지.**
- **Vault 확인이 오면 (순서)**: `--rope-scope all|m` 구현(기본 all = 현행과 비트 동일 확인 · `RoutingInterpreterStep.forward` 에서 routing 과 self-attn 주파수 분리 · M 디코더 `dec_pos_embed_m` 유지) → CPU 점검 → 1-GPU sanity(`CHECKPOINT_SUFFIX` 필수) → 두 판 제출(T1 과 같은 명령 = 아래 "T1 θ 점검" 절 + scope 인자 · ep4 자동 중지 체인 `scripts/cluster/rope/theta_chain.sh`) → 복원 평가 → 집계.
- **0 단계 결과 한 줄**: θ 읽기 = 못 가름(dev 제안 규칙) · 평행이동 · 확대 크롭 칸은 어떤 판 쌍도 못 가름 · 가르는 것은 못 본 장면(LIBERO · CALVIN) 4 칸뿐 · 규칙의 과반 조건은 구조적으로 도달 불가(문제로 보고 · 고치지 않음). 표 = `paper_artifacts/rope_judge/recon/recon_summary.md`.
- **재현 명령**: 복원 평가 = `python scripts/eval/recon_eval.py --checkpoint <ckpt> --out paper_artifacts/rope_judge/recon/<판> [--check]`(RoPE 옛 ckpt = env `ROPE_THETA` 필수 · T1th100 = 100 · T1th10000 · R0 = 10000) · 집계 = `python scripts/cluster/rope/recon_summary.py --arms A0 R0 C1DN C1ep4 T1th100 T1th10000 --pair T1th100 T1th10000 --pair R0 A0 --pair T1th100 C1ep4 --pair T1th10000 C1ep4`. 체크포인트 경로 = 위 "RoPE §8 0 단계" 절 · 표본별 값 `<판>.npz` 는 이번만 강제 커밋(`.gitignore` 의 `*.npz` 예외 · 규칙이 바뀌면 재측정 없이 다시 읽기 위함).
- **보류 그대로**: R-full 본학습 · θ 채택 · R₂(§4-1) — 전부 Vault.
- **시작 절차**: `git fetch && git merge --ff-only origin/main` → `ps -eo pid,etime,cmd | grep [c]laude`(같은 대화 두 프로세스 확인) → `squeue -u $USER`.
- **예산(§8 상한 ≈ 195 GPU·h)**: 지금까지 R0 28.1 + A0 24.0 + T1 28.7 = 80.8 GPU·h · MIG-1g 관문 · 판정 · 사전 점검 · 0 단계 합 ≈ 33 h · MIG-3g 1.1 h.
- 미추적 잔여(무관 · 건드리지 않음): `…_invalid_theta` 24 폴더(무효 결과 보존) · `external/VideoMAE` · alpha smoke json 2.

### 2026-11-25 RoPE §7-2 ③ T1 θ 점검 — 처음부터 4 ep 두 판 (사용자 11-25 "추천대로 T1 만" · `docs/rope_encoder_plan.md` §7-2 ③ 재설계)

**무엇**: θ 100 / θ 10000 두 판을 R-full 스케줄 첫 4 ep 로 — `ARM=R RECIPE=c1 SUFFIX=T1th{100,10000} [ROPE_THETA=100] BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1 bash scripts/cluster/rope/submit.sh --nodes=1 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=16 --time=05:00:00` = C1 `40275371` Model args + `--rope`(+ `--rope-theta 100`) · EPOCHS 50 · LR 2.8e-4 · 워밍업 5 ep · 유효 배치 1024. **체인**(olaf1 · `setsid` · 고정 사본 `…/logs/rope_theta_chain.sh`): ① Model args 에서 rope 인자를 뺀 것 = C1 인자 · 헤더(epochs 50 · 256/GPU · lr 2.8e-4) 확인 → 다르면 scancel ② `checkpoint_epoch0004.pt` 생기면 120 s 뒤 scancel ③ 관문 8 칸 × 판독기 seed 0·1·2(접두사 `t1_`) → `theta_summary.py` → `paper_artifacts/rope_judge/theta_t1.md`. 채택 규칙 = 계획서 §7-2 dev 조작화(결과 전 고정). 추정 [R0 속도] = 판당 복사 ≈ 78 분 + 4 × 34 분 ≈ 3.6 h × 4 GPU ≈ 14.3 GPU·h · 두 판 ≈ 28.5 GPU·h. 이긴 판은 Vault 확인 뒤 같은 SUFFIX 로 재제출 → `latest.pt` 이어 학습.

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 44562828 | AIP 1×4 H100 · CPU 16/task | 05:00:00 | T1 θ 100 · CHECKPOINT_SUFFIX `rope_T1th100` · 체인 로그 `…/logs/rope_theta_chain_T1th100.log` | ✅ ep4 자동 중지(의도된 scancel) · 11-25 11:50:25–15:24:49 · 3:34:24 × 4 = **14.3 GPU·h** · ep4 손실 0.0272 · 관문 24 칸(44585619–642) COMPLETED · **🔴 관문 값 무효**(로더 θ 미전달) |
| 44562829 | 같음 | 05:00:00 | T1 θ 10000 · CHECKPOINT_SUFFIX `rope_T1th10000` · 체인 로그 `…/logs/rope_theta_chain_T1th10000.log` | ✅ ep4 자동 중지 · 11-25 16:24:07–20:00:51 · 3:36:44 × 4 = **14.4 GPU·h** · ep4 손실 0.0277 · 관문 24 칸(44601472–495) COMPLETED · 값 유효 · 두 판 관문 합 5.83 MIG-1g·h(44585642 한 칸만 1h27m · olaf-g009 · 나머지 4–7 분) |

### 2026-11-26 T1 θ 100 관문 24 칸 재측정 (사용자 11-26 "추천대로" · 로더 θ 전달 수정)

**수정**: `pretrain.py` 저장 시 RoPE 판이면 `rope_theta` 기록 · `build_parvo_encoder` = ckpt 기록 또는 env `ROPE_THETA`(기록 없는 옛 ckpt · R0 는 10000) 로만 · 없거나 둘이 다르면 중단 · 로그에 `[parvo] rope_theta=…` · `theta_chain.sh` 가 `ROPE_THETA` 전달. CPU 확인 [확정]: R0 · T1th10000 · C1-DN 토큰 수정 전과 비트 동일 · 미지정/충돌 시 중단 · 기록된 ckpt 는 env 없이 100 복원. 무효 결과 24 폴더는 `…_invalid_theta` 로 이름 변경(집계 제외 · 삭제 아님).

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 44618194 + 체인 23 | mig-1g ×1 · CPU 4 · 48G | 02:00:00 | T1 θ 100 ep4 관문 8 칸 × 판독기 seed 0·1·2(`ROPE_THETA=100` · 나머지 설정 11-25 와 같음) · 첫 칸 확인 → 23 칸 → 24 로그 θ 확인 → `theta_summary.py` · 체인 `…/logs/rope_theta100_rerun.{sh,log}` | ✅ 24/24 COMPLETED(44618194 · 44618288–310) · 01:06–01:23 · **1.95 MIG-1g·h** · 24 로그 모두 θ 100 · **채택 θ 10000**(θ 100 M identity 잔여 +0.306 > 0.291 · 비중첩으로 더 나은 값 0) |

### 2026-11-25 RoPE §7-2 사전 점검 ①② — 최소 칸 (Vault 11-25 · 사용자 승인 · `docs/rope_encoder_plan.md` §7-2 · 결과 = 사후 보고 행 · §3 판정 불변)

**무엇**: ① 해상도 **보간** 재측정 — `--eval-perturb-list resi:288,320`(RoPE 좌표 × 14/g · APE 는 `res` 와 같은 bicubic) · 같은 칸에서 `res:288,320`(외삽)도 같이 재서 §3 값 재현 확인. ② **판독기 측 위치 임베딩** — `PROBE_PE=1` → `--probe-pos-embed`(attentive 판독기에 stream 별 학습 위치 임베딩 [S, 196, D] · std 0.02 · 토큰에 더한 뒤 풀링). CPU 점검 통과: 기본값 = 수정 전 비트 동일 · 보간 각도 오차 1e-6 · 배율 설정/복귀 뒤 224 · 외삽 표 불변 · 위치 임베딩 꺼짐 = 파라미터 · 난수 소비 동일. **확인 기준**: ① 칸의 깨끗한 값 · `res` 값 = `rj_R0_m_act_pos_s0` 그대로 · `resi` finite ② 칸 finite · `probe_pos_embed: true` 기록.

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 44562625 | mig-1g ×1 · CPU 4 · 48G | 03:00:00 | ① R0 · `m_only` · action · concat · gap20 · seed 0 · `EVAL_PERTURB="res:288,320 resi:288,320"` · SUFFIX `pc_ri_R0_m_act_pos_s0` | ✅ 12m52s · **§3 값 정확 재현**(깨끗한 0.865909 · 외삽 288 −6.588370 · 320 −9.219912 = `rj_R0_m_act_pos_s0`) · 보간 finite |
| 44562626 | 같음 | 03:00:00 | ② R0 · OOD libero_goal · `p_t_m` · attentive · seed 0 · `PROBE_PE=1` · SUFFIX `pc_pe_R0_ood_goal_attn_s0` | ✅ 5m32s · finite · `probe_pos_embed: true` · best ep 20 |
| 44562627 | 같음 | 03:00:00 | ② R0 · OOD CALVIN 교차 폴더 · gap30 · `p_t_m` · attentive · seed 0 · `PROBE_PE=1` · SUFFIX `pc_pe_R0_ood_calvin_attn_s0` | ✅ 9m49s · finite · `probe_pos_embed: true` · best ep 18 · 최소 칸 3 개 합 ≈ 0.47 MIG-1g·h |
| (체인) | olaf1 `setsid nohup` · PID 846108 | — | **나머지 108 칸**(`scripts/cluster/rope/precheck_chain.sh` 고정 사본 `…/logs/rope_precheck_chain.sh`) = ① R0 seed 1·2 + ② 세 모델 × seed 3 × (관문 8 + OOD attn 4) − 최소 칸 2 · 동시 8(접두사 `pc_`) · 끝나면 `precheck_summary.py` → `paper_artifacts/rope_judge/precheck.md` · 10:09 시작 | ✅ 108/108 COMPLETED · 10:09:45–11:54:10 · 합 **9.94 MIG-1g·h**(최소 칸 포함 ≈ 10.4) · 읽기 = ① **무너짐**(R0 보간 낙폭 288 +4.10 · 320 +7.79 vs A0 0.15 · 0.39 · 외삽 §3 재현) · ② **격차 그대로**(비중첩 하락 벤치 3 → 3 · 단 LIBERO 격차 절반 이하로 감소 · CALVIN 만 남음) · R0 PE 판 M identity 잔여 +0.402 · 상세 = 계획서 §7-2 "결과 ①②" · Vault 확인 항목 = `docs/VAULT_SYNC_TODO.md` |
| 44562750 | mig-1g ×1 · CPU 4 · 32G | 00:30:00 | **해상도 토큰 진단**(판정 아님 · ① 보조) — R0 · A0 · 프레임 8 쌍 · 240/256/288/320 × 외삽/보간: 보간 배율이 실제 토큰을 바꾸는가(APE 는 0 이어야) · 224 토큰 대비 코사인 · 노름 비 · 스크립트 `…/logs/rope_res_token_diag.py` | ✅ 수 초 · **보간 배율이 R0 토큰을 바꿈**(M 320 차 0.108 · A0 = 0) · 224 대비 코사인(보간) R0 M 0.988/0.978/0.896/0.824(240/256/288/320) vs A0 M 0.984–0.978 · R0 P 0.96 대 유지 · 노름 비 ≤ 1.08 → 붕괴는 R0 M 스트림 표현 이동(구현 결함 아님) |

### 2026-11-24 RoPE 판정 단계 — 새 측정 자 스모크 (C1-DN · 1 칸씩 · `docs/rope_encoder_plan.md` §3 dev 조작화)

**무엇**: 판정 단계에 필요한 새 자 셋(평행이동 교란 `--eval-perturb-list shift:…` · 해상도 `--img-size` · `scripts/eval/rope_position.py` 등변성 + 위치 판독)을 C1-DN 한 모델로 1 칸씩. CPU 점검 통과(교란 0 px = 원본 그대로 · 224 는 APE 불변 · 288/320 = C1-DN·R0 모두 동작 · 등변 지표 = 완전 등변 1.0 / 위치만 0.0). **확인 기준**: ① 교란 칸의 깨끗한 값이 C1-DN `fdn` M motion concat(0.899)과 같고(PROBE_SEED 없음 = 기존 규약) · 교란 0 px = 깨끗한 값 ② 288 칸 finite · 패치 324 ③ 위치 판독 top-1 ≈ SC 0.977(프레임 출처 차이로 다를 수 있음 · 보고).

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 44530620 | mig-1g ×1 · CPU 4 · 48G | 01:00:00 | 교란 칸 — `m_only` · action · concat · gap20 · attentive · `EVAL_PERTURB="shift:0,8,16,32"` · SUFFIX `judge_smoke_fdn_shift` | ✅ COMPLETED 9m07s · **깨끗한 값 = `fdn` 기존 칸과 같음**(R² agg 0.7582 · 위치 R² 0.8987 = 0.579 + 0.320) · 교란 0 px = 깨끗한 값 · 이동 8 / 16 / 32 px = 0.761 / 0.440 / −0.359(낙폭 0.138 / 0.459 / 1.258) |
| 44530621 | 같음 | 01:00:00 | 해상도 칸 — 같은 칸 · `IMG_SIZE=288` · SUFFIX `judge_smoke_fdn_res288` | ✅ COMPLETED 8m46s · 패치 324 · 위치 R² **0.904**(224 의 0.899 보다 +0.005 = 낙폭 없음 · 판독기를 288 에서 다시 학습) → 이 조작화 폐기(사용자 11-24) |
| 44531126 | mig-1g ×1 · CPU 4 · 48G | 01:00:00 | **해상도 고정 판독기 스모크** — 같은 칸 · `EVAL_PERTURB="res:224,288,320 shift:8"`(224 판독기로 288/320 평가) · 통과 기준 = 깨끗한 값 0.8987 · res 224 = 깨끗한 값(1e-6) · 해상도 왕복 뒤 shift 8 = 앞 스모크 0.7610 | ✅ COMPLETED · **smoke PASS**: 깨끗한 값 0.8987 · res 224 = 0.8987(왕복 정확) · 왕복 뒤 shift 8 = 0.7610(앞 스모크와 같음) · **고정 판독기 해상도 낙폭 = 288 0.651(−0.248) · 320 0.309(−0.590)** → 자가 구분력 있음 · 17:24 판정 격자 자동 시작 |
| (체인) | olaf1 `setsid nohup` · PID 886791 | — | **판정 격자 체인** `…/logs/rope_judge_launch.sh` → 스모크 통과 확인 → `scripts/cluster/rope/judge_chain.sh` 고정 사본 실행 = C1-DN · R0 즉시 · A0 ep10 생기면 · 모델당 16 칸 × 판독기 seed 3 + 등변성·위치 판독 1 + 4-a 3(mig-3g) = 모델당 52 · 총 156 · 동시 8 · 끝나면 `judge_summary.py` → `paper_artifacts/rope_judge/summary.md` | 로그 `/proj/external_group/mrg/logs/rope_judge_chain.log` · 잡 이름 접두사 `rj_` · ✅ 156 칸 제출(17:24 – 23:05) · **153 COMPLETED · 실패 0** · 합 MIG-1g 13.05 h(150 칸) · MIG-3g 1.06 h(6 칸) · A0 4-a 3 칸(44541707–09)은 mig-3g 대기(예상 시작 11-26 09:19)라 11-25 08:5x 취소 → mig-1g 재제출(아래) · **판정 = ① 성립 · ② 불성립**(`rope_encoder_plan.md` §3-5) |
| 44561680–44561682 | mig-1g ×1 · CPU 8 · 48G | 04:00:00 | A0 4-a 재제출(seed 42 · 1 · 2 · `alpha_readout.sbatch` · `-p mig-1g.10gb` · 출력 `paper_artifacts/rope_judge/alpha4a_A0`) · mig-1g 선례 = 10-20 42476734~ 14 칸 OOM 없음(⚠ 그건 `--target remaining` 모드 · 4-a 모드는 P 토큰 전부를 GPU 에 올림) | ❌ FAILED 3/3 · 2m04s · **CUDA OOM**(10 GB 조각 · P 토큰 캐시 1.67 GiB 추가 할당 실패) · 합 ≈ 0.1 MIG-1g·h → mig-3g 재제출(아래) |
| 44561684–44561686 | mig-3g ×1 · CPU 8 · 48G | 04:00:00 | A0 4-a 재재제출(seed 42 · 1 · 2 · `alpha_readout.sbatch` 기본 파티션 = fdn · R0 4-a 와 같은 자원 · 출력 `paper_artifacts/rope_judge/alpha4a_A0`) · V100 은 bf16 등 수치 조건이 달라 제외 | ✅ COMPLETED 3/3 · 11m27s–11m28s · 합 ≈ 0.57 MIG-3g·h · 4-a 위치 너머(나이 평균) A0 **0.293** [0.287, 0.299] = C1-DN 0.293 · R0 0.259(범위 안 겹침) · 보고 행 |
| 44530622 | 같음 | 01:00:00 | `rope_position.py` C1-DN → `paper_artifacts/rope_judge/smoke_fdn_position.json` | ✅ COMPLETED 29s · 위치 판독 top-1 **0.979**(seed 0·1·2 = 0.979/0.979/0.978 · SC 0.977 재현) · 등변성 P **1.000**(옮겨 간 코사인 0.997 > 같은 자리 0.910 · 천장) · M **0.206** [0.200, 0.211](같은 자리 0.958 > 옮겨 간 0.913) |

### 2026-11-23 RoPE 인코더 — 공학 단계 R0 sanity (Vault 11-23 (2)(3) · 사용자 확정 · `docs/rope_encoder_plan.md` §2)

**무엇**: C1-DN ep10 에서 이어 학습 · 판 R0 = 위치 전부 2D RoPE(사용자 11-23 선택 "전부 RoPE" · 인코더 self-attn + routing 교차 주의 Q/K + 디코더 self-attn · APE 4 개 삭제 · θ 10000) vs 판 A = APE 그대로 · 나머지 = C1-DN 레시피(`scripts/cluster/rope/submit.sh`). 코드 점검(CPU) 통과: rope off = 수정 전과 손실·grad·인코더 출력·키 비트 동일 · rope on = APE 4 키만 빠짐 · 모든 학습 파라미터 grad 도달 · 샘플별 마스크 위치 주파수 = 샘플별 수동 계산(max|diff| 1.3e-6) · 288 입력 동작 · C1-DN → R 로드 missing 0 / unexpected = APE 4 개. **sanity 설계**: 2 ep(ep1 = 워밍업 LR 1e-6 고정 → 첫 손실 급등 크기 · ep2 = LR 2.8e-5 → 회복 속도) · MAX_VIDEOS 200(2만 쌍/ep) · 배치 16 · 같은 seed·데이터 · 요약 `python scripts/cluster/rope/summarize_log.py <log>`.

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 44466134 | mig-1g ×1 · CPU 6 · 48G | 00:50:00 | **sanity R0** — `ARM=R SUFFIX=sanity_R0 EPOCHS=2 MAX_VIDEOS=200 BATCH_SIZE_PER_GPU=16 NUM_WORKERS=6` · 확인 = Model args 에 `--rope` · init 로그 `rope: dropped APE keys`(4 개) · 첫 손실 vs A · ep2 회복 · NaN 0 · 처리량 R/A | ✅ COMPLETED 12:38–12:49 · 11m19s ≈ 0.19 MIG-1g·h · init missing 0 / unexpected = APE 4 개 · NaN 0 · MaxRSS 14 GB · **첫 손실 0.122(A 의 11 배)**: L_mB 0.044(23 배) · L_pred 0.030(16 배) · L_mA 0.0125(A 0.0000) · L_t 0.018(5 배) → ep1(LR 1e-6) 끝 0.041 → ep2(LR 2.8e-5) 끝 **0.018(A 0.011 의 1.7 배)**: L_t 0.0045(A 0.0036) · L_pred 0.0050(A 0.0017 · 2.9 배) · L_mB 0.0040(A 0.0020 · 2.0 배) · 처리량 68.6–70.0 samp/s(A 의 0.85 배) |
| 44466135 | mig-1g ×1 · CPU 6 · 48G | 00:50:00 | **sanity A** — 위와 같음 · `ARM=A` (APE · init missing 0 / unexpected 0 기대) | ✅ COMPLETED 12:38–12:48 · 10m01s ≈ 0.17 MIG-1g·h · init missing 0 / unexpected 0 · NaN 0 · MaxRSS 14 GB · 손실 0.0109 → 0.0102(ep1) → 0.0109(ep2 끝 · LR 전환 직후 0.0126 로 튐) · 80.8–82.8 samp/s |
| 44466217 | AIP 1×4 H100 · CPU 16/task | 2-00:00:00 | **🚀 R0 본학습(사용자 "추천대로")** — `ARM=R SUFFIX=R0 EPOCHS=10 BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1`(유효 배치 1024 · 41245968 선례) · 추정 ≈ 7 h · ≈ 28 GPU·h [추정 = APE 24 ÷ 0.85] · 체인 `scripts/cluster/rope/gate_chain.sh 44466217 R0 2` = ep2 ckpt 생기면 예비 관문 8 칸(mig-1g · 학습은 계속) → `gate_summary.py rope_R0_ep2` · 문턱 크게 미달이면 중단 → 다음 변형 · 예비 수치는 공학 단계 수치(판정 아님) | ⏳ PENDING (Resources · AIP 5 노드 만석) · 11-23 17:16 확인 = 대기 54 · 스케줄러 예상 시작 11-25 09:29 · 첫 체인은 세션 종료와 함께 꺼짐 → **세션 분리(`setsid nohup`)로 재실행 · 로그인 노드 olaf1** · 실행 파일 = 고정 사본 `/proj/external_group/mrg/logs/rope_gate_chain_R0_ep2.sh`(실행 중 원본 편집이 bash 읽기 위치를 깨는 것 방지 · 빈 잡 ID 가드 추가판) · 로그 `…/rope_gate_chain_R0_ep2.log` → ✅ **COMPLETED 11-24 09:21–16:22 · 7h01m31s × H100 4 = 28.1 GPU·h**(olaf-g012 · 복사 78 분 포함) · 34 분/ep · 2,280 samp/s · 학습 손실 ep2 끝 0.014 → ep10 ≈ 0.012 · EgoDex 평가 ep5 0.0154 · NaN 0 · ep10 체인 = 사본 `…/rope_gate_chain_R0_ep10.sh`(olaf1) · 로그 `…/rope_gate_chain_R0_ep10.log` |
| 44497871–44497878 | mig-1g ×1 · CPU 4(할당 8) · 48G · 8 칸 | 02:00:00 | **R0 ep2 예비 관문**(체인 자동 제출) — STEP 1 same-probe 8 칸 = libero_object · attentive · gap20 · {m_only, p_t_only} × {action, identity} × POSCTRL {none, concat} · ckpt `two_stream_v15b_rope_R0/20261124_104046/checkpoint_epoch0002.pt` · tag `rope_R0_ep2` | ✅ COMPLETED 11:55–12:02 · 5m18s–6m51s · 합 2,886 s ≈ **0.80 MIG-1g·h** · **셋 다 통과**: M motion 0.731/Δ+0.285 · M identity 0.343/잔여+0.162 · P_t motion 0.645/Δ+0.182 · P_t identity 1.000 [공학 단계 수치 · probe 1 회] |
| 44502065 | AIP 1×4 H100 · CPU 16/task | 2-00:00:00 | **🚀 A0 본학습(APE 대조 판 · 사용자 "추천대로" · R0 ep10 전 미리 제출)** — `ARM=A SUFFIX=A0 EPOCHS=10 BATCH_SIZE_PER_GPU=256 USE_SCRATCH=1` · R0 와 같은 sbatch 인자 · 공통 수정 없음 · 추정 ≈ 6 h · ≈ 24 GPU·h(41245968 선례) · 이유 = AIP 대기(R0 16 h)를 R0 ep10 대기와 겹침 · 버려질 조건 = R0 ep10 미달 + 원인이 RoPE 고유 아님 | ✅ **COMPLETED 11-24 16:22–22:23 · 6h00m17s × H100 4 = 24.0 GPU·h**(olaf-g012 · 복사 ≈ 72 분 · 학습 시작 17:35 · ≈ 28 분/ep) · 학습 손실 ep10 0.0126 · 실행 로그 `[bright]` 통계 = R0 와 같음(gain std 0.115 · ramp 비율 0.50) |
| 44528940–44528950 (8 칸) | mig-1g ×1 · CPU 4(할당 8) · 48G | 02:00:00 | **R0 ep10 예비 관문**(체인 자동 제출) — ep2 와 같은 8 칸 · ckpt `…/checkpoint_epoch0010.pt` · tag `rope_R0_ep10` | ✅ COMPLETED · 5m06s–6m30s · 합 2,803 s ≈ **0.78 MIG-1g·h** · **셋 다 통과**: M motion 0.701/Δ+0.273 · M identity 0.401/잔여+0.207 · P_t motion 0.635/Δ+0.180 · P_t identity 1.000 [공학 단계 수치 · probe 1 회] → 공학 단계 출구 |

### 2026-10-26 α §4-h LIBERO 도메인 추가학습 (dev 세션 · 사용자 확정 · `alpha_plan.md` §4-h) — 인코더·디코더 학습

**무엇**: C1-DN ep10 에서 `INIT_FROM` · 모델 인자 = C1-DN 로그(40313842) 그대로 · 데이터만 LIBERO 시연(libero_goal 제외 4 suite · 앞+손목 · gap 균등 1..20 · 전처리 = α 평가와 픽셀 동일) · 10 ep · LR 2.8e-5 · 두 판(|ΔL| 가중 유지 / 제거). 코드 = `src/datasets/libero.py` · `pretrain.py --train-data libero` · sbatch `TRAIN_DATA` · `SAMPLE_DIST` · `LIBERO_SUITES`. eval = EgoDex test(망각 감시).

| 잡 ID | 자원 | --time | 무엇 | 결과 |
|---|---|---|---|---|
| 42638323 | mig-3g ×1 · CPU 32 | 01:30:00 | **sanity 1 ep** — libero_object 만(149k 쌍) · 배치 64 · LR 2.8e-5 · SUFFIX=sanity_alpha_4h. 확인 = Model args 가 C1-DN 과 데이터 인자(max-gap 20 · uniform)만 다름 · init 로드 · 손실 하강 · NaN 0 · 처리량(본학습 시간 추정) | ✅ COMPLETED 9m15s (≈ 0.15 MIG-3g·h) · **PASS**: Model args = C1-DN 과 `--max-gap 20 --sample-dist uniform` 만 다름 · init missing 0 / unexpected 0 · 손실 0.073→0.041–0.044(L_pred 0.019→0.007 · L_t 0.024→0.014) · NaN 0 · 312 samp/s (mig-3g) · dc_offset 0.0042(C1-DN 0.0042 동일) |
| 42638341 | AIP 1×3 H100 · CPU 16/task | 2-00:00:00 | **🚀 본학습 · 가중 유지 판**(scale 1 · 기본) — 4 suite · 10 ep · 배치 341×3 · LR 2.8e-5 · SUFFIX=alpha_4h_keepw · 최소 잡 먼저(제거 판은 경과 보고 뒤). 추정 ≈ 30–35 분/ep(1.89M 쌍 · C1-DN ≈ 1,000 samp/s 기준) × 10 ≈ 5–6 h [추정] | ❌ **FAILED (OOM) 17:39–17:44 · 4m58s × 3 H100 ≈ 0.25 GPU·h** · 배치 270 까지 손실 정상(0.052→0.045 · L_pred 0.012→0.009 · NaN 0) · 원인 [확정 · 로그인 노드 재현] = hdf5 핸들 유지 시 시연 그룹 메타데이터 캐시가 샘플당 ≈ 0.55 MB 무한 증가(파일 120 개 열린 뒤에도 1,500 샘플 456→1,388 MB) × 워커 36 → 379 GB 초과 (sanity 1 랭크·16 워커도 53 GB vs EgoDex C1-DN 3 랭크 28 GB). 수정 = 원시 uint8 추출 + pread(`src/datasets/libero.py` · 메모리 평평 · 픽셀 동일 · 읽기 0.7 ms) |
| 42643211 | mig-1g ×1 · CPU 4 | 04:00:00 | **프레임 추출 1 회**(학습 0 · GPU 안 씀) — `python -m src.datasets.libero` · 4 suite × 앞·손목 → `datasets/libero/frames_libero_object_libero_spatial_libero_10_libero_90_{agentview,wrist}.u8` + `_index.json` · 확인 = 끝 줄 `done: 6000 demos, 943890 frames/cam` · core_s(한도 2 h)는 재개 불가 작업이라 피함 | ✅ COMPLETED 8m06s (≈ 0.14 MIG-1g·h) · `done: 6000 demos, 943890 frames/cam` |
| 42643212 | mig-3g ×1 · CPU 32 | 00:30:00 | **sanity 재실행(새 pread 로더)** — afterok 42643211 · 본학습 env 그대로(4 suite 기본값) · 배치 64 · 1 ep · NUM_WORKERS 16 · SUFFIX=sanity_alpha_4h_pread · **타임아웃 종료 정상** · 확인 = 손실 하강 · NaN 0 · MaxRSS ≪ 53 GB · 처리량 | ✅ TIMEOUT 30m26s (정상 · ≈ 0.5 MIG-3g·h) · **PASS**: init missing 0 / unexpected 0 · 손실 0.056→0.035–0.041(L_pred 0.013→0.006–0.007) · NaN 0 · **MaxRSS 32 GB**(옛 hdf5 로더 sanity 53 GB · 그쪽은 9 분 · 1 suite · 이쪽은 30 분 · 4 suite · 샘플 3.7 배) · 8,710 배치 × 64 / ≈ 29 분 ≈ 320 samp/s (옛 sanity 312 · mig-3g) |
| 42644405 | AIP 1×3 H100 · CPU 16/task | 2-00:00:00 | **🚀 본학습 재제출 · 가중 유지 판**(새 pread 로더 · 그 외 42638341 과 동일 env) — 4 suite · 10 ep · 배치 341×3 · LR 2.8e-5 · SUFFIX=alpha_4h_keepw · 추정 30–45 분/ep · 첫 에폭 시간·MaxRSS 확인 뒤 제거 판 | ✅ COMPLETED 00:10–03:00 · 2:49:46 × 3 H100 ≈ 8.5 GPU·h · 에폭 ≈ 17 분 · 손실 0.042 → 0.0233(ep10) · EgoDex eval 0.0265(ep5) → 0.0260(ep10) · NaN 0 · RSS 40.9 → 41.4 GB 이후 평평 · ckpt `two_stream_v15b_alpha_4h_keepw/20261027_001208/checkpoint_epoch0010.pt` |
| 42644474 | AIP 1×3 H100 · CPU 16/task | 2-00:00:00 | **🚀 본학습 · 가중 제거 판**(`V15_M_RECON_SCALE=0` · 그 외 유지 판과 동일) — SUFFIX=alpha_4h_dropw · 유지 판 첫 에폭 확인 뒤 제출 | ✅ COMPLETED 00:33–03:25 · 2:52:05 × 3 H100 ≈ 8.6 GPU·h · 손실 0.0386 → 0.0202(ep10) · EgoDex eval 0.0248(ep5) → 0.0243(ep10) · NaN 0 · RSS 43.1 GB 평평 · ckpt `two_stream_v15b_alpha_4h_dropw/20261027_003636/checkpoint_epoch0010.pt` |
| 42645596 | mig-3g ×1 · 160G | 04:00:00 | **평가 최소 칸 · 유지 판** — §4-g 합성 경로 그대로 · `ARM=star AGE=1 COMPOSE=linear` · f0 s1 · `--checkpoint` = 유지 판 ep10 · 출력 `paper_artifacts/alpha_value/r8/keepw/linear` · 확인 = ★ 재적합 동작 · 1 차 신호(합성 패치 MSE < 앵커 복사 · 나이 1 5 10 20 · 폴드 0) | ✅ COMPLETED ≈ 15 분 · ★ 재적합 MAE 15.39 · 1 차 신호(폴드 0) 앞 카메라 나이 1·5 미달(합성 0.0054/0.0050 vs 복사 0.0010/0.0046) · 10·20 통과 · 손목 전 나이 통과 · P̂ 판독 MAE 70.6–82.3(C1-DN 134–143 · 평균 예측 41.9) |
| 42645597 | mig-3g ×1 · 160G | 04:00:00 | **평가 최소 칸 · 제거 판** — 위와 같음 · 제거 판 ep10 · 출력 `r8/dropw/linear` | ✅ COMPLETED ≈ 15 분 · ★ 재적합 MAE 15.61 · 1 차 신호(폴드 0) 앞 카메라 나이 1·5 미달(합성 0.0054/0.0050 vs 복사 0.0010/0.0046) · 10·20 통과 · 손목 전 나이 통과 · P̂ 판독 MAE 64.2–74.9(C1-DN 134–143 · 평균 예측 41.9) |
| 42645798~42645805 | mig-3g ×1 · 160G ×8 | 04:00:00 | 1 차 신호 완성 = 평가 에피소드 전체 — 두 판 × 폴드 1–4 × seed 1(유지 42645798 42645799 42645800 42645801 · 제거 42645802 42645803 42645804 42645805) · 출력 `r8/{keepw,dropw}/linear` | ✅ COMPLETED 04:07–05:58 · 8 잡 합 ≈ 2.3 MIG-3g·h(13–24 분/잡) · **1 차 신호 집계(5 폴드 · 평가 에피소드 전체)**: 두 판 모두 앞 카메라 나이 1·5 미달(유지 합성 0.00534/0.00499 vs 복사 0.00098/0.00456 · 제거 0.00533/0.00499 · 5/5 폴드) · 앞 10·20 · 손목 전 나이 통과 → 사전 고정 = 도메인 미해소 · 주 읽기 없음 · C1-DN(r7) 대비 합성 오차 앞 0.0117→0.0053 · 손목 0.0080→0.0022 |

### 2026-10-26 α §4-g 합성 복원 시험 (Vault 10-26 · 사용자 확정 · `alpha_plan.md` §4-g) — 학습 0 (인코더·디코더 동결)

**무엇**: P̂_t = 사전학습 L_pred 경로 predict(P_a 보임, mask, M(a→t))(C1-DN 디코더 그대로 · 상보 보임 4 등분 · 각 위치 = 가려진 3 회 평균 · [0,1] clamp) → P 인코더 재인코딩 → ★ 판독기(실물 P_t 로 학습)에 입력 · 나이 1 5 10 20 · 출력 `paper_artifacts/alpha_value/r7/{linear,tf1}`(`value_compose_*` = 기존 npz 형식 · `patch_err_f*.npz` = ① 영역 오차용 패치 MSE · 합성 vs 앵커 복사). **★ 판독기 가중치는 r2·r6 에서 저장되지 않았음** → 같은 seed·레시피로 실물 P_t 에 재적합하고 저장된 ★ 예측 재현을 점검(결과 전 고정 기준: 폴드별 MAE 차 ≤ 0.1 스텝 ∧ 프레임 예측 상관 ≥ 0.99) · 판독기는 P̂ 를 학습에서 보지 않음(Vault 의도 "재학습 없음" 유지). 판독 칸 = 2 판독기 × 3 seed × 5 폴드 = 30.

**▶ CoMP → SC 요청 (① 영역 오차 · SC 지시 (43) §3 의 "CoMP 로 세그 export" 와 같은 건)**: alpha_v1 662 에피소드(라벨 있는 것)의 **프레임별 영역 라벨 지도** — `{src: uint8 (T, 128, 128)}` · 값 = 0 배경 · 1 팔(그리퍼 포함) · 2 다뤄지는 물체(사건 물체) · (선택) 3 그 외 물체 · 프레임 번호 = `index.json` 의 frames start/len 과 같음 · 앞 카메라 필수 · 손목은 있으면 · 렌더 비결정 함정(SC 메모: 세그는 같은 실행 이미지와만 짝)에 맞춰 export 이미지와 같은 실행의 세그일 것. 경로를 SC `cluster_sessions.md` "▶▶▶ SC → CoMP 인계" 에 기입. **접촉 소실 시각은 이미 `index.json` event.t_drop 에 있음 → 추가 불필요.** CoMP 쪽은 224 리사이즈 뒤 16×16 패치 비율로 배정(`patch_err_f*.npz` 와 결합).

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42625582 | mig-3g ×1 · 160G | 04:00:00 | 스모크 (선형 · f0 s1 · 에피소드 4 · 합성 나이 1 20) — 합성 경로 동작 · npz 형식 · 합성 vs 앵커 복사 패치 MSE | ✅ COMPLETED 58s (~0.02 MIG-3g·h) · 오류 0 · npz 생성 · 합성 패치 MSE 0.0117 ≫ 앵커 복사 0.0011(나이 1) → 로그인 노드 CPU 점검: **EgoDex 에선 같은 코드로 합성 0.0005–0.0006 ≪ 복사 0.012–0.017(정상 · 버그 아님)** · **LIBERO 에선 제자리 복원(null routing · P_t 자신)도 0.010–0.015 · 그림 = EgoDex 색(살색·베이지)으로 무너짐** · 그림 `paper_artifacts/alpha_value/r7/sanity_*.png` |
| 42625584 (+29 체인) | mig-3g ×1 · 160G ×30 | 04:00:00 | **본 30 칸** — 첫 칸 선형 f0 s1 → 성공 시 29 칸 자동(`scripts/cluster/alpha_ladder/chain_compose.sh` · 로그 `logs/alpha_compose_chain.log`) | 첫 칸 ✅ 11m19s · **★ 재현 정확(MAE 15.571 = 저장값 · 예측 상관 1.0000)** · P̂ 판독 MAE 134–143 스텝(평균 예측 바닥선 41.9 보다 나쁨 · 1 칸) → 03:18 나머지 29 칸 제출(42625607~635) · ✅ **30/30 COMPLETED**(03:06 – 04:07 · 합 6.2 MIG-3g·h) · 판정 = README Round 7 |

### 2026-10-25 α §4-f 비선형 판독기 (Vault 10-25 (4) · 사용자 확정 · `alpha_plan.md` §4-f) — 판독기만 학습 · 인코더 0

**무엇**: §4-b·§4-c 의 음성이 선형 판독기(주의 풀링 + 선형) 아래였으므로 같은 격자를 비선형 판독기 1 종으로 재판. 판독기 = 토큰 트랜스포머 1 블록(d 384 · 6 heads · MLP ×4 · dropout 0.1 · 스트림 id) → 기존 주의 풀링 → concat + [q · 과제 · 나이] → 선형(`alpha_readout.py --readout tf1`). 학습 규약(결과 전 고정 · dev 선택): 학습 폴드 에피소드 10 % 홀드아웃 조기 종료 · 인내 5 · 상한 60 ep · 최저 홀드아웃 가중치 복원 · AdamW lr 3e-4 · wd 0.05 · bf16 · 배치 256(선형 = lr 1e-3 · wd 0 · 100 ep · 조기 종료 없음 · fp32). 팔 7 × seed 3 × 5 폴드 = 105 칸 · 출력 `paper_artifacts/alpha_value/r6/{base,p2,p9,m192x2}`.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42624486 · 42624487 | mig-3g ×1 · 160G | 01:00:00 | 스모크 tf1 (★ · P+M · f0 s1 · SMOKE = 에피소드 4 · 나이 1 10 20) — 동작 · 조기 종료 · npz 형식 | ✅ COMPLETED 1m09s · 1m12s (~0.04 MIG-3g·h) · 조기 종료 작동(최저 ep 7 → 13 ep 에서 멈춤) · npz 키 선형과 동일 · NaN·오류 0 |
| 42624506 (+104 체인) | mig-3g ×1 · 160G ×105 | 04:00:00 | **본 격자 105 칸** — 첫 칸 P+M f0 s1(시간·메모리 실측) → 성공 시 104 칸 자동(`scripts/cluster/alpha_ladder/chain_tf1.sh` · 로그 `logs/alpha_tf1_chain.log`) | ⏳ 첫 칸 ✅ 12m22s(조기 종료 ep 22 · 최저 ep 16 · fit 60,055 / hold 6,373 프레임 · 48 ep) → 22:24 나머지 104 칸 제출(42624513~616) · 동시 실행 26 · ✅ **105/105 COMPLETED**(10-25 22:10 – 10-26 00시대 · 칸당 평균 7.6 분 · 합 13.3 MIG-3g·h) · 판정 = README Round 6 |

### 2026-10-24 α §4-c M 크기 사다리 — 작은 M 스모크 (Vault 10-24 · 사용자 확정 "추천대로" · `alpha_plan.md` §4-c)

**무엇**: 동결 C1-DN P 위에 작은 M(폭 d_m · 깊이 L)만 M-recon 손실로 학습하는 코드(`--m-embed-dim` · `--m-only`) 검증. 사다리(결과 전 고정) = 192×2(0.43 GF) → 128×2(0.21) → 128×1(0.11) · X = 0.562 GF. 스모크 = ① 옵션 off 손실이 수정 전 코드와 같은가 ② 192×2 + P 동결에서 grad 가 M 쪽에만 가는가(C1-DN 로드 · 모양 다른 키 건너뜀) ③ 평가 로더(`build_parvo_encoder`)가 작은 M ckpt 를 읽는가. 학습 0.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42619445 | mig-3g ×1 | 00:30:00 | 작은 M 스모크 ①②③ (`scripts/cluster/alpha_ladder/smoke_small_m.sbatch`) | ❌ FAILED 15 s — 수정 전 코드 사본에 `external/VideoMAE` 없음(import 오류) · 사본에 링크 후 재제출 |
| 42619446 | mig-3g ×1 | 00:30:00 | 같은 스모크 재제출 | ✅ COMPLETED 1m02s (~0.02 MIG-3g·h) · ① off 손실 수정 전/후 2.8732879162 동일 · ② 192×2: 새로 초기화 = M 인코더 + m_up 뿐(P·M-recon 디코더 로드) · 학습 대상 11 모듈 8.33M(디코더 포함) · grad 없는 학습 대상 0 · 동결인데 grad 0 · ③ `build_parvo_encoder` 로드 OK · M 토큰 (197, 192) |
| 42619447 | mig-3g ×1 | 00:40:00 | **sanity 학습 1 ep** — 단 1 (192×2) · `M_EMBED_DIM=192 M_ONLY=1 V11_M_DEPTH=2` + C1-DN 레시피(part1 · comp · masked anchor · floor 0.02 · 밝기 증강 · 노이즈 0.01 · 장면 gain 0.73–1.37 · 타깃 aug) · `INIT_FROM`=C1-DN ep10 · MAX_VIDEOS=200 · 배치 64 · LR 2.8e-4 · SUFFIX=sanity_alpha_ladder_m192x2. 확인 = init 로그(건너뛴 키 = M 인코더뿐) · 손실 하강 · NaN 0 · 처리량 | ❌ FAILED 59 s (~0.02 MIG-3g·h) — init 정상(건너뜀 31 = M 인코더 · 학습 8.33M) · batch 0 손실 0.0573 뒤 DDP "grad 미수신" = M 인코더 Linear/Conv(LayerNorm 은 받음). 원인 = `m_only` 진단 M full-pass(no_grad)를 M-recon 앞에 둬 autocast 가중치 캐시가 grad 없는 fp16 사본을 재사용 · 수정 = 진단 pass 를 M-recon 뒤로. 재제출 전 서브에이전트 점검(사용자 지시) |
| 42619448 | mig-3g ×1 · CPU 32 | 01:00:00 | **sanity 재제출** (서브에이전트 점검 2건 반영: 코드 = 차단 없음 · autocast 진단 재현 확인 · init 건너뛰기를 M 인코더 키로 한정 + m_only 디코더 로드 assert / 효율 = 큰 중복 없음 · 병목은 데이터 로더 → 1 프로세스 배치 1024(유효 1024 = C1-DN) · NUM_WORKERS 24 · CPU 32 · GPFS) · MAX_VIDEOS=2000(실제 I/O 노출) · PRETRAIN_DIAG=1(데이터/계산 병목 판별) · 나머지 레시피 동일 | ✅ COMPLETED 3m37s (~0.06 MIG-3g·h) · init 건너뜀 31 = M 인코더뿐 · 손실 0.066 → 0.032(L_mA 0.017→0.004 · L_mB 0.050→0.028) · NaN 0 · **1,196 samp/s · COMPUTE-bound(데이터 34 %)** → 에폭 ≈ 64 분 · 학습 후 P 150 키 C1-DN 과 비트 동일 · 디코더 60 키 갱신 |
| 42619451 | mig-3g ×1 · CPU 32 | 2-00:00:00 | **🚀 단 1 본학습 192×2 (0.43 GF)** — sanity 와 같은 설정 · 10 ep · part1 전체 · SUFFIX=alpha_ladder_m192x2. 추정 ≈ 64 분/ep × 10 ≈ 11 h (규칙 ×1.3 ≈ 14 h · 학습 잡 규칙 = 파티션 최대). 완료 후 = 판독 15 칸(앞+손목 · seed 3 × 5 폴드) → 단별 판정(§4-c) · **체인** `scripts/cluster/alpha_ladder/chain_rung.sh`(학습 COMPLETED + ep10 ckpt 확인 → 판독 1 칸 → 성공 시 14 칸 · 출력 `paper_artifacts/alpha_value/r4/m192x2` · 로그 `logs/alpha_ladder_chain_m192x2.log`) | ⏳ RUNNING 10-24 01:45 (g005) · **중간 점검(서브에이전트 14:0x) OK**: 인자·init(건너뜀 31 · assert 없음) 정상 · NaN/Traceback 0 · 에폭 손실 0.0148→0.0028(ep9) · eval ep5 0.0032 · 76–81 분/ep · ep9 ckpt P 150 키 C1-DN 과 비트 동일 · M 폭 192·2 블록·m_up 확인 · 체인 대기 중 · 디스크 46 % · ✅ **COMPLETED 14:44:55 · 12:59:28 × MIG-3g 1 ≈ 13.0 MIG-3g·h** · ep10 ckpt `two_stream_v15b_alpha_ladder_m192x2/20261024_014642/checkpoint_epoch0010.pt` |
| 42619923 | mig-3g ×1 · 160G | 04:00:00 | 판독 첫 칸 (comp · 나이 입력 · f0 s1 · 단 1 ckpt) — 체인 자동 제출 | ❌ FAILED 49 s — `build_parvo_encoder` 가 작은 M 을 `m_only` 없이 생성 → 리뷰 반영 assert(m_embed_dim ⇒ m_only)에 걸림 · 수정 = 로더가 작은 M 이면 m_only=True · 두 ckpt 로드 확인 후 체인 재시작 |
| 42619979 + 42619983~996 | mig-3g ×1 · 160G ×15 | 04:00:00 | 단 1 판독 15 칸 (comp · 나이 입력 · 앞+손목 · seed 3 × 5 폴드 · 출력 `paper_artifacts/alpha_value/r4/m192x2`) | ✅ 15/15 COMPLETED 10-24 15:11–16:0x · 칸당 9.5–24 분 · 합 ≈ 3.5 MIG-3g·h · **결과는 Vault 10-25 지시대로 경쟁자 15 칸 제출 뒤 판정 때 처음 연다** |
| 42620573 (+14 체인) | mig-3g ×1 · 160G | 04:00:00 | **§4-c 경쟁자 = 주기-9 P 전용 판독기 15 칸** (Vault 10-25 · 사용자 확정 · 단 1 결과 전) — 앵커 P만 · 나이 {1..9} 로 학습·평가(4-b 주기-2 전용과 같은 경로 · `PK=9`) · 출력 `r4/competitor_p9` · 체인 `chain_competitor.sh 9`(1 칸 → 성공 시 14 칸 · 로그 `logs/alpha_ladder_competitor_p9.log`) | ✅ 15/15 COMPLETED 10-25 01:2x–02:0x · 칸당 ≈ 6 분 · 합 ≈ 1.6 MIG-3g·h · 판정: 단 1 주 FAIL(0.0825 < 0.0972) → 사다리 종료 · README Round 4 |

### 2026-10-20 α v2 J4 — DINOv2 앞 카메라 팔 최소 1칸 (`docs/alpha_plan.md` §3 표 [DINOv2] 행 · §4 J4 · 사전 등록 격자의 남은 팔)

**무엇**: 위 10-19 판독과 같은 데이터·판독기·폴드·seed, **앞 카메라 P 만 DINOv2-base**(4-a 와 같은 `DinoP` · 196 입력 · ImageNet 정규화 = DINO 고유) · 손목 = C1-DN 그대로 · 변화 채널 = C1-DN M / raw ΔL / 없음. 토큰 차원 = 768, 짧은 토큰(C1-DN P·M 384 · raw 256)은 0 패딩(분석 1 raw 규칙) → C1-DN 팔과 판독기 차원이 달라 **J4 는 DINOv2 팔끼리만 비교**. `--p-source dino` · sbatch `DINO=1` · `--mem` 120G → 160G(768 차원 train 특징 ≈ 80 GB 예상). 판정 J4 = DINOv2+M < DINOv2+raw MAE, seed 3 범위 비중첩(`--summarize` 에 줄 추가).

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42471701 | mig-3g ×1 · 160G | 00:30:00 | 배관 스모크 (dino_comp · 폴드 0 · seed 1 · 에피소드 4 · 나이 1/10/20 · probe 2 ep) | ✅ 1m48s · 배관 통과 (특징 (1120, 784, 768) · 수치 무의미) |
| 42471702 | mig-3g ×1 · 160G | 03:00:00 | 최소 1칸 (dino_comp · 폴드 0 · seed 1 · probe 100 ep · afterok 42471701) | ✅ 25m59s (~0.43 GPU·h × MIG 1/2) · MaxRSS 80 GB · 나이 평균 MAE 15.60 (평균 예측 41.94 · 같은 폴드·seed C1-DN 칸: comp 14.93 · star 15.85 · none 15.92 · raw 16.00 — 판독기 차원 달라 참고만) · 나이 1 16.52 → 20 15.12 · huber 수렴. JSON·preds `paper_artifacts/alpha_value/ref_r1_dino/value_dino_comp_f0_s1*` (10-20 격리) |
| 42471846~42471889 | mig-3g ×1 ×44 · 160G | 01:30:00 | J4 격자 나머지 (사용자 승인 10-20) = DINOv2 앞 × 팔 {comp, raw, none} × seed {1,2,3} × 폴드 {0..4} − 위 1칸 · 제출 순서 = 팔 → seed → 폴드 (comp 14 = 42471846~859 · raw 15 = 860~874 · none 15 = 875~889) · 예상 합 ~19 MIG-h · 완료 후 `alpha_readout.py --target remaining --summarize` 로 J4 | ❌ CANCELLED (02:15 · dev) — 원격 Vault 결정(10-19 앵커 나이 = 판독기 입력 · 10-20 DINOv2 ★ 포함 60칸)과 규칙 불일치. 846~848 은 15m25s 실행 후 취소(~0.26 GPU·h × MIG 1/2 × 3) · 나머지 41 은 대기 중 취소. 위 42471702 칸도 1차 규칙(나이 입력 없음)이라 2차 격자에 쓰지 않음(참고 보존) |

### 2026-10-20 α §4-b 비용 대등 대조 — 주기-2 P (Vault 10-20 · `alpha_plan.md` §4-b · α 닫기 판정) — 최소 칸

**무엇**: 같은 연산량(스텝당 4.60 GF vs 앵커 P + M 주기 20 = 5.04 GF)의 상대 = **앵커 P만 · 나이 {1,2} 로만 학습·평가**한 전용 판독기(2차 판독기와 같은 용량·나이 입력·q·과제 공변량). `--train-ages 1 2 --ages 1 2` · sbatch `ARM=none AGE=1 P2=1` · 출력 `paper_artifacts/alpha_value/r3/value_p2_f*_s*`. 판정(결과 전 고정) = 배포 평균 사건 창 등록률(P+M 나이 1..20 균등 vs 주기-2 나이 1·2) seed 3 비중첩 · 부 = MAE. 최소 잡 규칙: 스모크 + 본 1칸 먼저 → 나머지 14칸.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42476249 | mig-3g ×1 · 48G | 00:30:00 | 스모크 주기-2 P (에피소드 4 · probe 2 ep) | ❌ CANCELLED (19:2x · 미시작 · 2.5 h 대기 — mig-3g 8 슬롯 중 7 = SC 잡 · 사용자 승인으로 mig-1g 이동) |
| 42476250 | mig-3g ×1 · 48G | 01:30:00 | 본 1칸 (afterok 249) | ❌ CANCELLED (미시작 · 위와 같음) |
| 42476702 | mig-1g ×1 · 48G | 00:30:00 | 스모크 주기-2 P (재제출 · mig-1g.10gb · GPU 10 GB 첫 시도) | ✅ 배관 통과 |
| 42476703 | mig-1g ×1 · 48G | 01:30:00 | 본 1칸 주기-2 P · 폴드 0 · seed 1 (afterok 42476702) | ✅ 나이 평균 MAE 15.54 (자동 체인 확인) |
| 42476734~42476747 | mig-1g ×1 ×14 · 48G | 01:30:00 | 나머지 14칸(seed 1..3 × 폴드 0..4 − f0s1 · 사용자 사전 허락 10-20 · 체인 자동 제출) | ✅ 14/14 COMPLETED (12–23분 · 20:1x 종료) · 최소 칸 포함 합 4.6 MIG-1g·h · 1g 에서 OOM 없음 · **판정 §4-b 주(배포 평균 사건 창 등록률) FAIL**: P+M 0.141 [0.136, 0.145] vs 주기-2 P 0.333 [0.326, 0.337] · 부(MAE) P+M 15.70 < 주기-2 P 16.64 · 표 `paper_artifacts/alpha_value/README.md` Round 3 |

### 2026-10-20 α v2 2차 격자 — 앵커 나이 = 판독기 입력 (Vault 10-19 · 사용자 확정 · `alpha_plan.md` §3·§6 2b) — 최소 칸

**무엇**: 1차와 같은 데이터·판독기·폴드·seed, 공변량 끝에 **앵커 나이 ÷ 20 스칼라**(★ = 0) 추가(`--age-input` · sbatch `AGE=1`) · 출력 `paper_artifacts/alpha_value/r2/`(1차 파일 보존) · 범위 = C1-DN 5 팔 75칸 + DINOv2 블록 4 팔(★ · +M · +raw · 만) 60칸. 사건 창 `scripts/eval/alpha_j1.py <r2 경로>`(dino_ 접두 = J4) · MAE `--summarize --age-input`(J4-J3 줄). 최소 잡 규칙: 새 경로 둘(C1-DN comp 나이 입력 · DINOv2 ★)만 먼저.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42471945 | mig-3g ×1 · 64G | 00:30:00 | 스모크 C1-DN comp 나이 입력 | ✅ 23s · 배관 통과 |
| 42471946 | mig-3g ×1 · 64G | 00:30:00 | 스모크 DINOv2 ★ 나이 입력(0) | ✅ 49s · 배관 통과 (특징 (1120, 392, 768)) |
| 42471947 | mig-3g ×1 · 64G | 01:30:00 | 본 1칸 C1-DN comp · 폴드 0 · seed 1 (afterok 945) | ✅ 20m18s · `age_input=True` 확인 · 나이 평균 MAE 14.98 (1차 같은 칸 14.93 · 평균 예측 41.94) · huber 0.00998 |
| 42471948 | mig-3g ×1 · 64G | 01:30:00 | 본 1칸 DINOv2 ★ · 폴드 0 · seed 1 (afterok 946) | ✅ 18m22s · 나이 평균 MAE 16.02 (나이 0 고정 · 곡선 1점) · huber 0.00941 |
| 42471981~42472113 | mig-3g ×1 ×133 · C1-DN comp/raw 64G · 나머지 48G · DINOv2 comp/raw 120G · star/none 64G | 01:30:00 | 2차 격자 나머지 (Vault 10-19·10-20 결정 = 즉시 재실행 · 최소 칸 통과 뒤 dev 제출) · C1-DN 74 = 42471981~42472054 (팔 comp → raw → star → none → noq · seed → 폴드) · DINOv2 59 = 42472055~42472113 (star → comp → raw → none) · 예상 합 ~45 MIG-h · 완료 후 `--summarize --age-input` + `alpha_j1.py paper_artifacts/alpha_value/r2` | ✅ 133/133 COMPLETED (03:00 제출 → 14:22 마지막 종료 · 실패 0) · 합 51.7 MIG-h (× MIG 1/2 ≈ 25.8 GPU·h) · C1-DN 칸 ~24분 · DINOv2 +M/+raw ~41–49분(MaxRSS ~80 GB < 120G) · DINOv2 ★/만 ~18–29분 · 동시 3→8칸(11:30~) · **판정: J1·J2·J3 PASS · J4(DINOv2 블록 J1·J2·J3) PASS** · comp MAE 15.70 / ★ 16.65 · 사건 창 comp 0.098 vs ★ 0.365 · 표 `paper_artifacts/alpha_value/README.md` Round 2 |

### 2026-10-19 α v2 남은 스텝 판독 — 최소 1칸 (`docs/alpha_plan.md` §3·§6-1 · 데이터 = SC export `/proj/external_group/mrg/sfa_export/alpha_v1/`)

**무엇**: SC export(시연 500 + 복구 162 · 라벨 = 남은 스텝 T−1−t · 5 폴드 · 사건 색인)를 받아, 동결 C1-DN 토큰 [앞 P_a ‖ 앞 M(a→t) ‖ 손목 P_a ‖ 손목 M(a→t)] + 공변량(q(t) 12 · 과제 one-hot)을 분석 1 attentive 판독기(타깃 = 남은 스텝 ÷ 100 · Huber δ 0.1 · train 나이 ~U{1..20})로 학습 → 홀드아웃 폴드에서 나이 1..20 MAE(스텝) + 예측 npz. 스크립트 `scripts/eval/alpha_readout.py --target remaining` · `scripts/cluster/alpha_value.sbatch` · 출력 `paper_artifacts/alpha_value/`. 정합 기준 = SC V(s) 홀드아웃 MAE 10.6~14.1 과 같은 자릿수 · 평균 예측(SC 35.1)보다 확실히 낮음.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42458738 | mig-3g ×1 · 48G | 00:40:00 | 배관 스모크 (comp · 폴드 0 · seed 1 · 집합·출처별 에피소드 4 · 나이 1/10/20 · probe 2 ep) | ✅ 26s · 배관 통과 (수치 무의미) |
| 42458739 | mig-3g ×1 · 120G | 04:00:00 | 최소 1칸 (앵커 P + CoMP M · 앞+손목 · 폴드 0 · seed 1 · probe 100 ep · afterok 738) | ✅ 17m23s (~0.29 GPU·h × MIG 1/2) · **⚠ 무효: 00:07 재export 전 파일로 실행 → 실패 복구 13 에피소드에 틀린 라벨(끝 ≠ 성공) 포함 · 아래 재제출로 대체** · train 69,309 / eval 17,925 프레임 · 나이 평균 MAE 24.2 스텝 (평균 예측 50.5) · 시연 15.0 · 복구 39.6 (주입 전 40–44 · 복구 구간 33–34 · 구간 뒤 49–50) · 나이 곡선 거의 평탄 (23.9–25.2) · 사건 창 V̂(t_inj+10) − V̂(t_inj−1) 평균: 나이 1 +21.5 → 나이 7–16 −6~−10 (라벨 차는 항상 −11). JSON·preds `paper_artifacts/alpha_value/value_comp_f0_s1*` |
| 42458817~42458890 | mig-3g ×1 ×74 · 64G(comp·raw) / 40G(나머지) | 01:30:00 / 01:00:00 | 판독 격자 (사용자 승인 10-19 · J1 분모는 팔 비교 열기 전 Vault 확정) = 팔 {comp, raw, star, none, noq} × seed {1,2,3} × 폴드 {0..4} − 위 1칸 · 제출 순서 = 팔 → seed → 폴드 (comp 14 = 42458817~42458830 · raw 15 · star 15 · none 15 · noq 15 = …42458890) · 예상 합 ~14 잡·h, 8칸 동시면 벽시계 ~2 h | ❌ 74/74 FAILED 14–37s (~0.3 잡·h 미만) — SC 가 00:07 export 재작성(실패 복구 13 = `labeled=false` · 라벨 키 없음) → KeyError. 수정 = 라벨 없는 에피소드 학습·평가 제외 |
| 42458908 | mig-3g ×1 · 48G | 00:40:00 | 재제출 배관 스모크 (라벨 없는 에피소드 제외 수정 확인) | ✅ 13s |
| 42458909~42458983 | mig-3g ×1 ×75 · 64G(comp·raw) / 40G(나머지) | 01:30:00 / 01:00:00 | 판독 격자 재제출 (afterok 908) = 팔 {comp, raw, star, none, noq} × seed {1,2,3} × 폴드 {0..4} 전부(무효 1칸 포함) · 순서 = 팔 → seed → 폴드 (comp 909~923 · raw 924~938 · star 939~953 · none 954~968 · noq 969~983) · 예상 ~14 잡·h · 벽시계 ~2 h | ✅ 75/75 COMPLETED 00:36–03:33 · 합 22.7 잡·h × MIG 1/2 · 평균 comp 31.8m · raw 23.7m · star 9.1m · none 12.4m. 공통 프레임(t ≥ 20) 나이 평균 MAE seed 범위: ★ [16.73, 16.83] · M [15.89, 16.07] · raw [16.58, 16.98] · P만 [17.01, 17.17] · P만 q 없음 [17.27, 17.33] → J3 통과 · J2 MAE 쪽 통과 · J1 미개봉 |

### 2026-10-17 α 선행 판독 4-a·4-b (`docs/alpha_plan.md` §4 · 현 C1-DN · 판독기 = 분석 1 그대로)

**무엇**: Fuse 없이 [앵커 P 토큰(나이 a) ‖ 앵커→t 누적 변화 채널 한 장]을 분석 1 attentive 판독기(stream별 pool · 손 위치 RFF 공변량)로 직접 학습 → 나이 1..20 위치 너머 몫 + 같은 특징 릿지로 a_{t−1}·움직임 R². 칸 = P {C1-DN, DINOv2} × 변화 {CoMP M, raw ΔL, 없음} × seed {42,1,2} = 18잡. 스크립트 `scripts/eval/alpha_readout.py` · `scripts/cluster/alpha_readout.sbatch` · 출력 `paper_artifacts/alpha_readout/`. **최소 1칸 먼저**: C1-DN+M seed 2 — 정합 점검 = pos_only가 v4 object s2(나이 1/10/20 = 0.385/0.518/0.513)와 일치.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42295170 | mig-3g ×1 | 04:00:00 | 최소 1칸 · libero_object · ckpt+comp · seed 2 | ✅ 10m56s (~0.09 GPU·h, MIG 1/2). **정합 ✓** pos_only 나이 1/10/20 = 0.385/0.518/0.513 (v4 s2와 동일). 위치 너머 몫 나이 1/5/10/20 = 0.333/0.321/0.286/0.255 · 나이 평균 0.293 (v4 P+M 곡선 .352/.380/.326/.274보다 약간 낮음 · v3 20×1 0.271). 릿지 나이 평균 a_(t−1) 0.860 · 움직임 0.842 |
| 42295546~42295562 | mig-3g ×1 ×17 | 04:00:00 | 나머지 17칸 (C1-DN·DINOv2 P × CoMP M·raw ΔL·없음 × seed 42/1/2, 위 1칸 제외) · ID↔칸: 546=ckpt+comp:s42 · 547=ckpt+comp:s1 · 548=ckpt+raw:s42 · 549=ckpt+raw:s1 · 550=ckpt+raw:s2 · 551=ckpt+none:s42 · 552=ckpt+none:s1 · 553=ckpt+none:s2 · 554=dino+comp:s42 · 555=dino+comp:s1 · 556=dino+comp:s2 · 557=dino+raw:s42 · 558=dino+raw:s1 · 559=dino+raw:s2 · 560=dino+none:s42 · 561=dino+none:s1 · 562=dino+none:s2 | ✅ 17/17 COMPLETED 7–16m/잡 (합 ~3.4 GPU·h × MIG 1/2). **판정 ⓐ PASS** — 나이 평균 위치 너머 몫 DINOv2+M 0.299 [0.294, 0.307] vs DINOv2+raw 0.278 [0.275, 0.286] (간격 0.008 · seed 범위 = 판독기 초기화 변동만). ⓑ C1-DN+M 0.293 vs raw 0.201 비중첩. 표 `paper_artifacts/alpha_readout/README.md` |

### 2026-10-18 α 파일럿 진단 — 결정적 행동 롤아웃 (사용자 10-18: "매 스텝 추론이 청크보다 노이지한 탓?")

**무엇**: 파일럿 학습 ckpt 그대로, 롤아웃만 `--deterministic`(행동 = GMM 가중치 최대 성분의 평균, 기본은 `dist.sample()`). 학습 없음. 가설 = 매 스텝 무작위 추출 떨림이 ★ 성공률을 깎는다 → 결정적 ★가 크게 오르면 지지. ★ 먼저(최소 칸), 성공 시 나머지 세 팔. mig-1g · 100 ep · 롤아웃 seed 7. 판정 규칙 없음(진단).

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42442824 | mig-1g ×1 (osmesa) | 12:00:00 | ★ 결정적 | ✅ 48m · **SR 0.73** (추출 0.81) |
| 42442825 · 42442826 · 42442827 | mig-1g ×1 ×3 | 12:00:00 | P+M / P만 / mo 결정적 (afterok 42442824) | ✅ 28–35m (4잡 합 ~2.4 GPU·h × MIG 1/7). 결정적 SR: P+M **0.67** (추출 0.61) · P만 **0.95** (0.93) · mo 0.79 (0.81). **노이즈 가설 지지 안 됨** — ★가 오르지 않고(0.81 → 0.73) 팔 순서 불변 |

### 2026-10-18 E1 판정 — STEP 1 same-probe 8칸 (`alpha_plan.md` §2 통과 기준 · 결과 전 고정)

**무엇**: E1 ep50 ckpt · C1-DN 재측정(09-28 `fdn_*`)과 같은 설정: libero_object · attentive · gap20 · {m_only, p_t_only} × {action, identity} × POSCTRL {none, concat}. **통과** = M motion 위치 너머 몫 ≥ 0.27 ∧ P identity ≥ 0.99 ∧ M identity 잔여 ≤ 0.291 (C1-DN 0.241 + 0.05). 미달 → α 전체 현 C1-DN (E1은 부록 관찰). mig-3g 포화 → mig-1g.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42442528–535 | mig-1g ×1 ×8 | 01:00:00 | e1p_{m,pt}_{act,id}{,_pos} | ✅ 4–6m/잡 (~0.1 GPU·h). raw / Δ(위치 너머, 대조 0.579·0.314): M motion 0.773 / **+0.322** (≥0.27 ✓) · P identity **1.000** (✓) · M identity 0.477 / **+0.312** (≤0.291 ✗) · P_t motion 0.483 / +0.159. **사전 고정 판정 = 불통과 → α 전체 현 C1-DN, E1은 부록 관찰.** 관찰: M−P motion Δ 격차 C1-DN 1.5× → E1 2.0×(P가 motion을 덜 담음) · M identity 누설은 증가 |

### 2026-10-17 α ④ 파일럿 — copycat 실측 (`alpha_plan.md` §5-1 · 판정 결과 전 고정)

**무엇**: 표준 LIBERO BC-T(두 카메라 · attentive · seq 10 · 50ep · batch 32 · lr 1e-4 · AMP · aug-on · 시연 전부) · C1-DN ep10 · libero_object · seed 0 · 10 과제 × 10 trial. 팔 = ★(매 스텝 P) · P+M(앵커 20스텝) · P만(앵커 20스텝). 앵커 팔: 학습 창 배정 = **주기형(배포 모양 그대로, 10-17 사용자 동의)** · 일관성 손실 λ=1 · 앵커 나이는 정책 입력 아님. 롤아웃 앵커 팔 = 모드 A k=20. 처분 표(§5-1): P+M ≥ ★−0.15 → 본 격자 / P+M < P만 → copycat → DART 한 번 / 둘 다 ★−0.15 미만 & P+M ≥ P만 → 상태 손실, 본 격자 진행. 시간 선례: E3 데모 10 학습 45–52분 → 시연 전부 ~4h(★) · 앵커 팔 ~1.7×(스모크).

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42424986 | AIP H100 ×1 | 2-00:00:00 | 학습 ★ · SUFFIX alpha_pilot_star | ✅ 2h13m (20:23→22:36, ~2.2 GPU·h) |
| 42424987 | AIP H100 ×1 | 2-00:00:00 | 학습 P+M · SUFFIX alpha_pilot_pm | ✅ 4h56m (22:36→03:32, ~4.9 GPU·h · ★의 2.2×) |
| 42424988 | AIP H100 ×1 | 2-00:00:00 | 학습 P만 · SUFFIX alpha_pilot_p | ✅ 3h51m (~3.9 GPU·h) |
| 42424989 · 42424990 · 42424991 | mig-3g ×1 ×3 (osmesa) | 12:00:00 | 롤아웃 100 ep (afterok 각 학습) · ★ / P+M k=20 / P만 k=20 | ★ ✅ 36m · **SR 0.75 (75/100)** · 과제별 1.0/0.6/1.0/0.5/0.8/0.7/0.7/0.8/0.6/0.8 → 처분 문턱 ★−0.15 = 0.60 · P+M · P만 롤아웃(42424990·991)은 mig-3g 9h 대기(타 사용자 점유) → **10-18 12:55 취소(0 GPU·h)**, mig-1g로 재제출(아래) |
| 42442524 · 42442525 · 42442526 · 42442527 | mig-1g ×1 ×4 (osmesa) | 12:00:00 | **파일럿 롤아웃 재제출 (mig-1g, 네 팔 같은 파티션)** — ★ 재실행 / P+M k=20 / P만 k=20 / mo k=20 · 100 ep. ★는 mig-3g 결과(0.75)와 함께 기록, 판정은 같은 파티션 값 우선. 렌더러 osmesa 동일(GPU는 정책 추론만) | ✅ 29–46m/잡 (합 ~2.5 GPU·h × MIG 1/7). **SR (100 ep, seed 0)**: ★ 0.81 (mig-3g 첫 실행 0.75 — 같은 ckpt 롤아웃 변동 ±0.06) · **P+M 0.61** · **P만 0.93** · mo 0.81. 과제별 P+M 0.8/0.4/1.0/0.8/0.3/1.0/0.1/0.6/0.2/0.9 · P만 0.9/1.0/1.0/0.8/0.9/1.0/0.8/0.9/1.0/1.0 · mo 0.7/0.6/1.0/0.9/0.4/1.0/0.8/0.9/1.0/0.8 · P 인코딩 P+M 2230 / P만 1744 / mo 1934 (★ = 매 스텝). **사전 고정 처분 (★ = 같은 파티션 0.81, 문턱 0.66)**: P+M 0.61 < 0.66 ∧ P+M < P만 → **copycat 행 → DART 한 번** |
| 42425434 → 42425435 | mig-3g ×1 → mig-3g (osmesa) | 00:40:00 → 01:00:00 | **참조 팔 "앵커 P 한 번 + 스텝마다 M만"(mo, 사용자 10-17) GPU 스모크** — 창 10칸 = 카메라별 누적 M만 · 현재 앵커 P = 시간축 맨 앞 가상 시점 토큰 1개 · CPU 스모크 통과(★·기존 팔 비트 동일 · 롤아웃≡학습) · 롤아웃 task0×2 k=20 | ✅ 학습 24s · 롤아웃 1m09s (~0.03 GPU·h) |
| 42425436 → 42425437 | AIP H100 ×1 → mig-3g (osmesa) | 2-00:00:00 → 12:00:00 | **파일럿 mo 칸** (afterok 스모크 롤아웃) · SUFFIX alpha_pilot_po · 롤아웃 10×10 k=20 · 판정 없음(참조). ⚠ 창이 앵커 교체에 걸치면 교체 전 칸의 M 기준 P가 없음(설계상 한계) | 학습 ✅ 4h48m (~4.8 GPU·h) · 롤아웃 42425437 mig-3g 대기 → 취소, mig-1g 재제출 |

### 2026-10-17 α ③ 정책 앵커 규약 — GPU 스모크 (`alpha_plan.md` §3 · 두 카메라)

**무엇**: 신규 플래그(`--anchor-front/--anchor-wrist {now,p,pm,praw}` · `--front-p` · `--anchor-window` 기본 periodic · `--anchor-consistency 1.0` · 롤아웃 `--anchor-mode period|distance --anchor-k`)의 GPU 경로 점검. CPU 스모크 통과(★ HEAD 비트 동일 · 6팔 forward/backward · 롤아웃↔학습 경로 차 ≤1.2e-6 · P 인코딩 횟수 일치). C1-DN ep10 · libero_object task 0 · 1 epoch · 20 배치 · 기록할 것 = ★ vs 앵커 팔 스텝당 시간(본 격자 --time 산정). 롤아웃 = 1 과제 × 2 trial.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42418046 | mig-3g ×1 | 00:40:00 | ★ (매 스텝 P · `motion_source=none`) · SUFFIX alpha_smoke_star | ✅ 28s · 20배치 7s |
| 42418047 | mig-3g ×1 | 00:40:00 | P+M (두 카메라 pm) · SUFFIX alpha_smoke_pm | ✅ 34s · 20배치 12s (★의 ~1.7× = 일관성 항 정책 forward 2회 + 프레임 30장) · cons 0.0006 |
| 42418048 | mig-3g ×1 | 01:00:00 | 롤아웃 P+M · 모드 A 주기 k=20 (afterok 42418047) | ✅ 1m18s · JSON 저장(…_period20) |
| 42418049 | mig-3g ×1 | 01:00:00 | 롤아웃 P+M · 모드 B 거리 d=20 (afterok 42418047) | ✅ 1m22s · JSON 저장(…_distance20) |

### 2026-10-17 α 선행 판독 — 손목 칸 (`alpha_plan.md` 10-17 (2) 개정: 두 카메라 같은 규약)

**무엇**: 위 앞 카메라 판독과 같은 스크립트·판독기·split, 카메라만 `eye_in_hand_rgb` (`--view`, TAG 접미사 `_wrist`). C1-DN P × {CoMP M 누적, raw ΔL, 없음} × seed 42/1/2 = 9칸. 판정 없음(보고) — 앞 카메라와 나이 곡선 비교 + 손목 a_(t−1) 프로브. 첫 칸 성공 시에만 나머지 8칸 시작(afterok).

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42413437 | mig-3g ×1 | 04:00:00 | 손목 최소 1칸 · ckpt+comp · seed 42 | ✅ 10m49s |
| 42413438~42413445 | mig-3g ×1 ×8 | 04:00:00 | 나머지 8칸 (afterok 첫 칸) · 438=comp:s1 · 439=comp:s2 · 440=raw:s42 · 441=raw:s1 · 442=raw:s2 · 443=none:s42 · 444=none:s1 · 445=none:s2 | ✅ 8/8 COMPLETED 6–10m (9칸 합 ~1.3 GPU·h × MIG 1/2). 나이 평균 위치 너머 몫 손목 M 0.345 vs raw 0.288 vs 없음 0.278 (M > raw 비중첩). 표 `paper_artifacts/alpha_readout/README.md` 손목 절 |

### 2026-10-17 E1 — 증강 포함 scratch 본학습 (α 0층 인코더 · `docs/alpha_plan.md` §2 · 레시피 `claim_spine_v2.md` §5)

**무엇**: C1-DN 증강(쌍 공유 장면 gain U[0.73,1.37] · 프레임별 C1 밝기 증강 · M 타깃 = 밝기 보존·잡음 제거 ΔL)을 **처음부터 50ep**, M 입력 잡음을 가우시안 하나 → **종류 묶음**(샘플별 균등 1종: gaussian · shot σ√x · read = 블러(σ1px) 후 std 재조정 · jpeg). 세기 σ~U[0,0.01] 유지. **jpeg 품질 U{85..100}** = dev 보정(EgoDex part1 프레임 16장 휘도 RMS: q95 0.004 · q85 0.008 vs gaussian σ0.01 0.0067 — 같은 자릿수로 맞춤). 신규 플래그 `--m-noise-kinds` · `--m-noise-jpeg-quality` (sbatch `M_NOISE_KINDS` · `M_NOISE_JPEG_Q`), 기본값 = 기존 경로 그대로. 나머지 = C1 submit line(part1 · ViT-S 384/6 · m6 · no-Sobel · pair · comp · floor 0.02 · LR 2.8e-4 · 유효 배치 1024).
**sanity 게이트 (refinement_floor_plan §3.4)**: ① 스모크 = 기본값(off · C1-DN 설정) 손실이 수정 전 코드(HEAD worktree `/proj/external_group/mrg/tmp_aavrl_e1_head`)와 일치 + 4종 forward/backward ② 1ep(MAX_VIDEOS=1000): L_mB 자리(C1 sanity 0.044/0.040 @500/1000) · L_mA 양수 · dc_offset vs motion_absdl 같은 자릿수.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 42294782 | mig-1g ×1 | 00:20:00 | 스모크 (`scripts/cluster/e1/smoke_e1.sbatch`) | ❌ FAILED (수 분 · ~0.01 GPU·h) — HEAD worktree에 git 미추적 `external/VideoMAE` 없어 import 실패(환경, 코드 무관) → 심볼릭 링크 후 재제출 |
| 42294783 | mig-3g ×1 | 00:40:00 | sanity 1ep (afterok 42294782) | ❌ 의존성 불충족 → scancel (0 GPU·h) |
| 42294813 | mig-1g ×1 | 00:20:00 | 스모크 재제출 | ❌ FAILED 55s — parity 통과 후 e1 모드에서 `decode_jpeg`가 CUDA 바이트 거부 → 바이트를 CPU로 옮겨 GPU 디코딩하도록 수정 |
| 42294814 | mig-3g ×1 | 00:40:00 | sanity (afterok 42294813) | ❌ scancel (0 GPU·h) |
| 42294849 | mig-1g ×1 | 00:20:00 | 스모크 3차 | ❌ FAILED ~1m — C1-DN parity 일치(2.9991598129) · nvjpeg 인코딩이 MIG에서 실패('image encoding failed: 8') → JPEG를 CPU 인코딩·디코딩으로 변경 · 스모크 로그 잘림(`tee /dev/stderr`) 수정 |
| 42294850 | mig-3g ×1 | 00:40:00 | sanity | ❌ scancel (0 GPU·h) |
| 42294876 | mig-1g ×1 | 00:20:00 | 스모크 4차 | ✅ PASS ~2m — parity off 3.0025758743 · C1-DN 2.9991598129 (수정 전 코드와 비트 동일) · e1 forward/backward OK · 종류별 휘도 RMS(σ 0.01, 무작위 픽셀 입력) gaussian 0.0066 · shot 0.0047 · read 0.0067 · jpeg 0.015(무작위 픽셀 = JPEG 최악; EgoDex 실측 0.002–0.008) |
| 42294877 | mig-3g ×1 | 00:40:00 | sanity 1ep (afterok 42294876) · batch 64 · SUFFIX=sanity_e1 · 처리 속도 = C1 sanity 6m17s와 비교(CPU JPEG 비용) | ✅ 11m12s (~0.09 GPU·h, MIG 1/2). **게이트 손실 기준 PASS**: L_mB @500/1000 = 0.041/0.038 (C1 sanity 0.044/0.040) · L_mA 0.0026→0.0016 양수 · dc_offset 0.0039 / motion 0.1075 — 타깃 = 밝기 보존(aug)이라 DC 오프셋은 잡음만 반영, C1-DN 본학습 0.0042/0.106과 같음(§3.4 '같은 자릿수' 기준은 C1 clean 타깃 전제). Model args에 `--m-noise-kinds gaussian shot read jpeg` 확인. ⚠ **속도 1.8×**(C1 sanity 6m17s) → 원인 계측 |
| 42295216 | AIP H100 ×1 | 00:15:00 | 잡음 종류별 소요 시간(배치 128) + nvjpeg GPU 인코딩이 전체 H100에선 되는지 (`scripts/cluster/e1/time_noise.sbatch`) | ✅ 11s (~0.003 GPU·h). gaussian 0.7 · shot 0.8 · read 1.3 · **jpeg(CPU) 136 ms**/배치 128 → 스텝당(4회 호출) ~170 ms 추가 = 1.8× 원인. nvjpeg GPU 인코딩은 전체 H100에선 작동(실패는 MIG 전용) · 첫 호출 945 ms/32장(초기화 포함) |
| 42295238 | AIP H100 ×1 | 00:15:00 | 같은 계측 + 예열 후 nvjpeg 반복 측정 | ✅ <1m. nvjpeg 예열 후 5.8 ms/32장 (CPU 137 ms/128장 대비 ~6×) |
| 42295241 | AIP H100 ×1 | 00:15:00 | nvjpeg 우선·실패 시 CPU 경로로 재계측 | ✅ <1m. 모델 안에서 nvjpeg 실패 지속 + CPU 전환 플래그가 안 남음(연쇄 대입 버그) |
| 42295259 | AIP H100 ×1 | 00:15:00 | nvjpeg 진단 (`debug_jpeg.sbatch`) | ✅ <1m. **q 85/90/95 성공 · q 99/100 실패**('image encoding failed: 8') → MIG 실패도 같은 원인 추정. 텐서 형태 무관. → **jpeg 품질 U{85..95}로 축소**(EgoDex 휘도 RMS 0.004–0.008) · 플래그 버그 수정 |
| 42295284 | AIP H100 ×1 | 00:15:00 | 수정 후 재계측 (본학습 의존 조건) | ✅ <1m. 모델 내 nvjpeg 경로 작동(CPU 전환 없음) · jpeg 31 ms/배치 128 · 섞인 4종 9.0 ms/호출(CPU 경로 42 ms) → 배치 256·4회/스텝 ≈ +70 ms/스텝 |
| 42295585 | **AIP 1×4 H100** (32 CPU/task) | 2-00:00:00 | **🚀 E1 본학습** (afterok 42295284 — 재계측에서 nvjpeg 경로 확인 안 되면 시작 전 취소) · C1 submit line + C1-DN 증강(`M_NOISE_MAX=0.01 BRIGHT_TARGET=aug BRIGHT_SCENE_GAIN="0.73 1.37"`) + `M_NOISE_KINDS="gaussian shot read jpeg"`(jpeg q 85–95) · **scratch 50ep** · 배치 256/GPU×4 = 유효 1024(C1과 동일) · LR 2.8e-4 · `USE_SCRATCH=1` · 1노드 = C2 선례(18h49m, 75 GPU·h). SUFFIX=e1_scratch_aug. 예상 ~20–24h ≈ 80–100 GPU·h. 통과 기준(결과 전 고정) = `alpha_plan.md` §2 | ✅ **COMPLETED** 10-17 07:51 → 10-18 12:16, **1-04:24:47 × 4 GPU = 113.7 GPU·h** (stage-in 70분 포함). 50ep 완주, NaN 0, nvjpeg 전환 0. 최종 train 0.0135 / eval 0.0214 (ep6·ep24 일시 상승 후 회복). ckpt `two_stream_v15b_e1_scratch_aug/20261017_090108/latest.pt`(epoch 50) |

### 2026-10-10 관측기 v5 — 데이터 통계 없는 정규화 (Vault 3차 결정 10-10, 사용자 확정)

**무엇**: `observer_fuse_v4.py --norm ln` = Fuse 입력 = 동결 토큰 그대로 → Fuse의 토큰별 LayerNorm(inp[0], 학습 affine) · 복원 타깃 = 원본 토큰 · 손실 스케일 = 타깃 흐름별 전역 스칼라 1개(train 토큰 제곱 평균; 패치·차원별 통계 없음) · z 표준화 제거(인계 `z_stats=None`, z 스케일은 메타 참고값) · 나머지 v4 그대로 · 진입점 `ObserverV4` 인터페이스 유지(version 5). v3·v4 = "관측기 분석 1(패치별 표준화 판)" 봉인(README 상단).
**실행 계획**: 스모크 → goal × seed 3(42/1/2) × {CoMP M, raw ΔL} = 6잡 · P+P 전용 참조 없음 · 나이 1~20 곡선 · k=20은 v4 seed 2와 병기(정합 아님).
**인계 조건 (결과 전 고정, Vault)**: k=20 위치 너머 P+M 몫 CoMP M > raw ΔL, seed 범위 비중첩 → 중앙값 seed(k=1~20 평균 P+M 위치 너머 몫 기준) → `paper_artifacts/observer_fuse/ckpt/goal_c1dn_v5_handoff.pt` SC 인계. 겹침·역전 → 인계 없이 보고.
**진단 (a)**: object v4 Fuse를 goal에 **goal 통계로** 재판독(학습 0) — v3 전이(object 통계)의 붕괴가 전처리 몫인지 Fuse가 장면을 외운 몫인지 분리.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41468140 | mig-3g ×1 | 06:00:00 | v5 스모크 — goal 40 demos · 1500스텝 · k 1·5·20 · 인계 내보내기 시험(tmp) | ✅ 5m02s · 손실 하강(P 0.14→0.05, 전역 스케일 P 0.381 · M 0.498) · ⚠ **z가 입력 무시**: 위치 너머 P+P/P+M/앵커만 −0.02~+0.01로 서로 같음(같은 예산 v4 표준화판 k=20 P+P +0.147) — 10-09 표준화 도입 원인과 같은 증상 의심 · 인계 내보내기 경로 ✅ |
| 41468141 | mig-3g ×1 | 06:00:00 | 진단 (a) — TAG `diag_v4obj_on_goal_goalstats` (object v4 Fuse + goal 통계, k 1·5·10·20) | ✅ 2m30s · 위치 너머 k=20 P+P +0.082 / P+M -0.009 (v3 전이·object 통계 P+P +0.087 / P+M −0.156 · goal 자체 v4 +0.195/+0.194) → 전이 붕괴는 통계보다 **Fuse가 suite를 외운 몫** [잠정 · seed 1] |
| 41468156 | mig-3g ×1 | 06:00:00 | **v5 최소 1칸** — TAG `v5_goal_c1dn_s42` 전체 데이터·수렴 학습 · 로그에 붕괴 지표 추가 | ✅ 59m51s · 멈춤 20500 · 초반 2000스텝 z 붕괴(퍼짐 0.001) 후 탈출 → 퍼짐 0.34 · 위치 너머 P+M k=1/5/10/20 +0.157/+0.184/+0.173/+0.136 (v4 seed2 k=20 +0.194) → 정상, 나머지 5잡 제출 |
| 41468932 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dn_s1` | ❌ CANCELLED 1분 내 — 인계 내보내기 옵션 누락, 재제출 |
| 41468937 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dn_s1` 재제출 + 후보 인계 `ckpt/cand_v5_goal_c1dn_s1_handoff.pt` | ❌ CANCELLED 6–9분 (사용자 10-10: 멈춤 규칙 patience 4→10으로 6칸 재실행) |
| 41468933 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dn_s2` | ❌ CANCELLED 1분 내 — 인계 내보내기 옵션 누락, 재제출 |
| 41468938 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dn_s2` 재제출 + 후보 인계 `ckpt/cand_v5_goal_c1dn_s2_handoff.pt` | ❌ CANCELLED 6–9분 (사용자 10-10: 멈춤 규칙 patience 4→10으로 6칸 재실행) |
| 41468934 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dnraw_s42` | ❌ CANCELLED 6–9분 (사용자 10-10: 멈춤 규칙 patience 4→10으로 6칸 재실행) |
| 41468935 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dnraw_s1` | ❌ CANCELLED 6–9분 (사용자 10-10: 멈춤 규칙 patience 4→10으로 6칸 재실행) |
| 41468936 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dnraw_s2` | ❌ CANCELLED 6–9분 (사용자 10-10: 멈춤 규칙 patience 4→10으로 6칸 재실행) |

**멈춤 규칙 변경 (10-10 사용자 승인, raw ΔL 결과 전 · 6칸 동일 적용)**: 첫 칸이 손실 최저 18.5k 뒤 4회 정체로 20.5k에서 멈췄으나 z 퍼짐 계속 상승·직전 2500스텝 −7% → 짧은 정체에 걸린 것으로 판단. **patience 4 → 10**(개선 없는 연속 확인 10회 = 5000스텝), 상한 6만·min_rel 0.5% 그대로. 기존 첫 칸 결과는 `v5p4_goal_c1dn_s42.json`(ckpt `…/observer_fuse/v5p4_goal_c1dn_s42/`)로 보존 · 판정에는 patience 10 6칸만 사용.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41468963 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dn_s42` (patience 10) + 후보 인계 `ckpt/cand_v5_goal_c1dn_s42_handoff.pt` | ❌ CANCELLED ~37분 (밝기 차이 칸 v5 학습 실패 → 타깃 방식 전면 수정, 사용자 10-10) |
| 41468964 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dnraw_s42` (patience 10) | ✅ 멈춤 14500 · **학습 실패(z 붕괴)**: M 복원 손실 0.975 고정(=0 예측) · z 퍼짐 ≤0.04 · 위치 너머 P+P/P+M/앵커만 모두 ≈0 (k=20 P+M -0.010) → 비교 무효 |
| 41468965 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dn_s1` (patience 10) + 후보 인계 `ckpt/cand_v5_goal_c1dn_s1_handoff.pt` | ❌ CANCELLED ~37분 (밝기 차이 칸 v5 학습 실패 → 타깃 방식 전면 수정, 사용자 10-10) |
| 41468966 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dnraw_s1` (patience 10) | ✅ 멈춤 14500 · **학습 실패(z 붕괴)**: M 복원 손실 0.975 고정(=0 예측) · z 퍼짐 ≤0.04 · 위치 너머 P+P/P+M/앵커만 모두 ≈0 (k=20 P+M +0.002) → 비교 무효 |
| 41468967 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dn_s2` (patience 10) + 후보 인계 `ckpt/cand_v5_goal_c1dn_s2_handoff.pt` | ❌ CANCELLED ~37분 (밝기 차이 칸 v5 학습 실패 → 타깃 방식 전면 수정, 사용자 10-10) |
| 41468968 | mig-3g ×1 | 06:00:00 | TAG `v5_goal_c1dnraw_s2` (patience 10) | ❌ CANCELLED ~37분 (밝기 차이 칸 v5 학습 실패 → 타깃 방식 전면 수정, 사용자 10-10) |

**v5 원사양(원본 토큰 타깃) = 밝기 차이 칸 학습 실패 → 비교 무효, 인계 보류 (10-10)**: 밝기 차이 입력·타깃이 정지 패치에서 정확히 0이라 통계 정규화 없이 '0 예측'이 쉬운 해 → Fuse 전체가 평균 출력에 갇힘(P+P까지 0). 사용자 결정: **타깃 방식 전면 수정**, 데이터 통계 없이. 후보 = ① `--target-mode token`(타깃 토큰별 정규화: 토큰 자기 채널 평균·표준편차만, MAE norm-pix식) ② `--target-mode anchor_rel`(P 타깃 = P(t) − P(앵커), 샘플 내 차이). **선별 시험(결과 전 고정)**: 전체 데이터 6000스텝·조기 멈춤 없음 · 2방법 × {CoMP M, raw ΔL} · **통과 = 두 칸 모두 z 퍼짐 > 0.1 AND k=20 위치 너머 P+P > 0.05** · 둘 다 통과면 ①(원본 토큰 복원 사양에 더 가까움) · 둘 다 실패면 보고. 선택된 방법으로 6칸 수렴 재실행 → 인계 조건 판정.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41469033 | mig-3g ×1 | 06:00:00 | TAG `scr_token_c1dn` | ✅ 17m33s · z 퍼짐 0.102 ✓ · k=20 P+P 위치 너머 +0.033 ✗ · **P+P=P+M=앵커만 값 동일** = z가 앵커만 반영 |
| 41469034 | mig-3g ×1 | 06:00:00 | TAG `scr_token_c1dnraw` | ✅ 12m47s · z 퍼짐 0.029 ✗ · k=20 +0.008 ✗ · M 손실 0.213 고정 |
| 41469035 | mig-3g ×1 | 06:00:00 | TAG `scr_anchor_rel_c1dn` | ✅ 17m31s · z 퍼짐 0.009 ✗ · k=20 −0.005 ✗ · P(상대) 손실 1.06 고정(=0 예측보다 나쁨) |
| 41469036 | mig-3g ×1 | 06:00:00 | TAG `scr_anchor_rel_c1dnraw` | ✅ 12m46s · z 퍼짐 0.001 ✗ · k=20 −0.004 ✗ · 완전 붕괴 |

**선별 판정 (사전 고정 규칙) = 두 방법 모두 실패 → 보고.** 토큰별 정규화는 우리 M 칸도 z가 앵커만 담음(세 조건 값 동일) · 앵커 상대는 두 칸 모두 붕괴(P+P 입력에서 '현재 − 앵커'는 복사만 하면 되는데도 손실 1.06 = Fuse 병목이 패치별 미세 차이를 못 통과). 원본 토큰 타깃(v5 원사양)은 우리 M만 ~2500스텝 뒤 붕괴 탈출, 밝기 차이는 1.45만 스텝까지 미탈출.




### 2026-10-10 희소 M 계측 (종합 지시 ③)

**무엇**: M 인코더를 실제로 변한 패치(패치 평균 |ΔL| > τ = 1/255)만으로 돌려 연산을 줄일 수 있는지. (a) 0 아닌 패치 비율 분포(object·goal, 5프레임 격자 조각 · 부분 조각 1~4 · 20프레임 same-probe 쌍) (b1) same-probe M(m_only·attentive·gap20, action·identity) 전체 vs 희소 인코딩 (b2) v3 Fuse(c1dn seed 2) 위치 통제 판독 전체 vs 희소 (c) 희소 M FLOPs 기대값. **유지 판정(결과 전 고정)**: 짝 차이(전체 − 희소)의 데모 부트스트랩 95% CI가 0 포함. 빈 조각 = |ΔL| 최대 패치 1개 유지 · (b2) 표준화 통계 = 전체 토큰 통계(Fuse 학습과 동일). 스크립트 `scripts/eval/sparse_m.py` · `observer_fuse.py --m-sparse-tau` · `probe_action_libero.py --m-sparse-tau`.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41467746 | mig-3g ×1 | 04:00:00 | 스모크 — sparse_m ratio·flops·probe, 6 demos (`_smoke` 접미) | ❌ FAILED 00:00:25 — ratio 완료, flops에서 람다 변수 오류 |
| 41467747 | mig-3g ×1 | 06:00:00 | 스모크 — TAG `sparse_smoke` observer_fuse 희소 M 8 demos | ✅ 00:00:17 · 경로 완주(희소 캐시 → 짝 부트스트랩 → 판정 필드) |
| 41467748 | mig-3g ×1 | 04:00:00 | 스모크 재제출 — sparse_m flops·probe (FLOPs 람다 변수 오류 수정) | ✅ 00:00:20 · flops·probe 경로 완주 · 전부 보임 희소 = 전체 인코딩과 비트 동일(최대 차 0) |
| 41467749 | mig-3g ×1 | 04:00:00 | (a)+(c) sparse_m ratio(object·goal 전 데모) → flops (`sparse_ratio.json` · `flops_sparse.json`) | ✅ 00:00:52 · 0 아닌 패치 비율 5프레임 object 0.148 / goal 0.170 (중앙 30/32개) · 20프레임 0.191/0.214 · 빈 조각 4개(전부 1프레임) · GFLOPs 갱신 1회 P+P 10.04 vs 희소 P+M 4.38/4.47(−56/−55%) · 스텝당 2.22/2.31(−78/−77%) |
| 41467750 | mig-3g ×1 | 04:00:00 | (b1) sparse_m probe — same-probe M libero_object gap20 action·identity 전체 vs 희소 (`sparse_b1_libero_object.json`) | ✅ 00:05:08 · 전체 0.785/0.448 재현 · 전체로 학습한 판독기에 희소 → motion −0.535 · identity 0.052 (차 CI 0 미포함 = **유지 실패**) · 희소로 다시 학습한 판독기는 motion 0.821 · identity 0.590 |
| 41467751 | mig-3g ×1 | 06:00:00 | (b2) TAG `sparse_c1dn_s2` — v3_c1dn_s2 Fuse 재로드 · 위치 통제 · 희소 M 짝 비교 (기준 = v3pos_c1dn_s2) | ✅ 00:03:58 · 전체 0.7873 정확 재현 · P+M 5×4 위치 너머 몫 +0.275 → 희소 −0.194, 차 +0.469 [0.428, 0.510] = **유지 실패** (10×2·20×1도 실패) |

### 2026-10-10 관측기 v4 — 매 스텝 z (완결 5프레임 조각 + 부분 조각) · goal → object (사용자 확정 종합 지시 10-10 ②)

**무엇**: `scripts/eval/observer_fuse_v4.py`(v3 파일은 재현용 동결). 앵커 = 5프레임 격자 프레임 · 현재 = 앵커 + k, k ~ U{1..20} · M 입력 = 완결 5프레임 조각(캐시) + 마지막 부분 조각 1개(1~4프레임, 즉석 인코딩) · 조각 임베딩 = 시작 단위 + 길이(프레임 1~5) · 복원 타깃 = P(t) + M(앵커→t)(즉석) · M 표준화 통계 = 길이 1~20 혼합 표본 8192. 학습 = v3와 같은 수렴 멈춤. **평가 = 나이 k 1..20 곡선**: k마다 z_PP(train)+앵커 손 위치 RFF로 판독기 학습 → P+P / P+M / 앵커만에 적용, 위치 너머 몫 · motion 타깃 = 앵커→현재 손끝 변화 · identity는 k=20만. **1층 판정 재측정 아님**(k=20 = v3 5×4 구성) — 곡선은 기술(관찰). seed 2.
**인계(판정용 2층)**: `paper_artifacts/observer_fuse/ckpt/goal_c1dn_v4_handoff.pt` (goal) · `ckpt/object_c1dn_v4_handoff.pt` · 진입점 `scripts/eval/observer_fuse_v4.py:ObserverV4.z_seq(frames)` (앵커~현재 프레임 열) + `z_pp(anchor, current)`.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41467734 | mig-3g ×1 | 06:00:00 | 스모크 — `SCRIPT=observer_fuse_v4.py` · goal 40 demos · 1500스텝 · k 1·3·5·12·20 | ✅ 4m57s · 경로 완주(캐시 → 학습 → k 곡선) · 학습 ~6스텝/s(부분 조각 즉석 인코딩) |
| 41467738 | mig-3g ×1 | 06:00:00 | TAG `v4_goal_c1dn_s2` — **인계 `paper_artifacts/observer_fuse/ckpt/goal_c1dn_v4_handoff.pt`** (ObserverV4 로드 시험 ✅ srun: z_seq·z_pp가 학습 경로와 최대 0.002–0.035 차 = 배치 크기 의존 GPU 수치 잡음 추정) | ✅ 01:41:31 · 멈춤 36000 · 학습 95분 · 위치 너머 P+M k=1/5/10/20: +0.271/+0.319/+0.245/+0.194 · P+P k=20 +0.195 |
| 41467739 | mig-3g ×1 | 06:00:00 | TAG `v4_goal_c1dnraw_s2` | ✅ 00:30:30 · 멈춤 13000 · 학습 24분 · 위치 너머 P+M k=1/5/10/20: +0.149/+0.149/+0.123/+0.089 · P+P k=20 +0.115 |
| 41467740 | mig-3g ×1 | 06:00:00 | TAG `v4_goal_ref_c1dn_s2` | ✅ 02:24:17 · 멈춤 60000 (상한·미수렴) · 학습 138분 · 위치 너머 P+M k=1/5/10/20: -0.391/-0.622/-0.615/-2.314 · P+P k=20 +0.165 |
| 41467741 | mig-3g ×1 | 06:00:00 | TAG `v4_object_c1dn_s2` | ✅ 01:23:32 · 멈춤 28500 · 학습 76분 · 위치 너머 P+M k=1/5/10/20: +0.352/+0.380/+0.326/+0.274 · P+P k=20 +0.263 |
| 41467742 | mig-3g ×1 | 06:00:00 | TAG `v4_object_c1dnraw_s2` | ✅ 01:07:53 · 멈춤 32500 · 학습 60분 · 위치 너머 P+M k=1/5/10/20: +0.334/+0.330/+0.295/+0.236 · P+P k=20 +0.259 |
| 41467743 | mig-3g ×1 | 06:00:00 | TAG `v4_object_ref_c1dn_s2` | ✅ 02:26:03 · 멈춤 60000 (상한·미수렴) · 학습 138분 · 위치 너머 P+M k=1/5/10/20: -0.988/-0.911/-0.743/-0.870 · P+P k=20 +0.271 |

### 2026-10-10 관측기 libero_goal — CoMP 두 번째 suite + SC 2층용 goal 관측기 (SC 저장소 Vault 회신 10-10 (2))

**지시 출처**: SC 저장소 `docs/cluster_sessions.md` "◀◀◀ Vault 회신 2026-10-10 (2)" + `docs/layer2_spec.md`. 두 번째 suite = **libero_goal 확정**(spatial 6잡 취소) · **CoMP 세션이 돌리고 SC가 소비**(중복 실행 금지) · v3_c1dn 프로토콜(seed 2 · 수렴 학습 · P+P 전용 참조 · 위치 통제 판독) · 전이 참고값(object Fuse → goal 무학습, goal → object) 병기(판정 아님).
**산출 위치**: 결과 JSON `paper_artifacts/observer_fuse/goal_*.json` · **인계 파일 = `paper_artifacts/observer_fuse/ckpt/goal_c1dn_s2_handoff.pt`**(Fuse 가중치 + 입력 토큰 위치·차원별 표준화 통계 + train z_PP 통계 + 메타; 43MB라 git 제외, 클러스터 경로로 소비) · 진입점 `scripts/eval/observer_fuse.py:Observer`. object 인계본 사본 `ckpt/object_c1dn_s2_handoff.pt`.
**전이 측정 규칙**: `--load-fuse` + `--stats-from`(원 suite의 표준화 통계) · 판독기는 대상 suite z_PP로 학습. goal 밝기 차이 칸은 seed 1(관찰).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41467669 | mig-3g ×1 | 06:00:00 | TAG `goal_c1dn_s2` — **인계 파일 생성됨** `paper_artifacts/observer_fuse/ckpt/goal_c1dn_s2_handoff.pt` | ✅ 00:47:10 · 멈춤 26000 · 학습 44분 · 위치만 0.598 · 위치 너머 P+P +0.197 / P+M 5×4 +0.196 / 앵커만 -0.005 · P 복원 0.48 |
| 41467670 | mig-3g ×1 | 06:00:00 | TAG `goal_ref_c1dn_s2` | ✅ 01:01:16 · 멈춤 35000 · 학습 58분 · 위치만 0.598 · 위치 너머 P+P +0.163 / P+M 5×4 -0.593 / 앵커만 -0.184 · P 복원 0.31 |
| 41467671 | mig-3g ×1 | 06:00:00 | TAG `goal_c1dnraw_s2` | ✅ 00:38:37 · 멈춤 21000 · 학습 35분 · 위치만 0.598 · 위치 너머 P+P +0.166 / P+M 5×4 +0.144 / 앵커만 +0.040 · P 복원 0.51 |
| 41467672 | mig-3g ×1 | 06:00:00 | TAG `xfer_obj2goal_c1dn_s2` | ✅ 00:03:10 · 학습 없음(전이) · 위치만 0.598 · 위치 너머 P+P +0.087 / P+M 5×4 -0.156 / 앵커만 -0.151 · P 복원 130.70 |
| 41467673 | mig-3g ×1 | 06:00:00 | TAG `xfer_goal2obj_c1dn_s2` (afterok goal_c1dn_s2) | ✅ 00:04:27 · 학습 없음(전이) · 위치만 0.513 · 위치 너머 P+P +0.202 / P+M 5×4 -0.945 / 앵커만 -0.158 · P 복원 36.19 |

### 2026-10-10 관측기 확장 — 연산량 · 2층 인계 · LIBERO spatial (Vault 결정 10-10)

**무엇**: ① `--flops` = 부품별 순전파 FLOPs(배치 1, FlopCounterMode): P 인코딩·M 인코딩·DINOv2·Fuse(P+P / 앵커만 / 조각 1·2·4) + 갱신 1회 비용(P+P = P 1회+Fuse · P+M = M 조각 1개+Fuse(4조각)+앵커 P를 4회 갱신에 분할) → `paper_artifacts/observer_fuse/flops.json`. ② **2층 인계 = v3_c1dn seed 2**(위치 너머 P+M 5×4 몫 0.270/0.293/0.275 중 중앙값) Fuse 재로드 → `{ckpt_root}/handoff/c1dn_s2_handoff.pt` (Fuse 가중치 + 입력 토큰 위치·차원별 표준화 통계 + train z_PP 통계 + 메타; 진입점 `scripts/eval/observer_fuse.py:Observer`). 판독값이 v3_c1dn_s2와 같아야 함(정합). ③ **libero_spatial**(시연 75~197프레임) 같은 프로토콜(수렴 학습 + 위치 통제 판독) · C1-DN P + CoMP M vs raw ΔL × seed 3.
**spatial 판정 (결과 전 고정 = object와 같은 규칙)**: P+M 5×4 위치 너머 몫 CoMP M vs raw ΔL — seed 범위 비중첩 & CoMP 높음 → "우위 재현" / 겹침 → "동급" / raw 높음 → "역전".

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41467656 | mig-3g ×1 | 06:00:00 | TAG `flops` | ❌ FAILED 42s — FlopCounterMode 모듈 추적 훅이 no_grad 출력에서 assert → Fuse 계측을 no_grad 밖으로 |
| 41467664 | mig-3g ×1 | 06:00:00 | TAG `flops` 재제출 | ✅ 9s · GFLOPs(배치 1): P 인코딩 9.20 · M 인코딩 4.58 · DINOv2-B 35.07 · Fuse P+P 0.84 · Fuse 4조각 1.39 · **갱신 1회 P+P 10.04 vs P+M 8.27 (−18%)** |
| 41467657 | mig-3g ×1 | 06:00:00 | TAG `v3handoff_c1dn_s2` | ✅ 4m02s · 인계 파일 작성 `/proj/external_group/mrg/checkpoints/observer_fuse/handoff/c1dn_s2_handoff.pt` · 정합 ✓(판독값 v3_c1dn_s2와 소수 4자리 동일) |
| 41467658 | mig-3g ×1 | 06:00:00 | TAG `spatial_c1dn_s42` | ❌ CANCELLED 6분 (Vault 10-10 (2): 두 번째 suite = libero_goal 확정 → spatial 취소) |
| 41467659 | mig-3g ×1 | 06:00:00 | TAG `spatial_c1dnraw_s42` | ❌ CANCELLED 6분 (Vault 10-10 (2): 두 번째 suite = libero_goal 확정 → spatial 취소) |
| 41467660 | mig-3g ×1 | 06:00:00 | TAG `spatial_c1dn_s1` | ❌ CANCELLED 6분 (Vault 10-10 (2): 두 번째 suite = libero_goal 확정 → spatial 취소) |
| 41467661 | mig-3g ×1 | 06:00:00 | TAG `spatial_c1dnraw_s1` | ❌ CANCELLED 6분 (Vault 10-10 (2): 두 번째 suite = libero_goal 확정 → spatial 취소) |
| 41467662 | mig-3g ×1 | 06:00:00 | TAG `spatial_c1dn_s2` | ❌ CANCELLED 6분 (Vault 10-10 (2): 두 번째 suite = libero_goal 확정 → spatial 취소) |
| 41467663 | mig-3g ×1 | 06:00:00 | TAG `spatial_c1dnraw_s2` | ❌ CANCELLED 6분 (Vault 10-10 (2): 두 번째 suite = libero_goal 확정 → spatial 취소) |

### 2026-10-10 관측기 v3 위치 통제 재판독 (약점 1, 사용자 승인)

**무엇**: 저장된 v3 Fuse 21개를 `--load-fuse`로 불러 재학습 없이 다시 판독. same-probe와 같은 위치 공변량(앵커 시점 t−20의 손 위치 → train 통계 z-score → RFF 128, pooled 뒤 concat) 추가 · 위치만 판독기(선형, 같은 epoch) 별도. **위치 너머 몫 = (z+위치) − (위치만)**. 정합 확인 = 위치 없는 기존 판독값이 v3 JSON과 같아야 함(평가 결정적).
**결과 (10-10)**: 정합 21/21 ✓. **판정 = 우위 유지** — 같은 C1-DN P에서 P+M 5×4 위치 너머 몫 CoMP M 0.270/0.293/0.275 vs raw ΔL 0.236/0.252/0.247 (범위 비중첩, seed별 짝 차 +0.034/+0.041/+0.028). 관찰: 위치 너머 P+P는 전 칸 0.25–0.27로 같음 → 'M 복원이 P+P를 올린 몫'(A′)은 대부분 위치 단서였음(CoMP 0.270 vs P+P 전용 0.265). 유지율(위치 너머, ÷ P+P 전용): CoMP 1.05 · C0 1.08 · raw 0.92 · DINO+raw 0.90. P+P 전용 Fuse에 M을 넣은 조건은 학습 밖 입력이라 무의미(음수).
**판정 (결과 전 고정, dev 조작화 · 사용자 승인 방법)**: 같은 C1-DN P에서 P+M 5×4의 위치 너머 몫, CoMP M vs raw ΔL — seed 3개 범위 비중첩 & CoMP 높음 → "우위 유지" / 범위 겹침 → "동급(위치로 설명됨)" / raw 높음 → "역전". 나머지 칸·유지율(위치 너머 몫 기준)은 관찰.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41467415 | mig-3g ×1 | 06:00:00 | 최소 1칸 먼저 — TAG `v3pos_c1dn_s42` (v3_c1dn_s42 Fuse 재판독 + 정합 확인) | ✅ 4m22s · 정합 ✓(위치 없는 판독값 v3와 소수 4자리 동일) · 위치만 R² 0.527 · P+M 5×4 위치 너머 +0.270 · P+P +0.256 |
| 41467455 | mig-3g ×1 | 06:00:00 | TAG `v3pos_ref_c1dn_s42` | ✅ 00:07:36 · 위치만 0.527 · 위치 너머 P+P +0.255 / P+M 5×4 -0.565 |
| 41467456 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c1dnraw_s42` | ✅ 00:03:00 · 위치만 0.527 · 위치 너머 P+P +0.249 / P+M 5×4 +0.236 |
| 41467457 | mig-3g ×1 | 06:00:00 | TAG `v3pos_ref_c0_s42` | ✅ 00:07:37 · 위치만 0.527 · 위치 너머 P+P +0.244 / P+M 5×4 -0.405 |
| 41467458 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c0_s42` | ✅ 00:07:36 · 위치만 0.527 · 위치 너머 P+P +0.247 / P+M 5×4 +0.268 |
| 41467459 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3pos_dinoraw_s42` | ✅ 00:05:23 · 위치만 0.527 · 위치 너머 P+P +0.242 / P+M 5×4 +0.218 |
| 41467460 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3pos_ref_dino_s42` | ✅ 00:05:35 · 위치만 0.527 · 위치 너머 P+P +0.242 / P+M 5×4 -0.837 |
| 41467461 | mig-3g ×1 | 06:00:00 | TAG `v3pos_ref_c1dn_s1` | ✅ 00:07:33 · 위치만 0.499 · 위치 너머 P+P +0.273 / P+M 5×4 -1.532 |
| 41467462 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c1dn_s1` | ✅ 00:07:32 · 위치만 0.499 · 위치 너머 P+P +0.282 / P+M 5×4 +0.293 |
| 41467463 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c1dnraw_s1` | ✅ 00:02:59 · 위치만 0.499 · 위치 너머 P+P +0.282 / P+M 5×4 +0.252 |
| 41467464 | mig-3g ×1 | 06:00:00 | TAG `v3pos_ref_c0_s1` | ✅ 00:07:35 · 위치만 0.499 · 위치 너머 P+P +0.271 / P+M 5×4 -0.818 |
| 41467465 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c0_s1` | ✅ 00:06:10 · 위치만 0.499 · 위치 너머 P+P +0.276 / P+M 5×4 +0.288 |
| 41467466 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3pos_dinoraw_s1` | ✅ 00:06:57 · 위치만 0.499 · 위치 너머 P+P +0.271 / P+M 5×4 +0.234 |
| 41467467 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3pos_ref_dino_s1` | ✅ 00:05:19 · 위치만 0.499 · 위치 너머 P+P +0.264 / P+M 5×4 -3.572 |
| 41467468 | mig-3g ×1 | 06:00:00 | TAG `v3pos_ref_c1dn_s2` | ✅ 00:06:10 · 위치만 0.513 · 위치 너머 P+P +0.265 / P+M 5×4 -0.569 |
| 41467469 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c1dn_s2` | ✅ 00:04:35 · 위치만 0.513 · 위치 너머 P+P +0.272 / P+M 5×4 +0.275 |
| 41467470 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c1dnraw_s2` | ✅ 00:02:46 · 위치만 0.513 · 위치 너머 P+P +0.262 / P+M 5×4 +0.247 |
| 41467471 | mig-3g ×1 | 06:00:00 | TAG `v3pos_ref_c0_s2` | ✅ 00:04:31 · 위치만 0.513 · 위치 너머 P+P +0.256 / P+M 5×4 -3.181 |
| 41467472 | mig-3g ×1 | 06:00:00 | TAG `v3pos_c0_s2` | ✅ 00:04:33 · 위치만 0.513 · 위치 너머 P+P +0.259 / P+M 5×4 +0.279 |
| 41467473 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3pos_dinoraw_s2` | ✅ 00:03:58 · 위치만 0.513 · 위치 너머 P+P +0.261 / P+M 5×4 +0.232 |
| 41467474 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3pos_ref_dino_s2` | ✅ 00:03:47 · 위치만 0.513 · 위치 너머 P+P +0.254 / P+M 5×4 -1.075 |

### 2026-10-09 관측기 재설계 v3 — v2 + 수렴까지 학습 (사용자 10-09: "수렴까지가 공정 · 비용·수렴 속도 표기")

**v2 대비 바뀐 것**: 고정 6000스텝 → **검증 손실 수렴 멈춤**(train 데모 마지막 10% = 검증, 고정 16배치 · 500스텝마다 · 최저 대비 0.5% 넘는 개선 없이 4회 연속이면 멈춤 · 최저 시점 가중치 복원 · 상한 60000) · LR = 500스텝 워밍업 후 고정. JSON `train` = 멈춘 스텝·최저 스텝·학습 초·검증 곡선. 스모크 41467102 ✅ 5m42s(40 demos·3000스텝, 아직 미수렴). **판정은 v2 절 규칙 그대로**(공통 분모 대비 유지율 ≥0.90, seed 3 평균). 보고 표에 수렴 스텝·학습 시간 열 추가.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41467110 | mig-3g ×1 | 06:00:00 | TAG `v3_ref_c1dn_s42` | ✅ 01:42:50 (19:21→21:04) · 멈춤 60000 (상한·미수렴) · 학습 99분 · motion P+P 0.652 / P+M 5×4 -3.818 / 앵커만 -0.903 |
| 41467111 | mig-3g ×1 | 06:00:00 | TAG `v3_c1dn_s42` | ✅ 00:50:57 (19:21→20:12) · 멈춤 28000 · 학습 47분 · motion P+P 0.769 / P+M 5×4 0.787 / 앵커만 0.258 |
| 41467112 | mig-3g ×1 | 06:00:00 | TAG `v3_c1dnraw_s42` | ✅ 00:39:09 (19:21→20:00) · 멈춤 21500 · 학습 37분 · motion P+P 0.756 / P+M 5×4 0.730 / 앵커만 0.607 |
| 41467113 | mig-3g ×1 | 06:00:00 | TAG `v3_ref_c0_s42` | ✅ 01:29:27 (19:21→20:50) · 멈춤 52000 · 학습 86분 · motion P+P 0.641 / P+M 5×4 -0.414 / 앵커만 -1.201 |
| 41467114 | mig-3g ×1 | 06:00:00 | TAG `v3_c0_s42` | ✅ 00:53:39 (19:21→20:15) · 멈춤 29500 · 학습 50분 · motion P+P 0.760 / P+M 5×4 0.779 / 앵커만 0.458 |
| 41467115 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3_dinoraw_s42` | ✅ 00:19:29 (19:31→19:50) · 멈춤 15500 · 학습 14분 · motion P+P 0.672 / P+M 5×4 0.653 / 앵커만 0.299 |
| 41467116 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3_ref_dino_s42` | ✅ 00:37:59 (19:31→20:09) · 멈춤 38500 · 학습 33분 · motion P+P 0.643 / P+M 5×4 -0.449 / 앵커만 -0.536 |
| 41467117 | mig-3g ×1 | 06:00:00 | TAG `v3_ref_c1dn_s1` | ✅ 01:28:47 (19:27→20:55) · 멈춤 51500 · 학습 85분 · motion P+P 0.666 / P+M 5×4 -1.581 / 앵커만 -0.057 |
| 41467118 | mig-3g ×1 | 06:00:00 | TAG `v3_c1dn_s1` | ✅ 00:53:59 (19:32→20:26) · 멈춤 30000 · 학습 51분 · motion P+P 0.768 / P+M 5×4 0.779 / 앵커만 0.462 |
| 41467119 | mig-3g ×1 | 06:00:00 | TAG `v3_c1dnraw_s1` | ✅ 00:54:03 (19:32→20:27) · 멈춤 30500 · 학습 52분 · motion P+P 0.747 / P+M 5×4 0.707 / 앵커만 0.552 |
| 41467120 | mig-3g ×1 | 06:00:00 | TAG `v3_ref_c0_s1` | ✅ 01:43:13 (20:00→21:43) · 멈춤 60000 (상한·미수렴) · 학습 100분 · motion P+P 0.673 / P+M 5×4 -2.180 / 앵커만 -3.344 |
| 41467121 | mig-3g ×1 | 06:00:00 | TAG `v3_c0_s1` | ✅ 00:59:13 (20:12→21:11) · 멈춤 33000 · 학습 56분 · motion P+P 0.755 / P+M 5×4 0.766 / 앵커만 0.465 |
| 41467122 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3_dinoraw_s1` | ✅ 00:23:27 (19:31→19:55) · 멈춤 20000 · 학습 18분 · motion P+P 0.661 / P+M 5×4 0.637 / 앵커만 0.276 |
| 41467123 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3_ref_dino_s1` | ✅ 00:42:09 (19:42→20:24) · 멈춤 45500 · 학습 39분 · motion P+P 0.654 / P+M 5×4 -3.988 / 앵커만 -0.004 |
| 41467124 | mig-3g ×1 | 06:00:00 | TAG `v3_ref_c1dn_s2` | ✅ 01:42:56 (20:15→21:58) · 멈춤 60000 (상한·미수렴) · 학습 99분 · motion P+P 0.693 / P+M 5×4 -1.664 / 앵커만 -0.122 |
| 41467125 | mig-3g ×1 | 06:00:00 | TAG `v3_c1dn_s2` | ✅ 01:07:33 (20:26→21:34) · 멈춤 38000 · 학습 64분 · motion P+P 0.773 / P+M 5×4 0.775 / 앵커만 0.324 |
| 41467126 | mig-3g ×1 | 06:00:00 | TAG `v3_c1dnraw_s2` | ✅ 00:36:14 (20:27→21:03) · 멈춤 20000 · 학습 34분 · motion P+P 0.738 / P+M 5×4 0.713 / 앵커만 0.562 |
| 41467127 | mig-3g ×1 | 06:00:00 | TAG `v3_ref_c0_s2` | ✅ 01:05:14 (20:50→21:56) · 멈춤 37000 · 학습 61분 · motion P+P 0.642 / P+M 5×4 -5.198 / 앵커만 -0.654 |
| 41467128 | mig-3g ×1 | 06:00:00 | TAG `v3_c0_s2` | ✅ 00:54:21 (20:55→21:50) · 멈춤 30000 · 학습 51분 · motion P+P 0.756 / P+M 5×4 0.777 / 앵커만 0.414 |
| 41467129 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3_dinoraw_s2` | ✅ 00:21:44 (19:47→20:08) · 멈춤 20000 · 학습 18분 · motion P+P 0.686 / P+M 5×4 0.675 / 앵커만 0.254 |
| 41467130 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v3_ref_dino_s2` | ✅ 00:32:26 (19:50→20:23) · 멈춤 33000 · 학습 28분 · motion P+P 0.684 / P+M 5×4 -1.135 / 앵커만 -0.401 |

### 2026-10-09 관측기 재설계 v2 — 결함 수정 · seed 3 · 공통 분모 (사용자 승인 10-09)

**바뀐 것**: EMA teacher 평가 모드 복사(dropout 끔) · 데모 분할 seed 42 고정(`--split-seed` 기본 42) · 공통 분모 = **P+P만으로 학습한 Fuse**(`--pp-only`, M 입력·M 복원 없음)를 P 인코더별(C1-DN·C0·DINO)로. 스모크 41467079 ✅ 1m08s.
**판정 (결과 전 고정)**: 칸마다 유지율 = mean_seed(z_PM 5×4 motion R²) ÷ mean_seed(같은 P 인코더의 pp-only z_PP motion R²). **유지 = 유지율 ≥ 0.90** (seed 최저값 병기). 보조(주장 A′, 관찰) = 칸 자신의 z_PP − pp-only z_PP (M 복원이 P+P 경로를 올린 몫). identity는 천장이지만 병기(사용자 지시). 위치 통제 없음(제한점).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41467080 | mig-3g ×1 | 06:00:00 | TAG `v2_c1dn_s42` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467081 | mig-3g ×1 | 06:00:00 | TAG `v2_c0_s42` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467082 | mig-3g ×1 | 06:00:00 | TAG `v2_c1dnraw_s42` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467083 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v2_dinoraw_s42` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467084 | mig-3g ×1 | 06:00:00 | TAG `v2_ref_c1dn_s42` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467085 | mig-3g ×1 | 06:00:00 | TAG `v2_ref_c0_s42` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467086 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v2_ref_dino_s42` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467087 | mig-3g ×1 | 06:00:00 | TAG `v2_c1dn_s1` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467088 | mig-3g ×1 | 06:00:00 | TAG `v2_c0_s1` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467089 | mig-3g ×1 | 06:00:00 | TAG `v2_c1dnraw_s1` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467090 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v2_dinoraw_s1` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467091 | mig-3g ×1 | 06:00:00 | TAG `v2_ref_c1dn_s1` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467092 | mig-3g ×1 | 06:00:00 | TAG `v2_ref_c0_s1` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467093 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v2_ref_dino_s1` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467094 | mig-3g ×1 | 06:00:00 | TAG `v2_c1dn_s2` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467095 | mig-3g ×1 | 06:00:00 | TAG `v2_c0_s2` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467096 | mig-3g ×1 | 06:00:00 | TAG `v2_c1dnraw_s2` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467097 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v2_dinoraw_s2` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467098 | mig-3g ×1 | 06:00:00 | TAG `v2_ref_c1dn_s2` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467099 | mig-3g ×1 | 06:00:00 | TAG `v2_ref_c0_s2` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |
| 41467100 | AIP 1×1 H100 (cpu 8) | 06:00:00 | TAG `v2_ref_dino_s2` | ❌ CANCELLED 19:14 (사용자: 수렴까지 학습이 공정 → v3) |

### 2026-10-09 1층 관측기 Fuse — 동결 C1-DN 위 z_PM ≈ z_PP (Vault 결정 10-09, STATUS "다음")

**목적**: 옛 앵커 P 한 장 + M 조각 열(z_PM)이 매번 두 프레임을 새로 인코딩한 z_PP를 따라잡는지. 도구 `scripts/eval/observer_fuse.py` (동결 토큰 캐시 = 5프레임 격자 · 학습 = 앵커 나이 {5,10,15,20}프레임 무작위 + 조각 나눔 무작위 = "다양한 간격"). **평가·판정(10-09 사용자 결정, 결과 전 고정)**: 앵커 나이 20프레임(1초)만. 판독기(same-probe와 같은 attentive)를 z_PP 학습 split으로 학습·고정 → z_PM 투입. 유지 성공 = 5프레임×4 조각 조건의 motion R²·identity acc가 둘 다 z_PP의 ≥90%. 통과 검사(앵커만, 대 5×4 조건) = M 복원 오차 ≥2배 · motion ≤0.5배 · P 복원 오차 ≤1/0.9배 · identity ≥0.9배 (임계는 dev 조작화).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41466888 | mig-3g ×1 | 06:00:00 | **스모크** — C1-DN ep10 · `--max-demos 8 --steps 200 --probe-epochs 3` · TAG `smoke_c1dn` | ❌ FAILED 51s (`self.type`이 nn.Module.type와 이름 충돌 → `tok_type`으로 수정) |
| 41466889 | mig-3g ×1 | 06:00:00 | 스모크 재제출 (설정 동일) | ❌ FAILED 30s — 학습 200스텝 정상(P 1.33→0.13), 평가에서 eval 전용 task 라벨 KeyError(스모크 데모 축소 탓) → 라벨 사전 train∪eval |
| 41466890 | mig-3g ×1 | 06:00:00 | 스모크 3차 (설정 동일) | ❌ FAILED 29s — 판정 비율 계산 0 나눗셈(스모크 eval task가 train에 없어 pp identity 0) → pp≤0이면 NaN |
| 41466891 | mig-3g ×1 | 06:00:00 | 스모크 4차 — `--max-demos 40` (task 고르게) | ✅ 36s · 경로 완주. ⚠ 200스텝 Fuse 출력이 입력 무관(조건별 recon 동일 0.1161) · probe 3ep 미학습(identity 0) |
| 41466894 | mig-3g ×1 | 06:00:00 | 스모크 5차 — 40 demos · 2000 steps · probe 20ep (붕괴 vs 미학습 구분) | ✅ 3m37s · loss P 0.13→0.06 · 여전히 조건별 recon 동일 + **동결 인코더 직접 판독도 identity 0.0·motion R² 0.0005** → 캐시·판독기 의심 |
| 41466897 · 41466898 | mig-3g ×2 | 06:00:00 | 스모크 6차 — 진단 출력(토큰 프레임 간 분산·task 분포) + probe 100ep · 짝 = `--align-weight 0` (붕괴 vs 구현 문제 분리) | ✅ 각 ~4m · align 0에서도 입력 무관 → EMA 붕괴 아님. 대화형 디버그(srun mig-3g ~10분): 토큰은 identity 담음(중심 분류 eval 0.78), attentive probe 120스텝 미학습(train 0.27) → 원인 = 위치별 공통 성분 ≫ 프레임 간 편차. 수정: Fuse 입력·타깃 위치·차원별 표준화 + probe 100ep |
| 41466921 | mig-3g ×1 | 06:00:00 | 스모크 7차 — 표준화 적용 · 40 demos · 2000 steps · probe 100ep | ✅ 3m50s · 경로 정상: 조건별 갈라짐(M 복원 앵커만 1.02 vs P+M 0.68) · z 판독 identity P+P 0.92·motion 0.60 (스모크 수치, 판정 아님) · ⚠ 원 토큰 직접 판독 기준선은 여전히 우연 수준(소량 데이터 미학습 추정) |
| 41466935 | mig-3g ×1 | 06:00:00 | **본 실행 (최소 1칸)** — C1-DN ep10 · 전체 libero_object · 6000 steps · probe 100ep · TAG `c1dn_s42` | ✅ 13m36s (17:32→17:45, mig-3g ~0.23 GPU·h). train 10296 / eval 2582 표본. **유지 판정 PASS**: 5×4 조각 motion R² 0.664 / P+P 0.713 = 93.2% · identity 0.9996 / 1.000. 3 조각 나눔 모두 ≥87% (10×2 90.3% · 20×1 87.1%). **통과 검사 2/4 FAIL (사전 고정 임계)**: motion 붕괴 ✓(앵커만 0.116) · identity 유지 ✓ · M 복원 붕괴 ✗(앵커만 0.878 vs 0.475 = 1.85× < 2×) · P 복원 유지 ✗(0.928 vs 0.822 = 1.13× > 1.11×). ⚠ identity는 앵커만도 0.999 = 천장(판별력 없음). 원 토큰 직접 판독 motion 0.393 · identity 1.0. 결과 `paper_artifacts/observer_fuse/c1dn_s42.json` |
| 41467014 | mig-3g ×1 | 06:00:00 | **비교군 (10-09 사용자 승인)** — C0 동결(`step1_comp_mae_s/20260629_101634/latest.pt`) · 설정 c1dn_s42와 동일 · TAG `c0_s42` | ✅ 14m11s (18:08→18:22, mig-3g ~0.24 GPU·h). motion P+P 0.720 · P+M 5×4 0.671 (93.3%) · 10×2 0.670 · 20×1 0.660 · 앵커만 0.262 · identity 전 조건 0.998. 통과 검사 동일 패턴(2/4) |
| 41467015 | mig-3g ×1 | 06:00:00 | **비교군** — raw ΔL 융합: 앵커 P = C1-DN · M 자리 = 학습 없는 ΔL 16×16 패치(256→384 0-pad) `--m-source raw` · TAG `c1dn_rawdl_s42` | ✅ 13m14s (18:08→18:21, ~0.22 GPU·h). motion P+P **0.565** · P+M 5×4 0.553 (97.8%) · 10×2 0.545 · 20×1 0.556 · 앵커만 **0.399** · identity 1.0. ⚠ raw ΔL 표준화 복원 오차 2.47 — ⚠ 10-09 정정: 학습 손실은 정상(M 0.37 < C1-DN 0.45), 2.47은 eval에서 학습 통계 표준편차≈0 픽셀이 폭발한 착시 → 이 팔의 z_PP 자체가 낮아 비율 분모가 팔마다 다름. 앵커만 0.40 = 위치 단서 바닥 추정 |
| 41467038 | AIP 1×1 H100 (cpu 8) | 06:00:00 | **비교군 (10-09 사용자 지시)** — 범용 P: DINOv2-base 동결(196px 입력 → 14×14 토큰, ImageNet 정규화 = DINO 규약) + M 자리 raw ΔL · `--p-source dino --m-source raw` · TAG `dino_rawdl_s42`. 768-d 캐시 ~22GB라 MIG 대신 H100 | ❌ FAILED 1m53s — DinoP 클래스에 no_grad 데코레이터가 붙은 편집 실수 → 수정 |
| 41467039 | AIP 1×1 H100 (cpu 8) | 06:00:00 | DINO 칸 재제출 (설정 동일) | ✅ 9m10s (18:37→18:46, H100 ~0.15 GPU·h). motion P+P 0.631 · P+M 5×4 0.595 (94.3%) · 10×2 0.596 · 20×1 0.599 · 앵커만 0.346 · **원 DINO 토큰 직접 판독 0.684** · identity 전 조건 1.0. ⚠ 판정 보류 — Fuse 결과 seed 안정성 진단 중 |
| 41467042 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성) 스모크** — 신규 opt-in 플래그(`--split-seed --m-weight --load-fuse --probe-seeds --diag`) 경로 확인 · 40 demos · 200 steps · TAG `diag_smoke` | ✅ 41s · 신규 플래그 경로 완주 · probe 결정성 확인(같은 seed → 같은 값) |
| 41467043 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — C1-DN 팔 seed 42 완전 재현(종단 결정성) + probe만 seed 42/1/2 · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_c1dn_s42rep` | ✅ 23m00s · z_PP motion 0.7205(원본 0.7131 — 같은 seed인데 다름 = Fuse 학습 GPU 비결정) · 5×4 0.681(94.5%) · 앵커만 0.304(원본 0.116) · P 캐시 해시 = raw 팔과 동일 · probe만 seed 42/1/2: z_PP 0.7205/0.7195/0.7207 · 직접 판독 0.3930/0.3919/0.3885(원본과 비트 동일) |
| 41467044 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — C1-DN 팔 Fuse·probe seed 1 (split 42 고정) · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_c1dn_s1` | ✅ 23m02s · z_PP 0.7148 · 5×4 0.683(95.5%) · 앵커만 −0.479 |
| 41467045 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — C1-DN 팔 Fuse·probe seed 2 (split 42 고정) · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_c1dn_s2` | ✅ 15m27s · z_PP 0.7155 · 5×4 **0.580(81.1% — 0.9 임계 미달)** · 앵커만 0.285 |
| 41467046 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — raw ΔL 팔 seed 42 완전 재현 + probe만 seed 42/1/2 + P 캐시 해시(팔 간 비교) · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_raw_s42rep` | ✅ 22m41s · z_PP 0.5689 · 5×4 0.590(103.7%) · 앵커만 0.426 · probe만 seed 42/1/2: 0.5689/0.5664/0.5605 · 표준화 raw M |z| 최대 96.8(eval M 복원 2.47 착시 원인 확인) |
| 41467047 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — raw ΔL 팔 seed 1 (split 42 고정) · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_raw_s1` | ✅ 15m15s · z_PP **0.6589** · 5×4 0.630(95.5%) · 앵커만 0.378 |
| 41467048 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — raw ΔL 팔 seed 2 (split 42 고정) · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_raw_s2` | ✅ 22m35s · z_PP 0.5567 · 5×4 0.567(101.8%) · 앵커만 0.417 |
| 41467049 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — C1-DN 팔 M 복원 손실 가중 0 (원인 분리) · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_c1dn_mw0` | ✅ 23m02s · z_PP **0.510**(M 복원 있을 때 0.713~0.721) · 5×4 0.529 · 앵커만 0.308 → C1-DN 팔 z_PP 이득의 원천 = M 복원 손실 |
| 41467050 | mig-3g ×1 | 06:00:00 | **진단(seed 안정성)** — raw ΔL 팔 M 복원 손실 가중 0 (원인 분리) · `--split-seed 42 --diag --probe-seeds 42 1 2` · TAG `diag_raw_mw0` | ✅ 14m52s · z_PP 0.542 · 5×4 0.559 · 앵커만 0.400 → M 복원 끄면 두 팔 모두 ~0.51–0.54로 수렴 |

### 2026-10-06 M-recon |ΔL| 비례 가중 제거 — C0 이어 학습 10ep (Vault 결정 10-06, STATUS "다음")

**목적**: M-recon 손실 가중 `w = floor + scale·mean|ΔL|`에서 scale=0 → 작은 변화 패치(다뤄지는 물체)의 손실 영향력이 큰 변화 패치(팔)에 눌리던 것을 제거. 레시피 = C1-DN 선례(ckpt에서 `INIT_FROM` 가중치만 + 10ep · LR 2.8e-5), 증강(밝기·노이즈) 없음 = C0와 scale만 다름. 나머지 = 제출본 C0 레시피(part1 · ViT-S 384/6 · no-Sobel · pair · comp_mae · floor 0.02 · 유효 배치 1024). 측정(영역별 M-recon 패치 오차 팔/물체/배경, C0 vs 이 모델 + same-probe 건강 확인)은 학습 후. **판정 기준(결과 전 고정, 10-06 사용자 승인)** — 비교 = 비례항 제거 모델(ep10) vs C0, 같은 LIBERO 표본·같은 마스크 seed. **해소** = ① 다뤄지는 물체 영역 **정지 패치의 절대 오차(MSE, 목표≈0 → 상대 오차 정의 불가)가 20% 이상 감소** AND ② 팔 영역(움직인 패치) **상대 오차(MSE/목표 에너지) 악화 ≤ 10%** AND ③ 건강: same-probe M motion·P identity가 C0 대비 크게 붕괴하지 않음(STEP 1 프로토콜). ①만 충족 = 개선이나 비용 있음(기록) · ① 불충족 = 해소 안 됨. 정지/움직임 구분 |ΔL| 문턱은 측정 도구 정의를 C0 결과 보기 전에 고정해 따름. C0 값은 이 기준 고정 후 확인.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41245968 | AIP 1×4 H100 (cpu 64) | 20:00:00 | **학습** — `INIT_FROM=C0 latest.pt` · `V15_M_RECON_SCALE=0` · EPOCHS=10 · 배치 256/GPU · LR 2.8e-5 · `USE_SCRATCH=1`. SUFFIX `refine_comp_s_mrecon_noscale` | ✅ COMPLETED 6h01m (19:49→01:51, H100 4장 ~24.1 GPU·h; scratch 복사 76분 포함). Model args `--v15-m-recon-scale 0` · init C0 확인. 마지막 L_mj 0.00139, final train loss 0.0132. ckpt `…mrecon_noscale/20261006_210748/checkpoint_epoch0010.pt` |
| 41258681 · 41258682~689 | mig-1g ×1 · mig-3g ×8 | 02:00 · 00:40 | **자동 평가 체인** (afterok 41245968) — ① 영역별 M-recon 오차(고정 표본, C0와 동일 기본값) ② same-probe 8칸(C1-DN `fdn_*` 설정 복원: libero_object·attentive·gap20·{m_only,p_t_only}×{action,identity}×POSCTRL{none,concat}, SUFFIX `fns_*`). ckpt = ep10 실행 시 해석. `paper_artifacts/tables/mrecon_region/submit_noscale_eval.sh` | ✅ 9/9 COMPLETED 01:51→01:56 (ep10 ckpt 사용 확인, ~0.5 GPU·h). **사전 등록 판정 = 해소**: ① 타깃 정지 절대 MSE 9.72e-4 → 4.40e-4 (−54.7%) ② 팔 움직임 상대 오차 0.341 → 0.338 ③ same-probe M motion 0.834/+0.338 · M id 0.524/+0.304 · P_t motion 0.557/+0.130 · P_t id 0.999 (C0와 동일 수준). ⚠ 정지 패치 개선이 전 영역 공통(배경 −47%), 팔 근처/먼 비 6.4×→7.7× — 선택적 해소 아님. 표 `paper_artifacts/tables/mrecon_region/README.md` |

**대조 추가 (10-07 사용자 승인)** — 비례항 제거 모델은 "scale=0"과 "C0 + 10ep 추가 학습"이 겹침 → 대조 = 같은 레시피에 **scale=1 유지**. **새 판정(결과 전 고정)**: 비례항 제거 vs 대조, ① 타깃 정지 절대 MSE ≥20% 낮음 AND ② 팔 움직임 상대 오차 악화 ≤10% AND ③ same-probe 건강 → "비례항 제거의 몫 확인", 아니면 "10-07 해소는 추가 학습 효과". 기존 판정(vs C0 = 해소)은 그대로 기록. P 측(P 현재 프레임 복원 `L_t`·M 경유 미래 예측 `L_pred` 영역별 오차)은 **관찰(판정 없음)**.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41302870 | AIP 1×4 H100 (cpu 64) | 20:00:00 | **대조 학습** — 위 41245968과 동일 + `V15_M_RECON_SCALE=1.0`. SUFFIX `refine_comp_s_mrecon_scale1_ctrl` | ✅ 6h08m (05:39→11:47, H100 4장 ~24.5 GPU·h). ckpt `…scale1_ctrl/20261007_070348/checkpoint_epoch0010.pt` |
| 41302888 · 41302889~899 | mig-1g ×1 · mig-3g ×8 | 02:00 · 00:40 | 대조 자동 평가(afterok 41302870): 영역별 M-recon 오차 + same-probe 8칸(SUFFIX `fsc_*`). `submit_scale1ctrl_eval.sh`(첫 실행이 `head` 파이프로 2잡 후 중단 → 나머지 7잡 수동 제출, 설정 동일) | ✅ 9/9 COMPLETED 11:47→11:5x (~0.5 GPU·h). 대조 ① 9.07e-4 ② 0.342 · same-probe M motion 0.834/+0.338 · M id 0.525/+0.304 · P_t motion 0.535/+0.124 · P_t id 0.999. **새 판정(제거 vs 대조) = 비례항 제거의 몫 확인**: ① −51.5% ② −1.2% ③ 동급. 추가 학습만의 효과 = 타깃 정지 −7%. 표 `paper_artifacts/tables/mrecon_region/README.md` |
| 41304703 | AIP 1×1 H100 (cpu 4) | 01:00:00 | **P 측 영역별 오차 (관찰) — C0** · 도구 확장(`branch` = m_recon / p_recon(`L_t`, null routing) / p_pred(`L_pred`, M routing)), 같은 고정 표본·영역·|ΔL| 상태. 출력 태그 `…latest__mp` (M-only 기존 파일 보존, M 수치 동일 확인용) | ✅ 4m59s (05:55→06:00, H100 1장 ~0.08 GPU·h). 재현 검증: 모델 자체 `_forward_pair_comp` 마스크로 L_t 0.020121 · L_pred 0.023304 = 도구 값(차 0.0). M 27그룹 기존 파일과 완전 동일(①9.723e-4 ②0.34108). P 정지 타깃 절대 MSE: p_recon 2.25e-2 (근처 2.21e-2 / 먼 2.27e-2) · p_pred 3.31e-2 (근처 3.57e-2 / 먼 3.19e-2) · 팔 움직임 p_recon 3.41e-2 · p_pred 3.26e-2 (복사 기준 대비 rel 0.640) |
| 41304704 | AIP 1×1 H100 (cpu 4) | 01:00:00 | 같은 측정 — 비례항 제거(scale=0) ep10, 태그 `…epoch0010__mp` | ✅ 5m16s (05:55→06:00, ~0.09 GPU·h). 재현 차 0.0. M 그룹 기존 파일과 완전 동일(①4.401e-4 ②0.33759). P는 C0 대비 거의 불변·약간 악화: 정지 타깃 p_recon +3.8% · p_pred +1.5% (근처 −0.0% / 먼 +2.3%) · 팔 움직임 p_recon +0.6% · p_pred +0.1% · 배경 정지 p_recon +4.6% |
| 41304726 | AIP 1×1 H100 (cpu 4) | 01:00:00 | 같은 측정 — 대조(scale=1) ep10 (afterok 41302870, ckpt 경로 실행 시 해석), 태그 `…epoch0010__mp` | ⏳ 대기(의존) |

### 2026-10-06 영역별 M-recon 오차 측정 도구

**목적**: 위 판정 ①②용 측정 도구 `scripts/eval/mrecon_region_error.py`(+ `scripts/cluster/mrecon_region_error.sbatch`) 스모크. LIBERO 데모 state를 같은 프로세스에서 RGB+세그로 재렌더(고정물 복원) → M-recon(Case B 복제, 고정 seed 마스크+여집합) 패치 오차를 팔/타깃/받침/기타/배경 × 정지·움직임(|ΔL| 문턱 1/255)으로 집계. C0만, 출력 `paper_artifacts/tables/mrecon_region/`.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41246216 | mig-1g.10gb 1 (cpu 4, osmesa) | 02:00:00 | 스모크 1 — C0 · libero_object task 0,1 × demo 2 (61쌍) | ✅ 22 s (19:00:07–19:00:29, 1 MIG × 0.006h). 재렌더 비트 동일 4/4 · 렌더 0.11 s/쌍 · 모델 0.03 s/쌍. ① 타깃 정지 절대 MSE 1.56e-3 (n=26) · ② 팔 움직임 상대 오차 0.344 (n=1324). 출력 `smoke41246216_C0_obj_t01_d2.*` |
| 41246248 | mig-1g.10gb 1 (cpu 4, osmesa) | 02:00:00 | 스모크 2 — C0 · task 2–9 × demo 1 (BDDL 타깃 매핑 전 과제 확인) | ✅ 38 s (19:01:21–19:01:59, 1 MIG × 0.011h). 8/8 과제 타깃 화소 검출(0.2–1.1 %) · 재렌더 비트 동일 8/8 · 121쌍. ① 1.08e-3 (n=37) · ② 0.349 (n=2768). 출력 `smoke41246248_C0_obj_t2-9_d1.*`. 비교용 고정 표본(기본값) = 10과제 × 데모 10 |
| 41246317 | mig-1g.10gb (cpu 4) | 02:00:00 | **C0 기준값 — 고정 표본**(libero_object 10과제 × 데모 10, 간격 10·stride 10, seed 0, 정지 문턱 1/255; 판정 기준 고정 후) | ✅ 3m39s (~0.06 GPU·h, MIG 1/7). 1,370쌍대 · 재렌더 비트 동일 전 데모 · |ΔL| 질량 비배경 0.918. **C0 기준값: ① 타깃 정지 절대 MSE 9.72e-4 (n=466) · ② 팔 움직임 상대 오차 0.341 (n=31,683)** → 새 모델 해소 문턱 ① ≤ 7.78e-4 · ② ≤ 0.375. 참고(정지 절대 MSE): 받침 3.7e-4 · 기타 물체 6.5e-4 · 팔 1.0e-3. 손실 몫(정지 타깃): w=1 7.0e-5 → w=0 6.5e-4. `paper_artifacts/tables/mrecon_region/two_stream_v15b_step1_comp_mae_s__…latest.{json,csv}` |

### 2026-10-04 E3 1단계 — 저데모 최소 셀 ②(외형 2장) vs ④(외형 1장 + CoMP M) ([claim_spine_v2.md](claim_spine_v2.md) §4.4)

**목적**: 같은 두 프레임을 "외형 두 장"으로 주는 것과 "외형 1장 + 그 사이 모션"으로 주는 것이 저데모(데모 10, 0단계 ② SR 39%)에서 갈리는가. libero_object · C0 · g=10 · dropout 0.1 · attentive · aug-on · 50ep, seed {0,1,2}. ② seed 0 = 0단계(40843201/40843449) 재사용. 사전 등록 판정(§4.4): ④−② SR 차의 seed 3개 CI가 0 초과 → 1차 통과, 0 포함/음수 → 주장 C 폐기, ④가 ② 절반 이하 → 7월 재발로 보고 원인 분리 후 1회 재판정. 분리 축 1단계 부분 통과(10-04)로 외형 이동 셀 유지(별도). 신규 = `--motion-source {rgb_prev,comp_m,none}`(어댑터 스트림 [P_prev,P_curr] / [P_curr,M] / [P_curr], dropout은 현재 프레임 P 외 마스킹; ②④ 둘 다 2×384 = 특징 폭 동일). 롤아웃 = osmesa(②와 동일 렌더러). MIG는 SFA 백로그(mig-3g 예상 2027) → AIP(H100, ②와 같은 GPU 계열).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41075628 | AIP 1×1 H100 | 00:45:00 | **스모크** — 어댑터 3모드 shape·dropout 대상 · comp_m 1ep 10배치 · 롤아웃 task0×2 (`logs/e3/smoke_m4.sh`) | ✅ 6m26s (~0.11 GPU·h). 출력 rgb_prev/comp_m (2,3,768) · none (2,3,384) · dropout 대상 ② 과거 P 0.117 / ④ M 0.108 / 현재 P 0 · trainable 2.9M(②와 동일) · 1ep 학습·롤아웃 경로 정상(0/2, 1ep 모델) |
| 41076173 → 41076174 | AIP 1×1 H100 → AIP 1×1 (osmesa) | 2-00:00:00 → 12:00:00 | **최소 칸: 팔 ④ seed 0** — 학습(SUFFIX `e3c1_p1m_d10_g10_dp01_s0`) → afterok 롤아웃 500 ep(`CKPT_SUFFIX`, rollout sbatch 신규 옵션). 대조 = ② seed 0 SR 39.0%. `submit_e3_min.sh`, 목록 `paper_artifacts/tables/e3/jobs_e3_min_20261004.txt` | 학습 ✅ 52m(20:32→21:24, H100 ~0.87 GPU·h, 60 s/ep), best eval loss −23.12(② −22.50; eval 누수라 판정 무관) · 롤아웃 ✅ 5h26m(21:24→02:50, ~5.4 GPU·h). **SR 3.4% (17/500)** 과제별 12/0/2/0/10/2/2/2/0/4% vs ② 34/6/86/24/6/90/58/24/32/30% → **② 절반 이하(사전 등록 "7월 재발" 갈래)** |
| 41107266 → 41107267 | AIP 1×1 H100 → AIP 1×1 (osmesa) | 2-00:00:00 → 12:00:00 | **원인 분리: 팔 ① seed 0** (사용자 승인 10-05) — 외형 1장만(`MOTION_SOURCE=none`), 데모 10·g=10·p=0.1 동일. 팔 ④가 과제 0–2에서 ② 대비 절반 이하(34/6/86 → 12/0/2) · 영상상 잡기 전 단계 실패(빈손 운반, 약 240프레임에 일제히 운반 전환) → ① ≈ ④면 외형 1장 탓(M 무기여), ① > ④면 M이 해로움(인과 혼동). SUFFIX `e3c1_p1_d10_g10_dp01_s0` | ✅ 학습 45m(02:50→03:35, ~0.76 GPU·h) · 롤아웃 4h14m(03:35→07:49, ~4.2 GPU·h). **SR 47.2% (236/500)** 과제별 92/12/80/12/76/48/20/62/54/16% |
| 41107393 | AIP 1×1 (osmesa) | 00:25:00 | **롤아웃 스모크: 잡기 기록 + M 끄기** — 신규 `--ablate-extra`(비현재 스트림 0 = 학습 dropout 상태, 분포 내) · 에피소드별 `*_trace.npz`(EE·그리퍼 qpos·그리퍼 명령·물체 *_pos; 기록 실패는 에피소드에 영향 없게 격리). 팔 ④ s0 ckpt · task2 × 2 | ✅ 1m44s(03:12→03:13). 0/2(M 끔) · trace.npz 280스텝 × (EE·그리퍼 qpos·명령·물체 7종 pos·물체→EE 상대위치) 정상 · metadata ablate_extra=True |
| 41107438 | AIP 1×1 (osmesa) | 12:00:00 | **원인 분리: 팔 ④ s0 M 끄기 롤아웃** 500 ep — afterok(④ 롤아웃 41076174 · 스모크 41107393). 올라가면 M이 해로움, 그대로/하락이면 M 무기여 또는 의존 | ✅ 5h27m(03:13→08:40, ~5.5 GPU·h). **SR 0.6% (3/500)** 과제별 0/0/4/0/2/0/0/0/0/0% — M을 끄면 더 떨어짐 = 정책이 M에 강하게 의존 |
| 41075939 | AIP 1×1 H100 (osmesa, cpu 4) | 00:20:00 | **외형 이동 렌더 테스트** — libero_object task0 init0: (A) `scene_properties` 바닥/벽 텍스처 교체 · (B) 런타임 `mat_rgba` 틴트(바닥/벽·물체) 전후 PNG + 저차원 상태·성공 판정 불변 확인 (`logs/e3/appearance_test/`) | ❌ FAILED 10-04 19:45–19:45:56 (28 s · 1 GPU × 0.008h) — 스크립트 버그(`MjModel.mat_id2name` 없음, env 생성·init 0 적용까지는 정상). 스크립트 수정 완료·미재제출 |
| 41076196 | AIP 1×1 H100 (osmesa, cpu 4) | 00:20:00 | **외형 렌더 테스트 재제출** — 41075939 실패 원인(robosuite MjModel에 `mat_id2name` 없음 → `mujoco.mj_id2name`) 수정본. (A) `scene_properties` 바닥/벽 교체 · (B) `mat_rgba` 틴트 · 상태·성공 판정 불변 + PNG | ✅ COMPLETED 10-04 21:13:33–21:14:21 (48 s · 1 GPU × 0.013h) — (A) `scene_properties` floor wood-plank: 저차원 obs 차 init 0.0 / 20step 0.0, 성공 플래그 동일, 픽셀 |Δ| 42.5 (바닥 확연히 변경, 벽은 agentview에 안 보임) · (B) `mat_rgba` 틴트(floorplane·walls_mat·alphabet_soup_1_textured·basket_1_basket): init 0.0 / 20step 1.1e-3(별도 env 인스턴스 + `sim.forward()` 영향 추정), 성공 동일, 픽셀 |Δ| 60.6 (바닥 갈색·바구니 파랑, 수프캔 틴트 약함) |

### 2026-10-04 분리 축 2단계 — P 외형 판독(블록 위치) ([factor_shift_plan.md](factor_shift_plan.md) §3)

**목적**: 분리가 P의 외형 판독을 해치지 않는가(판정 = C0 P_t ≥ plain P_t, CI 비열위) + gap 스윕 관찰(§3-b). 타깃 = 프레임 t 블록 3개 xyz 9-d(`scene_obs` 6:9/12:15/18:21 — lift_blue_block 세그먼트로 인덱스 확인). 조건 = D→D(`TRAIN_SCENES=D`), attentive·cap 200·gap 10/20/30/45·probe seed {42,1,2}. 신규 = `--target scene_pos`(`calvin_scene_target`, `load_segment_frames(with_scene)`, `out_dim` 전달, CSV 차원 동적). 팔 5 = C0 P_t · plain P_t · C0 M(낮아야 정상) · C0 P 2장 · no-M Image MAE P_t(ViT-B 768, 크기 불일치 → 참고 팔). 제출 `paper_artifacts/tables/factor_shift/submit_fs2.sh {min|full}`. 사용자 승인 10-04.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 41026898 | normal V100 1×1 | 06:00:00 | **최소 칸** — C0 P_t × seed 42 (신규 타깃 end-to-end 확인) | ✅ 27m20s (~0.46 GPU·h). 파이프라인 정상(D 4764→200, eval 1087) · **블록 위치 9-d R² ≈ 0 (gap10/20/30/45 = 0.005/0.008/0.008/0.001, cos 0.91 = 평균 예측)**. 타깃 자체는 정상(std 10–18cm, 195/200 고유 배치, 학습/시험 분포 유사) → 원인 후보: 단일 쿼리 attentive 판독기로 3물체 위치 동시 추출 불가 vs C0 P가 위치를 안 담음 |
| 41037641 | normal V100 **2 GPU** (mem 170GB) | 06:00:00 | **양성 대조** — DINOv2(위치 정보 풍부, 2프레임 rgb) 같은 타깃·판독기 · gap30 · seed 42. ≈0이면 판독기 구조 원인, 높으면 C0 P 표현 원인 | ❌ FAILED 15s — CALVIN probe의 attentive는 parvo/videomae(vla)만 지원(DINOv2 attentive는 E0 ΔL 경로 전용) |
| 41037935 | normal V100 2 GPU | 06:00:00 | **양성 대조 대체** — VideoMAE-ours(vla, MAE 패치 토큰) 같은 타깃·판독기 · gap30 · seed 42 | ✅ 10m58s (V100 2장 ~0.37 GPU·h). **9-d R² 0.102** (블록별 x/y/z: 빨강 −0.45/+0.39/−0.07 · 파랑 +0.13/+0.28/+0.22 · 분홍 +0.06/+0.32/+0.24) vs C0 P_t 0.008. 판독기가 위치를 일부 뽑지만 양성 대조로도 약함 → 판독기 구조 한계 + 표현 차이 둘 다 시사(분리 불가) |
| 41069003 · 41069004 | normal V100 2장 · 1장 | 06:00:00 | **블록별 판독기(쿼리 1개 × 블록 3) 측정 가능 확인** (사용자 승인 10-04, 결과 전 고정 = factor_shift_plan 결정 이력) — 003 VideoMAE-ours gap30 s42(기준 ≥0.3) · 004 C0 P_t s42 gap 4종(본 비교 첫 칸 겸용). 단일 쿼리 최소 칸(41026898) 산출 폴더는 같은 SUFFIX라 삭제(수치는 위 행에 기록) | ✅ 003 17m12s(V100 2장) · 004 28m18s. **VideoMAE 9-d 0.134 < 0.3 → 사전 등록대로 2단계 "이 판독 방식으로 측정 불가" 종료.** 블록별 x/y/z: VideoMAE 빨강 −0.07/0.33/0.04 · 파랑 0.07/0.26/0.12 · 분홍 0.03/0.28/0.16 · C0 P_t gap30 0.032(y만 0.1~0.14, x·z ≈0). 단일 쿼리 대비 VideoMAE 0.102→0.134, C0 0.008→0.032 |

### 2026-10-03 분리 축 1단계 — CALVIN 외형 이동(ABC→D) probe ([factor_shift_plan.md](factor_shift_plan.md) §2)

**목적**: 외형만 바뀔 때 분리된 M의 모션 판독이 섞인 표현보다 덜 떨어지는가. 판독기 학습 환경 ABC(이동) vs D(기준), 시험 = validation(D) 1087 세그먼트 공통. 측정 = 팔별 Δshift = R²(ABC→D) − R²(D→D). 프로토콜 = 라운드 1 승계(cross-folder · attentive · cap 200 · gap 10/20/30/45 · probe seed {42,1,2}). 신규 = `--train-scenes`(`src/datasets/calvin.py` `load_scene_ranges`·`filter_segments_by_scene`; training 세그먼트 환경 경계 걸침 0 확인 — A 6027/B 6465/C 5710/D 4764). 팔 5 = C0 M · C0 P 2장 · plain P 2장 · C0 P_t⊕M · raw ΔL(바닥선). SiamMAE 같은 데이터 ckpt 없음 → 열 비움(계획서 규칙). 제출 `paper_artifacts/tables/factor_shift/submit_fs1.sh {min|full}`. 최소 칸 먼저(사용자 규칙).
⚠️ 자원: 10-03 21:3x 기준 MIG 대기열에 같은 계정 SFA 잡 배열 ~2,147개 PD → mig-1g 예상 시작 10-05, mig-3g 2027(백로그), normal 10-04 18:38, CPU(normal_cpu/long_cpu) 10-05, core_* QOS 불가 → **AIP(10-04 08:49 예상)로 제출**.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 40863271 · 40863272 | AIP 1×1 H100 ×2 (8 CPU) | 06:00:00 | **최소 칸** — C0 M(`m_only`) × {ABC, D} × probe seed 42 × gap 4종. 목록 `jobs_fs1_min_20261003.txt` | ✅ 둘 다 COMPLETED 17m46s (10-04 02:02→02:19, 예상보다 일찍 시작; ~0.59 GPU·h). 필터 정상: ABC 22966→18202 · D 22966→4764 세그먼트 → cap 200, 학습 쌍 ABC 10036 / D 10047(gap10) 동등. **EE 위치 R²(dims 0–2 평균) ABC→D / D→D / Δshift**: gap10 0.320/0.418/−0.098 · gap20 0.413/0.538/−0.125 · **gap30 0.373/0.475/−0.102** · gap45 0.331/0.424/−0.093. D→D gap30 0.475 ≈ 라운드 1 C0 M 0.47(정합). 판정은 대조 팔 필요 |
| 40957282~309 | normal V100 1×1 ×28 (8 CPU) | 06:00:00 | **1단계 전체** (사용자 승인 10-04) — 팔 5(C0 M · C0 P 2장 · plain P 2장 · C0 P_t⊕M · raw ΔL) × {ABC, D} × probe seed {42,1,2}, 최소 칸 2잡 제외. normal = 즉시 시작·라운드 1과 같은 V100 (AIP 10-05 00:43, mig-1g 10-05 21시 예상). 목록 `jobs_fs1_full_20261004.txt` | **중간 점검(서브에이전트, 12/28 완료 시점) 통과**: 12/12 COMPLETED · 환경 필터·세그먼트 200/1087·eval 쌍 32183·체크포인트·parvo_mode·train_scenes·probe_seed 전부 정합 · NaN/Traceback 0 · 소요 raw 17.5 / M 21 / 2스트림 25분 · ✅ **28/28 COMPLETED** (09:30→10:30, 합 9.51 GPU·h V100). 집계 `paper_artifacts/tables/factor_shift/{fs1_agg.txt,README.md}` |
| 40974182~189 | normal V100 1×1 ×6 (8 CPU) | 06:00:00 | **VideoMAE-ours 대조군 추가** (사용자 승인 10-04, 결과 전 판정 고정 = factor_shift_plan 결정 이력) — plain P 2장 D→D 0.071 바닥 → 섞어 배웠지만 모션을 읽는 대조군. `videomae-ours` · `videomae/20260415_012017/best_model.pt` · vla · attentive × {ABC, D} × seed {42,1,2}. 목록 `jobs_fs1_vmae_20261004.txt` | ❌ **6/6 OUT_OF_MEMORY** (14–31분, 합 1.75 GPU·h) — attentive 판독용 ViT-B 패치 토큰(768-d×2프레임) 적재가 normal 1 GPU 고정 배분 85.2GB 초과(MaxRSS 55GB 시점에 kill, gap10 eval 53923쌍 인코딩 직후). 비교: C0 P 2장(384-d) 피크 37GB |
| 40981190~195 | normal V100 ×6 | 06:00:00 | 위 재제출 `--mem=180G` | ❌ CANCELLED (~1분) — normal은 GPU당 cpu 12·mem 85200M 강제 배분, `--mem` 무시 확인 후 취소 |
| 40981341~346 | normal V100 **2 GPU**×6 (cpu 24·mem 170.4GB) | 06:00:00 | 위 재제출 — 메모리 확보용 GPU 2장 요청(1장은 유휴, 코드·측정 경로 무변경). `NGPU=2` | ✅ 6/6 COMPLETED (11:56→13:34, 합 9.82 GPU·h ×2장 기준). gap30 VideoMAE D→D 0.648 · ABC→D 0.240 · **Δshift −0.408±0.382** vs C0 M −0.098±0.030 → 고정 규칙 **동급**(CI 겹침). seed별 VideoMAE −0.374/−0.274/−0.576 vs M −0.102/−0.085/−0.108. 표 `factor_shift/README.md` |

### 2026-10-03 E3 0단계 — 데모 수 캘리브레이션 ([claim_spine_v2.md](claim_spine_v2.md) §4.4)

**목적**: BC 가치 실험(주장 C)의 좌표 설정. 팔 ②(외형 2장 = 기존 "P-only") × C0 인코더(`two_stream_v15b_step1_comp_mae_s/20260629_101634/latest.pt`)로 SR 20~60% 데모 수를 찾음. 필수 교정 §4.3 적용: 간격 g=10(LIBERO 20Hz → 0.5s = 사전학습 gap 중심 15@30fps) · copycat dropout p=0.1(과거 프레임 채널) · `--max-demos-per-task`(seed·task 고정 부분집합). 신규 플래그 `--motion-gap`·`--motion-dropout-p`·`--max-demos-per-task`(sbatch `MOTION_GAP`·`MOTION_DROPOUT_P`·`MAX_DEMOS`). 최소 잡 먼저(사용자 규칙).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 40843199 | mig-3g.40gb 1×1 (8 CPU) | 00:40:00 | **스모크** — ① 어댑터 단위 검사(g=10 짝짓기 = 기존 경로 (j, j+10) 쌍과 일치 · dropout이 과거 프레임 P에만 ~0.1) ② libero_object · 데모 5 · g=10 · p=0.1 · 1ep 10배치 end-to-end + aug PNG. 스크립트 `/proj/external_group/mrg/logs/e3/smoke.sh` (로그인 노드 CPU forward 10분 timeout → 컴퓨트로) | ✅ 1m37s (~0.01 GPU·h, MIG 1/2). ① 출력 (2,3,768) · dropout 과거 P 0.097 / 현재 P 0.000 · PAIR_OK False → 아래 40843200에서 TF32 오차로 판명 ② obs (32,20,3,224,224)·actions (32,10,7) 짝 일치 · 데모 5 → task당 639~782 시퀀스(총 7224) · trainable 2.9M · loss 5.52→ep 3.99 · aug PNG 시점 일관 확인 |
| 40843200 | mig-3g.40gb 1×1 (4 CPU) | 00:15:00 | **짝짓기 수치 점검** — 스모크 ①에서 PAIR_OK False(atol 1e-4) → g 경로 vs (j, j+10) 쌍 max\|diff\|를 TF32 on/off·배치 shape 잡음 기준선과 비교 (`logs/e3/pair_check.sh`) | ✅ <1분. TF32 off: max\|diff\| 4.8e-7 (일치) · TF32 on: 7.9e-4 (\|feat\| 0.79 대비 0.1%) → **로직 정상, False는 TF32 수치 오차** |
| 40843201 | mig-3g.40gb 1×1 (8 CPU) | 2-00:00:00 | **최소 칸** — 팔 ② · libero_object · **데모 10** · seed 0 · 50ep · attentive · AMP · aug-on(정규 §6) · g=10 · p=0.1. SUFFIX=`e3cal_p2_d10_g10_dp01`. 롤아웃 위치 미정(사용자 확인) | ✅ COMPLETED 1h26m (14:32→15:58, MIG 1/2 → ~0.72 GPU·h H100 환산). 50ep 완주, 103 s/ep. eval loss −2.28(ep1)→−16.6(ep10)→−22.50(ep50, best=final). ⚠️ eval split은 같은 데모의 시퀀스 무작위 분할(누수) → 과적합 판단 불가, 판정은 SR로. ckpt `libero_bct/parvo-ptptk_libero_object_seed0_20261003_143234_e3cal_p2_d10_g10_dp01/best.pt`. **SR 롤아웃 미실행** |
| 40843399 | normal V100 1×1 (8 CPU) | 00:40:00 | **클러스터 롤아웃 스모크** (사용자 승인 10-03: 롤아웃 = 클러스터) — 신규 `scripts/cluster/rollout_libero_bct.sbatch`(EGL·normal; MIG는 EGL 실패 선례) · 위 ckpt · task 0 × 2 trial. 확인: EGL 렌더 · g=10 롤아웃 히스토리 경로 무에러 · 에피소드당 시간 | ❌ CANCELLED (미시작, 과금 0) — normal V100 만석·대기 38·예상 시작 10-04 14:27. osmesa 대안(40843414) 통과로 취소 |
| 40843414 | mig-3g.40gb 1×1 (8 CPU) | 00:40:00 | **롤아웃 스모크 osmesa 대안** — 같은 ckpt·task 0 × 2 trial, `RENDER=osmesa`(CPU 렌더, SFA 검증 폴백; MIG는 EGL 불가). 즉시 시작 가능. 에피소드당 시간으로 500ep 비용 판단 | ✅ 1m35s (~0.01 GPU·h). 에피소드 2개 63 s(성공 160 step · 실패 290 step) → **~30 s/ep**, errored 0, g=10 히스토리 경로 정상. task0 1/2 성공(n=2, 판정 아님). sbatch 기본값을 osmesa·mig-3g로 변경 |
| 40843449 | mig-3g.40gb 1×1 (8 CPU) | 12:00:00 | **E3 0단계 롤아웃 본** — 위 데모 10 ckpt · libero_object 10 task × 50 trial = 500 ep · rollout seed 7(§6) · osmesa. 예상 ~4–5h. 결과 `results/libero_rollouts/<stem>_t50/` | ✅ COMPLETED 4h09m (16:34→20:43, MIG 1/2 → ~2.1 GPU·h H100 환산). **SR 39.0% (195/500)**, errored 0. 과제별 34/6/86/24/6/90/58/24/32/30% (편차 6~90%). → 0단계 목표 구간(20~60%) 안 = **데모 10을 E3 저데모 지점으로 확정**, 데모 5·20 추가 학습 불필요. ~25 min/과제 |

### 2026-10-02 E0 — 외부 RGB 인코더 + ΔL 바닥선 ([claim_spine_v2.md](claim_spine_v2.md) §3)

**목적**: 리뷰어 UnGc W1 미측정분 — DINOv2·SigLIP·VC-1에 ΔL 한 장을 이미지로(부호 유지 `0.5+0.5·ΔL` / `|ΔL|`, 3채널 복제) 먹여 라운드 1과 같은 probe(CALVIN cross-folder gap30 attentive · LIBERO 전이 행렬, probe seed {42,1,2}). 대조 행(C0/C1 M·F1·F3) = 라운드 1 재사용. 사전 등록 판정 = claim_spine_v2 §3. 최소 칸 먼저(사용자 규칙) → 보고 → 전체. 제출 스크립트 `paper_artifacts/tables/refinement_floor/submit_e0.sh`. 파티션 = 라운드 1·2와 같은 normal V100.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 40769305 | normal 1×1 V100 (4 CPU) | 00:20:00 | **스모크** — 세 인코더 × 두 입력 변형 patch 토큰 shape·유한성 + VC-1 토큰 경로 재구현이 원본 CLS와 일치하는지 (로그인 노드 10분 timeout → 컴퓨트로) | ✅ 47s (~0.01 GPU·h). DINOv2 (n,256,768) · SigLIP/VC-1 (n,196,768) fp16 유한 · VC-1 CLS 재현 max\|diff\| 0.0 |
| 40769563 | normal 1×1 V100 | 02:30:00 | **최소 칸** — DINOv2 · `dl_signed` · CALVIN · probe seed 42 | ✅ 11m23s (~0.19 GPU·h). 쌍 6114/32183 = 라운드 1 일치. **pos R² −0.333** (per-dim +0.021/−0.308/−0.713, agg +0.047, best_ep 15) — raw ΔL 0.218·C0 M 0.470보다 낮음. 전체 제출은 사용자 확인 대기 |
| 40773417~455 | normal 1×1 V100 ×35 | 02:30:00 | **E0 전체** (사용자 승인 10-02) — {dinov2,siglip,vc1} × {dl_signed,dl_abs} × probe seed {42,1,2} × {CALVIN, LIBERO 전이 행렬}, 최소 칸 제외. 잡 목록 `paper_artifacts/tables/refinement_floor/jobs_e0_full_20261002.txt`. sbatch에 `python -u` 추가(진행 로그 버퍼링 해소, 결과 무영향) | ❌ **취소** 10-02 20:52 (사용자 승인). V100 32장 중 31장이 타 사용자 2~3일 잡 점유 + 남은 1장 노드 CPU 4개(요청 12) → 34잡 대기. 실행 중이던 40773417(xfer dinov2_signed s42)도 이동 위해 취소 — **20m32s × 1 V100 ≈ 0.34 GPU·h 소모, 산출 없음**(spatial in-suite 0.749까지만 로그). 목록 `jobs_e0_full_v100_cancelled_20261002.txt` |
| 40776608~644 | mig-1g.10gb 1×1 ×35 (8 CPU) | 02:30:00 | **E0 전체 재제출** — 위와 같은 35칸, 파티션만 mig-1g.10gb(빈 조각 53개). 취소 후 재제출(scontrol 파티션 변경 = GPU 종류 바뀌면 자원 부풂 선례 → 금지). 하드웨어 V100→H100 1/7 = 라운드 1과 차이(09-28 MIG 재측정 drift 0 선례). 목록 `jobs_e0_full_20261002.txt` | ✅ 35/35 COMPLETED 20:41→21:19 (10–35m/잡, **합 12.3 MIG-1g slice·h**). 쌍 개수 라운드 1 일치(CALVIN 6114/32183 · LIBERO spatial 41700/9690·object 50679/12710·goal 41270/11100). 하드웨어 parity: xfer dinov2_signed s42 spatial 0.7487 = V100 취소분 로그와 동일. 집계 `paper_artifacts/tables/refinement_floor/e0_agg.txt` → 판정 = claim_spine_v2 결정 이력 10-02 |

### 2026-09-28 C2 거울 ablation — M-recon만 제거, routing 유지 (사용자 승인 09-28)

**목적**: STEP 1 caveat ① 해소 + 리뷰어 공통 요구. 기존 plain(36652564)은 M-recon off + routing `v_from_m` 두 노브를 동시에 바꿈 → C2 = plain submit line에서 **`V11_ROUTING_MODE=v_from_p` 하나만** 되돌림(= CoMP에서 M-recon만 제거). config = plain Model args 그대로(part1·50ep·batch128/GPU eff1024·LR2.8e-4·384/6·m6·no-Sobel·pair·pixel_pred·masked_anchor·indep_rot0). **판정(사전 등록, 결과 전 고정)**: STEP 1 same-probe 8칸. M motion 위치 너머 Δ ≤ +0.05(plain +0.016 수준) → M-recon 단독 인과 · C0 수준(~+0.3) 생존 → routing도 grounding 기여, 주장 = "M-recon + routing 결합"으로 수정. 중간 → 중간값 그대로 보고.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 40323989 | AIP 1×1 H100 | 00:40:00 | **sanity 1ep** (MAX_VIDEOS=1000·batch64) SUFFIX=sanity_c2_mirror. 점검: Model args에 `--v11-routing-mode v_from_p --v15-pixel-pred --v15-masked-anchor`·loss finite·L_mj=0(M-recon off)·params = plain 48,834,432 | ✅ COMPLETED 6m33s (~0.11 GPU·h). **4항목 PASS**: Model args = plain 36652564와 routing 한 곳만 다름 · params 48,834,432 일치 · L_mj=0 전 구간 · ep1 loss 0.2275 (batch500/1000 L_t 0.069/0.044, plain 0.075/0.048 동급) |
| ~~40329601~~ | AIP_long 2×4 H100 | 2-00:00:00 | C2 본학습 최초 제출 | ❌ **취소** 09-29 09:50 (0 GPU·h, 미시작). 대기 사유가 "higher priority partitions"로 전환 — AIP(PriorityTier 20)가 AIP_long(tier 2)보다 항상 먼저 배치되고, 타 사용자가 AIP에 3일짜리 1-GPU 잡을 연속 투입 중 → AIP_long은 사실상 기아. 사용자 승인 후 AIP로 이동 |
| 40373002 / 40373003 | AIP 1×1 H100 ×2 (32 CPU) | 01:30:00 | **1노드 대안 준비 sanity** (09-30 사용자 지시: 1노드 사본 추가 + 노드 효율화) — AIP_long/AIP 모두 2노드 확보 불투명(스케줄러 기본 backfill 창 24h → 2노드 예약이 안 잡혀 1-GPU 3일 잡이 계속 선점). launcher 수정: scratch stage-in을 video 디렉터리 단위 32-병렬 복사 + 종료 시 scratch 정리 trap. 002=`USE_SCRATCH=1` / 003=`USE_SCRATCH=0`, 둘 다 batch **256**/GPU(1노드×4 = eff 1024 본학습 설정)·1ep·MAX_VIDEOS=1000. 점검: stage-in 소요·파일 수 · OOM 없음 · 처리량 scratch vs GPFS · loss 정상 | 003(GPFS) ✅ 4m45s: 파라미터 48,834,432·loss 정상(ep1 0.4806, 마지막 배치 L_t 0.078)·OOM 없음·**449.8 samp/s**(1 GPU, batch256) · 002 ❌ 4s FAILED: g012에 `/scratch/tmp` 없음(`mkdir Permission denied`) — 노드별 상이(g001·g002 있음). → launcher에 `/tmp`(노드 로컬 7 TB 디스크) fallback 추가 후 재제출 |
| 40373042~044, 40373065~067 | AIP 1×1 H100 ×6 (1 CPU) | 00:03:00 | 노드 로컬 디스크 확인(g001/g002/g012, 각 1초). 첫 3개는 출력 경로를 로그인 노드 전용 /tmp로 잡아 결과 유실 → 공유 logs로 재실행 | ✅ /scratch/tmp: g001·g002 있음, g012 없음 · `/`(=/tmp) 7 TB 로컬 · RAM 1 TB · /dev/shm 504 G |
| 40373080 | AIP 1×1 H100 (32 CPU, g012 지정) | 01:30:00 | scratch sanity 재제출 — `/tmp` fallback 경로 검증 위해 g012 고정 | ✅ COMPLETED 1h19m (~1.3 GPU·h). `/tmp` fallback 작동 · **stage-in 71.8분**(part1+test, 32-병렬, 노드 디스크 +~300 GB) · **처리량 904.5 samp/s vs GPFS 449.8 (2.0×)** · ep1 loss 0.4859(GPFS 0.4806 동급) → 사전 기준(>4%) 충족, 1노드 본학습에 scratch 채택 |
| 40374065 | AIP 1×4 H100 (32 CPU/task) | 3-00:00:00 | **🚀 C2 본학습 1노드 사본** (09-30 사용자 지시) — env 동일, batch **256**/GPU×4 = eff 1024(plain과 동일)·`USE_SCRATCH=1`·SUFFIX=refine_c2_mirror_s_1n. 2노드 사본 40343290과 병행, **먼저 RUNNING 된 쪽 채택·나머지 자동 취소**(체인 `c2_chain2.sh`, 이후 probe 8칸 자동). 추정 stage-in ~72분 + 학습 18–40h | ✅ **COMPLETED** 10-01 09:12 → 10-02 04:01, **18:48:59 × 4 GPU = 75.3 GPU·h** (stage-in 71분 포함). 50ep 완주, final train 0.0832 / eval 0.0861. ep6 붕괴 상태(loss ~0.09)에서 말단 소폭 하강(ep47–50 0.086→0.083)만, 회복 없음. ckpt `two_stream_v15b_refine_c2_mirror_s_1n/20261001_102526/latest.pt`. 체인은 세션 재시작으로 소멸 → probe 수동 제출 |
| 40690666~673 | mig-3g.40gb 1×1 ×8 | 00:40:00 | **C2 판정 8칸** (사전 등록, STEP 1 same-probe: `fc2_{m,pt}_{act,id}{,_pos}`, ep50) | ✅ 2–3m/잡 (~0.2 GPU·h MIG 1/2). raw/Δ: M motion **0.154/+0.017** · M identity 0.141/+0.024 · P identity 0.706/+0.494 · P motion 0.102/−0.014 → **사전 등록 기준(Δ ≤ +0.05) 충족 = M-recon 단독 인과**. C2 ≈ plain(0.107/+0.016) |
| 40452004~007 | mig-3g.40gb 1×1 ×4 | 00:40:00 | **C2 중간 점검** — 망가지기 전(ep4) vs 후(ep12) ckpt × {M motion raw, P_t identity raw}, STEP 1 same-probe 조건. 목적: 복원 손실 정체가 표현 붕괴인지 판정(판정 해석 오염 여부) | ✅ ~3m/잡. **ep4: M motion 0.094 · P identity 1.000** / **ep12: M 0.116 · P identity 0.186**(chance 0.10) → ep6 이후 P 표현 붕괴 확인. M은 붕괴 **전**부터 이미 낮음(plain 최종 0.107 수준) |
| 40452905~907 | mig-3g.40gb 1×1 ×3 | 00:40:00 | 같은 시점(ep4) 기준점: C0 ep4 M motion · plain ep4 M motion · plain ep4 P identity — "M 미형성이 붕괴 때문인가" 분리 | ✅ ~3m/잡. ep4 M motion: **C0 0.795 / plain 0.183 / C2 0.094** · plain ep4 P identity 1.000 (세 모델 모두 ep4엔 학습 건강) |
| 40454825 | mig-3g.40gb 1×1 | 00:40:00 | 미학습 M 기준점(`parvo-random` init seed 0) M motion, 같은 arena | ✅ 2.5m. **0.400** → M-recon 없이 P만 돕는 M(plain 0.183·C2 0.094)은 **미학습보다 낮음** = P 보조 gradient가 M의 motion 가독성을 깎음 [잠정: init seed 1·probe 1회] |
| ~~40343290~~ | AIP 2×4 H100 | 2-00:00:00 | C2 본학습 2노드 사본 (AIP 재제출) | ❌ **취소** 09-30 (0 GPU·h, 미시작) — 사용자 결정: 1노드 사본(40374065)만 유지. 2노드 사본이 우선순위가 더 높아 24h backfill 창 안에 들면 노드 2대를 예약해 1노드 사본 시작을 막을 수 있음 + 1노드가 GPU·h·속도(로컬 NVMe) 우위. 비교 조건 차이(4 GPU·데이터 순서)는 각주 |

### 2026-09-28 C1-DN factorization 재측정 (STEP 1 same-probe 재현)

**목적**: 주장 모델 C1-DN(`…_denoise_augtgt/20260927_235906/checkpoint_epoch0010.pt`)이 STEP 1 메커니즘 지표(M motion·P identity 이중분리)를 C0 수준으로 유지하는지. 프로토콜 = 07-08 STEP 1 판정(36785365~380) 그대로: libero_object·attentive·gap20·parvo `m_only`/`p_t_only` × action/identity × raw / ⊕pos(POSCTRL=concat). 추가로 C0(`step1_comp_mae_s/20260629_101634/latest.pt`) raw 2×2 재측정 = 07-02 이후 probe 코드 변경에 의한 drift 점검(기준 0.835/0.526/0.547/0.999). motion 지표 = 위치 3축 R² 평균(07-08 표 규약). AIP 대신 mig-3g.40gb(유휴 8 slice, 단가 절반).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 40321645~656 | mig-3g.40gb 1×1 ×12 | 00:40:00 | C1-DN 8잡(`fdn_{m,pt}_{act,id}{,_pos}`) + C0 drift 4잡(`fc0_{m,pt}_{act,id}`) | ✅ 12/12 COMPLETED 2~3m/잡 (~0.3 GPU·h, MIG 1/2). **C0 drift 없음**(0.835/0.526/0.547/0.999 정확 재현). C1-DN raw/Δ: M motion 0.785/+0.320 · M identity 0.448/+0.241 · P_t motion 0.621/+0.209 · P_t identity 1.000 → 방향성 이중분리 유지, 단 M−P motion Δ 격차 축소(C0 2.7× → 1.5×, P가 motion을 더 담음). 표 = refinement_floor README |

### 2026-09-25 Refinement-floor C1 — 밝기 증강 CoMP-S ([refinement_floor_plan.md](refinement_floor_plan.md))

**목적**: 새 base C1 = 제출본 CoMP-S(36177296) + 프레임 쌍 독립 밝기 증강(`BRIGHT_AUG=1`). CPU smoke PASS(증강 off = 수정 전 코드와 전 loss 항 소수 8자리 일치, C0 latest.pt strict load). AIP 20/20 점유(+g003 타 2노드 잡 예약) → sanity는 mig-3g.40gb.

| JobID | 자원 | --time | 목적 | 결과 |
|---|---|---|---|---|
| 40275368 | mig-3g.40gb 1×1 | 00:40:00 | **sanity 1ep** (plan §3.4-2) — C0 submit line(part1·384/6·m6·no-Sobel·pair·comp·floor0.02·LR2.8e-4) + `BRIGHT_AUG=1`, MAX_VIDEOS=1000·**batch64**(40GB slice 선례). SUFFIX=sanity_refine_bright. 점검: L_mB 자리·L_mA 양수·`[bright] dc_offset` vs `motion_absdl` 자릿수 | ✅ COMPLETED 6m17s (~0.05 GPU·h, MIG 1/2). **게이트 PASS**: L_mB step500/1000 = 0.044/0.040 (C0 36177296 동 step 0.038/0.033 — 깨끗한 타깃 복원이라 +20%, 같은 자리) · L_mA 0.0008→0.0003 (0 붕괴 없음) · `[bright]` dc_offset **0.051** vs motion_absdl **0.080** (같은 자릿수, plan 기대 0.05–0.1) · gain std 0.115(=U[0.8,1.2] 이론 0.1155)·ramp_frac 0.499. params 56,109,568 = C0 일치. `--bright-aug` Model args 전달 확인 |
| 40275371 | AIP_long 2×4 H100 | 2-00:00:00 | **🚀 C1 본학습** — C0 submit line 그대로(part1·50ep·batch128/GPU eff1024·LR2.8e-4·384/6·m6·no-Sobel·pair·comp·floor0.02, caseA1.0·indep_rot0.1·qk off 기본값) + `BRIGHT_AUG=1`. SUFFIX=refine_comp_s_bright. 예상 ~14h wall ≈ 110 GPU·h (C0 실측 13h42m). `--test-only` 예상 시작 09-26 02:03 (AIP 전 노드 점유) | ✅ COMPLETED 09-25 16:33 → 09-26 13:09, **20:35:22 × 8 GPU = 164.7 GPU·h** (C0 대비 34% 느림, 원인 미확인). 50ep 완주, NaN·발산 없음. 최종 L_t 0.00389 / L_pred 0.00206 / L_mj 0.00226 (C0 ep50 L_t ~0.0048). [bright] 50ep 내내 안정(dc_offset 0.056 / motion 0.071). ckpt `two_stream_v15b_refine_comp_s_bright/20260925_163504/latest.pt` |
| ~~40275521~523~~ | mig-3g.40gb 1×1 ×3 | 01:30:00 | 아래 3잡 최초 제출 | ❌ 즉시 취소(0 GPU·h) — mig-3g 큐가 타 세션(SFA) 잡으로 09-26 14시까지 적체 → V100 재제출 |
| 40275526 | normal V100 1×1 | 01:30:00 | **2단계 최소 칸 ① F1 raw ΔL 단독** — CALVIN xfold gap30 attentive (`ENCODER=raw-dl`, 토큰 196×256, 학습 파라미터 0). SUFFIX=refine_F1_m | ✅ 7m12s (~0.12 GPU·h V100). pos R² **0.225** (dim 0.331/0.094/0.252), best_ep=20(=마지막 → probe 미수렴 가능) |
| 40275527 | normal V100 1×1 | 01:30:00 | **② C0 M 단독** (`PARVO_MODE=m_only`, C0 latest.pt) — ①과 같은 조건. SUFFIX=refine_C0_m | ✅ 7m47s (~0.13 GPU·h). pos R² **0.444** (0.623/0.328/0.382), best_ep=17 |
| 40275528 | normal V100 1×1 | 01:30:00 | **③ C0 P_t⊕M** (`p_t_m`) — 파이프라인·V100 parity 점검 (기존 H100 값 pos 0.487 재현 기대). SUFFIX=refine_C0_ptm | ✅ 8m18s (~0.14 GPU·h). pos R² **0.535** — 기존 H100 0.487 대비 **+0.048** (같은 segment·pair 6,114/32,183·seed42) → run-to-run/하드웨어 변동 폭 미확인, seed 반복 필요. 세 잡 설정 동일 확인(중간 점검 에이전트). CSV `paper_artifacts/tables/refinement_floor/calvin_min_cell.csv` |
| 40275837~842 | normal V100 1×1 ×6 | 01:00:00 | **seed 변동 폭 측정** — 위 ①F1 raw ΔL·③C0 P_t⊕M 두 팔 × {같은 설정 재실행(837/838, 재현성) · probe seed 1(839/840) · probe seed 2(841/842)}. 신규 `PROBE_SEED`(데이터 segment 고정·probe 초기화/셔플만 변경). 판정: seed std<0.05면 나머지 5팔 seed3 확장, ≥0.1이면 seed 수/probe 안정화 재검토. SUFFIX=refine_{F1_m,C0_ptm}_s{rep,1,2} | ✅ 각 3~5m (합 ~0.4 GPU·h V100). **재실행 = 비트 동일**(F1 0.2254·C0 0.5351, V100 결정론적). pos R² seed{42,1,2}: F1 0.225/0.191/0.237 → **0.218±0.024** · C0 P_t⊕M 0.535/0.451/0.479 → **0.488±0.043** (기존 H100 0.487 = seed 평균과 일치 → 0.535는 유리한 seed, 하드웨어 설명 불필요). std<0.05 → 확장 기준 충족. ⚠️ best_ep 거의 전부 20(마지막) = 20ep probe 미수렴이 전 팔 공통 |
| 40276310~323 | normal V100 1×1 ×14 | 01:00:00 | **바닥선 팔 확장 (사용자 승인 09-25)** — CALVIN xfold gap30 attentive, M 단독 열, probe seed {42,1,2}(`PROBE_SEED`, 데이터 고정): C0 M 단독 seed1·2(310/311) · F1′ 고정 랜덤 투영 256→384(`RAW_DL_VARIANT=proj`) · F1-aug probe 학습 split만 C1 밝기 증강(`aug`) · F2 전역평균 제거+패치 표준화(`norm`) · F3 미학습 CoMP-S(`parvo-random`, init seed 0/1/2↔probe 42/1/2). F4 DINOv2+ΔL은 입력 규약 미정(plan 미기재)으로 보류. SUFFIX=refine_{C0_m,F1proj_m,F1aug_m,F1norm_m,F3_m}_s{42,1,2} | ✅ 3~6m/잡 (합 ~1.4 GPU·h V100). M 단독 pos R² (seed3 평균±std): **C0 M 0.470±0.049** · F3 random-init 0.246±0.014 · F1′ 투영 0.239±0.011 · F1 raw 0.218±0.024 · F2 정규화 0.130±0.010 · F1-aug 0.052±0.004 (C0 P_t⊕M 0.488±0.043). raw 계열 best_ep 전부 20 → 미수렴 진단 60ep 잡(아래) |
| 40276371~376 | normal V100 1×1 ×6 | 01:30:00 | **probe 수렴 진단** — F1 raw·C0 M 단독 × seed{42,1,2}, `PROBE_EPOCHS=60`(정규 20의 3배, 진단 전용·표에 미혼입). 질문: 20ep 비교가 raw에 불리하게 치우쳤나. SUFFIX=refine_{F1_m,C0_m}_e60_s{42,1,2} | ✅ 4~9m/잡 (합 ~0.6 GPU·h V100). 60ep pos R²: F1 raw **0.223±0.005**(20ep 0.218, best_ep 30/44/58 = 평탄 수렴) · C0 M **0.576±0.033**(20ep 0.470, best_ep 59/56/56 = 아직 상승). → 20ep 미수렴은 raw가 아니라 **C0에 불리**했음, 격차 확대(×2.2→×2.6) |
| 40277161~163 | normal V100 1×1 ×3 | 02:00:00 | **3단계 nuisance 강건성 파일럿** (plan §5.3-e, 판정축 ⓢ) — 깨끗한 train으로 probe 1회 fit(20ep, seed42, best epoch 고정) → eval 프레임 교란 후 ΔL 재계산·재인코딩: gain{0.9,1.1,1.2,1.3}(t+k)·ramp{0.1,0.2,0.3}(t+k)·**shadow{0.2,0.4,0.6}**(t+k, 학습 미경험)·noise σ{0.01,0.02,0.04}(양 프레임). 교란 난수 (kind,level) 고정 → 팔 간 동일. 161=C0 M 단독 · 162=F1 raw · 163=F2 정규화. 그림자 타원 반축 0.15–0.35·경계 폭 0.1 = 구현 선택(plan 미기재). SUFFIX=refine_pert_{C0_m,F1_m,F1norm_m}_s42 | ✅ 33~44m/잡 (합 ~2 GPU·h V100). pos R² clean→교란: **C0 M** 0.496 → gain0.9 −9.9·1.3 −20.2 / ramp0.3 −0.40 / shadow0.6 −2.95 / **noise0.01 −2.01(0.04 −1.89, 강도 무관 평탄)** · **F1 raw** 0.225 → gain1.3 −4.2 / ramp0.3 +0.158 / shadow0.6 −0.31 / noise0.04 +0.223(무영향) · F2 0.123 → ramp0.1 −15.1 / shadow0.6 −1.02 / noise −0.39. ⚠️ C0 noise 평탄 = 구현 버그 배제 진단 필요 → 아래 |
| 40277461 | normal V100 1×1 | 01:00:00 | **교란 구현 진단** — C0 M 단독: gain 1.0(항등 → clean 재현돼야) · noise σ 0.001/0.003(평탄 원인 = 문턱 효과인지). SUFFIX=refine_pertdiag_C0_m_s42 | ✅ 14m32s (~0.24 GPU·h). **gain 1.0 = clean 정확 재현(0.4956) → 구현 정상**. noise σ: 0.001 → 0.492 · 0.003 → 0.406 · (파일럿) 0.01 → −2.01 · 0.04 → −1.89 = 0.003~0.01 사이 급락 후 포화 (σ0.01 ≈ 8bit 2.5단계). CSV `paper_artifacts/tables/refinement_floor/calvin_perturb_pilot.csv` |
| 40278188~202 | normal V100 1×1 ×15 | 02:00:00 | **교란 강건성 비교군 전체 (seed 3)** — 코드 리뷰·실측 2중 검증 통과 후(eval_protocols §4-b 확정). 고정 `EVAL_PERTURB` 4종 13단계. C0 M·F1 raw·F2 정규화 seed{1,2} 추가(seed42는 파일럿) + F1′ 투영·F1-aug·F3 random-init seed{42,1,2}. SUFFIX=refine_pert_{C0_m,F1_m,F1norm_m,F1proj_m,F1aug_m,F3_m}_s{42,1,2} | ✅ 15/15 COMPLETED (~03:20, 합 ~10 GPU·h V100). seed3 평균 pos R² clean→shadow0.6/noise0.01: C0 M 0.49→−2.59/−2.57 · F1 raw 0.22→−0.32/+0.22 · F1′ 0.24→−0.63/+0.24 · **F1-aug 0.05→0.04/0.05(clean부터 바닥 → §6(C) s* 정의 불가)** · F2 0.13→−0.92/−0.26 · F3 random-init 0.25→−4.93/**+0.24**. CSV `calvin_perturb_seed3.csv` |
| 40279535 | normal V100 1×1 | 02:00:00 | **LIBERO suite 간 무재학습 전이 최소 잡** (plan §5.3-d, 판정 (A)) — raw ΔL(F1), attentive, gap20, probe seed 42, `TRANSFER=1`: suite별 표준 split으로 probe fit·고정 → 3×3 행렬(대각=같은 suite, 비대각 6=전이). 판정 = 6방향 평균(사용자 결정 09-26). CPU 스모크(소형 데이터) 통과: 대각값 = 적합 시 best 소수 4자리 일치. SUFFIX=refine_xfer_F1_m_s42 | ✅ 7m11s (~0.12 GPU·h). pair 수 = 기존 표준 LIBERO probing과 일치(41,700/9,690 · 50,679/12,710 · 41,270/11,100). raw ΔL pos R²: 같은 suite 0.116/0.198/0.172 (평균 0.162) · 6방향 전이 평균 **−0.320** (spatial↔goal −0.085/−0.131, object 관련 −0.12~−1.12) |
| 40279609 | normal V100 1×1 | 02:00:00 | **라벨 효율 최소 잡** (plan §5.3-b, 판정 (B)) — CALVIN xfold gap30 attentive, raw ΔL, seed 42, `LABEL_FRACS="1.0 0.2 0.05 0.02"`: train pair 무작위 부분표본(비율마다 재샘플) → probe fit → 같은 전체 eval. **구현 선택 2건(plan 미기재)**: pair 단위 표본 · optimizer step 수를 100%와 일치(2%=480ep, 평가 20회). SUFFIX=refine_label_F1_m_s42 | ✅ 8m49s (~0.15 GPU·h). raw ΔL pos R² 라벨 100/20/5/2% = 0.214/0.230/0.260/0.223 (best_ep 20/96/240/384) → raw는 라벨 2%에도 안 무너짐 |
| 40285696~40285765 | normal V100 1×1 ×64 | 02:00:00 | **C1 측정 + 판정 (A)·(B) 비교군 (사용자 "이어서 진행" = 추천안 승인 해석, 09-26 13:4x)** — 팔 = C1·C0·F1·F1′·F1-aug·F2·F3 (M 단독) × probe seed {42,1,2}. ① CALVIN 교란 C1 ×3 (`EVAL_PERTURB` 고정 4종; LABEL_FRACS도 켜짐 — 부가, 판정 무관) ② LIBERO suite 간 전이 `TRANSFER=1` ×20 (F1 s42 기존) ③ CALVIN 라벨 효율 step 매칭 ×20 (F1 s42 기존) ④ 라벨 효율 20ep 고정 참고 열 `LABEL_FIXED_EPOCHS=1` ×21 (판정 미사용, step 매칭 편향 점검). ID 목록 scratch c1batch_ids.txt. SUFFIX=refine_{pert,xfer,label,labelfix}_{arm}_m_s{42,1,2} | ✅ 64/64 COMPLETED 14:54 (오류 0, 설정 점검 64/64 PASS). 합 ~25 GPU·h V100. 결과 = `paper_artifacts/tables/refinement_floor/verdict_inputs_20260926.txt` |
| 40298731~748 | normal V100 1×1 ×18 | 02:30:00 | **P_t⊕X 열 (사용자 지시 09-26: C1 + 강한 비교군 1개 먼저)** — 사다리 1단: P_t(C1의 P, 두 팔 공유) ⊕ {C1 M (`parvo p_t_m`) | raw ΔL (`parvo-raw`, 256d→384 zero-pad = 추가 probe 용량 0)} × 교란(CALVIN)·suite 간 전이(LIBERO)·라벨 효율(CALVIN) × probe seed {42,1,2}. CPU 스모크: 결합 토큰의 P/raw 부분 = 단독 인코딩과 일치, pad=0. 나머지 비교군 P_t⊕X는 이 결과 보고 후 결정. SUFFIX=refine_{pert,xfer,label}_{PtC1M,PtRaw}_s{42,1,2} | ✅ 18/18 COMPLETED ~16:13 (오류 0, 점검 PASS, 합 ~7 GPU·h). P_t⊕C1M vs P_t⊕raw: 전이 6방향 −1.29 vs −10.15 · 그림자0.6 −1.99 vs −3.75 · 노이즈0.01 −1.28 vs +0.22 · 라벨5% 0.33 vs 0.19. ⚠️ PtRaw probe best_ep 2–3(조기 과적합). `paper_artifacts/tables/refinement_floor/pt_x_20260926.txt` |
| 40310541 | core_s CPU 8c | 01:30:00 | **라운드 2 R2-4 진단 (plan §9, 2026-09-26 Vault 지시)** — 정확히-0 ΔL 비율: CALVIN(validation)·LIBERO 3suite·EgoDex part1 각 500쌍, gap 1프레임·1초, probe 입력 경로(224 bilinear) 그대로. 지표 = 픽셀 ΔL==0 · 16×16 패치 전부 0 · |ΔL|<1/255. `scripts/eval/diag_exact_zero_dl.py`. 로그인 스모크(8쌍) 통과 | ✅ 5m30s (~0.012 노드·h). 1초 간격 픽셀 정확히-0 / 전부-0 패치: CALVIN 0.767/0.585 · LIBERO spatial 0.796/0.698 · object 0.847/0.764 · goal 0.837/0.762 · **EgoDex 0.023/0.000** (1프레임 간격 EgoDex 0.158/0.013). `paper_artifacts/tables/refinement_floor/round2_exact_zero.txt` |
| 40310546~563 | normal V100 1×1 ×18 | 02:30:00 | **라운드 2 R2-1 (plan §9): P_t⊕P_tk(사다리 0단)를 분포 이동 시험에** — 배포 P 두 장(`parvo p_t_p_tk`) × {C1의 P, C0의 P} × {CALVIN 교란 4종 전 강도(깨끗한 값 포함) · CALVIN 라벨 효율 step 매칭 · LIBERO suite 간 전이} × probe seed {42,1,2}. 새 코드 없음(라운드 1 경로·설정 동일). 제출 스크립트·목록 = `paper_artifacts/tables/refinement_floor/{submit_round2.sh,jobs_round2_20260926.txt}`. SUFFIX=refine2_{pert,label,xfer}_PtPtk{C1,C0}_s{42,1,2} | ⏳ 1/18 완료(40310546, 51m45s): P_t⊕P_tk(C1) CALVIN 깨끗 0.369 · 노이즈 0.01–0.04 전부 +0.37 · 그림자0.6 −0.24 · 배율1.3 −5.15. 나머지 17 **취소(09-27 09시)** — 🔴 `scontrol hold/release` 후 요청 자원이 V100 1→8·CPU 96·mem 681G(노드 전체)로 부풀어 예상 시작 09-29. 시작 전이라 손실 0 |
| 40312857~873 | normal V100 1×1 ×17 | 02:30:00 | **R2-1 재제출** (위 17잡과 동일 설정, `RESUB=1 submit_round2.sh r21`, 완료된 pert C1 s42 건너뜀). ReqTRES 정상(gpu 1·cpu 12) 확인, 즉시 17 R | ✅ 17/17 COMPLETED 09:55 (Traceback 0, 7.3 GPU·h). 배포 P(C1) 노이즈 불변·그림자0.6 −0.13·배율1.3 −4.4·전이 −0.56 / C0의 P 전이 −1.94. README Round 2 |
| 40313093~096 | normal V100 1×1 ×4 | 02:30:00 | **데이터 다양성 → 교란 강건성 검증 (사용자 승인 09-27, 최소 칸)** — 라운드 1 CALVIN 교란 시험(교란 4종 고정 문자열) × M 단독 × probe seed 42, 기존 ckpt 4개(학습 없음): S×p13(2.16×, qk) · S×full(6.8×, qk, 7ep compute-matched) · B×part1 · B×full(7ep). 기준 = C0(S×part1) 라운드 1 값. **판독 규칙(제출 전 고정)**: 같은 모델 크기 안에서 데이터가 많은 쪽이 그림자0.6·배율1.3의 깨끗한 값 대비 하락이 **S·B 양쪽에서** 작으면 "다양성 → 강건성" 파일럿 지지 → seed 3 확장 제안. 한쪽만/반대면 지지 없음. seed 1이라 파일럿, 판정 아님. 교란: S p13/full은 qk 구조(C0와 아키 다름) · S-full 발산 이력 · B-part1 P 발산 병리. SUFFIX=refine2_pert_{Sp13,Sfull,Bp1,Bfull}M_s42 | ✅ 4/4 COMPLETED 10:44 (~3.8 GPU·h). 그림자0.6 / 배율1.3: S×part1 −2.95/−20.2 → S×p13 −1.67/−8.7 → S×full −1.53/−3.8 (개선) · B×part1 −0.94/−3.5 → B×full −3.51/−16.1 (**악화**). **판독 규칙상 "지지 없음"(한쪽만)** → seed 3 확장 안 함. S 개선은 qk 구조 교란(p13·full만 qk)과 분리 불가. `scale_pilot_20260927.txt` |
| 40313666 | AIP 1×4 H100 | 14:00:00 | **§10 센서 노이즈·조명 수준 사전학습 파일럿 (사용자 승인 09-27 "파일럿과 확인까지")** — C1 latest.pt `INIT_FROM` + 10ep, LR 2.8e-5(C1의 1/10), GPU당 배치 256(유효 1024=C1), `M_NOISE_MAX=0.01`(M 입력만 RGB 가우시안 σ~U[0,0.01]) + `BRIGHT_SCENE_GAIN="0.73 1.37"`(쌍 공유 ±1 stop), 나머지 C1 submit line 동일. 사전 등록 = plan §10(판정 ①held-out 잡음 3종 중 2종 ≥ raw ②CALVIN≥0.40·LIBERO≥0.60·raw 2배). CPU 스모크: 옵션 off 시 C1 loss 동일(0.0120)·Case A 계산됨·dc_offset 0.062(C1 0.073). 2노드 자리 없음(타 사용자 ~2일) → 1노드. 인자 로그 확인. SUFFIX=refine_comp_s_denoise_pilot | ❌ **취소 13:48 (1ep, 1h36m ≈ 6.4 GPU·h)** — 사용자 의도 확인: 밝기는 타깃에 보존(원래 조명 복원 아님). 1ep 점검은 정상(L_mj 0.00230, dc 0.061). ckpt 기록용 보존 |
| 40313835 | AIP 1×4 | 14:00:00 | §10.4 재제출 시도 — `--gres=gpu:4` 무타입이 gtx1080ti로 해석 + H100 전 노드 점유(예상 09-29) → 즉시 취소 | ❌ 취소 |
| 40313842 | AIP 1×3 H100 | 18:00:00 | **§10.4 파일럿 (밝기 보존 타깃)** — 위와 동일 + `BRIGHT_TARGET=aug`(M-recon 타깃 = 밝기 바꾼 그대로·노이즈 없는 ΔL), LR 2.8e-5(사용자 선택 B), H100 3장 × 배치 341(유효 1023). g012에서 타 사용자 잡 ~10h 후 3장 확보 예상. 전환 규칙: 1ep L_mj ≥ 0.0115(시작 0.023의 절반) → LR 2.8e-4 재제출 제안. SUFFIX=refine_comp_s_denoise_augtgt | ⏳ 16:26 시작(g012). 전환 점검 통과: L_mj 1ep 0.00318(기준 <0.0115, 시작 ~0.023) → 2ep 0.00232 → 3ep 0.00229, NaN 0. ~81분/ep, 종료 ~09-28 06시 예상. 세션 재접속으로 체인 재설정(종료 → 평가 12잡 → 집계) | ❌ **FAILED 22:33 (6h07m ≈ 18.3 GPU·h)** — 6ep 시작 직후 NCCL allreduce 10분 timeout(rank 2 정지, 인프라성 추정). 5ep까지 정상(L_mj 0.00318→0.00226, NaN 0), ckpt `…_denoise_augtgt/20260927_162840/checkpoint_epoch0005.pt`. ⚠️ 체인 버그(로그 경로 `.out` 누락 → 실패 미감지)로 **5ep ckpt가 평가됨** |
| 40315475~486 | normal V100 1×1 ×12 | 02:30:00 | §10.2 파일럿 평가 (⚠️ 5ep ckpt) — CALVIN 교란(held-out shot·corr·jpeg + 가우시안·그림자·배율) × {파일럿 M, C1 M, raw} + LIBERO 같은 suite(파일럿 M) × probe seed 3 | ✅ 12/12 (6.6 GPU·h). ① shot0.01 0.26±0.32 ≥ raw 0.22 ✓ · corr0.01 −0.06±0.58 < 0.22 ✗ → **① 불통과(5ep)** · ② CALVIN 0.44·LIBERO 0.68 ✓. C1 대비 shot/corr/가우시안 0.01: −1.47/−1.40/−1.43 → +0.26/−0.06/+0.27. `pilot10_ep5_20260927.txt` |
| 40315549 | AIP 1×3 H100 | 12:00:00 | **§10 파일럿 재개 (사용자 승인 "추천대로")** — 40313842의 `checkpoint_epoch0005.pt`에서 `RESUME`(전체 상태, LR 1.64e-5 이어짐 확인) → 6~10ep. 설정 동일. 완료 후 파일럿 팔만 평가 6잡(`submit_round2.sh pilotonly`, arm PilotM10). 체인 수정: 로그 `.out` 경로·잡 State=COMPLETED·ckpt epoch=10 확인 후에만 평가 | ⚠️ **10ep 학습 완료(06:00 `checkpoint_epoch0010.pt`, LR→0, L_mj 0.00226→0.00222, NaN 0) 후 06:10 NCCL allreduce timeout으로 FAILED** (6h13m ≈ 18.6 GPU·h). 🔴 두 실행 모두 **같은 SeqNum 203358**에서 정지 = 프로세스당 5ep 처리 후 결정적 hang(인프라 아님 추정, 3-GPU 구성) → 50ep 본학습 전 원인 수정 필수. 체인은 FAILED로 평가 보류 → ep10 ckpt로 수동 제출 |
| 40321093~098 | normal V100 1×1 ×6 | 02:30:00 | §10 파일럿 10ep 평가 — PilotM10 × {CALVIN 교란(5ep와 같은 문자열), LIBERO 같은 suite} × probe seed 3. 비교 = C1M·F1 기평가값 | ✅ 6/6 (2.7 GPU·h). ① shot0.01 0.21 vs raw 0.22 ✗(동급) · corr0.01 0.00±0.04 ✗ → **① 불통과** · ② CALVIN 0.43(≥0.40 ✓, raw 2배 0.436 ✗ 근소) · LIBERO 0.68 ✓. 약한 잡음 0.005는 shot 0.40·corr 0.34 > raw. `pilot10_ep10_20260928.txt` |
| 40321404 | AIP 1×3 H100 | 01:30:00 | **eval hang 수정 검증 sanity** — 원인: `evaluate()`가 rank 0 단독으로 DDP 래퍼 forward 호출(buffer 3개·broadcast_buffers 기본 True → rank 0만 collective 추가 → barrier 짝 어긋남). 수정 = `model.module`로 호출(`save_epoch_samples`와 동일). 검증 = 멈춘 조건과 같은 1노드×H100 3 + 파일럿 증강, MAX_VIDEOS 200, 6ep(5ep에 eval). 성공 = eval 통과 후 COMPLETED. SUFFIX=sanity_evalfix | ✅ COMPLETED 2m39s (~0.13 GPU·h). 5ep `[Eval]` 후 6ep 완주, watchdog 0. 한계: 수정 전 코드로 같은 소규모 조건 재현은 안 함(대조 없음) |
| 40310564~566 | normal V100 1×1 ×3 | 02:30:00 | **라운드 2 최소 칸 (새 코드, 최소 잡 먼저 규칙)** — ① R2-2 P_t⊕raw ΔL `RAW_PAD=linear`(probe 안 학습 256→384 투영, probe 파라미터 6k→154k) CALVIN 교란 s42 ② R2-3 C1 M 단독 CALVIN, probe 학습·시험 양쪽 노이즈 σ0.01 s42 ③ R2-3 같은 조건 LIBERO(전이 모드 → 대각=같은 suite) s42. CPU 스모크: 투영 grad가 pad 열 0·노이즈 결정성·CALVIN 경로 완주. 확인 후 전체 제출 | ✅ 3/3 COMPLETED (45m13s / 5m33s / 17m32s, 합 ~1.1 GPU·h). 중간 점검 서브에이전트: 에러 0, pair 수 라운드 1과 일치. ① P_t⊕raw linear: 깨끗한 0.237(zero-pad 0.208)·best_ep 3 그대로·그림자0.6 −1.71(zero-pad −3.49, raw 단독 −0.31)·배율1.3 −15.3 ② C1 M 노이즈 양쪽 CALVIN 0.469(깨끗 0.466) ③ 같은 조건 LIBERO 같은 suite 0.666(깨끗 0.716)·전이 −0.366 |
| 40310996~311097 | normal V100 1×1 ×102 | 02:30:00 | **라운드 2 전체 (사용자 승인 09-27 "추천대로 진행")** — ① R2-2 나머지: P_t⊕raw ΔL `RAW_PAD=linear` × {CALVIN 교란 s1·s2, CALVIN 라벨 효율 ×3, LIBERO 전이 ×3} = 8 ② R2-3: probe 학습·시험 양쪽 픽셀 노이즈 σ{0.01,0.02} × 팔 8개(C1 M·C0 M·raw F1·F1′·F3 random-init M·P_t⊕P_tk·P_t⊕C1 M·P_t⊕raw linear; P_t=C1의 P) × {CALVIN 깨끗한 값, LIBERO 전이 모드(대각=같은 suite)} × seed {42,1,2} − 최소 칸 2 = 94. 설정 문자열 dry-run 확인. 목록 = `jobs_round2_20260926.txt` 하단, 스크립트 `submit_round2.sh full`. SUFFIX=refine2_{test}_{arm}_s{seed} | ✅ 102/102 COMPLETED 02:57 (Traceback 0, 합 19.9 GPU·h V100). 중간 점검: 설정·pair 수 전부 일치. 집계 = `round2_agg.txt` |

### 2026-07-10 Full-data scaling — CoMP-B × part1-5 compute-matched ([fulldata_scaling_plan.md](fulldata_scaling_plan.md))

**목적**: B deployed-P 병리의 원인 판정(데이터 기아 vs 구조적 병리). 기준런 `36186569`(part1 50ep)과 config 완전 동일, 변경 = DATA(part1-5)·EPOCHS만.
**🔴 가드 2 재산정**: part1-5 실제 = 46,234+95,125+53,779+44,129+75,572 = **314,839 vids = part1의 6.81×** (계획 ≈5× 추정 보정) → compute-matched EPOCHS = 50/6.81 = 7.34 → **7ep 확정** (샘플 수 기준런의 95.3%; 10ep는 +36% 과잉). 비용 재산정 ≈ **18.1h wall ≈ 145 GPU·h** (기준런 1367s/part1-ep 앵커).
**가드 1 (LR step-매칭)**: 스케줄러 epoch-granularity(SequentialLR) → warmup `max(1,7//10)`=1 full-ep=30,746 steps (기준런 5ep=22,575 steps, +36%·비율 13.6% vs 10%) = epoch 단위 제약 내 최선. cosine envelope step-공간 동일. **가드 3**: SPLITS 명시 열거 = test 누출 구조적 불가. **가드 4**: save_interval 자동 `max(1,7//12)`=1 → 매 epoch 저장.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36822612 | AIP 2×4 H100 | 00:40:00 | **sanity 1ep** (1차) — MAX_VIDEOS=200/split, B config(768/h12/m4·no-Sobel·pair·mask_m-recon0.6·caseA0.25·floor0.02·batch128·LR2.8e-4). SUFFIX=sanity_fulldata_comp_b | ⚠️ COMPLETED 1m45s (~0.23 GPU·h)이나 **SPLITS 콤마 이스케이프 실패 → part1만 로드** (`--export=…,SPLITS=part1\,part2…`는 sbatch 콤마 파싱에 잘림). model args·loss 스케일(1.97→1.30)은 정상. 교훈: 콤마 값은 --export로 못 넘김 — sbatch 기본값(part1-5) 사용 |
| 36822618 | AIP 2×4 H100 | 00:40:00 | **sanity 1ep** (2차, SPLITS 미지정 → 기본 part1-5) — 나머지 동일 | ⚠️ COMPLETED 2m04s (~0.27 GPU·h). **5-split ConcatDataset 로드 확인**(각 200 vids → 100,000 samples)·param 기준런 일치(207,749,632/172,305,664). 단 **같은 SUFFIX로 1차 ckpt auto-resume → 학습 0 step** (start_epoch=2>1). 교훈: sanity 반복 시 SUFFIX 매번 갱신 |
| 36822703 | AIP 2×4 H100 | 00:40:00 | **sanity 1ep** (3차, fresh SUFFIX=sanity3_fulldata_comp_b, MAX_VIDEOS=1000/split → 500k samples 488 steps) — 5-split 실학습 throughput·loss 실측 (앵커: 기준런 3382 samp/s) | ✅ COMPLETED 5m36s (~0.75 GPU·h). **3041.6 samp/s** (cold 1ep 포함; steady는 기준런 3382 근접 예상). loss 1.83→0.25 정상 감쇠, L_mB 수렴·L_mA caseA 간헐 발화 정상. 에러 없음 → **본 잡 게이트 PASS** |
| 36822727 | AIP_long 2×4 H100 | 2-00:00:00 | **🚀 본 잡: CoMP-B full-data 7ep compute-matched** — part1-5(314,839 vids)·EPOCHS=7(가드2 재산정: 50/6.81=7.34→7, 기준런 샘플의 95.3%)·warmup 1ep·save 매 ep·SUFFIX=fulldata_comp_mae_b_7ep. 나머지 config = 기준런 `36186569` 동일. 예상 **18.1~20.1h wall ≈ 145~161 GPU·h** | ✅ COMPLETED (07-10 14:34→07-11 23:48, **33h13m = 265.8 GPU·h**, 예상 +65%: per-sample throughput 3400→~1470 samp/s **I/O 병목** — 실측·개선 후보 = [fulldata_scaling_plan §5](fulldata_scaling_plan.md)). 7ep 완주, train 0.0112/eval 0.0124, collapse 없음. ckpt `two_stream_v15b_fulldata_comp_mae_b_7ep/20260710_143730/` (매 ep 저장, latest=best=ep7) |

### 2026-07-12 Correspondence label-prop (JHMDB) — 옵션 A 실행 ([correspondence_eval_plan.md](correspondence_eval_plan.md))

**목적**: general-motion external validity — readout-free JHMDB PCK. gate **X=+0.05 사전 등록**(plan §5, 결과 확인 전 고정). 데이터: JHMDB 4.5GB+DAVIS 833MB 신규 다운로드(`datasets/{jhmdb,davis2017}`, 병렬 range로 단축). harness 합성 unit test 10/10 PASS 후 제출.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36828463/464 | normal V100 1×1 ×2 | 02:00:00 | **sanity 5클립** — 463=dinov2 / 464=parvo-m(CoMP-S) | ✅ 각 ~1m (~0.03 GPU·h). dinov2 PCK@0.1 0.388 / parvo-m 0.383 — 문헌 정합(coarse 14×14), 파이프라인 PASS |
| 36828465~469 | normal V100 1×1 ×5 | 02:00:00 | **본 측정 268클립** — 465=parvo-p·466=parvo-m(CoMP-S) / 467=dinov2·468=siglip / 469=videomae-vla(`videomae/20260415_012017/best`). 전파 하이퍼 전 encoder 동일(τ0.1·topk5·r3·n_last7·grid14) | ✅ 각 2m11s (~0.2 GPU·h 합). 268클립·8,858프레임 전 encoder 동일(parity ✓). **PCK@0.1: parvo-p 0.312 / parvo-m 0.294 / dinov2 0.363 / siglip 0.299 / vmae-vla 0.350** |

### 2026-07-12 S-full 본학습 — CoMP-S × part1-5 compute-matched 7ep

**목적**: ① fulldata plan §1 옵션② (2×2 scale×다양성 완성, 효율 표 참조 행) ② SSv2 data-matched 비교 — VideoMAE-ours는 원래 full(314k) 학습이라 S-full이 **비교를 공정하게 만듦** (기존 S-part1 vs vmae-full은 우리 핸디캡). SSv2 확증 gate = correspondence_eval_plan §7 경로 1-c 사전 등록. config = S 기준런 `36177296` 동일, 변경 = SPLITS(part1-5)·EPOCHS(50→7, B-full과 동일 compute-matched 로직). 예상 ~33h wall ≈ 265 GPU·h (I/O-bound, B-full 실측 앵커).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36829370 | AIP 2×4 H100 | 00:40:00 | **sanity 1ep** (MAX_VIDEOS=1000/split, fresh SUFFIX=sanity_fulldata_comp_s) — S arch × 5-split 로드·throughput·loss 앵커 | ✅ 5m14s (~0.7 GPU·h). params 56,109,568 = S ckpt 정확 일치·5-split 500k 로드·loss 0.49 정상·3,887 samp/s → **게이트 PASS** |
| 36829403 | AIP_long 2×4 H100 | 2-00:00:00 | **🚀 본 잡: CoMP-S full-data 7ep compute-matched** — config = S 기준런 `36177296` 동일, 변경 = SPLITS(part1-5)·EPOCHS(7). SUFFIX=fulldata_comp_mae_s_7ep. 예상 ~33h(I/O-bound) ≈ 265 GPU·h. 1차 시도 07-12 17:58 노드 장애 requeue(36m, ~4.8 GPU·h 손실, ckpt 미저장 → fresh start) | ✅ COMPLETED (07-13 20:29→07-14 12:23, **15:54:39 = 127.3 GPU·h**, requeue 손실 포함 총 ~132 GPU·h). run dir `20260713_203245`(구 `20260712_172523` 사장). 7ep 완주, throughput **~4,100 samp/s 유지**(B-full 1,470과 대조 — §5 I/O 가설 재검토 필요: 동일 31.5M 랜덤 액세스에서 S는 무저하). ⚠️ **ep6 batch ~26,200 loss spike**: 0.026→0.155 전 성분(L_t/L_tk/L_pred/L_mB) 동시, 이후 LR≤1.88e-5라 부분 회복만(ep7末 배치 ~0.045, spike 전 0.027). NaN 없음. **best_model.pt=ep5**(유일 eval 0.0288, spike 이전) / **latest.pt=ep7 post-spike 부분회복 상태** — 판독 caveat, fulldata_scaling_plan §4-b에 probe 판독 전 고정. B-full은 동종 spike 없음(단조 감소) |
| 36831289 | core_s CPU 1노드 | 00:05:00 | **compute node sbatch 가능 검증** — orchestrator(dependency 잡)가 compute node에서 후속 잡을 제출할 수 있는지 사전 확인 | ✅ 15s (CPU ~0.004 노드·h). `sbatch --test-only` controller 통신 성공 = 제출 가능 확인 |
| 36831319 | core_s CPU 1노드 | 00:10:00 | **후속 15잡 자동 제출 orchestrator** (`scripts/cluster/submit_sfull_followup.sh`, `--dependency=afterok:36829403 --kill-on-invalid-dep=yes`) — 학습 성공 완료 시 최신 `latest.pt` glob + ep7 완주 확인 후 ① EgoDex same-probe 3잡(36197899 프로토콜) ② OOD 8잡(STEP 2(A) 프로토콜, SUFFIX=`sfull_{mean,attn}_ptm`) ③ SSv2 1-c 4잡(표준+comp × p_t_m/p_t_p_tk, V100) 제출. DRY_RUN 검증 PASS | ✅ 17s (07-14 12:24). **15잡 전부 제출 성공** (`36832609~623`) — 아래 "S-full 후속 측정" 표 |

### 2026-07-14 S-full 후속 측정 15잡 (orchestrator 36831319 자동 제출)

**목적**: fulldata_scaling_plan §4-b 측정 1·2. ckpt = `…_s_7ep/20260713_203245/latest.pt` (ep7). 판독 기준 = §4-b 사전 등록(07-14 고정) + SSv2 1-c(§7 07-12 고정).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36832609/610/611 | AIP 1×1 H100 ×3 | 03:00:00 | **EgoDex same-probe** — 609=`attentive_concat_p_t_p_tk`(deployed-P) / 610=`attentive_m`(단조성) / 611=`attentive_concat_p_m`(P_t⊕M) | ✅ 9~10m/잡 (~0.5 GPU·h). **deployed-P best 0.019 / M 0.095 / P_t⊕M 0.082** — S-part1(0.329/0.293/0.286) 대비 붕괴 수준 |
| 36832612/616 | AIP 1×1 H100 ×2 | 02:00:00 | **CALVIN xfold** — 612=mean / 616=attn (`p_t_m`) | ✅ 13/14m (~0.4 GPU·h). gap30 pos(근사): mean ~0.15 / attn ~0.19 (S-part1 attn 0.487) |
| 36832613~619 | AIP 1×1 H100 ×6 | 01:30:00 | **LIBERO 3suite** — 613/617=spatial·614/618=object·615/619=goal (mean/attn, `p_t_m`) | ✅ 5~9m/잡 (~0.7 GPU·h). gap20 pos attn: spatial **0.306**/object **0.531**/goal **0.297** (S-part1 0.814/0.851/0.751) — **🔴 §4-b 기준 ①②③ 전부 미충족, in-domain까지 붕괴 = ep6 spike 손상 가설 유력** → ep5 재probe 등록·제출(아래). 판독 = fulldata_scaling_plan §4-b |
| ~~36832620~623~~ | normal V100 1×1 ×4 | 04:00:00 | **SSv2 경로 1-c** — ⚠️ ckpt=latest(ep7, post-spike) | ❌ **시작 전 취소** (0 GPU·h) — spike 손상 확정으로 손상-ckpt 관찰 가치 소멸, 청정 재학습(36833097) 완료 후 orchestrator가 재제출 |
| 36833097 | AIP 2×4 H100 | 10:00:00 | **🚀 A안 수리 잡: ep5 재개 → ep6-7 재실행** (사용자 확정: seed 동일 = 재시 시 원인 진단). 시드 dir `20260714_ep5seed/latest.pt` = `checkpoint_epoch0005.pt` 복사(auto-resume glob 최신). env = 36829403 동일(EPOCHS=7). 재개 확인: `Resumed from epoch 5, LR 7.00e-05, starting from epoch 6` ✓ | ✅ 완주했으나 **🔴 spike 재발** (~5.5h ≈ 44 GPU·h): 원 지점 26,200은 무사 통과(0.033) 후 **batch ~28,400에서 재발**(0.029→0.086~0.098, L_mA 발화 동일 signature), ep7 평균 ~0.05로 종료 = 원 런과 동일한 손상 상태. **진단 확정: 데이터 고정점 아님(다른 batch)·노드 아님(다른 노드) → S×part1-5×저LR 말단의 시스템적 불안정(2/2 재현)**. L_mA(정지 calibration, 평시 정확히 0)가 spike 중 0.0002~5 발화 = 가중치가 minimum 밖으로 튕김. 수리-재실행 전략 무효 판정 → 옵션 = fulldata_scaling_plan §4-b |
| ~~36833098~~ | core_s CPU | 00:10:00 | orchestrator 재장전 (`afterok:36833097`) | ❌ **발동 전 취소** — 수리 런도 손상 상태로 종료 확정되어 15잡 자동 제출 차단 (0 GPU·h) |

> 산출물 격리 (07-14): 손상 ep7 probe 산출물 dir suffix `_sfull_` → `_sfullspike_` rename (CALVIN 2 + LIBERO 6) — 이후 build script glob이 청정 재측정 `sfull_*`과 혼합되지 않도록. ep5 관찰은 `sfullep5_*` 유지.
| 36832860~870 | AIP 1×1 H100 ×11 | 03:00/02:00/01:30 | **ep5 best_model 재probe** (spike 이전, §4-b 등록 후 실행) — 860/861/862=EgoDex 3modes · 863/867=CALVIN mean/attn · 864~866/868~870=LIBERO 3suite mean/attn. SUFFIX=`sfullep5_{mean,attn}_ptm`. 판정: ep5 회복 = spike 손상 확정 / ep5도 저조 = 스케일링 자체 negative | ✅ 5~13m/잡 (합 ~1.5 GPU·h). **OOD ep7 대비 ~2× 회복**(attn pos ~0.39/0.66/0.74/0.50), M 0.195(ep7 0.095) → **spike 손상 확정, 7ep 런 측정 무효**. 단 S-part1엔 미달(under-training 유보) · deployed-P는 ep5도 ~0(별도 신호 후보). 판독·수리 옵션 = fulldata_scaling_plan §4-b |
| 36835705 | AIP 1×4 H100 | 00:40:00 | **spike-guard sanity #1** (옵션 i 방어 코드 검증, commit `8b182c5`) — 1ep, MAX_VIDEOS=1000/split, SUFFIX=sanity_spikeguard, **SPIKE_GUARD_K=1.05**(자연 grad 변동으로 skip 경로 발동 기대). 검증: ① `--spike-guard-k` plumbing ② skip 로그 ③ 완주·NaN 없음 ④ epoch末 guard summary | ✅ 6m13s (0.41 GPU·h). plumbing·EMA(0.453)·summary ✓, 976 batch 완주·loss 0.358 정상. **단 skip 0회** — 초반 학습은 grad norm 지속 하강이라 EMA(지연 추종)를 못 넘음 → skip 분기 미검증, K=0.5 sanity #2로 강제 발동 |
| 36835711 | AIP 1×4 H100 | 00:30:00 | **spike-guard sanity #2** — 동일 config, SUFFIX=sanity_spikeguard2(fresh), **K=0.5**(gn > 0.5×EMA면 skip = warmup 후 대부분 step 강제 skip). 검증: skip 분기 실행·DDP desync 없이 완주 | ✅ 5m46s (0.38 GPU·h). **skip 637회 발동**(b334~975), desync/hang 없이 완주, skip된 norm의 EMA 미반영 확인(EMA 1.79→1.745 유지) → **게이트 PASS** |
| 36835715 | AIP 2×4 H100 | 10:00:00 | **🚀 3차 본 잡: ep5 재개 ep6-7 재실행 + spike-guard K=4.0** (옵션 i, §4-b 수리 결정 2차). `RESUME`=`20260713_203245/checkpoint_epoch0005.pt` 명시(glob 우회), 그 외 env = 36829403 동일. K=4.0 근거: sanity #1에서 자연 변동이 1.05×EMA도 미초과 → 평시 무개입·spike 이벤트만 차단 | ✅ 5h31m 완주 (44.1 GPU·h), exit 0 — 그러나 **🔴 청정 완주 아님**: spike 3차 재발이 ep6 b243부터 지속화, guard가 **ep6 20,748 / ep7 28,345 skip**(ep당 ~30,745 batch의 67%/92%) = ep6 초반 이후 사실상 학습 정지. grad EMA 0.037→0.213 지속 상승, ep7 loss 0.157(ep6 0.047). guard는 가중치 오염은 차단했으나 불안정 자체는 미해소 |
| 36835716 | core_s CPU | 00:10:00 | orchestrator 재장전 #2 (`afterok:36835715`, kill-on-invalid-dep) — 청정 완주 시 후속 15잡(EgoDex 3 + OOD 8 + SSv2 1-c 4) 자동 제출 | ✅ 27s. ⚠️ afterok는 exit code만 보므로 skip-정지 상태에서도 발동 → 15잡 자동 제출됨(아래) |
| 36837641 | AIP_long 2×4 H100 | 2-00:00:00 | **🚀 4차: from-scratch 재학습** (07-15 사용자 결정) — 근거: 2·3차가 모두 1차 런의 ep5 ckpt 공유 = "3/3 재현"에 공유-초기조건 confound(1차 ep0-5 중 잠재 손상 가능성 미배제). env = 36829403 원 submit line 동일 + `CHECKPOINT_SUFFIX=fulldata_comp_mae_s_7ep_fs`(신규 dir → auto-resume 미발동, fresh init = 독립 초기조건; sampler seed 0 유지 = 데이터 순서 통제) + `SPIKE_GUARD_K=4.0`(보험, 가중치 보호용). 판별: 청정 완주 = 1차 런 고유 손상 쪽 + 그 자체가 §4-b 유효 측정 / 재발 = 시스템적 불안정 확정 → 서랍/스케줄변경. fresh start·`--spike-guard-k 4.0` 전달·31.5M 샘플 로드 확인 ✓ | ✅ 17h09m 완주 (**137.2 GPU·h**), exit 0 — 그러나 **🔴 guard 오발동 대량 skip으로 판별 실험 불성립**: ep1 b12,990부터 skip 시작, 총 **167,295/215,215 (78%)** skip. **skip norm 분포 = max 5.58·max ratio 41×·99.8%가 10× 미만 → 진짜 spike(1차 84+, ~400×) 서명은 한 번도 없었음** = K=4.0이 from-scratch 자연 tail(4~10×)을 오차단 + EMA-freeze ratchet. 유효 업데이트 ~48k(≈1.5ep 상당), eval 0.0412(1차 ep5 0.0288 하회) — compute-matched 측정 무효, ep6 재발 여부도 판별 불가(궤적 자체가 변형됨). 부산물: guard 보정 데이터 확보(자연 tail ≤41× vs 진짜 spike 400×+ → K=64~100이면 양쪽 분리) |
| 36837669 | core_s CPU | 00:10:00 | orchestrator 재장전 #3 (`afterok:36837641`, kill-on-invalid-dep) — **skip-게이트 신설**: 학습 로그 guard summary 합계 > 2,000(전체 step ~1%)이면 후속 제출 차단 (36835715 재발 방지, exit 0만으로 발동하던 구멍 봉합). 음성(sg 로그 49,093 skip → 차단)·양성(청정 로그 → 15잡) 테스트 PASS. `CKPT_BASE`·`TRAIN_LOG_GLOB` env로 `_fs` 런 지정 | ✅ **게이트 정상 작동** (54s, FAILED=의도된 차단): skip 167,295 > 2,000 감지 → 15잡 제출 차단 (무효 ckpt probe 비용·산출물 오염 방지) |
| 36841352 | AIP_long 2×4 H100 | 2-00:00:00 | **🚀 5차: from-scratch 재시도 + K=100** (07-16 사용자 확정, fulldata_scaling_plan §4-b 옵션 i′) — env = 4차(36837641) 동일, 변경 = `CHECKPOINT_SUFFIX=fulldata_comp_mae_s_7ep_fs2`(신규 dir, fresh init) + `SPIKE_GUARD_K=100`. K=100 근거(4차 실측): 자연 grad tail 상한 41× ≪ 100 ≪ 진짜 spike ~400× → 평시 무개입·재난만 차단, ratchet 원천 차단. 판별 사전 등록 = 4차와 동일(청정 = §4-b 유효 측정 / ep6 재발 = 시스템적 불안정 확정·서랍) | 🔴 **진짜 spike 재발 확인 → 사용자 결정으로 ep3 중 취소** (6h59m = **55.9 GPU·h**). ep1 skip 0(K=100 평시 무개입 입증) → **ep2 b19,766부터 grad 40~97(≈EMA의 200~500×, 1차 spike 동일 서명) 연속 10,979 skip**(에폭 잔여 전부, norm 78%>50 무감쇠) → ep3 warmup 후 3 skip, 이후 정상 복귀(guard 가중치 보호 작동). **판정(사전 등록 분기): fresh init·다른 노드 재발 = 초기조건-독립 S×part1-5 시스템적 불안정 확정(5/5). 신규 정보 = 고LR(2.6e-4)·ep2 발생 → "저LR 말단" 조건부 기각·1차 런 고유손상(하드웨어) 가설 기각**. skip 10,982 > 게이트 2,000 = 비청정 확정 → 잔여 ~15h(~120 GPU·h)는 관찰 가치만이라 취소. 다음 = fulldata_scaling_plan §4-b 종결 옵션 |
| 36841353 | core_s CPU | 00:10:00 | orchestrator 재장전 #4 (`afterok:36841352`, kill-on-invalid-dep) — skip-게이트(>2,000 차단, 4차에서 검증됨) + `CKPT_BASE`·`TRAIN_LOG_GLOB`=`_fs2` | ❌ 발동 전 취소 (0 GPU·h) |
| 36848626 | AIP 1×4 H100 | 00:40:00 | **안정화 sanity** (§4-b iii′-a 재설계, 사용자 확정 — commit `9851613`) — 1ep·MAX_VIDEOS=1000·SUFFIX=sanity_qknorm. **QK_NORM=1 + ADAM_BETA2=0.95 + ADAM_EPS=1e-6 + K=100**. 검증: ① `--qk-norm`·betas 로그 출력 ② qk-norm 텐서 124개 ckpt 반영 ③ loss 정상(앵커 ~0.49) ④ guard 무발동 완주 | ✅ 9m29s (0.63 GPU·h, 07-17 06:56~07:05). **4항목 전부 PASS**: ① model args `--qk-norm` + `betas=(0.9, 0.95), eps=1e-06` 로그 확인 ② ckpt `q_norm/k_norm` 텐서 정확히 124개 (blocks_p 48·blocks_m 24·decoders 32·routing 8·interpreter 12) ③ ep1 avg loss 0.3750 (spike-guard sanity #1 0.358 동급, 감쇠 정상·NaN 없음) ④ skip 0회·EMA 0.460 완주. params 56,117,504 (기준 56,109,568 + qk-norm 7,936). → 안정화 6차 본 잡 게이트 PASS |
| 36852005 | AIP_long 2×4 H100 | 2-00:00:00 | **🚀 6차: 안정화 재설계 본 잡** (§4-b iii′-a, sanity 36848626 PASS 후 07-17 제출) — env = 5차(36841352) submit line 동일 + **QK_NORM=1·ADAM_BETA2=0.95·ADAM_EPS=1e-6** + `CHECKPOINT_SUFFIX=fulldata_comp_mae_s_7ep_qk`(신규 dir, fresh init) + `SPIKE_GUARD_K=100`(보험). ⚠️ arch 변경(qk-norm)이라 S-part1 앵커와 엄밀 matched 아님 — 각주 필수(plan §4-b iii′-a). 예상 ~16-17h wall ≈ 130-140 GPU·h | ✅ **청정 완주** (07-17 19:49→07-18 15:22, **19h33m = 156.4 GPU·h**). **7ep 전부 skip 0회** — 5차 spike 지점(ep2 b19,766)·1차 spike 지점(ep6 b~26,200) 모두 무사 통과 = **안정화가 5/5 시스템적 불안정 해소 (qk-norm+beta2 혼합, 단독 기여 미분리)**. loss 단조: ep1 0.1204→ep7 **0.0106**, eval 0.0111, grad EMA 2.255→0.009, NaN 없음. ckpt `two_stream_v15b_fulldata_comp_mae_s_7ep_qk/20260717_195118/` (latest=best=ep7). 1차(15.9h) 대비 +3.6h = qk-norm/I/O 오버헤드 |
| 36852006 | core_s CPU | 00:10:00 | orchestrator 재장전 #5 (`afterok:36852005`, kill-on-invalid-dep) — skip-게이트(>2,000 차단) + `CKPT_BASE`·`TRAIN_LOG_GLOB`=`_qk`. 청정 완주 시 후속 15잡(EgoDex 3 + OOD 8 + SSv2 1-c 4, SUFFIX=`sfull_*`) 자동 제출 | ✅ 1m39s (07-18 15:24). skip-게이트 통과(skip 0 ≤ 2,000) → **15잡 전부 제출 성공** (`36854931~945`) — 아래 표 |

### 2026-07-18 S-full(qk) 후속 측정 15잡 (orchestrator 36852006 자동 제출)

**목적**: fulldata_scaling_plan §4-b 측정 1·2 — 최초의 **청정 S-full ckpt** (`…_s_7ep_qk/20260717_195118/latest.pt`, ep7). 판독 기준 = §4-b 사전 등록(07-14 고정) + SSv2 1-c(§7 07-12 고정). ⚠️ qk-norm 아키 각주 전제.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36854931/932/933 | AIP 1×1 H100 ×3 | 03:00:00 | **EgoDex same-probe** — 931=`attentive_concat_p_t_p_tk`(deployed-P, 기준③) / 932=`attentive_m`(단조성, 기준②) / 933=`attentive_concat_p_m` | ✅ 8~10m/잡 (~0.5 GPU·h). best R²: **deployed-P 0.203 / M 0.119 / P_t⊕M 0.123** — S-part1(0.329/0.293/0.286) 전면 하회. deployed-P는 손상런(~0) 대비 회복(=붕괴는 spike artifact 확인)이나 기준③(≥0.329) 미달·기준②(M≥0.293) 대폭 미달 — B의 M 다양성 이득(0.352→0.401)이 S에선 역전(0.293→0.119) |
| 36854934/938 | AIP 1×1 H100 ×2 | 02:00:00 | **CALVIN xfold** — 934=mean / 938=attn (`p_t_m`, 기준①) | ✅ 14m/잡 (~0.5 GPU·h). gap30 pos: mean 0.287 / attn **0.413** (S-part1 attn 0.487) |
| 36854935~941 | AIP 1×1 H100 ×6 | 01:30:00 | **LIBERO 3suite** — 935/939=spatial·936/940=object·937/941=goal (mean/attn, 기준①) | ✅ 5~10m/잡 (~0.7 GPU·h). gap20 pos attn: spatial **0.623**/object **0.780**/goal **0.618** (S-part1 0.814/0.851/0.751). **🔴 기준① 판정: VideoMAE-ours 대비 격차 4/4 벤치 확대**(−0.123/−0.256/−0.123/−0.212 vs S-part1 −0.123/−0.065/−0.052/−0.079) → data-matched 승격 없음 |
| 36854942~945 | normal V100 1×1 ×4 | 04:00:00 | **SSv2 경로 1-c** — 942/943=std/comp `p_t_m`·944/945=std/comp `p_t_p_tk` (§7 gate 기등록) | ✅ 12~20m/잡 (~1.1 GPU·h). top1: std p_t_m **4.90**/p_t_p_tk 3.58(내부 대조 **+1.32%p** < +2%p gate) · comp 5.96/4.24(+1.72%p) — **1-c gate FAIL** (S-part1 +2.77/+2.46, B-full +4.13과 대조) |

### 2026-07-18 후속연구 앵커: CoMP-S(qk) × part1+3 50ep (사용자 확정, ~100만원 예산)

**목적**: AAAI 무관(포함 안 함) — **후속 연구용 새 앵커**. qk-norm 기본 아키로 전환 + part1보다 큰 데이터(2.16×)로 승격. 겸사 확인: 다양성 2.16×를 part1 동일 반복 수(50 노출/vid)로 소화하는가 = 용량 절벽 위치. config = S 기준런 + 안정화 3종(QK_NORM=1·β₂0.95·eps1e-6, 6차 검증) + K=100 보험. 예산 역산: 0.71 GPU·h/M샘플(6차 실측) × 500M샘플 ≈ **355 GPU·h ≈ 90만원** (wall ~44h). ⚠️ SPLITS 콤마는 `--export` 리스트로 못 넘김(36822612 교훈) → **셸 env 상속(`SPLITS=… sbatch --export=ALL,…`) 우회, CPU 테스트로 검증 후 제출**.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36855034 | core_s CPU | 00:02:00 | **SPLITS 콤마 env-상속 검증** (`--wrap` echo) | ✅ 즉시 (~0). `SPLITS=[part1,part3]` 보존 확인 |
| 36855035 | AIP_long 2×4 H100 | 2-00:00:00 | **🚀 본 잡: CoMP-S(qk) part1+3 50ep** — SPLITS=part1,part3(100,013 vids)·EPOCHS=50·SUFFIX=comp_mae_s_p13_50ep_qk(fresh init)·QK_NORM=1·β₂0.95·eps1e-6·K=100. 시작 로그 검증 ✓: `Splits: part1,part3`·10,001,300 samples·`--qk-norm`·params 56,117,504(6차 sanity 일치)·save 4ep·eval 5ep | ✅ **청정 완주** 1-20:25:42 (07-18 17:18 → 07-20 13:44, **8 GPU × 44.4h ≈ 355.4 GPU·h ≈ 예산 추정치 정확 일치**). 50ep 전 epoch spike-guard skip **0** (안정화 3종 유효 재확인), final train 0.00977 / eval 0.01211, ep50 grad_norm EMA 0.007, throughput ~3,157 samples/s. ckpt = `two_stream_v15b_comp_mae_s_p13_50ep_qk` |
| 36855038 | AIP_long 2×4 H100 | 1-00:00:00 | **timeout-resume 잡** (`afternotok:36855035`, kill-on-invalid-dep) — 48h 초과 시 auto-resume로 잔여 ep 완주(same SUFFIX dir glob). 정상 완주 시 자동 취소 | ✅ 설계대로 자동 취소 (CANCELLED, 0 GPU·h) |
| 36878011~013 | AIP 1×1 H100 ×3 | 03:00:00 | **p13 EgoDex same-probe** (성공 기준 검증: S-part1 동급 이상인가, ckpt=`p13_50ep_qk/20260718_172013/latest.pt`) — 011=`attentive_concat_p_t_p_tk`(deployed-P) / 012=`attentive_m` / 013=`attentive_concat_p_m`. 36197899 프로토콜. 참조 S-part1: 0.329/0.293/0.286 | ✅ 8~12m/잡. ⚠️ **36873864~866과 중복 제출**(동일 ckpt·프로토콜, 세션 간 이중 계획) — 결과 재현 확인: 0.211/0.382/0.375 (본판정은 36873864~866 행 참조) |
| 36878014~021 | AIP 1×1 H100 ×8 | 02:00/01:30 | **p13 OOD 8잡** — 014/018=CALVIN mean/attn · 015~017/019~021=LIBERO 3suite mean/attn (`p_t_m`, SUFFIX=`p13_{mean,attn}_ptm`). 참조 S-part1 attn: 0.487/0.814/0.851/0.751 | ✅ 5~18m/잡 (11잡 합 ~1.8 GPU·h). ⚠️ attn 4잡(018~021)은 **36873867~870과 중복**(산출물 수치 동일 — 신규 정보는 mean 4잡뿐). **mean**: CALVIN gap30 pos 0.502 / spatial 0.721 / object 0.778 / goal 0.616 (attn 대비 −0.02~−0.08, 기존 attn≥mean 경향 유지) |

### 2026-07-20 p13 50ep 앵커 표현 검증 핵심 7잡 + 🚨 qk-norm probe parity 버그 수정

**🚨 제출 전 parity 버그 발견·수정**: probe의 parvo 로더(`probe_action.py` `load_encoder` + `probe_action_libero.py` `build_parvo_encoder` — CALVIN·SSv2도 후자 공유)가 `QK_NORM_DEFAULT` 미설정 → qk ckpt의 q_norm/k_norm 가중치 124개를 `strict=False`가 **조용히 드랍**(아키 불일치 inference). 수정 = sd에서 `.q_norm.` 키 자동 감지 → 모델 생성 전 전역 스위치 + 드랍 방지 assert. 검증 = qk ckpt(124개 로드·flag True) / 구형 ckpt(flag False) 양방향 CPU 테스트 통과. **⚠️ 영향: 07-18 S-full(qk) 후속 15잡(36854931~945) 전부 qk-드랍 상태로 측정** — S-full(qk) vs S-part1(non-qk 청정) 간 교차-아키 비교는 S-full에 불리한 바이어스 가능. §4-b 서랍 판정 재검토 필요 여부는 사용자 결정 대기.

**목적**: 완주한 p13 50ep 앵커 ckpt(`…_p13_50ep_qk/20260718_172013/latest.pt`, ep50) 표현 품질 핵심 측정 — 용량 절벽 위치(EgoDex same-probe, S-part1 0.329/0.293/0.286 대비) + OOD 효율(attn readout, 3b 표 비교). SSv2(서랍 종결)·mean readout(보조)은 제외.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36873864/865/866 | AIP 1×1 H100 ×3 | 03:00:00 | **EgoDex same-probe** — 864=`attentive_concat_p_t_p_tk`(deployed-P) / 865=`attentive_m`(M 단조성) / 866=`attentive_concat_p_m` | ✅ 7~11m/잡 (~0.4 GPU·h). best R²: **deployed-P 0.212 / M 0.384 / P⊕M 0.389** — 성공 기준(S-part1 0.329/0.293/0.286) 대비 **deployed-P 미달(−0.117)**, M/P⊕M은 상회(+0.091/+0.103, M은 B-part1 0.352도 상회) → **다양성 2.16×의 M 이득은 S 용량에서도 성립, deployed-P(identity 축)만 퇴화 = 용량 절벽이 part1→p13 사이에 이미 존재** (50 노출/vid 동일 = 반복수 아닌 다양성 원인) |
| 36873867 | AIP 1×1 H100 | 02:00:00 | **CALVIN xfold attn** (`p_t_m`, SUFFIX=p1350_attn_ptm) | ✅ 19m. gap30 pos **0.521** (S-part1 0.487 상회 +0.034) |
| 36873868/869/870 | AIP 1×1 H100 ×3 | 01:30:00 | **LIBERO 3suite attn** — 868=spatial/869=object/870=goal (`p_t_m`, SUFFIX=p1350_attn_ptm) | ✅ 8~10m/잡 (~0.4 GPU·h). gap20 pos: spatial **0.734**/object **0.831**/goal **0.693** (S-part1 0.814/0.851/0.751 — 3/4 하회 −0.080/−0.020/−0.058). **앵커 성공 기준(S-part1 동급 이상) 종합 FAIL**: deployed-P·LIBERO 3suite 하회, CALVIN·M만 상회 |

### 2026-07-20 S-full(qk) ep7 재측정 7잡 — qk-드랍 오염 판독 교정 (사용자 승인)

**배경**: 07-18 후속 15잡이 전부 qk-드랍 probe로 측정(§ 위 버그 항목) → §4-b 기준①②③ 판정 근거 오염. 수정된 로더로 동일 프로토콜 재측정 (ckpt = `…_s_7ep_qk/20260717_195118/latest.pt`, 동일 ep7). SSv2 1-c는 제외 — SSv2 서랍 판정은 청정 S-part1 gate FAIL이 근거라 재측정 불요. **제출 전 동종 버그 전수 감사**: BC-T adapter(`parvo_pt_ptk.py` finetune+rollout 양 경로)·rollout(`eval_libero.py` qk_norm 추론 배선)·`viz_rollout_success.py`·pretrain `init_from` 즉사 가드 — 4곳 추가 수정, CPU 검증 통과. strict=True 경로(visualize_comp_mae 등)는 loud-fail이라 안전, droid probe는 fixed `load_encoder` 재사용.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36873891/892/893 | AIP 1×1 H100 ×3 | 03:00:00 | **EgoDex same-probe 재측정** — 891=deployed-P(기준③) / 892=M(기준②) / 893=P_t⊕M. 오염값 0.203/0.119/0.123 교정 | ✅ 8~10m/잡 (~0.4 GPU·h). best R²: **deployed-P 0.328 / M 0.333 / P⊕M 0.348** (오염값 대비 +0.125/+0.214/+0.225 대폭 상향) — **기준②(M≥0.293) FAIL→PASS 반전** · 기준③(deployed-P≥0.329) 사실상 동급(−0.001) |
| 36873894 | AIP 1×1 H100 | 02:00:00 | **CALVIN xfold attn 재측정** (`p_t_m`, SUFFIX=sfullfix_attn_ptm). 오염값 0.413 교정 | ✅ 18m. gap30 pos **0.549** (오염 0.413 → S-part1 0.487 **상회 반전** +0.062) |
| 36873895/896/897 | AIP 1×1 H100 ×3 | 01:30:00 | **LIBERO 3suite attn 재측정** — 895=spatial/896=object/897=goal. 오염값 0.623/0.780/0.618 교정 | ✅ 8~9m/잡 (~0.4 GPU·h). gap20 pos: spatial **0.773**/object **0.859**/goal **0.711** (오염 대비 +0.150/+0.079/+0.093; S-part1 0.814/0.851/0.751 — object만 상회). **기준① vs VideoMAE-ours 격차 = −0.061/−0.106/−0.044/−0.119** (CALVIN·object 축소, spatial·goal 확대) — 오염 판독 "4/4 확대"가 **2/4로 반전** |

> **⚠️ 재측정 후 §4-b 판정 지형 변화 (07-21 판독)**: 교정 결과 기준② PASS 반전 · 기준③ 동급(−0.001) · 기준① 2/4 축소로 — 오염 판독의 "①②③ 전부 미충족"은 더 이상 성립하지 않음. 단 서랍 판정의 나머지 근거 2개는 probe 버그와 무관하게 유효: **불안정 5/5**(학습 로그 기반) · SSv2 1-c(단, S-full SSv2 4잡은 여전히 qk-드랍 오염 측정 — 재검토 진입 시 재측정 필요). **서랍 재판정 여부 = 사용자 결정 대기** (아래 07-18 판정은 오염 당시 기록으로 보존).

> **🔴 §4-b 종합 판정 (07-18)**: 사전 등록 기준 ①②③ + SSv2 1-c **전부 미충족** → **S-full 축 서랍 종결**. 통합 해석 = 불안정(5/5)과 표현 퇴화는 같은 용량-다양성 미스매치의 두 증상(2×2 완결: B×full만 개선, S×full만 발병). qk-norm 원인론은 손상 전 ep5 관찰치(동수준)로 반박. 기준④대로 3b 효율 headline(S-part1 표) 무피해. 6차 사이클 ≈ 159 GPU·h, S-full 축 누적 ~624 GPU·h. 판독 상세 = fulldata_scaling_plan §4-b.
| 36835972~986 | AIP 1×1 H100 ×11 + normal V100 1×1 ×4 | 03:00/02:00/01:30/04:00 | **S-full(sg ep7) 후속 15잡** (orchestrator 자동 제출) — 972~974=EgoDex 3modes · 975/979=CALVIN mean/attn · 976~978/980~982=LIBERO 3suite · 983~986=SSv2 1-c 4잡. SUFFIX=`sfull_*`(07-15) | ✅ 5~22m/잡 (H100 합 ~1.7 + V100 합 ~1.1 GPU·h). ⚠️ ckpt = skip-정지 ep7(≈ep5+ep6 초반 243 step): **EgoDex deployed-P 0.0007 / M 0.197 / P⊕M 0.181**(ep5 재probe와 동급) · OOD attn pos: CALVIN gap10 0.065 / spatial 0.430 / object 0.727 / goal 0.530 · SSv2 top1: p_t_m **5.72**(comp 6.74) / p_t_p_tk 1.63(comp 2.29) — S-part1(5.72/2.95)과 p_t_m 동일, p_t_p_tk만 하락. **§4-b 판정 적용 불가**(7ep compute-matched 아님 — 유효 학습량 ≈ 5ep+ε). 다음 옵션 = fulldata_scaling_plan §4-b |

> 산출물 격리 (07-15): sg 런(skip-정지 ckpt) probe 산출물 dir suffix `_sfull` → `_sfullsg` rename (CALVIN 2 + LIBERO 6 + SSv2 4) — 4차 from-scratch 런의 청정 `sfull_*`과 glob 혼합 방지. (`sfullspike`=1차 손상 ep7, `sfullep5`=ep5, `sfullsg`=3차 skip-정지 관찰)

### 2026-07-12 SSv2 2-frame linear probe — 경로 1 ([correspondence_eval_plan.md](correspondence_eval_plan.md) §7)

**목적**: correspondence(경로 2) FAIL 후 사용자 결정으로 경로 1 실행. gate 사전 등록(§7): ① acc(`p_t_m`)−acc(`p_t_p_tk`) ≥ +2%p ② max(CoMP) ≥ max(DINOv2,SigLIP)−2%p. **데이터 신규**: SSv2 19.4GB(공식 20-part HF 미러) → `datasets/ssv2/`, 220,847 webm 해제·개수 정합, cv2 VP9 디코드 검증.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36828508 | normal V100 1×1 | 04:00:00 | **sanity 500클립** — parvo p_t_m (최복잡 경로 e2e) | ✅ 35s (~0.01 GPU·h). 추출→probe(loss 5.16→3.27)→방향 control→summary e2e PASS (top1 1.2%는 500클립 학습이라 무의미 — 파이프라인 검증 목적) |
| 36828510~514 | normal V100 1×1 ×5 | 04:00:00 | **본 측정** (train 169k·val 24.8k, gap12·pair train2/val3·mean-pool linear 20ep) — 510=parvo `p_t_m`·511=parvo `p_t_p_tk`·512=dinov2·513=siglip·514=videomae-vla | ✅ 22m~1h08m/잡 (합 ~3.8 GPU·h). **top1(val, 클립 레벨): p_t_m 5.72 / p_t_p_tk 2.95 / dinov2 22.76 / siglip 21.79 / vmae-vla 4.98** (%). Δdir(pair 반전 하락): CoMP +0.3%p vs DINOv2 +4.4%p |

| 36828700/701 | normal V100 1×1 ×2 | 04:00:00 | **SSv2 B-full exploratory** (관찰 전용, JHMDB 선례와 동일 규율 — gate=S 확정, 사후 구제 금지) — 700=`p_t_m`·701=`p_t_p_tk` | ✅ 40m/54m (~1.6 GPU·h). top1: **p_t_m 7.97 / p_t_p_tk 3.84** (S: 5.72/2.95). **내부 대조 +4.13%p (S +2.77%p — scale로 M 기여 1.5×)** = M-recon scale 단조성(R² 0.401)과 정합. 외부 격차는 여전(7.97≪22.8), Δdir 여전히 미미(+0.5%p) |
| 36828832~836 | normal V100 1×1 ×5 | 04:00:00 | **meanmax 본 매트릭스** (S 5케이스, fp16+rev재사용 — sanity 실측 ~3-4× 단축) — 832=`p_t_m`·833=`p_t_p_tk`·834=dinov2·835=siglip·836=vmae | ✅ 19~25m/잡 (합 ~1.8 GPU·h, mean fp32 대비 2.7×↓). top1: p_t_m **6.66**(+0.94) / p_t_p_tk 3.60(+0.65) / dinov2 **23.42**(+0.66) / siglip 21.31(−0.48) / vmae 5.98(+1.00) |

| 36829353 | normal V100 1×1 | 04:00:00 | **compositional split sanity** (500클립, p_t_m) — Something-Else split(물체 train/val disjoint 검증 완료) `--ann-dir` 경로 e2e. 사전 등록 = correspondence_eval_plan §7 경로 1-b | ✅ 41s. top1 정확히 0 = 버그 아님: comp json이 클래스 정렬이라 앞 500 절단 시 train∩val 클래스 0 → 본 런(무절단, 174 공유) 무관. e2e 기계 PASS |
| 36829354 | normal V100 1×1 | 04:00:00 | **m_only 표준 split** (S, mean) — 사용자 가설: "P의 semantic이 M의 motion 분류를 방해했나" (선례: B-part1 P⊕M<M단독 red flag). 비교: p_t_m 5.72/p_t_p_tk 2.95. ⚠️ 1-stream=절반 차원 caveat | ✅ 18m. **top1 5.31** — p_t_m(5.72)에 근접(절반 차원으로 93%), 역전은 없음 → **방해 가설 기각, 단 P 순기여 +0.41%p 미미 = M이 CoMP SSv2 점수 전담** |
| 36829355~359 | normal V100 1×1 ×5 | 04:00:00 | **compositional 본 매트릭스** (train 54.9k/val 57.9k, mean·fp16) — 355=`p_t_m`·356=`p_t_p_tk`·357=dinov2·358=siglip·359=vmae. 판정 = §7 경로 1-b 사전 등록(내부 대조 ≥+2%p AND 격차 ≥5%p 축소) | ✅ 12~17m/잡 (7잡 합 ~1.7 GPU·h). top1: p_t_m **6.85**/p_t_p_tk 4.39/dinov2 **20.59**/siglip 18.85/vmae **7.70**. **판정 ① PASS(+2.46%p)·② 미달(격차 17.04→13.74 = −3.3%p < 5%p) → 관찰 기록**. 방향은 가설대로: appearance만 하락(−2.2/−2.9), motion 모델은 train 1/3에도 상승(vmae +2.72로 CoMP 추월) = **appearance shortcut 실재하나 DINOv2 우위의 주성분은 전이 semantic**. 상세 = correspondence_eval_plan §7 경로 1-b |
| 36829360 | normal V100 1×1 | 04:00:00 | **m_only compositional** — P-방해 가설을 물체-disjoint 조건에서도 검정 (표준 m_only 36829354와 쌍) | ✅ 11m. **top1 5.42** ≤ p_t_m 6.85 (역전 없음, comp서 P 기여 +1.43%p로 오히려↑ — P의 전이 성분(손·배치)은 물체-disjoint서도 유효) |

**🔴 readout-병목 판정: 아님 (표현 차이 확정).** meanmax 이득이 전 encoder +0.6~1.0%p 수준 균등(siglip은 −0.5) — CoMP 차등 상승 없음, 외부 격차 사실상 불변(mean 17.0%p → meanmax 16.8%p). 내부 대조 +2.77→**+3.06%p**(소폭↑). ∴ mean-pool 희석은 격차의 ~1%p 미만 설명, **5.7 vs 22.8 격차는 표현(semantic 부재)의 문제로 확정** — gate FAIL 결론 견고. Δdir 패턴도 불변(dinov2 +4.7%p vs CoMP +0.25%p). caveat: meanmax 런은 fp16(잡음 미미 추정). attentive는 학습 head(artifact 실패모드)+비용(token 캐시 ~100GB)으로 미실행 — max가 국소-보존 readout의 무학습 상한 근사.
| 36828716/717, ~~718~~ | normal V100 1×1 ×2 | 04:00:00 | **meanmax readout sanity** (3000클립) — 효율 개선(autocast fp16 + rev 토큰 재사용) throughput 실측(기준 dinov2 59/parvo 166 c/s). 716=dinov2·717=p_t_m. ~~718 m_only~~ = 시작 전 취소(0 GPU·h) — 단독 track 불필요 판단(M 기여는 p_t_m−p_t_p_tk 차이 방식이 정규, 사용자 확인). 본 매트릭스 = **meanmax × 5케이스**(m_only/p_t_only 제외) | 🔄 제출 (2026-07-12) |

**🔴 SSv2 gate 판정 (사전 등록 §7): ① PASS · ② FAIL → 서랍.** ① 내부 대조 p_t_m−p_t_p_tk = **+2.77%p ≥ +2%p ✓** (M의 실질 기여, 상대 +94% — on-thesis 신호 성립). ② 외부 대조 max(CoMP) 5.72 ≪ max(DINOv2,SigLIP)−2 = 20.76 **✗**. 둘 다 충족 조건 미달 → 논문 미반영, negative 기록. 관찰: (a) EgoDex 학습 모델 전부(vmae 5.0 포함)가 인터넷-scale에 대패 — correspondence와 동일 패턴의 극단형(semantic-rich appearance가 mean-pool linear 분류에 지배적). (b) **방향성 control 역설**: Δdir가 DINOv2(+4.4%p)>CoMP(+0.3%p) — "M이 방향 정보 운반" 기대에 반하는 정직 신호(probe가 M의 방향성을 거의 사용 안 함). (c) 절대수치는 2-frame 프로토콜 전용, SOTA 비교 금지(사전 등록). 산출물 = `paper_artifacts/ssv2_linear_probe/*_20260712_054912/`.
| 36828523/524 | normal V100 1×1 ×2 | 02:00:00 | **JHMDB B-full exploratory** (호기심 확인, 523=P/524=M) — ⚠️ gate는 ckpt=S로 사전 등록·FAIL 확정, 본 결과는 **관찰 전용**(사후 gate 구제 금지, 보고하려면 새 사전 등록 필요) | ✅ 각 ~3m (~0.1 GPU·h). PCK@0.1: **P 0.314 (S 0.312, +0.002) / M 0.308 (S 0.294, +0.014)** — scale-up 이득 미미, DINOv2(0.363) 격차 유지. action probing 대폭 개선(P R² +0.046/M +0.108)과 대조 = CoMP scale이 올리는 건 action 정보이지 매칭용 appearance 변별력 아님 → **"S가 작아서 진 게 아님" = 서랍 판정 견고성 확인** |

**🔴 gate 판정 (사전 등록 X=+0.05): FAIL → 서랍.** max(CoMP-P,M)=0.312 − max(DINOv2,SigLIP)=0.363 = **−0.052**. 계획대로 negative 기록·논문 미반영, 글쓰기 옵션 B+C 회귀(limitations "general motion 미검증" 유지 + framing 강화). 정직 신호: on-thesis 기대("M이 appearance보다 correspondence↑")가 불성립 — M(0.294)이 최약체, ΔL 기반 motion feature는 저속 구간(ΔL≈0)서 매칭용 appearance 변별력이 없는 것으로 해석(추정). 참고: CoMP-P는 SigLIP 상회(0.312>0.299), same-data VideoMAE(86M, full 314k)도 DINOv2 하회(0.350<0.363) = EgoDex 사전학습 전반이 인간-비디오 OOD correspondence서 internet-scale 대비 열세(plan §5 예고된 비대칭). 산출물 = `paper_artifacts/correspondence_labelprop/*_20260712_050420/`.

### 2026-07-12 B-full probing 게이트 (11잡)

**목적**([fulldata_scaling_plan.md](fulldata_scaling_plan.md) §3 — **판정 기준 사전 등록됨**, probe 결과 확인 전 고정): B-full ep7 `latest.pt` same-probe 판정(데이터 기아 vs 구조적 병리). EgoDex 3잡 = `36197899` 프로토콜 그대로(parvo·split=test·gap=10·MAX_VIDEOS=1500·40ep) / OOD 8잡 = STEP 2(A) `36785986~993` 프로토콜 그대로(parvo `p_t_m`·CALVIN xfold MAX_EPISODES=200·LIBERO 3suite·mean+attn·SUFFIX=`bfull_{mean,attn}_ptm`).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36828291/292/293 | AIP 1×1 H100 ×3 | 03:00:00 | **EgoDex same-probe** — 291=`attentive_concat_p_t_p_tk`(**deployed-P★ 주판정**: 발산 소멸+best≥0.15=완화) / 292=`attentive_m`(단조성, 기대 ≳0.35) / 293=`attentive_concat_p_m`(P_t⊕M red-flag 잔존 확인) | ✅ 9~10m/잡 (~0.5 GPU·h). **291 deployed-P best 0.375·ep40 0.323 발산 소멸** → 사전 등록 기준 ①② 충족 = **완화 판정** (B-part1 −0.49 발산 → +0.375, S 0.329도 상회). **292 M best 0.401** = 단조성 유지·초과 (S 0.293→B-p1 0.352→B-full 0.401). **293 P_t⊕M 0.361** — red-flag 대폭 완화(B-p1 M대비 −0.116→−0.040)나 P 기여는 여전히 0 이하 |
| 36828294/295 | AIP 1×1 H100 ×2 | 02:00:00 | **CALVIN B-full** — 294=mean / 295=attn (xfold, `p_t_m`) → efficiency 참조 행 | 294 ✅ 16m. gap30 agg 0.057, pos-dim 0.64/0.49/0.47 (S mean pos 0.405 상회 추정 — 정식 집계는 CSV) · **295 ❌ OOM**(48GB>63GB cap, B 768d attentive) → 36828338 재제출 |
| 36828296~301 | AIP 1×1 H100 ×6 | 01:30:00 | **LIBERO B-full** — 296/297=spatial·298/299=object·300/301=goal (각 mean/attn, `p_t_m`) | 5/6 ✅ (7~15m/잡). gap20 pos-dim(근사): spatial mean ~0.81/attn ~0.85 · object mean ~0.86 · goal mean ~0.75/attn ~0.70 (S attn 0.814/0.851/0.751 동급~상회). **299 object attn ❌ OOM** → 36828339 재제출 |
| 36828338/339 | AIP 1×1 H100 ×2 | 02:00:00/01:30:00 | **OOM 재제출** (cpus 8→16 = RAM 63→126GB) — 338=CALVIN attn / 339=object attn | ✅ 24m/16m (~0.7 GPU·h). CALVIN attn pos 0.571 / object attn pos 0.881 |

**B-full OOD pos R² 확정치** (build script와 동일 집계 = dim0-2 평균; CALVIN gap30 xfold / LIBERO gap20): CALVIN **0.532/0.571**(mean/attn) · spatial **0.813/0.850** · object **0.857/0.881** · goal **0.753/0.703** — S(attn 0.487/0.814/0.851/0.751) 대비 CALVIN·spatial·object 상회, **goal attn만 하회**(0.703<0.751, mean은 0.753 동급). same-data VideoMAE-ours(attn 0.610/0.879/0.903/0.830)에 근접하나 전 벤치 하회(특히 goal). efficiency.csv 정식 행 추가는 build script 확장 시.

### 2026-07-09 CoMP-MAE ep50 가시화 요소별 재생성 (--save-elems)

**목적**: 최종(ep50) recon 가시화의 cell 단위 개별 저장(재조합·다른 렌더링용). `visualize_comp_mae.py`에 `--save-elems` 추가(RGB=PNG, ΔL=colormap PNG+raw npy, `<out_stem>_elems/`) 후 S·B ep50 재실행 — seed 42 고정이라 기존 composite(`recon_ep0050_droid.png`)과 동일 샘플.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| ~~36789450/451~~ | mig-1g.10gb 1×1 ×2 | 00:30:00 | 최초 제출 (S/B) | ❌ **취소**(0 GPU·h) — mig-1g.10gb 만석(타그룹 3-day 잡 14 slice 점유), 예상 시작 07-11 → normal(V100) 재제출 36790391/392 (선례 36186233·36197884 동일 파티션) |
| 36790391 | normal V100 1×1 | 00:30:00 | **CoMP-MAE-S ep50** (`…comp_mae_s/20260629_101634/latest.pt`, 기본 arch 384/h6/m6/mask_m0.5, +DROID) → `scratch/viz/comp_mae_s/recon_ep0050_droid{.png,_elems/}` | ✅ COMPLETED 1m39s (~0.03 GPU·h). elems 54 PNG+24 npy. 품질 기존 동급(Case-A static 0.0001~2, M-recon(B)≈target) |
| 36790392 | normal V100 1×1 | 00:30:00 | **CoMP-MAE-B ep50** (`…comp_mae_b/20260630_073500/latest.pt`, 768/h12/m4/mask_m0.6, +DROID) → `scratch/viz/comp_mae_b/recon_ep0050_droid{.png,_elems/}` | ✅ COMPLETED 1m39s (~0.03 GPU·h). elems 54 PNG+24 npy. ⚠️ gap 샘플링이 seed 미통제(np.random 별도) → composite는 **새 샘플로 재생성·덮어씀**(구 gap15/5/10/25/12/11 → 신 13/22/9/15/9/5) — composite↔elems 1:1 일치는 보장 |

### 2026-07-09 STEP 2(B) — CoMP-S·plain LIBERO BC-T reportable finetune (클러스터=finetune / 로컬=rollout)

**목적**([factorization_crossover_plan.md](factorization_crossover_plan.md) §4.3 (B)): CoMP-S + plain **P-only·attentive·aug-on·full-suite** reportable 매트릭스 = 2 encoder × 3 suite × seed{0,1,2} = 18잡. 프로토콜 = baseline v3와 동일([eval_protocols.md](eval_protocols.md) §6: frozen·GMM5·use_joint·ColorJitter0.3+TranslationAug4·50ep·batch32·lr1e-4·seq10). pooling=**attentive**(stream별 pool_q만 학습, CoMP·plain 동일 = 내부 matched). AMP=1(bf16). **제출 전 점검**: 코드리뷰(aug 순서 128→resize·frozen no_grad·pool_q optimizer 수거·seed 통제·best.pt self-contained) + CPU 어댑터 체크(comp/plain × attentive: (2,10,768) finite, trainable=pool_q만) PASS. ⚠️ 역할분담 정정: finetune=클러스터(eval_protocols §6 정규 — 07-01 "모두 로컬" 메모는 폐기), rollout=로컬 docker.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36786144 | AIP 1×1 H100 | 00:30:00 | **smoke plain**(object task0·1ep·10batch·aug-check PNG) — plain ckpt × 어댑터 end-to-end | ✅ COMPLETED 47s. trainable 2.9M(pool_q, CoMP 탐색과 동일), loss 5.44→3.38, 입력 [0,1] 확인. aug PNG 육안 검증: 시점·카메라 일관 augmentation 정상 |
| 36786153~161 | AIP 1×1 H100 ×9 | 08:00:00 | **CoMP-S reportable 9잡** — {spatial,object,goal}×seed{0,1,2}, P-only·attentive·aug-on·50ep. SUFFIX=s2rep_comp_ponly_attn | ✅ 9/9 COMPLETED (2.8~3.4h/잡, 합 ~27.6 GPU·h). 50ep 완주·best.pt 9개 확인. best eval loss: spatial −20.5~−20.9 / object −23.2~−24.0 / goal −20.6~−21.2 |
| 36786162~170 | AIP 1×1 H100 ×9 | 08:00:00 | **plain reportable 9잡** — 동일 매트릭스. SUFFIX=s2rep_plain_ponly_attn | ✅ 9/9 COMPLETED (2.9~3.6h/잡, 합 ~28.3 GPU·h). 50ep 완주·best.pt 9개 확인. best eval loss: spatial −20.7~−21.1 / object −23.6~−24.0 / goal −20.6~−21.0 (⚠️ eval loss는 CoMP와 비슷 — 판정은 rollout SR로) |

### 2026-07-09 STEP 2(A) — plain OOD 효율 probing (8잡)

**목적**([factorization_crossover_plan.md](factorization_crossover_plan.md) §4.3 (A)): plain(`two_stream_v15b_step1_plain_xmae_s/20260708_012539/latest.pt`)을 STEP 0 효율 표 프로토콜 그대로(CALVIN xfold MAX_EPISODES=200 gaps 10/20/30/45 + LIBERO spatial/object/goal gaps 1/13/20/40, `p_t_m`, mean+attn) probing → `efficiency.csv`에 plain 행 추가. **신규 배선 없음** — probe forward = `_encode_p/m_unmasked`(STEP 1 판정 16잡과 동일 경로). 제출 전 CPU smoke PASS(plain ckpt × `p_t_m` × mean(2,768)/attentive(2,392,384) finite, `_comp`=False 자동감지). SUFFIX=`s2px_{mean,attn}_ptm`(기존 `*step0_*` glob과 무충돌).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36785986/987 | AIP 1×1 H100 ×2 | 02:00:00 | **CALVIN plain** — 986=mean / 987=attn (xfold, `p_t_m`) | ✅ 13m/13m. CALVIN pos R²(gap30): mean **0.014** / attn **0.030** |
| 36785988/989 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_spatial plain** — 988=mean / 989=attn | ✅ 5/7m. spatial pos R²(gap20): mean **0.123** / attn **0.127** |
| 36785990/991 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_object plain** — 990=mean / 991=attn | ✅ 6/9m. object pos R²(gap20): mean **0.112** / attn **0.109** |
| 36785992/993 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_goal plain** — 992=mean / 993=attn | ✅ 5/7m. goal pos R²(gap20): mean **0.018** / attn **0.059** |

**🟢 STEP 2(A) 게이트 판정 (2026-07-09, 8잡 합 ~1.1 GPU·h)**: plain `P_t⊕M`이 4벤치 전부에서 CoMP-S 대비 **붕괴 수준**(CALVIN 0.03 vs 0.49 / spatial 0.13 vs 0.81 / object 0.11 vs 0.85 / goal 0.06 vs 0.75, attn 기준) — same param(32.3M)·same data에서 **efficiency는 CoMP mechanism의 산물** 확정. parity 앵커 전부 일치(CALVIN 32183 / spatial 9690 / object 12710 / goal 11100). 내부 정합: object attn 0.109 ≈ STEP 1 판정의 M motion raw 0.107 + P_t motion 0.014(동일 arena·protocol). `efficiency.csv` 재생성 + build 스크립트 plain 2행 추가 완료. 게이트 (A) **PASS** → 남은 것 = §4.3 (B) LIBERO BC-T reportable(로컬).

### 2026-07-08 STEP 1 판정 — same-probe crossover signature Δ (16잡)

**목적**([factorization_crossover_plan.md](factorization_crossover_plan.md) §4.1 판정): 완료된 2런 ckpt(`…_s_vp`·`…_plain_xmae_s`, 둘 다 `latest.pt` = Phase A parity)에 Phase A와 동일 arena·protocol(libero_object·attentive·gap20)로 **raw 2×2 + beyond-position Δ 2×2**(POSCTRL=concat) 측정. 위치 ctrl(only 0.314/0.579)은 arena 공통 → Phase A 값 재사용. 기준 signature(CoMP-MAE-S): M motion Δ+0.338 ≫ P Δ+0.126 · M-identity 잔여 +0.307. **판정**: V_P 스칼펠에서 M signature 붕괴 → V_M grounding = 인과 / 유지 → no-op. **제출 전 점검**: probe forward = `_encode_p/m_unmasked`(인코더 전용, v_source·pixel_pred 노브와 분리) 확인 + CPU smoke(두 ckpt × m_only/p_t_only × mean/attentive finite, `_comp` 자동감지 True/False 정확) PASS.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36785365~372 | AIP 1×1 H100 ×8 | 00:40:00 | **#1 V_P 스칼펠 판정 8잡** (`s1vp_{m,pt}_{act,id}{,_pos}`) — raw 2×2 + ⊕pos 2×2 | ✅ 전부 COMPLETED ~2.5m/잡 (16잡 합 ~0.7 GPU·h). **M motion raw 0.829/Δ+0.331 = 기준(0.835/+0.338)과 동일 → M signature 생존**. M identity 0.497/Δ+0.274(≈기준). 🚨 **P 훼손**: P_t identity **0.224**(기준 0.999)·P_t motion 0.055(기준 0.547) — "P-recon 불변=난이도 매칭" 전제 붕괴, M-recon grad의 P 관통이 P 표현 오염 |
| 36785373~380 | AIP 1×1 H100 ×8 | 00:40:00 | **#2 plain baseline 판정 8잡** (`s1px_…` 동일 매트릭스) | ✅ 전부 COMPLETED. **M motion raw 0.107/Δ+0.016 = M grounding 붕괴**(M-recon off면 cross-attn 사용 gradient로는 안 생김). M identity 0.134/Δ+0.029. P_t identity 0.800/Δ+0.508(appearance 유지, 기준 0.999보단 낮음)·P_t motion 0.014 |

**🟢 STEP 1 판정 (2026-07-08, 결과 = `paper_artifacts/libero_action_probing/*_s1{vp,px}_*`)**: ① **M-recon 존재 = M grounding의 인과** — plain(M-recon off)에서 M motion 0.835→0.107 완전 붕괴. v_from_m cross-attn으로 M이 gradient를 받아도 자기 recon 목적 없이는 grounding 안 됨. 골격만으로 factored 안 됨 = CoMP mechanism이 plain cross-modal MAE를 이김(외부 headline control 성립). ② **V 소유(V_M vs V_P)는 M grounding의 인과 아님** — 스칼펠에서 M signature 완전 생존(§4.1 조건문 "무너지면 V_M 인과"는 불성립). ③ **대신 V_P는 P를 오염** — P_t identity 0.999→0.224. 스칼펠이 "M만 외과적 off"가 아니라 "P를 motion-화"하는 개입이었음 → **V_M이 올바른 설계**(M grounding 유지 + P 무손상)의 인과적 정당화. ⚠️ caveat: ①의 귀속은 plain이 2노브 동시 off(M-recon+라우팅)라 M-recon 단독 몫은 미분리(§4.1 #3a 생략분) — 단 "M이 사용(gradient)돼도 붕괴"라 M-recon 필요성 자체는 확정.

### 2026-07-04 STEP 1 인과 ablation — part1 2런 (§4.1: #1 V_P 스칼펠 · #2 plain baseline)

**목적**([factorization_crossover_plan.md](factorization_crossover_plan.md) §4.1): M-recon grounding이 factorization의 **인과**인지 판정. **신규 배선**(이 세션): ① `--v15-m-recon-v-source {m,p}` — M-recon 라우팅 V 소유만 M→P 스위치(residual·P-recon 불변 = 난이도 매칭 스칼펠), `MotionRoutingBlock`에 `v_source={owner,helper}` 추가(param-symmetric, 입력만 교체). ② `--v15-independent-rotation-prob` CLI 노출(§4.1 선결: 0 = joint rotation만 — 교차회전 ΔL 아티팩트 방지; 기존 default 0.1은 유지). plain baseline(#2)은 기존 노브 조합 = `V15_PIXEL_PRED=1 + V11_ROUTING_MODE=v_from_m + V15_MASKED_ANCHOR=1`(CoMP가 P-recon decoder complete-first 강제라 masked_anchor 명시 필요; 잔여 차이 = null helper가 CoMP는 learned token, pixel_pred는 M_enc(ΔL=0) full-pass). CPU smoke PASS: 3구성 forward·backward finite, 스칼펠 loss 분기(2.774→2.740), param-symmetric(1,034,112 동일).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| ~~36652377/378~~ | AIP 1×1 H100 ×2 | 00:30:00 | sanity 2잡 최초 제출 | ❌ **취소**(0 GPU·h) — AIP 20/20 GPU 점유·Slurm 추정 시작 07-06. mig-3g.40gb 유휴 7 slice로 재제출 → 36652536/537 |
| 36652536 | mig-3g.40gb 1×1 | 00:30:00 | **sanity #1 V_P 스칼펠** (comp, `V15_M_RECON_V_SOURCE=p`·caseA_prob0.25·floor0.02·indep_rot0, 1ep·MV200·**batch64**(40GB slice 안전)) SUFFIX=step1_comp_vp_sanity | ✅ COMPLETED 3m33s (~0.06 GPU·h). loss 0.630, L_mB 0.042 active·L_mA 간헐(caseA 0.25 정상). 플래그 전달 확인(`--v15-m-recon-v-source p`) |
| 36652537 | mig-3g.40gb 1×1 | 00:30:00 | **sanity #2 plain baseline** (pixel_pred·v_from_m·masked_anchor·indep_rot0, 1ep·MV200·batch64) SUFFIX=step1_plain_xmae_sanity | ✅ COMPLETED 3m33s (~0.06 GPU·h). loss 0.489. 플래그 전달 확인(`v_from_m`·`--v15-masked-anchor`) |

**본학습 2런** (sanity PASS 후 제출, 2026-07-04). config = CoMP-MAE-S 36177296과 matched(part1·50ep·ViT-S 384/6·m6·batch128/GPU eff1024·LR 2.8e-4·no-Sobel·pair·floor0.02·mask_m0.5·λ_M1.0), 차이 = ablation 노브 + 선결(caseA_prob 0.25↓·indep_rot 0). 판정 = §4 규율: raw 금지, Phase A same-probe **crossover signature Δ**로만.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36652563 | AIP_long 2×4 H100 | 1-00:00:00 | **#1 V_P 스칼펠 본학습** — M-recon V 소유 M→P(`V15_M_RECON_V_SOURCE=p`), M grounding만 외과적 off. no-op 판정의 정본. 추정 ~13h(S 13h42m − caseA 절감), ~110 GPU·h. SUFFIX=step1_comp_mae_s_vp | ✅ **COMPLETED** 07-07 15:33 → 07-08 12:01, 20h27m52s = **~163.7 GPU·h** (8 H100). 50ep 완주, final train 0.0229 / eval 0.0235 (L_mA≈0·L_mB 0.0045 active — caseA_prob0.25 정상). std_m=0.023·std_p=0.100. 최종 throughput ~3333 samp/s(초기 2966에서 회복, 기준런 4694의 71% — g003↔g012 경로 의심 유지). ckpt=`two_stream_v15b_step1_comp_mae_s_vp`. → 판정은 same-probe crossover signature Δ 대기 |
| 36652564 | AIP_long 2×4 H100 | **2-00:00:00** (07-07 상향) | **#2 plain baseline 본학습** — pixel_pred(M-recon off)+`v_from_m`(표준 cross-attn)+masked_anchor(CoMP P-recon과 동일 complete-first). ≈temporal MultiMAE 외부 headline control. 추정 ≤13h. SUFFIX=step1_plain_xmae_s | ✅ **COMPLETED** 07-08 01:24 → 07-08 20:40, 19h16m10s = **~154.2 GPU·h** (8 H100). 50ep 완주, final train 0.0609 / eval 0.0619 (L_mj=0 = M-recon off 확인). std_m=0.078·std_p=0.036. throughput ~3014 samp/s. ckpt=`two_stream_v15b_step1_plain_xmae_s` |

### 2026-07-01 STEP 0 value 게이트 — CoMP-MAE-S/VideoMAE OOD probing (CALVIN·LIBERO)

**목적**(restart_plan §3.1): CoMP-MAE-S를 STEP 1(대규모 학습) 전에 OOD probe → same-corpus slope(ours vs VideoMAE −0.083) + OOD-motion 절대값으로 value 현상 판정. **신규 배선**: `probe_action_libero.py`(공유 base)에 parvo(CoMP-MAE) 로더 + VideoMAE-VLA 토큰 로더 + `AttentivePoolProbe` + `--readout {mean,attentive}`·`--parvo-mode {p_t_p_tk,p_t_m}`·`--videomae-encoder {adapter,vla}` (CALVIN/LIBERO 상속). CPU smoke 통과(mean 768·attentive (392,384) fp16). readout parity: EgoDex in-domain = patch_mean concat P_t⊕P_tk **+0.236**/M patch_mean **+0.094**. attentive는 comp+videomae 2개만 배선(frozen baseline 후속). CALVIN eval=32,183 pairs(ViT-S 384d attentive ~10GB fp16 → 노드 안전, EgoDex 180k OOM과 무관).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36222791 | AIP 1×1 H100 | 00:40:00 | **CALVIN sanity** (comp attentive `p_t_m`, cross-folder, MAX_EPISODES=10·gap30) — 데이터 로더·preprocess parity·attentive 메모리 검증 | ✅ COMPLETED 4m04s, MaxRSS 23.3GB. R²=−0.10(10ep train 언더핏, 파이프라인 PASS). readout=attentive n_streams=2 정확. |
| 36222792 | AIP 1×1 H100 | 00:40:00 | **LIBERO sanity** (comp attentive `p_t_m`, libero_spatial·task0·5demos·gap20) | ✅ COMPLETED 38s. R²=+0.12(5demo). 파이프라인 PASS. |

**본 매트릭스 12잡** (sanity PASS 후 제출) — comp{mean,attentive}×{p_t_p_tk,p_t_m} + videomae-vla{mean,attentive}, GAPS default(CALVIN 10/20/30/45·MAX_EPISODES=200 xfolder, LIBERO_spatial 1/13/20/40). 게이트 판독 = slope_comp − slope_VideoMAE(mean, gap30/20) + mean→attentive crossover.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36224980/981 | AIP 1×1 H100 ×2 | 02:00:00 | **CALVIN comp mean** — 980=`p_t_p_tk` / 981=`p_t_m` | ✅ 13m. CALVIN pos R²(gap30): ptptk **0.257** / ptm **0.405** |
| 36224982/983 | AIP 1×1 H100 ×2 | 02:00:00 | **CALVIN comp attentive** — 982=`p_t_p_tk` / 983=`p_t_m` | ✅ 14m. CALVIN pos: ptptk **0.175** / ptm **0.486**(attn>mean=M국소) |
| 36224984/985 | AIP 1×1 H100 ×2 | 02:00:00 | **CALVIN videomae-vla** — 984=mean / 985=attentive (self-consistent) | 984 ✅ pos **0.529**. 985 ❌ **OOM**(768d 토큰 `torch.cat` 스파이크>63GB) → mem=120G 재제출 **36225602** |
| 36224986/987 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_spatial comp mean** — 986=`p_t_p_tk` / 987=`p_t_m` | ✅ 5m. LIBERO pos R²(gap20): ptptk **0.741** / ptm **0.809** |
| 36224988/989 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_spatial comp attentive** — 988=`p_t_p_tk` / 989=`p_t_m` | ✅ 7m. LIBERO pos: ptptk **0.766** / ptm **0.814** |
| 36224990/991 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_spatial videomae-vla** — 990=mean / 991=attentive | ✅ 11/21m. LIBERO pos: mean **0.853** / attn **0.879** |
| 36225602 | AIP 1×1 H100 (mem120G) | 02:00:00 | **CALVIN vmae attentive 재제출**(985 OOM 수정) | ✅ COMPLETED 21m35s. CALVIN pos **0.610**(mean 0.529). mem120G로 해결. |
| 36225603 | AIP 1×1 H100 | 03:00:00 | **VideoMAE attentive in-domain EgoDex**(`attentive_concat_p_t_p_tk`) — attentive slope-diff에 필요 | ❌ **OUT_OF_MEMORY** MaxRSS **545GB**(768d × full EgoDex 180k 토큰). = 문서화된 "B(768d) disk-backed 필요" 케이스. → **attentive slope-diff 유보**(comp 384d는 통과, VideoMAE in-domain attentive만 blocked). 후속 = pre-alloc/disk-backed 캐시. |

### 2026-07-02 STEP 0 efficiency 표 확장 — LIBERO object·goal probing

**목적**: 3b efficiency 표를 libero_spatial 외 **object·goal** suite로 확장. spatial 매트릭스(07-01 `36224986–991`)를 2개 suite로 복제 — CoMP-MAE-S{mean,attn}×{p_t_p_tk,p_t_m} + VideoMAE-vla{mean,attn}, 이 두 모델만 mean/attn 둘 다. ckpt·readout·gaps(`1 13 20 40`)·view 전부 spatial과 동일(parity, TASK_SUITE만 차이). baseline(VC-1/DINOv2/SigLIP object·goal)은 `tab2_probing/libero_all_gaps_summary.csv`에 기존재 → 재제출 불필요. ⚠️ build 스크립트 확장 시 parity 앵커는 spatial(9690) 전용이라 suite별 n_eval로 분리 필요.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36300651~654 | AIP 1×1 H100 ×4 | 01:30:00 | **LIBERO_object comp** — 651 mean_ptptk / 652 mean_ptm / 653 attn_ptptk / 654 attn_ptm | ✅ 5~9m. object pos R²(gap20, n_eval=12710): mean ptptk **0.811**·ptm **0.838** / attn ptptk **0.829**·ptm **0.851** |
| 36300655/656 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_object videomae-vla** — 655 mean / 656 attn | 655 ✅ 12m pos **0.867**. 656 ❌ **OOM**(768d attentive 스파이크, CALVIN 985와 동일) → mem120G 재제출 **36303903** |
| 36300657~660 | AIP 1×1 H100 ×4 | 01:30:00 | **LIBERO_goal comp** — 657 mean_ptptk / 658 mean_ptm / 659 attn_ptptk / 660 attn_ptm | ✅ 5~9m. goal pos R²(gap20, n_eval=11100): mean ptptk **0.702**·ptm **0.708** / attn ptptk **0.709**·ptm **0.751** |
| 36300661/662 | AIP 1×1 H100 ×2 | 01:30:00 | **LIBERO_goal videomae-vla** — 661 mean / 662 attn | ✅ 10/16m. goal pos: mean **0.791** / attn **0.830** |
| 36303903 | AIP 1×1 H100 (mem120G) | 01:30:00 | **LIBERO_object vmae attentive 재제출**(656 OOM 수정) | ✅ COMPLETED 19m43s. object attn pos **0.903**(mean 0.867). mem120G로 해결(CALVIN 985→602와 동일 패턴). |

### 2026-07-02 Factorization crossover Phase A — identity probe (신규)

**목적**: [factorization_crossover_plan.md](factorization_crossover_plan.md) 주장1 이중분리 2×2. probe_action_libero.py 확장(순수 stream `m_only`/`p_t_only` + `--target identity` task-id 분류, majority-baseline 병기). libero_object(10-obj, motion 매칭). **smoke·gate·code-review 후 제출.** ⚠️ identity는 GAPS=20 단일(review #1: p_t_only feature gap-무관).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36452844 | AIP 1×1 H100 | 00:20:00 | **smoke** (parvo m_only identity, obj 10-task×3demo) — 분류 파이프라인 end-to-end | ✅ 42s. 파이프라인 정상. acc=0.0=MAX_DEMOS=3 split 아티팩트(클래스 미커버), 코드버그 아님 |
| 36466299 | AIP 1×1 H100 | 00:40:00 | **유효성 게이트** (dinov2 identity, 전 demo) — appearance 모델이 object 분류하나 | ✅ COMPLETED. **acc=1.0000**(chance 0.10, n_eval 12710) → 축 유효·파이프라인 확정. ⚠️1.0=too-easy(배경 spurious 가능) → majority-baseline로 방어 |
| 36526242~245 | AIP 1×1 H100 ×4 | 00:40:00 | **CoMP-MAE-S crossover 2×2** (attentive, gap20): 242 m×action / 243 m×identity / 244 p_t×action / 245 p_t×identity | ✅ ~2m. **2×2**: M motion **0.835**/identity **0.526** ‖ P_t motion **0.547**/identity **0.999** (chance 0.10) |
| 36526246~248 | AIP 1×1 H100 ×3 | 00:40:00 | **baseline identity sanity** (mean, gap20): 246 siglip / 247 vc1 / 248 vmae-vla | ✅ 3~5m. identity acc: siglip **1.000**/vc1 **0.9998**/vmae **1.000** (전부 appearance로 trivial) |

| 36526571~573 | AIP 1×1 H100 ×3 | 00:40:00 | **spatial disambiguation** (identity=순수 위치, 같은 bowl): 571 comp m / 572 comp p_t / 573 dinov2 | ✅ ~2~5m. spatial identity acc: **M 0.846** / P_t 0.674 / DINOv2 0.980 (chance 0.10) |

**🟢 disambiguation 판정 (2026-07-02)**: spatial(전 클래스 동일 물체→appearance 차이 0, 위치만 단서)에서 **M=0.846** → **M은 위치/reach를 강하게 인코딩**. ⟹ object의 M-identity 0.526은 **appearance 누수 아닌 위치 누수** → "M은 appearance 버린다" **반증 안 됨**(factorization 생존). 단 clean 양성 증명은 여전히 없음(appearance⊥위치 arena 필요: object-centric crop 등). EgoDex P_t motion −0.009(clean)는 P-side 유효.

| 36526817~820 | AIP 1×1 H100 ×4 | 00:40:00 | **rotation de-confound** (pair 동일각 랜덤회전, identity): 817 obj m / 818 obj p_t / 819 sp m / 820 sp p_t | ✅ ~2m. identity acc: obj **M 0.347·P_t 0.913** / sp **M 0.713·P_t 0.545** (no-rot 대비 obj M −34%·P_t −9%) |

**🟡 rotation de-confound 판정 (2026-07-02)**: ❌ 방법 부분실패 — spatial이 chance 안 됨(0.71/0.55): **중심회전은 radial distance 보존** → 위치 단서 완전제거 실패. ✅ 상대패턴은 factorization 지지: object에서 **P_t 회전강건(−9%) ↔ M 민감(−34%)** = P=appearance(회전불변)·M=geometry. spatial은 appearance 無라 둘 다 위치의존(둘 다 하락). ⟹ **clean 방법 = 회전+translation**(radial까지 무작위화, rotate_pair에 shift 추가)으로 재검증 필요.

| 36526910~913 | AIP 1×1 H100 ×4 | 00:40:00 | **rotation+translation de-confound** (radial까지 무작위화, ±0.2 shift): 910 obj m / 911 obj p_t / 912 sp m / 913 sp p_t | ✅ ~2m. identity acc: obj **M 0.278·P_t 0.851** / sp M 0.608·P_t 0.503 |

**🟢 factorization Phase A 최종 (2026-07-02, object arena robust)**: de-confound 강도별(none→rot→rot+trans) object: **P_t 0.999→0.913→0.851**(appearance ceiling 유지) vs **M 0.526→0.347→0.278**(chance로 단조수렴). appearance 보존·geometry 무작위화 변환에서 **P는 object-identity 유지·M은 붕괴** = **이중분리 = factorization 지지**(directional). ⚠️ caveat: ① **spatial은 clean 위치통제 아님**(task별 anchor 물체 다름→scene appearance 단서 포함 가능, 앞선 "spatial=순수위치" 전제 정정) → object arena만으로 결론 ② M 잔여 0.278(정확 chance 아님, aug 불완전) 단 단조감소로 수렴 정합 ③ 더 강한 aug는 물체 프레임이탈로 P도 붕괴위험(현 실용한계). **다음(선택)**: Phase B readout-free(k-NN/correspondence) bulletproof, 또는 EgoDex clean arena.

**🔴 crossover 판정 (2026-07-02, 잠정=confound)**: 대각선 방향은 성립(M이 motion 상대우위 0.835>0.547, P_t가 identity 상대우위 0.999>0.526)이나 **off-diagonal이 높아 clean factorization 아님**. **핵심 confound**: libero_object는 물체가 **서로 다른 위치**에 있어 identity↔motion이 **위치를 매개로 상관** → ① M identity 0.526은 appearance 누수가 아니라 **reach 방향(위치)으로 분류** 가능(순수 motion이어도 高) ② P_t motion 0.547은 P가 motion 인코딩이 아니라 **scene이 궤적을 결정**(EgoDex P_t motion −0.009와 대조). 두 축이 독립이 아니라 2×2 분리 불가 → **libero_object는 crossover arena로 부적합**(§2/§5 가드 적중). de-confound 필요.

**STEP 0 게이트 판독 (mean slope-diff 완결 / attentive slope-diff 유보=vmae in-domain OOM)**:
- attentive OOD 절대값(참고): CALVIN pos comp ptm **0.486** vs vmae **0.610** / LIBERO comp ptm **0.814** vs vmae **0.879** (comp 40M < vmae 86M, 효율 신호 유지). attentive slope-diff는 VideoMAE in-domain EgoDex attentive(545GB OOM)가 막혀 미완 — comp crossover(아래)만 확정.
- **slope-diff = slope_comp − slope_VideoMAE** (in=EgoDex 18d − OOD=CALVIN pos; diff-in-diff로 target-space confound 상쇄): **p_t_m −0.247**(comp가 M 통해 OOD서 gap 좁힘=factorization 신호) vs **p_t_p_tk +0.038**(appearance 단독=이득 없음, 정상 null). → **M stream이 OOD robustness 원천** = Paper 2 가설 정합.
- **B(OOD-motion 효율)**: comp p_t_m ≈ VideoMAE 양 벤치(LIBERO attn 0.814 vs 0.879 / CALVIN attn 0.486 vs 0.529), comp ViT-S 40M < ViT-B 86M → 효율 신호 有.
- **attentive crossover**: p_t_m서 attn>mean(CALVIN +0.081) = M 공간국소(mean under-read) 확증 / p_t_p_tk는 attn<mean = appearance holistic. 사용자 attentive 직관 검증.
- ⚠️ caveat(추정): comp p_t_m in-domain 낮음(0.099)→OOD서 회복 = regression-to-mean 일부 가능. slope-diff가 부분 통제하나 완전치 않음. attentive slope-diff(pending)로 재확인.
- **잠정 판정(2026-07-01, 후속 철회)**: value 신호(A·B) 존재로 STEP 1 지지 판단했으나 ↓서 정정.

**🔴 최종 판정 (STEP 0.5 de-confound, 2026-07-02)**:
- **slope(3a) 폐기**: ① dim-match(rightHand≈18d, −0.248 유지) + ② LIBERO(p_t_p_tk null 깨짐) + **로그 스캔 결정타**(EgoDex in-domain 300 probe 전부 ~0.47 천장) → slope는 in(0.47 어려움)/OOD(0.85 쉬움) **난이도 비대칭이 지배 = regression-to-ceiling**, motion robustness 아님. diff-in-diff도 이 스케일링 못 잡음.
- **살아남은 주장 = 3b efficiency(절대값)**: 검증·parity 통과 표 → [`paper_artifacts/tables/step0_ood_efficiency/`](../paper_artifacts/tables/step0_ood_efficiency/README.md). comp `P_t⊕M`(~32M P+M) > DINOv2/SigLIP(86M), VC-1/VideoMAE(86M)에 근접. ⚠️ **LIBERO baseline은 spatial-only여야**(3-suite 평균 금지 — 초안 오류 정정: dinov2 0.766≠0.644, siglip 0.787≠0.694).
- **다음 = ③ controlled-shift corrupt-in-place**(selectivity mechanism, 유일한 클린 테스트) → 그 후 STEP 1.

### 2026-07-02 Factorization 통계적 de-confound — 위치 partial-out (plan §진행요약 ①)

**목적**: off-diagonal 두 셀(M-identity 0.526, P_t-motion 0.547)이 **위치로 설명되는지** aug 아닌 통계로 분리. `--position-control {only,concat}` 신규 — `only` = ee_pos(t) z-score→**RFF 128d**(linear head가 3d에서 identity 비선형 경계 못 읽는 underfit 방지, smoke 0.13→0.21) 단독 probe = 위치 ceiling / `concat` = feature⊕RFF(pos) → Δ(concat−only) = 위치 너머 기여. ⚠️ 공변량 = ee_pos(**t만**) — t+k는 pose-Δ 타깃 직접 누수. 판정: off-diagonal Δ≈0(위치 매개) + M-motion Δ≫0 유지 → beyond-position crossover. 로컬 CPU smoke: identity ctrl 0.21 / action ctrl pos-R² 0.550(≈P_t 0.547, 예비 신호).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36527863 | AIP 1×1 H100 | 01:30:00 | **concat 경로 sanity** (m_only⊕pos, attentive, identity, obj MAX_DEMOS=10) — AttentivePoolProbe extra covariate 배선 검증 | ✅ 40s. acc 0.396 (subset) — 배선 정상 |
| 36527884~885 | AIP 1×1 H100 ×2 | 01:30:00 | **위치 control** (pos-RFF 단독, full obj, gap20): 884 identity / 885 action — 위치 ceiling | ✅ ~1m. ctrl identity **0.314** / ctrl action posR² **0.579** (P_t 단독 0.547보다 높음!) |
| 36527886~889 | AIP 1×1 H100 ×4 | 01:30:00 | **partial-out 2×2** (feature⊕pos, attentive, full obj, gap20): 886 m⊕pos ident / 887 p_t⊕pos ident / 888 m⊕pos act / 889 p_t⊕pos act | ✅ ~3m. identity: m⊕pos **0.621**(Δ+0.307)·p_t⊕pos 0.999(ceiling) / action posR²: m⊕pos **0.917**(Δ+0.338)·p_t⊕pos **0.705**(Δ+0.126) |
| 36527920~922 | AIP 1×1 H100 ×3 | 01:30:00 | **pos+Δ 공변량 정제** (identity 전용, [ee_pos(t),Δpos] 6d RFF — M의 정당한 실현운동까지 통제 → 잔여=appearance 누수): 920 ctrl / 921 m⊕posd / 922 p_t⊕posd | ✅ ~2m. ctrl(pos+Δ) **0.469** / m⊕posd **0.649**(Δ**+0.180**) / p_t⊕posd 0.999(ceiling) |

**🟢 통계적 de-confound 최종 판독 (2026-07-02)**: 공변량 강화에 따라 M-identity 잔여 단조수축 **0.526(raw) → +0.307(pos 너머) → +0.180(pos+실현운동 너머)**. ① **motion 행 해결** — P_t 0.547 < pos ctrl 0.579(arena 예측가능성 이하) vs M Δ+0.338 ≫ P Δ+0.126 → M만 위치 너머 실현운동 보유. ② **identity 행** — P ceiling(0.999) vs M 잔여 +0.180: ΔL이 담는 **mover silhouette**(움직인 물체의 형상 = appearance-인접 정보) 매개 가능성이 남은 후보 — "M은 scene appearance를 광범위하게는 안 담지만 mover 형상 흔적은 0 아님"이 정직한 서술. aug 경로(rot+trans: P 0.851 vs M 0.278)와 통계 경로가 **독립적으로 같은 방향** → Phase A = directional 이중분리 + off-diagonal 잔여는 기전 귀속 가능(공변량 불완전·mover silhouette) 수준. beyond-position Δ 2×2 = STEP 1 same-probe 기준 signature로 사용 가능.

**🟢 위치 partial-out 1차 판독 (2026-07-02)**: ① **P_t-motion 셀 해체** — P_t 단독 0.547 < 위치 ctrl 0.579: P의 motion 예측은 arena 예측가능성 이하(EgoDex −0.009와 정합). 잔여 Δ+0.126은 ee_pos가 못 담는 object 배치 매개 가능(공변량 불완전 한계). ② **M-motion Δ+0.338 ≫ 0** = M은 위치 너머 실현운동 보유(대각선 생존). ③ M-identity Δ+0.307은 아직 애매 — M은 두 프레임을 봐 reach 방향(운동)을 정당 보유하고 이 arena에선 운동→identity 예측이 됨 → **pos+Δ 공변량**(identity 타깃은 Δpos 누수 아님)으로 운동까지 통제한 잔여 = appearance 누수만 격리 (920~922).

### 2026-06-30 CoMP-MAE-S STEP 1 gate — EgoDex action probing (조합 sweep)

**목적**: CoMP-MAE-S(step1 ep50)가 action 정보를 인코딩하는지 + 어떤 표현 조합이 best인지. 게이트 R² readout. **EgoDex `test` split 정규 프로토콜**(gap=10, 20ep, batch256, 180921/40914 샘플 = 과거 baseline parity). 비교: VideoMAE input-only **+0.4705** / 과거 Parvo(붕괴본) P_t⊕P_tk **+0.2884**·P_t⊕M **+0.1051**.

**코드**: `probe_action.py` parvo 로더 = ckpt에서 arch(dim/head/m_depth/comp_mae) **추론**(ViT-S 384 자동 대응, 기존 768 하드코딩 제거) + 신규 `patch_mean_p_t` 모드(P(t) 단독 = Paper1 single-frame readout). CPU smoke 통과(p_t 384·p_t_p_tk 768·m 384, finite).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36186234→36186237 | AIP 1×1 H100 | 03:00:00 | **probe P(t) only** (`patch_mean_p_t`, 384d) — 단일프레임 appearance baseline | ❌ 36186234 FAILED 11s (argparse `choices` 누락). 수정 후 **36186237** ✅ COMPLETED 8m33s. **R²=−0.009 (≈0)** — 단일프레임 appearance는 action 정보 거의 0. |
| 36186235 | AIP 1×1 H100 | 03:00:00 | **probe P(t)⊕P(t+k)** (`patch_mean_concat_p_t_p_tk`, 768d) — 2프레임 appearance | ✅ COMPLETED 14m34s. **R²=+0.236 ★ best** — 2프레임 페어가 action 정보 최다. 단 VideoMAE input-only +0.4705 미달, 과거 붕괴본 ViT-B +0.2884에도 못 미침(⚠️ size confound: 본건 ViT-S 384 vs 비교군 ViT-B 768). |
| 36186236 | AIP 1×1 H100 | 03:00:00 | **probe M(t,t+k)** (`patch_mean_m`, 384d) — motion(ΔL) 단독 | ✅ COMPLETED 14m33s. **R²=+0.094** — motion 단독은 양수(>0=motion 인코딩 有)이나 2프레임 appearance(+0.236)보다 낮음. 3잡 합 ~0.63 GPU·h. |
| 36186442 | AIP 1×1 H100 | 03:00:00 | **probe P(t)⊕M** (`patch_mean_concat_p_t_m`, 768d=384×2) — appearance(t)+motion(t,tk) 통합 readout | ✅ COMPLETED 15m44s. **R²=+0.099** ≈ M 단독(+0.094) → **M이 combo 지배**(P(t)≈0이라 가산 효과 ~0). 과거 붕괴본 +0.1051과 동급. 결론: ΔL(M)에 raw 2번째 프레임보다 action 정보 적음(P(t)⊕P(t+k) +0.236 ≫ P(t)⊕M +0.099). |

### 2026-06-30 LIBERO BC-T: CoMP-MAE-S attentive + M-stream + AMP 배선

**구현**(어댑터 `parvo_pt_ptk.py` + `finetune_libero_bct.py` + sbatch): ① **arch 추론**(ckpt→384/768, CoMP-MAE-S 대응) ② **attentive pooling**(`--pooling attentive`, stream별 learnable query, encoder frozen·query만 학습) ③ **M-stream**(`--use-m`, ΔL 현재−직전 motion → P_t⊕P_tk⊕M, M도 frozen·별도 query) ④ **속도개선 즉시2개**: AMP bf16(`--amp`, autocast)·frozen encoder no_grad. baseline 공정성 기확보(모든 image enc가 prev+curr 2프레임). ⚠️ M rollout gap=1 vs 학습 gap~15 분포차(성능 미지수, parity는 BC train/rollout 일관).

| JobID | 자원 | 목적 | 결과 |
|-------|------|------|------|
| 36189071 | AIP 1×1 H100 | smoke: CoMP-MAE-S **attentive** P-only (TASK0·10batch·1ep) | ✅ COMPLETED 1m15s. trainable 2.9M(pool_q 포함), loss 5.94→4.11/eval0.57. **AMP 없이 11s/ep** |
| 36190397 | AIP 1×1 H100 | smoke: **full-stack**(attentive+use_m+AMP) | ✅ COMPLETED 22s. trainable 3.0M, loss 5.56→3.65/eval0.65, NaN無. **6s/ep = AMP로 ~1.8×↑**(M 추가에도). 전 기능 검증 통과 |
| 36190933/935/937 | AIP 1×1 H100 ×3 | **CoMP-MAE-S BC-T P-only attentive** (libero_object **task0 단일**·50ep·AMP·aug off). seed 0/1/2. SUFFIX=ponly_attn | ✅ COMPLETED ~18분/seed. ep50 eval: s0 −19.95·s1 −19.03·s2 −20.09 → **mean −19.69** |
| 36190934/936/938 | AIP 1×1 H100 ×3 | **CoMP-MAE-S BC-T P+M attentive** (`use_m`, 동일 조건). seed 0/1/2. SUFFIX=pm_attn | ✅ COMPLETED ~23분/seed. ep50 eval: s0 −20.81·s1 −21.83·s2 −20.94 → **mean −21.19** |

**결과 (eval NLL)**: **P+M −21.19 < P-only −19.69 (−1.50, 전 seed 완전 분리** — 최악 P+M −20.81 > 최선 P-only −20.09, 겹침 0). ⚠️ **eval NLL ≠ SR** — 확정은 로컬 rollout. 단일 task·aug off = 탐색. 최종 reportable = aug-on full-suite 별도. ~~M stream robust 기여~~ → **아래 SR로 철회**.

**✅ 로컬 rollout SR (2026-07-01, task0 × 50 trials, seed=7)**: **P-only 68.7%**(s0 80·s1 62·s2 64) vs **P+M 2.0%**(s0 6·s1 0·s2 0) — **eval NLL 완전 역전**. NLL 우위 P+M이 SR **붕괴**. 원인: M=ΔL(직전프레임 변화)=직전행동 효과 → open-loop teacher-forced NLL은 컨닝으로 낮추나, closed-loop선 자기 오차 강화 피드백(**causal confusion/copycat**) + M-encoder gap OOD로 발산. baseline task0 대조: VC-1 94.0·Parvo(붕괴본) 90.0·SigLIP 86.0·DINOv2 85.3 ≫ **CoMP P-only 68.7** > VideoMAE 13.3 ≫ **CoMP P+M 2.0**. ⚠️ CoMP=aug-off·단일task vs baseline=aug-on·full-suite → 경향 지표. 상세·원인·문헌 = [comp_mae_plan.md](comp_mae_plan.md) §6.
> 🔧 rollout 배선 수정(commit): `ParvoPtPtkAdapter`가 arch를 별도 pretrain ckpt에서만 추론 → rollout(cfg.encoder.checkpoint=None)서 assert 실패. **policy_state_dict(encoder self-contained)에서 arch 추론**하도록 수정 → pretrain ckpt 없이 rollout 가능. + docker `libero-eval` 드라이버 desync(NVML) 재시작 복구.

**로컬 rollout 절차 (참고, ✅ 완료됨)** — 클러스터는 학습만, SR은 로컬 docker `libero-eval`.
1. 반출: 6× best.pt(각 226MB) → `/mnt/data/checkpoints/libero_bct/<run_dir>/best.pt` (3-hop = `docs/artifacts.md` §2a).
2. rollout: ⚠️ **단일 task 학습이라 `--task-ids 0` 필수**(suite 전체 rollout 시 미학습 task 실패). `run_libero_rollouts.sh`는 task-ids 미지원 → `src/eval_libero.py` 직접:
   ```
   for d in /mnt/data/checkpoints/libero_bct/parvo-ptptk_libero_object_seed*_*attn; do
     docker exec -e CUDA_VISIBLE_DEVICES=0 libero-eval python src/eval_libero.py \
       --checkpoint "$d/best.pt" --task-suite libero_object --task-ids 0 --num-trials 50 \
       --output-dir data/libero/results/comp_mae_s_attn --video-dir data/libero/videos/comp_mae_s_attn/$(basename $d)
   done
   ```
3. 집계: `scripts/eval/aggregate_libero_rollouts.py` → P-only vs P+M SR(seed3 평균) 비교 = eval NLL 우위가 SR로 이어지는지 판정.

**다음**: reportable = **P-only** full-suite·aug-on 매트릭스(P+M은 rollout 붕괴로 배포 제외 — comp_mae_plan §6). pretrain ckpt 로컬 전송 선결. LIBERO finetune+rollout 모두 **로컬**(역할 분담 정정 — 탐색만 클러스터였음).

### 2026-06-30 Attentive-pooling probing (readout 축 — mean vs attentive)

**배경**: mean-pool은 중립 readout 아님(holistic 유리·분산 MAE 불리). attentive pooling을 **모든 비교군 uniform** 적용해 readout 강도를 *축*으로 보고, mean→attentive **crossover**로 "정보가 분산 공간구조에 있다"를 입증. capacity는 linear와 맞춤(`AttentivePoolProbe` = stream별 query 1개, **attentive/linear param 1.055×**)해 structure vs capacity 혼동 차단. M/P 별도 query(구조적 분리). input-only(P_t 단독)=null anchor. 구현: `probe_action.py` `encode_batch_tokens`+`AttentivePoolProbe`(단위검증 통과). 비교 대상 mean baseline(split=test·gap=10): P_t **−0.009** / P_t⊕P_tk **+0.236**★ / M **+0.094** / P_t⊕M **+0.099**.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36188581 | AIP 1×1 H100 | 03:00:00 | **attentive probe sanity** (CoMP-MAE-S, `attentive_concat_p_t_p_tk`, MAX_VIDEOS=40·5ep) | ❌ FAILED 11s — argparse `choices`에 attentive 모드 누락. choices 추가 후 재제출(36188590). |
| 36188590 | AIP 1×1 H100 | 03:00:00 | **attentive sanity 재실행** (동일 config) | ✅ COMPLETED — **파이프라인 PASS**. 토큰 `[2765,392,384]`(2stream×196×384) 정확, AttentivePoolProbe(D384/n_streams2/params14.6k), R² −0.59→−0.10 단조상승(학습 정상). R²<0은 MAX_VIDEOS=40·5ep underfit(threshold 0.7 무관). 토큰 추출 20.5s. |
| 36188593~596 | AIP 1×1 H100 ×4 | 03:00:00 | **attentive gate 매트릭스** (CoMP-MAE-S, split=test·gap=10·full·**40ep**). 593=`attentive_p_t`(null) / 594=`attentive_concat_p_t_p_tk`(배포P★) / 595=`attentive_m` / 596=`attentive_concat_p_m`. **mean→attentive crossover 판독**(mean baseline: −0.009/+0.236/+0.094/+0.099). | ⚠️ single-stream만 완료: **593 R²=0.0007**(null, mean −0.009 → flat=capacity 아님 ✅) · **595 R²=0.2393**(M, mean +0.094 → **+0.145 점프**=M motion이 mean에 under-read). **594·596 concat(392토큰) OUT_OF_MEMORY** — 토큰캐시 fp32 ~134GB>노드 126GB. fp16 수정 후 재제출(33/34). |
| 36188633/634 | AIP 1×1 H100 ×2 | 03:00:00 | **concat 모드 재제출** (fp16 토큰캐시 + eval 배치화). 633=`attentive_concat_p_t_p_tk`(배포P★ vs mean +0.236) / 634=`attentive_concat_p_m`(P⊕M vs mean +0.099) | ✅ COMPLETED. **633 R²=0.2924**(배포P, mean +0.236 → +0.056) · **634 R²=0.2418**(P⊕M, mean +0.099 → +0.143). ⚠️ **MaxRSS 279GB**(fp16인데도 — `torch.cat` 리스트+결과 2× 스파이크). B(768d, 캐시 2×)·SiamMAE attentive 전 캐시 누적 pre-alloc/disk-backed 수정 필수. |

### 2026-06-30 size 격리 — CoMP-MAE-S vs B (둘 다 attentive, 동일 데이터)

**배경**: VideoMAE(ViT-B)를 ViT-S와 비교는 size confound(readout 맞춰도 무의미) → 깨끗한 size 테스트 = **같은 모델 S vs B, 같은 attentive readout**. B는 학습 중(ep28 ckpt, ep50 아님) → epoch-mismatch. "B-now ≥ S-ep50"이면 강한 신호. 메모리: pre-alloc(`torch.cat` 2× 제거)+**MAX_VIDEOS=1500 캡**(B 768d concat full이면 134GB>126GB). S도 같은 캡 재측정(데이터량 confound 차단).

| JobID | 자원 | 목적 | 결과 |
|-------|------|------|------|
| 36188929/930 | AIP 1×1 H100 ×2 | **deployed-P** (`attentive_concat_p_t_p_tk`) — 929=S / 930=B(ep28). MAX_VIDEOS=1500·40ep | **929 S R²=0.329** ✅(full 0.292보다↑=캡 효과). **930 B R²=−0.028 ❌ 무효**: arch 추론 정상(768d/h12) but **probe overfit/발산**(Train MSE↓ but Eval R² ep1 −0.028→ep40 **−1.92**). best=ep1(거의 untrained). "size 나쁨" 아니라 B feature에서 일반화 해 못 찾음. 의심: fp16×B outlier dim / attentive 불안정. |
| 36188931/932 | AIP 1×1 H100 ×2 | **M** (`attentive_m`) — 931=S / 932=B(ep28). 동일 캡 | **931 S R²=0.293** ✅ · **932 B R²=0.320** ✅. → **B-M > S-M = M stream이 size로 개선**(ep28 미완인데 S-ep50 상회). **attentive-on-B 정상**(fp16/attentive 일반 버그 아님) → 930 B-deployed-P 발산은 **B의 P-stream 특정 문제**(ep28 미수렴 P feature outlier 추정). |
| 36188970 | AIP 1×1 H100 | **진단1: B mean-pool(fp32)** `patch_mean_concat_p_t_p_tk` — B P feature가 informative한가 격리(안정 readout) | ✅ COMPLETED. **best −0.013 → ep40 −0.73 발산**(attentive와 동일 overfit) → attentive/fp16 아니라 **B-P ep28 feature 자체가 미수렴**(appearance 풍부, action linear-decodable 미형성). ep50 재측정 필요. |
| 36197899/900/901 | AIP 1×1 H100 ×3 | **B-ep50 재측정** (수렴본 `latest.pt`, S/B 1500과 동일조건: split=test·gap=10·MAX_VIDEOS=1500·40ep). 899=`attentive_concat_p_t_p_tk`(deployed-P★)·900=`attentive_m`·901=`attentive_p_t`(null). | ✅ COMPLETED. **deployed-P −0.026→ep40 −0.49 여전히 발산**(ep28과 동일 — 수렴 문제 아님) · **M best 0.352**(안정) · null −0.020(≈0). |
| 36197909/910 | AIP 1×1 H100 ×2 | **concat_p_m 보강** (`attentive_concat_p_m`=P_t⊕M, 1500·40ep). 909=B-ep50·910=S-ep50(matched) | ✅ COMPLETED. **B-ep50 0.236(안정)** · S 0.286. |

**S vs B size matrix (attentive, 1500·40ep, ep50 수렴본)**:
| mode | S | B(ep28) | **B(ep50)** |
|---|---|---|---|
| null(p_t) | 0.001 | — | −0.02 |
| deployed-P(P_t⊕P_tk) | 0.329 | −0.03 발산 | **−0.03 발산** |
| **M** | 0.293 | 0.320 | **0.352** |
| concat_p_m(P_t⊕M) | 0.286 | — | 0.236 |

**결론**: ① **M stream이 size·학습으로 단조 증가**(S 0.293→B28 0.320→B50 0.352) — 깨끗한 size 효과. **B-M(0.352) > S deployed-P(0.329)** = 작은 motion 인코더가 큰 2프레임 P readout을 능가(efficiency 가설 강화). ② **deployed-P는 B에서 overfit**(ep28·ep50 둘 다) — 원인=**P_t⊕P_tk redundancy**(concat_p_m 1536은 안정 → 차원 아님; ep50도 발산 → 수렴 아님). B의 풍부한 appearance 두 장을 attentive probe가 memorize. ③ concat_p_m에서 B(0.236)<S(0.286): B의 P_t가 M readout을 끌어내림(부분 overfit 오염). ⚠️ **P+M(0.236) < M단독(0.352)은 red flag** — 건강하면 무용 스트림은 무시되어야 하는데 P_t가 *적극적으로 해를 끼침*(overfit-유발 appearance 주입). → **deployed-P size 비교는 weight decay로 P-appearance overfit 억제 후 재측정 필요.**

| 36198128/130 (B), 36198129/131 (S) | AIP 1×1 H100 ×4 | **WD probe disambiguate** — deployed-P(`attentive_concat_p_t_p_tk`, 1500·40ep) + weight decay. {S,B}×WD{0.1,1.0} matched. | ✅ COMPLETED. **S**: WD0.1 **0.318**(healthy)·WD1.0 0.235(약간↓, 안정). **B**: WD0.1 **−0.79**·WD1.0 **−1.67** (둘 다 발산). **판정: WD 정상작동(S 예상대로), but B는 WD-저항성 발산** → 표준 overfit 아님 = **feature-geometry 병리**(B의 P_t⊕P_tk에 outlier/massive-activation dim → attentive single-query latch). **probe-design 아티팩트지 표현 결함 아님.** ⚠️ **"데이터부족 overfit" 가설 약화** — 데이터발이면 WD가 도왔어야(S엔 도움). 데이터量 아니라 feature 기하 문제. **deployed-P 발산은 배포(LIBERO BC P+M 작동)와 직교 → 추격 실익 낮음.** 확정 결론=M scale(size↑) + BC P+M로 충분. |

**EgoDex 데이터**: part1~5 + test 전부 추출됨(`/proj/external_group/mrg/datasets/egodex/frames/`) — 현재 part1만 학습. full-data 본학습은 데이터측 준비 완료.

**가설(다음 방향)**: B(ViT-B)의 P-appearance overfit-proneness = **데이터(EgoDex part1) 대비 모델 규모 과대** 정황. part1은 appearance 다양성 제한 → 큰 모델이 part1-특정 appearance를 고밀도 memorize → probe overfit. **EgoDex 전체 학습**이 appearance 일반화로 완화 기대(M은 이미 part1로도 clean·scale). 검증: WD probe로 readout-overfit vs data-부족 먼저 disambiguate 후 full-data 본학습 결정.

**Gate 결론 (CoMP-MAE-S, mean→attentive crossover)**: null anchor flat(−0.009→0.0007)=capacity 아님 ✅ · M 대폭(+0.094→0.239, +0.145)=mean이 M motion under-read · 배포P modest(+0.236→0.292) · P⊕M(0.242)≈M(0.239)=P_t 기여 0. **배포P 0.292 > 과거붕괴 ViT-B(+0.288) 넘었으나 VideoMAE +0.47(mean)엔 미달** → readout이냐 size냐는 **baseline도 attentive 재측정 필요**(uniform readout). Gate=통과 → SiamMAE-S 학습+baseline attentive+LIBERO BC attentive GO. 추천 순서: 메모리픽스→VideoMAE attentive(즉시)→SiamMAE-S 결정.

### 2026-06-30 CoMP-MAE-**B** scale-up (size confound 해소) — ViT-B 768

**배경**: CoMP-MAE-S(ViT-S 384) in-domain probing이 VideoMAE +0.47·과거 Parvo +0.29(둘 다 **ViT-B 768**)에 미달 → size confound. **인코더 ViT-B(768/d12)로 키워 동일 학습·테스트 재측정**. M-stream은 비대칭 강화(**m_depth 6→4**) + 마스킹 0.5→**0.6**(사용자 결정: M-recon이 OOD도 잘 복구=추론 쉬움). caseA_prob 1.0→**0.25**(연산 점검: Case A 정지 calibration이 매 step 돌지만 L_mA→0 trivial → skip 효율). floor 0.02 유지.

**연산 점검 결과**(forward 추적): init은 이미 최적(comp_mae가 teacher_p/m·interpreter_1·M-jepa decoder del, null_motion_token이 M full-forward 1회 대체). 유일 절감 = caseA_prob↓. 3× predict·P-helper full-pass는 중복 아님(각자 다른 routing/target).

**비용 추정**: ViT-S 110 GPU·h(50ep) → 폭 2× → ~4× → **50ep ≈ 440 GPU·h**(40ep ~350 + 나머지 10ep ~88). 8 GPU max(2노드×4) → 40ep ~44h(48h 캡 내). 월누적 ceil ~1.1M원 상당.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36186567/568 | AIP 1×1 H100 ×2 | 00:20:00 | **CoMP-MAE-B batch sweep** (embed768/h12/m_depth4/mask_m0.6/caseA0.25, 1ep MV200 part1). 567=batch128·568=batch64. ViT-B OOM 확인 + throughput → 본학습 batch·LR 확정 | ✅ COMPLETED ~2분 each. **OOM 없음**. throughput/GPU: **batch128=418.9 > batch64=371** → **batch128 채택**(eff1024). ⚠️ **비용 추정 정정**: ViT-S 578→ViT-B 418.9 = **1.38×만 느림**(추정 4× 오류 — 이 규모는 compute가 d²-bound 아님 + m_depth4·caseA0.25 절감). **50ep ≈ 19h ≈ ~154 GPU·h**(추정 440 대폭 하향), 48h 캡 내 단일잡 충분. |
| 36186569 | AIP_long 2×4 H100 | 1-06:00:00 | **CoMP-MAE-B 본학습 (size-matched, 50ep)** — embed**768**/h12/**m_depth4**(비대칭↑)·no-Sobel·pair·part1·**mask_m0.6**·**caseA_prob0.25**·floor0.02·batch128(eff1024)·LR2.8e-4. SUFFIX=step1_comp_mae_b. **목적**: ViT-S size confound 해소 → VideoMAE/Parvo(둘 다 ViT-B)와 epoch-matched 비교 | ✅ COMPLETED 50ep, **18h59m** (8 GPU = **~152 GPU·h**). 최종 loss 0.0165, L_t/tk~0.006·L_pred~0.0024·L_mB~0.0034·L_mA→0. ckpt `latest.pt`(=ep50)·epoch0004~0048. **다음: attentive probing으로 S vs B size 확정**(B-P는 ep28 overfit이었으니 ep50 수렴본으로 재측정). |
| 36188199 | normal V100 1×1 | 00:20:00 | **CoMP-MAE-B ep8 중간 가시화** (`checkpoint_epoch0008.pt`, 학습 중 progress 점검). `visualize_comp_mae.py` B arch(embed768/h12/m_depth4/mask_m0.6) + DROID 행. OUT=`scratch/viz/comp_mae_b/recon_ep0008_droid.png` | ✅ COMPLETED ~1분(~0.02 GPU·h), 06-30 11:00. **붕괴 없음**(중간 ep): P-recon 형상 coherent(rec_t/pred_tk std≈0.12), ΔL_recon(B)가 target motion edge 추종(DROID x-domain 포함). 단 **미성숙**: M-recon(B) std 0.027~0.062 ≪ target 0.048~0.232(undershoots), Case-A static 0.026(ep50 S=0.0001 대비 calibration 미수렴). ep50 향해 sharpening 예상. |
| 36197884 | normal V100 1×1 | 00:20:00 | **CoMP-MAE-B ep50 최종 가시화** (`latest.pt`=ep50). 동일 B arch + DROID 행. OUT=`scratch/viz/comp_mae_b/recon_ep0050_droid.png` | ✅ COMPLETED. **수렴 완료**(ep8→16→28→50 궤적 마감): Case-A static **0.0002**(S ep50 0.0001급, →0 도달)·M-recon in-domain target의 ~85-92%(SEEN 0.068/0.080·UNSEEN 0.119/0.130)·DROID x-domain 67-75%(cross-domain 한계)·P rec_t std 0.17~0.22. 붕괴 無, S(384)와 동급 복원 품질(size 열화 없음). |
| 36188942 | normal V100 1×1 | 00:20:00 | **CoMP-MAE-B ep28 중간 가시화** (`checkpoint_epoch0028.pt`). 동일 B arch + DROID 행. OUT=`scratch/viz/comp_mae_b/recon_ep0028_droid.png` | ✅ COMPLETED ~1분. **순항 지속**: Case-A static **0.0016(ep16)→0.0005**(ep50 S=0.0001 향해 수렴) · M-recon(B) in-domain target의 ~90-95%(SEEN 0.075/0.079·0.059/0.065)·**DROID gap8 0.032/0.034=94%**(ep16 undershoot 해소). P rec_t std 0.11~0.23 성숙. 붕괴 無. |
| 36188300 | normal V100 1×1 | 00:20:00 | **CoMP-MAE-B ep16 중간 가시화** (`checkpoint_epoch0016.pt`, ep8 대비 sharpening 점검). 동일 B arch + DROID 행. OUT=`scratch/viz/comp_mae_b/recon_ep0016_droid.png` | ✅ COMPLETED ~1분, 06-30 ~11:30. **ep8 대비 뚜렷한 sharpening 확인**(중간 ep 미성숙 = 단순 학습부족 재확인). ① **Case-A static 0.026→0.0016**(16× 감소, ep50 S=0.0001 향해 수렴). ② M-recon(B)가 target 근접: SEEN 0.086/0.093·UNSEEN 0.119/0.133·0.135/0.153(ep8 undershoot ~40% → ~90%). ③ P rec_t std 0.11~0.226(ep50 S 0.11~0.23 범위 도달). DROID x-domain은 아직 undershoot 잔존(0.052/0.092). 붕괴 無, 순항. |

### 2026-06-30 CoMP-MAE-S OOD probing (DROID cross-domain, gap=15)

**목적**: in-domain 조합 sweep(위) → cross-domain 일반화. DROID 15Hz **gap=15(1초=EgoDex 학습 분포 일치, 변별 최대)**, max_ep200, 20ep. 비교: VideoMAE DROID gap=15 **−0.035**(전 gap 음수), 과거 v11 best +0.005. ⚠️ DROID 절대 R²~0.005 noise 수준([[feedback_droid_image_only_limitation]]).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36186541 | AIP 1×1 H100 | 03:00:00 | **DROID probe P(t) only** (`patch_mean_p_t`) | ✅ COMPLETED 1m11s. **R²=−0.0035** |
| 36186542 | AIP 1×1 H100 | 03:00:00 | **DROID probe P(t)⊕P(t+k)** | ✅ COMPLETED 1m11s. **R²=−0.0039** |
| 36186543 | AIP 1×1 H100 | 03:00:00 | **DROID probe M(t,t+k)** | ✅ COMPLETED 1m11s. **R²=+0.0099** (4개 중 유일 양수, VideoMAE −0.035 상회) |
| 36186544 | AIP 1×1 H100 | 03:00:00 | **DROID probe P(t)⊕M** | ✅ COMPLETED 1m34s. **R²=+0.0012**. 합 ~0.08 GPU·h. **종합: 4개 모두 ±0.01 noise 수준(DROID 한계)** — in-domain 순위(P_t⊕P_tk 우위)와 달리 OOD에선 M이 미세 우위지만 변별 불가. cross-domain은 LIBERO BC-T로 판정 권장. |

### 2026-06-22 no-M ablation (§11) — motion routing 기여 격리

**배경**: Parvo BC-T 0.785 ≈ v15-ptptk(현상유지). §11.4 "motion routing이 LIBERO control 표현에 load-bearing이냐" 판정 = **같은 코드에서 routing만 끈 인코더 학습 후 동일 P-only BC-T 비교**. 효율형 `--v15-no-motion` 플래그 구현(`_forward_pair`에서 M/JEPA 분기 skip + M stream·p_motion_decoder 동결 → dead branch ~절반 제거, teacher_p full forward 등 제거. DDP-safe smoke 통과: 192 trainable 전부 grad 수신). encoder A(Run B-2)와 **환경 완전 동일** + no_motion만 추가.

⚠️ **part1 단독 확정**: A scratch(35788399)·continuation(36045098) 로그 확인 = **part1만**(46234 vid) 학습. 기존 doc "part1-5"는 오류(Run A·Parvo main 포함 최근 Parvo 계열 전부 part1 개발 런). B도 part1로 맞춤 = valid control. **논문용 part1-5 full 학습(full Parvo + no-M)은 별도 후속 결정**(현재는 개발 단계 비교).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36126892 | AIP_long 2×4 H100 | 18:00:00 | **no-M scratch (20ep, part1)** — A scratch(35788399) env 완전 동일 + `V15_NO_MOTION=1`. ep20 후 continuation 예정 | ✅ COMPLETED 20ep, 5h27m (~43.7 GPU·h), 06-22 15:59. ckpt `two_stream_v15b/20260622_103242/checkpoint_epoch0020.pt` |
| 36128321 | AIP_long 2×4 H100 | 18:00:00 | **no-M continuation (+30ep, part1)** — Parvo runB2cont(36045098) 정확 미러 + `V15_NO_MOTION=1`. init_from no-M ep20, EPOCHS=30, LR=1e-4, masked_anchor+λ_m_jepa=0+gate0+warmup5, pair, no-sobel, `CHECKPOINT_SUFFIX=noM_cont`. → Parvo와 동일 누적 50ep 매칭. 완료 후 BC-T(libero_object) 제출 예정 | ✅ COMPLETED 30ep, 7h55m (~63.3 GPU·h), 06-23 01:22. ckpt `two_stream_v15b_noM_cont/20260622_172841/checkpoint_epoch0030.pt`. ep30 recon 건강(L_t/tk≈0.028), P CLS std_p=0.090(Parvo 0.008보다 덜 붕괴=순수 MAE 정상). → BC-T(libero_object) 제출 대기 |
| 36130509~511 | AIP 1×1 H100 ×3 | 2-00:00:00 | **no-M BC-T (libero_object × seed 0/1/2)** — Parvo BC-T(36053625~627) 정확 미러 + ckpt만 no-M ep30(`two_stream_v15b_noM_cont/.../epoch0030.pt`)으로 교체. ENCODER=parvo-ptptk(P_t⊕P_tk, strict=False), V3(use_joint+aug)·50ep, SUFFIX=noM. **목적**: §11 M 기여 격리 — no-M vs Parvo(object 0.885) epoch-matched 비교. Parvo 최고 suite만(연산 절감) | ✅ COMPLETED 06-24 (s0 1d10h12m / s1 1d09h50m / s2 1d10h05m, 각 1 GPU = **~102.1 GPU·h**). ep50 best.pt 3개: `libero_bct/parvo-ptptk_libero_object_seed{0,1,2}_20260623_084816_noM/best.pt`. ⚠️ **클러스터는 학습만 — rollout(SR) 미실행**(eval loss s0 −24.86까지). **SR은 로컬 rollout 후 산출** → v15b_status §11 미기입. |
| 36130526~529 | AIP 1×2 H100 ×4 | 00:30:00 | **신규 baseline sanity** (1ep, 64vid, 2-GPU=DDP unused-param 검출). 526=SiamMAE-base, 527=SiamMAE-small, 528=§9 pixel-pred base, 529=§9 pixel-pred small(ViT-S P=384/6) | ✅ COMPLETED 전부 통과(각 ~1m). **DDP-safe**(unused-param 0). params(trainable): SiamMAE 120M/56M, §9 158M/40M(base/small). §9 L_t/tk/pred 전부 계산·L_mj=0. ⚠️ §9 frozen 207M(teacher EMA+interpreter) 메모리 낭비 — 본학습 전 del 검토 **(✅ 2026-06-23 완료, commit 42db84c: teacher/interpreter_1/M-decoder del)** |
| 36137148 | AIP 1×1 H100 | 02:00:00 | **MCP-MAE-S sanity** (§9 pixel-pred, ViT-S 384/6·m_depth6, no-Sobel, pair, part1 MV200, 5ep, batch32, SUFFIX=sanity_mcp_s). STEP 1 본학습 전 검증 | ✅ COMPLETED 5m54s (~0.1 GPU·h), 06-23 19:03. **healthy**: L_t/L_tk/L_pred≈0.025 균형(λ=1 적정)·recon no-M(0.028)급. CLS collapse(cos_intra_p=1.0)=정상(cls_p 학습압력0→patch로 판단). **254.9 samp/s/GPU @batch32, COMPUTE-bound** → full part1 50ep ≈ **252 GPU·h**(3×predict 오버헤드, no-M 대비 2.3×). ⚠️ batch32=ViT-S GPU 저활용 → **batch↑(128+) 권장**(throughput·비용). launcher 4GPU·36h 부족(≈63h wall) → 8GPU/2노드 또는 batch↑ 필요 |
| 36138625/628 | mig-3g.40gb→AIP | 00:20:00 | **MCP-MAE-S recon 가시화** (sanity ep5) | ❌ 둘 다 CANCELLED(MIG·AIP 큐 혼잡) → **로그인 노드 CPU로 실행**(viz는 소규모). 결과: nomask는 평균색(OOD 아티팩트)이나 **masked 복원 std=0.156(vs target 0.20)=학습 정상**. PNG `paper_artifacts/mcp_mae_sanity_recon/` |
| 36138706→36138720 | normal V100 1×1 | 00:30:00 | **MCP-MAE-S viz v2 (V100)** — 8열(frame_t/t+k + recover_t·recover_t+k·predict_t+k 각 **mask/nomask**) × **seen(EgoDex part1)/unseen(DROID cross-domain)** 2샘플씩. 706=part4(취소)→720=DROID(잡이라 95k 스캔 감당). `sanity_ep5_droid.png` | 🔵 RUNNING(720) |
| 36138668 | AIP_long 2×4 H100 | 1-12:00:00 | **MCP-MAE-S 풀 학습 (STEP 1, ours/gate)** — §9 pixel-pred·ViT-S(384/6·m6)·no-Sobel·pair·**part1·50ep**. batch **64**/GPU(eff 512; sanity서 batch32 GPU 저활용 관찰→2×)·LR **4e-4**(linear 2×). SUFFIX=step1_mcp_mae_s. 8GPU로 ~16h 예상. gate=첫 run health(collapse 없이 patch+CLS R²)+slope vs VideoMAE(−0.083) | ❌ CANCELLED 3m27s (~0.46 GPU·h), 06-26 17:13. 시작 직후 사용자 요청으로 취소(재제출 대기) |
| 36177294/295 | AIP 1×1 H100 ×2 | 00:20:00 | **CoMP-MAE-S batch sweep** (본학습 GPU 활용 최적 batch 결정). 1ep·MV200·part1·floor0.02, 294=batch128·295=batch256 | ✅ COMPLETED ~1m each (~0.04 GPU·h). throughput: **batch32=249 → 128=578 → 256=628 samp/s/GPU**(둘 다 OOM 없음). 128→256은 +9%뿐(GPU 포화)·eff 2배 → **batch128 선택**(포화+eff1024 수렴 안전). LR sqrt→2.8e-4 |
| 36177296 | AIP_long 2×4 H100 | 1-12:00:00 | **CoMP-MAE-S 본학습 (STEP 1, ours/gate)** — v16 대칭 cross-recon·ViT-S(384/6·m6)·no-Sobel·pair·**part1 full·50ep**. **batch128/GPU(eff 1024)·LR 2.8e-4**(sweep 최적). floor**0.02**(|ΔL| 가중 유효화)·caseA_prob1.0·λ_M1.0·mask_m0.5. SUFFIX=step1_comp_mae_s. 추정 ~111 GPU·h(8GPU ~15-20h wall). gate=health(collapse 없이 patch+CLS R²)+OOD slope vs VideoMAE(−0.083). 모니터: L_t/tk/pred + L_mA(정지)/L_mB(동적) | ✅ COMPLETED 50ep, 13h42m (8 GPU = **~109.7 GPU·h**), 06-29 23:58. **patch healthy**: L_t/L_tk 0.048→**0.0048**(10× 단조감소)·L_pred 0.0023·**L_mB 0.0024(동적 active)·L_mA→0(정지 calibration 정상)**. throughput 4694 samp/s(8GPU, batch128 sweep 일치). CLS는 collapse(std_p 0.076→0.013, cos_intra_p→1.0, cos(pred,tgt)=1.0) = **cls_p 학습압력0 → 비판단**([[feedback_no_cls_collapse_judgement]] 메모리·CLAUDE.md). ckpt `two_stream_v15b_step1_comp_mae_s/20260629_101634/{best_model,latest,epoch0004~0048}.pt`. ⚠️ **gate 미완**: patch health는 통과했으나 probing R²(patch)+OOD slope vs VideoMAE 미측정 → 다음 단계. |
| 36186233 | normal V100 1×1 | 00:20:00 | **CoMP-MAE-S ep50 가시화** (step1 본학습 latest.pt). `visualize_comp_mae.py`: P-recon(rec_t/rec_t+k/pred_t+k masked) + M-recon(ΔL_target/recon_B/static_A) × seen(part1)/unseen(part4)/DROID x-domain. ⚠️ 로그인 노드 CPU 先시도 30분 미완(forward 과다) → V100 전환(선례 viz=normal 1~2분). OUT=`scratch/viz/comp_mae_step1_ep50/recon_ep50.png` | ✅ COMPLETED 1m32s (~0.03 GPU·h), 06-30 01:08. **§6 검증 충족**: M-recon(B) std≈target(SEEN 0.083/0.092·0.074/0.086, UNSEEN 0.063~0.095, **DROID x-domain 0.040/0.043**=cross-domain motion 복원)·**Case A static_t/tk=0.0001~0.0002≈0**(정지 calibration 도메인 불변). P-recon coherent(rec_t/pred_tk std≈0.11~0.23, motion routing 무손실). PNG 6행(seen2/part4·2/DROID2)×9열. |
| 36177262 | AIP 1×1 H100 | 02:00:00 | **CoMP-MAE-S sanity** (v16 대칭 cross-recon, ours 축 = MCP-MAE 대체). ViT-S 384/6·m6, no-Sobel, pair, part1 MV200, 5ep, batch32, SUFFIX=sanity_comp_s. 신규 M-recon 분기 첫 검증 + **각 loss 분리 모니터링**(L_t/L_tk/L_pred + L_mA(정지)/L_mB(동적)) → λ·caseA 균형 결정. 기본값 caseA_prob=1.0·λ_M=1.0·mask_m=0.5·floor=0.1 | ✅ COMPLETED 6m32s (~0.11 GPU·h), 06-29. **healthy**: ep5 L_t/tk/pred≈0.025(MCP-MAE 동급)·**L_mA→0(정지 calibration 정상)**·L_mB≈0.020. collapse 없음. **249 samp/s/GPU**(MCP-MAE 255와 동급 — M-recon 오버헤드 batch32 저활용분 흡수). ⚠️ 본학습 전 튜닝: **floor=0.1 과대**(측정상 patch mean\|ΔL\| median 0.012, 90%<0.1 → floor가 90% patch 지배해 \|ΔL\| 가중 무의미) → **floor↓ 0.01~0.02 권장**. caseA 빠르게 0수렴→caseA_prob↓ 여지 |

### 2026-06-18 Parvo LIBERO BC-T (현재 모델 control 평가)

**배경**: EgoDex 선형 probe(변화 인지)에선 VideoMAE +0.47 > Parvo +0.29지만, **control(LIBERO BC-T)에서 two-stream이 VideoMAE 압도**(legacy v15-ptptk 0.63/0.86/0.84 vs VideoMAE 0.22/0.24/0.42) = readout↔control dissociation. → 현재 Parvo(Run B-2 cont ep30)로 BC-T 직접 측정. **CLS std/cos로 붕괴 판단 안 함**(cls_p 학습압력 0, patch-level healthy = 유효 지표).

**신규 코드**: Parvo 전용 BC-T 어댑터 [src/encoders/adapters/parvo_pt_ptk.py](../src/encoders/adapters/parvo_pt_ptk.py) (`parvo-ptptk`). 기존 v15-ptptk 어댑터는 v11(Sobel 5ch) instantiate라 Parvo(no-Sobel 3ch) 부적합 → `TwoStreamV15Model(use_sobel=False, pair_mode=True)` + `_encode_p_unmasked`. base.py dispatch + finetune choices 등록.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 36053580/603/621 | mig-1g.10gb | 00:10:00 | **어댑터 parity sanity** (3차 시도: /tmp→GPFS, PYTHONPATH fix) | ✅ 36053621 COMPLETED 22s. **PARITY OK**: compute_p_channel [0,1] RGB 3ch passthrough(no-Sobel, 학습 입력 일치), forward (B,T,1536) 정상 |
| 36053622~630 | AIP 1×1 H100 ×9 | 2-00:00:00 | **Parvo BC-T 매트릭스** (parvo-ptptk × {spatial,object,goal} × seed{0,1,2}, ckpt=parvo_runB2cont ep30, V3 cfg=use_joint+aug, 50ep). vs baseline siglip .80/.91/.86 / VideoMAE .22/.24/.42 | 🔵 RUNNING. 622-624 spatial, 625-627 object, 628-630 goal (seed 0/1/2) |
| 36055271 | normal(V100) | 00:20:00 | **VideoMAE 도메인 의존성 viz** (신규 [visualize_videomae_recon.py](../scripts/eval/visualize_videomae_recon.py)): SEEN(EgoDex) vs UNSEEN(DROID) 2-frame 복원. masked recon(학습 mask 0.5) + full recon, GT 통계 de-normalize(normalize_target=True). epoch_030_pair 구도 | ✅ COMPLETED 1m28s. `videomae_recon_seen_vs_unseen_ep49.png`. (full recon은 디코더 OOD=mask-token만 학습 → 깨짐 정상) |
| 36115626 | normal(V100) | 00:20:00 | **Parvo viz에 self-pair 라우팅 열 추가** (runB2cont ep30, no-sobel+masked-anchor). `Motion x→x (self-pair, M(x,x)≈0)` = 단일프레임 inference 모드. ⚠️ M엔 OOD(학습은 실제 motion). "정지 관찰을 라우팅이 어떻게 변환하나" 진단 | ✅ COMPLETED 1m30s. `epoch_030_pair.png` 갱신(9열, 우측 끝 self-pair). 전체 키 매칭 |

### 2026-06-16 Run B-2 continuation — baseline 성숙 (init_from ep20 +30ep)

**배경**: B-2 ep20 probing P R²=0.30/M 0.28(양수, patch healthy) → 가설 A("masked MAE concat baseline 쓸만") 지지. 더 학습 시 R² 오르는지 검증. **resume_from은 ckpt scheduler(T_max=15 이미 끝=LR≈0) 복원해 ep21+ 학습 안 됨** → `init_from`(가중치만+fresh LR)로 우회.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| ~~35956105~~ | AIP_long (요청 gtx1080ti×8) | 18:00:00 | **B-2 continuation** 1차 제출 | ❌ CANCELLED. **GRES 오지정** — AIP_long엔 H100만 있는데 `gres/gpu:gtx1080ti=8` 요청(클러스터엔 jepyc 파티션 2장뿐) → 영원히 매칭 불가(Reason=None). 36045098로 재제출 |
| 36045098 | AIP_long 2×4 H100 | 18:00:00 | **B-2 continuation 재제출** (init_from ep20=`parvo_runB2/20260615_212918/checkpoint_epoch0020.pt`, EPOCHS=30, LR=1e-4 gentle, masked_anchor+L_m_jepa=0 동일, gate=0+warmup5, pair-mode, no-sobel, SUFFIX=runB2cont) | ✅ COMPLETED 11h12m (**~89.6 GPU·h** = 8 GPU × 11.2h), 06-18 07:25 종료. **P 붕괴 지속**: ep30 std_p≈0.008, cos_intra_p→1.000, cos(pred,tgt)→1.000 (M·DINO는 std≈0.19 정상). anti-collapse 0이라 예상 범위 — continuation이 ep20 붕괴 basin 못 벗어남(CLS 레벨; patch는 별개, probing으로 확정). 누적 50ep(20+30, 단 fresh LR 2구간) |
| 36052423 | mig-1g.10gb | 00:20:00 | **ep30(누적 50ep) viz** (dependency=afterok:36045098, no-sobel + masked-anchor, OUT_DIR=parvo_runB2cont_recon_samples). 최종 모델 reconstruction 가시화 | 🔵 RUNNING (학습 완주 즉시 자동 실행됨, olaf-g009) |
| ~~36052433~~ | AIP 1×1 H100 | 06:00:00 | ~~ep30 EgoDex probing (part4 full)~~ | ❌ CANCELLED (06-18). **split parity 오류 발견** — baseline(v15 +0.39, VideoMAE, v11 등) 전부 `test` split(3243 vid, 180921/40914 샘플)에서 측정됐는데 이 잡은 `part4`(44129 vid, **3.34M/827K 샘플** ~18배)로 제출됨. `test`≠`part4`(별도 공식 split). 라인 "full part4라 직접 비교 가능"은 **오류** → 36052612로 재제출 |
| 36052612 | AIP 1×1 H100 | 03:00:00 | **ep30 EgoDex probing 재제출** (SPLIT=`test` = baseline 정규 프로토콜 정확 일치: 180921/40914, gap=10, 20ep, batch 256, p_t_p_tk, target_mode=same) | ✅ COMPLETED 15m24s (~0.26 GPU·h). **R²=+0.2884** (best-ep). **input-only baseline VideoMAE +0.4705에 못 미침** — Run B-2 붕괴와 일관(ep20 MIG +0.30 → continuation 미개선). scaffold 미지지, "Parvo(붕괴본) < multi-frame MAE concat baseline" |
| 36052991 | AIP 1×1 H100 | 03:00:00 | **ep30 EgoDex probing — P_t⊕M mode** (신규 cls_mode `patch_mean_concat_p_t_m` = P(frame_t) appearance ⊕ M(t,tk) motion, 1536-d. p_t_p_tk가 우회한 **M stream 직접 평가**. test split 동일 프로토콜) | ✅ COMPLETED 15m9s (~0.25 GPU·h). **R²=+0.1051** (best-ep). **동일 full-test에서 P_t⊕P_tk(+0.2884)보다 낮음** → 2번째 component로 M(motion 인코딩)이 P(tk)(2번째 appearance)보다 action 정보 적음. M stream이 raw 2-frame appearance보다 약함(붕괴본 한정). MIG M-only +0.28은 small-sample(MV300) 낙관 의심 |
| 35956537/540/541 | mig-1g.10gb ×3 | 00:20:00 | **B-2 viz 재생성** (ep2/11/20, `--masked-anchor`: decode_first 일치 + col5에 "masked t→라우팅→t+k 예측" 컬럼 신설) | ⏳ RUNNING |
| 35956542 | mig-1g.10gb | 02:00:00 | **routed_tk probe** (ep20 part4 gap10 MV300). frame_t→라우팅→추론 t+k 임베딩 patch_mean(mean only). vs P_t⊕P_tk(0.30) — 라우팅이 action 정보 담나 | ⏳ RUNNING |

### 2026-06-15 Run B-2 — masked anchor (마스킹만으로 붕괴 해결 검증)

**배경**: Run A(full anchor + variance reg λ=1.0) 붕괴(ep2 cos_intra_p→1.0). penalty가 강한 attractor에 짐 → **task-structural 해법 직행**. 가설(사용자) = anti-collapse 알고리즘 *없이* masking만으로 상수 read-off를 약화시킬 수 있나. 설계 = [v15b_retraining_status.md](v15b_retraining_status.md) §8.

**설계 (커밋 예정)**: V-JEPA P를 MAE 포맷으로 통일 — ① anchor = student VISIBLE frame_t(MAE p_t_visible 재사용) + mask token 주입 → ② **interp(self-attn=완성)→routing(모션)** 순서(decode_first) → ③ **masked 위치에서만** teacher frame_tk 예측 loss. ④ M은 conditioning oracle이라 full routing 유지하되 **L_m_jepa 폐기**(λ_m_jepa=0, M 일관성). anti-collapse 알고리즘(variance reg/target_ln) **0**. 코드: `_vjepa_p_masked`, `RoutingInterpreterStep(decode_first)`, `--v15-masked-anchor`. CPU smoke 통과.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 35788399 | AIP_long 2×4 H100 | 18:00:00 | **Run B-2 본학습 (20ep)** (parvo pair scratch, masked_anchor + L_m_jepa=0, reg 없음, gate=0+warmup5, batch 64, **part1**(로그 확인, 기존 "part1-5"는 오류), SUFFIX=runB2) | ❌ COMPLETED 20ep 7h29m (**~60 GPU·h**) but **붕괴 — 마스킹만으론 불충분**. 궤적: **ep1-2 Run A보다 건강**(ep2 std_p=0.261/cos_intra_p=0.877, Run A는 ep2 0.039/0.999) → ep3 붕괴 → **ep4-7 부분 회복**(std_p 0.05-0.075, 진동) → ep12+ 완전 붕괴(std_p 0.006, cos_intra_p=1.0, cos(pred,tgt)=0.999). **마스킹이 basin을 *완화·지연*했으나 상수 attractor가 결국 승**(예측대로 "minimum 미제거"). M(std_m 0.18)·DDP(λ_mj=0)는 정상. **사고: ep4 abort 미설정**(21:28 야간 시작, 무감시 완주) → sbatch는 Monitor/wakeup 능동 폴링 필요. 다음 = B-1(masked + *타게팅 수정*된 reg) |

| 35926031/032 | mig-1g.10gb ×2 | — | Run B-2 probing 1차 | ❌ CANCELLED. parvo probe 경로 작동 확인(embed_dim 1536, 가중치 로드 OK) but **max_videos 미설정 → part4 전체 4.2M 샘플 폭증**(MIG 2h 내 불가). probe sbatch에 MAX_VIDEOS 인자 추가 후 재제출 |
| 35948313/314 | mig-1g.10gb ×2 | 02:00:00 | **Run B-2 probing 재제출** (MAX_VIDEOS=300, ep20 part4 gap10). 313=P, 314=M | ✅ COMPLETED 2m9s/1m28s. **P R²=0.30 / M R²=0.28 (둘 다 양수)** → **patch 표현 healthy**(CLS만 붕괴, scaffold trivial). unmatched 맥락: v11 +0.29 / v15 +0.39 / VideoMAE +0.47 → v11급. 가설 A(masked MAE concat baseline) 지지 → continuation(35956105) |
| 35924392/554/555 | normal(V100) 1×1 ×3 | 00:20:00 | **Run B-2 가시화 3시점** (collapse 진행 시각화, NO_SOBEL=1, OUT_DIR=parvo_runB2_recon_samples). 392=ep20(붕괴 std_p 0.006), 554=ep2(건강 std_p 0.26=peak, best_model.pt은 eval loss 함정이라 제외), 555=ep11(중간) | ⏳ 제출 (전부 PENDING, V100 자원 대기) |

### 2026-06-15 Run A — target 정규화 anti-collapse (붕괴 정공법 전환)

**배경**: SSIM/LR/warmup 5연패(35757465·35760276·35760399·35760680) 종결. 붕괴 근인 재진단 = V-JEPA P **자기참조 constant collapse**(target=EMA student 거울 → student 저분산화하면 target도 따라 무너져 loss→0). recon 노브는 증상만 건드림. → **target 정규화**(① target LayerNorm ② VICReg variance reg)로 전환. masked anchor(scaffold용)는 별개 영역이라 **Run B로 분리**(단일변수 격리). 상세 = [v15b_retraining_status.md](v15b_retraining_status.md) §8.

**코드**: `lambda_var`(VICReg, P enc 출력 per-dim std<1 hinge) + `target_ln`(I-JEPA식 target LayerNorm) 신규 플래그 (기본 off=기존 동작). [two_stream_v15.py](../src/models/two_stream_v15.py) `_variance_loss`/`_vjepa_p_one_segment`/`_forward_pair`, [pretrain.py](../scripts/pretrain.py) `--v15-lambda-var`/`--v15-target-ln`, sanity sbatch env wiring. CPU 소형 smoke 통과(forward/backward·loss finite·variance grad→P enc norm 5.45).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 35763563 | AIP 1×1 H100 | 02:00:00 | **Run A sanity** (parvo pair, gate=0, V15_LAMBDA_VAR=1.0 + target_ln, 50vid×3ep, SUFFIX=runA). 체크: DDP/GPU 무크래시·NaN 없음·loss 스케일·std 회복 | ✅ COMPLETED 3m13s (~0.05 GPU·h). **붕괴 궤적 역전 확인**: std_p 0.58→**1.0**(옛 붕괴는 →0, variance reg가 target=1로 끌어올림), cos_intra_p 0.60→**0.165**(P 다양화), cos(pred,tgt) 0.57~0.84(0.99 미saturate), NaN 없음. ⚠️ std_m 0.05(M엔 reg 없음, 옛 transient 패턴). 3ep라 증명 아님 but 궤적 명백 역전 → 통과 |
| 35764680 | AIP_long 2×4 H100 | 18:00:00 | **Run A 본학습 (cap 20ep)** (parvo pair scratch, V15_LAMBDA_VAR=1.0+target_ln, gate=0+warmup5, batch 64, lr 2e-4, **part1**(로그 확인, 기존 "part1-5"는 오류), SUFFIX=runA) | ❌ CANCELLED 2h19m (~18.6 GPU·h, ep5). **붕괴 재현 — variance reg(λ=1.0) 실패**: ep2부터 cos_intra_p→1.0, std_p→0.02, cos(pred,tgt)→0.995. **sanity(35763563)의 std_p 1.0은 오판** — 18 step뿐이라 붕괴 발현 전. 본학습은 ep1에 9030 step → 강한 collapse attractor가 λ_var=1.0 압도. 진단: λ_var 과소 or directional collapse(cos_intra→1, magnitude varies라 per-dim variance reg 미발화) → λ_var↑(VICReg=25) 또는 normalize-then-var 타게팅 수정, 혹은 Run B(task-structural)로 직행 |

### 2026-06-12 Parvo 2-frame pair 재설계 (compose 제거 + ep8 init)

**배경**: 3-frame Parvo(35560151) ep12+ V-JEPA P trivial collapse (cos(pred,tgt)→1.0, M 기여=0) → 19h45m(158 GPU·h)에 중단. 진단: collapse 근인 = V-JEPA P 자체 trivial(정지영역 지배), compose와 독립. 사용자 결정: **compose(미입증) 배제 + 2-frame pair**로 motion routing만 격리 검증. ep8(gate 구간 pure-MAE, collapse 전 최신 ckpt)에서 가중치만 init.

**코드 (커밋 7b47a7f)**: `pair_mode`/`use_compose` 플래그 + `_forward_pair`(P MAE×2 + V-JEPA P×1 + V-JEPA M×1, L_compose 제거, composition_head 미생성). `--init-from`(strict=False 가중치만). training loop pair unpacking/forward/eval. 독립 크롭 유지(사용자 의도=global-shift 불변 correspondence 학습).

**sanity (35755046)**: ep8 init 정상(L_t 0.0015), L_compose=0, ~37% 빠름(51s vs 81s/50vid). cos(pred,tgt) ep3 0.94 (3-frame 0.999 대비 미붕괴 — 단 3ep라 비결정적).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 35560151 | AIP_long 2×4 H100 | — | 3-frame Parvo 본학습 | ❌ CANCELLED 19h45m (158 GPU·h). ep12+ V-JEPA collapse |
| 35755051 | AIP_long 2×4 H100 | 2-12:00:00 | **2-frame pair 본학습** (compose 제거, ep8 init, batch 64, gate=0 warmup 5ep, 40ep) | ❌ FAILED 4h20m (35 GPU·h). ep10에서 NCCL/IB 네트워크 장애(olaf-g001↔g002, vendor err 249)로 죽음 — 코드 버그 아님. ckpt latest.pt/ep9 보존. **지표 판단 주의**(사용자 지적): cls_p에는 학습 압력 없음 → cos_intra_p/std_p(CLS)로 성패 판단 무효. 유효 지표 = P 복구 L_t/L_tk(patch MAE, ep10 ~0.003) + V-JEPA P cos(pred,tgt)=0.993·L_pred 0.005. cos(pred,tgt)>0.99는 V-JEPA P trivial 의심 신호이나 target informativeness 미확인 → **가시화로 확정 필요**(35757146) |
| 35757146 | AIP 1×1 H100 | 00:20:00 | **parvo_pair 복구+라우팅 가시화** (latest.pt=ep10, NO_SOBEL=1). P MAE nomask 복구 + V-JEPA P motion routing 픽셀화 | ✅ COMPLETED 1m43s (0.03 GPU·h). 산출물 `paper_artifacts/parvo_pair_recon_samples/epoch_010_nomask.png`. **판독**: ep8 init 대비 ep10이 형상/고주파 정보 더 반영(사용자 확인) — collapse 아님. warmup(λ_pred·λ_m_jepa 0.01→1.0, 5ep)으로 loss 복잡화 = 학습 진행. cos(pred,tgt) 단독으론 trivial 판정 불가(target informativeness·routing-off 대조 필요). 주의: viz가 모델을 pair_mode 없이 생성→has_compose=True(ckpt에 ep8 stale composition_head 잔존, pair loss 미사용), col10 무시 |
| 35757158 | AIP_long 2×4 H100 | 2-00:00:00 | **parvo_pair 본학습 resume** (35755051 NCCL 장애 이어받기, ep11~40). 새 run_dir `parvo_pair/20260613_072456` | ❌ CANCELLED 5h26m (~43 GPU·h, ep23까지). resume 정상. **중지 사유**: ep23 가시화(35757428) 결과 P 복구가 ep10 대비 균일 갈색으로 흐려짐(고주파/형상 손실). 원인 진단 = **v15 복구 loss가 MSE-only** → MSE는 평균색만 맞춰도 낮아 형상 collapse에 둔감(L_t 0.003 유지하나 실제 형상 붕괴). 과거 two-stream(v4~v10)엔 있던 `mse+0.1·ssim`의 **SSIM term이 v15 `_mae_one_frame`에서 누락**됨. → SSIM 보강 후 재학습 결정 |
| 35757428 | AIP 1×1 H100 | 00:20:00 | **parvo_pair ep23 가시화** (resume run latest.pt, NO_SOBEL=1) | ✅ COMPLETED (0.03 GPU·h). 산출물 `paper_artifacts/parvo_pair_recon_samples/epoch_023_nomask.png`. ep10 대비 복구 균일 갈색으로 흐려짐(형상 손실) → MSE-only 복구 loss 진단 근거 |
| 35757463 | AIP 1×1 H100 | 02:00:00 | **SSIM 보강 sanity** (scratch, MODEL=parvo PAIR_MODE no-sobel, lambda_ssim=0.1, gate=0 V-JEPA 활성, 50vid×3ep). 체크: L_t(MSE+SSIM) 정상·BF16 NaN 없음·loss 스케일 | ✅ COMPLETED. **NaN 없음**, L_t ep1 0.122→ep3 0.048 단조감소(MSE-only ~0.0015 대비 상승 = SSIM 0.1 가중 작동 확인). scratch forward 정상 |
| 35757465 | AIP_long 2×4 H100 | 2-00:00:00 | **SSIM 보강 parvo_pair 본학습** (scratch, lambda_ssim=0.1, gate=5+warmup=10). ckpt `parvo_pair_ssim/` | ❌ CANCELLED 5h26m (~44 GPU·h, ep11+). **복구 퇴화 재발**: L_t ep3 0.034(복구됨)→ep5 0.053 역행→평탄. 가시화(`parvo_pair_ssim_recon_samples/epoch_{003,011}_pair.png`) ep3 장면 복원 vs ep11 균일 갈색. **진단(diagnose_ssim_scale.py)**: L_t=MSE+0.1·SSIM에서 **SSIM term이 MSE 압도**(ep3 3.4×). 퇴화=MSE 0.0066→0.0228 폭증인데 SSIM 거의 불변 → SSIM이 MSE 픽셀압력 가려 균일화 방어 실패. **lambda_ssim 0.1 과도가 원인**(사용자 가설=loss 스케일 적중). v15(MSE-only) 뭉갬 적던 것과 일관 |
| 35760276 | AIP_long 2×4 H100 | 2-00:00:00 | **SSIM 재보강 본학습** (scratch, lambda_ssim=0.02, gate5+warmup10, LR 2e-4). ckpt `parvo_pair_ssim002/` | ❌ CANCELLED 4h18m (~34 GPU·h, ep10+). **lambda_ssim 효과 확인 but 퇴화 별개**: 가시화(`parvo_pair_ssim002_recon_samples/epoch_{003,009}_pair.png`) **ep3 GT급 선명 복구**(0.1 run 흐릿 대비 개선=MSE 주도 효과 입증) vs **ep9 균일 갈색 재퇴화**. L_t ep3 0.0115→ep5 0.0155 역행 패턴 동일. → SSIM 스케일은 복구 품질엔 기여, **퇴화 원인은 LR/scratch 초기 불안정**(ep4 LR peak 도달 타이밍, 두 run 공통)으로 분리 확정 |
| 35760399 | AIP_long 2×4 H100 | 2-00:00:00 | **LR 인하 본학습** (scratch, LR 2e-4→1e-4, warmup 4ep, lambda_ssim=0.02·gate5). ckpt `parvo_pair_lr1e4/` | ❌ CANCELLED 2h15m (~18 GPU·h, ep5+). **LR peak 주범 아님 확정**: ep3 L_t 0.0081(역대 최저, 가시화 GT급 선명) → ep4 0.0195 역행. peak 절반으로 낮췄는데 ep4 역행 **오히려 더 큼**(2.4× vs 2e-4의 1.25×). 두 run 모두 ep4(LR warmup 종료)에 역행 → 원인=peak 크기 아닌 **warmup 종료 시 급가속 충격** 가설. 가시화 `parvo_pair_lr1e4_recon_samples/epoch_{003,004}_pair.png` |
| 35760680 | AIP_long 2×4 H100 | 2-00:00:00 | **🔵 LR warmup 연장 본학습** (scratch, **LR warmup 4→10ep**(ep10까지 천천히 증가, 급가속 충격 완화), LR peak 1e-4·lambda_ssim 0.02·gate5 동일=변수 격리). 코드: `--lr-warmup-epochs` 인자 신설([pretrain.py](../src/training/pretrain.py#L1186)). ckpt `parvo_pair_wu10/` | ❌ CANCELLED 06-15 (~20h13m, ~161 GPU·h, ep35+). warmup 연장도 collapse 미방지(35763305 viz 확정). **SSIM/LR/warmup 5연패 종결** → 진단 전환: 붕괴 근인 = V-JEPA P 자기참조(teacher=EMA student) constant collapse. recon 노브가 아니라 **target 정규화(variance reg + target LayerNorm)**가 정공법 → Run A로 전환 |
| 35762739 | AIP 1×1 H100 | 00:20:00 | parvo_pair_wu10 가시화 (AIP 풀 H100) | ❌ CANCELLED (PENDING-Resources). 가시화=추론이라 풀 H100 불필요 → 최소사양으로 재제출 |
| 35762741 | mig-1g.10gb 1×1 | 00:20:00 | parvo_pair_wu10 가시화 (MIG 시도) | ❌ CANCELLED. MIG-1g 슬라이스 28개 전부 점유 → 예상 시작 **~2일 뒤**. V100으로 전환 |
| 35763304 | normal(V100) 1×1 | 00:20:00 | parvo_pair_wu10 가시화 (V100, sbatch module load) | ❌ FAILED 1s. **V100 노드엔 `module load miniforge3` 모듈 없음** → conda env GPFS python 직접 호출로 회피 |
| 35763305 | normal(V100) 1×1 | 00:20:00 | **parvo_pair_wu10 본학습 가시화** (latest.pt=ep35, NO_SOBEL=1, pair_mode, env python 직접호출 --wrap). 핵심 판독=warmup 연장(4→10ep)이 collapse 막는지 | ✅ COMPLETED 1m37s (~0.03 GPU·h, V100). bf16 V100 정상. **판독 = collapse 재현**: nomask 복구(col5-6)·motion routing(col7) **전부 균일 남보라**(완전 붕괴, V-JEPA P trivial=M기여0). 75%-masked 복구만 보이는 패치 부분복원. ep3 GT급→ep35 균일 = **warmup 연장도 collapse 미방지**. 산출물 `paper_artifacts/parvo_pair_wu10_recon_samples/epoch_035_pair.png`. **이후 viz/추론 = V100(normal) + env python 직접호출이 기본**(viz_v15.sbatch 변경, 단가 최저+최다가용) |

**코드 변경 (커밋)**: ① cleanup(b6d912e): 루트 tar 69GB + deprecated v12-14 스크립트 12개 삭제. ② rename(9ce778d): `MODEL=parvo`→내부 v15b 정규화 + ckpt `parvo/` (최소 rename, 코드 식별자 별도). ③ no-Sobel(9ce778d): `use_sobel` 플래그 — Paper 2(Parvo)는 P=RGB(3ch)/M=ΔL(1ch), Sobel은 Paper 1 주제라 격리. M depth 6 유지(1ch≠작은모델). ④ 진단계측(cd23ee8): `PRETRAIN_DIAG=1`로 첫 batch 입력통계+data/compute 병목분리, NaN guard 상시.

검증: CPU forward 양 모드 통과(sobel True 5/3ch, False 3/1ch).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 35550604 | AIP 1×1 H100 | 02:00:00 | **Parvo no-Sobel 진단 sanity** (gate=0, 50vid×3ep, PRETRAIN_DIAG=1) | ✅ COMPLETED 5m15s (0.09 GPU·h). **입력 parity OK**(P=RGB 3ch [0,1], M=ΔL 1ch [-0.7,0.7]). loss 스케일 Sobel판과 동등(L_t 0.047→0.019). **병목 = COMPUTE-bound 99%, data-load ≤1%** (3-frame 추출 병목 아님 확정). NaN 없음 |
| 35560151 | AIP_long 2×4 H100 | 5-00:00:00 | **Parvo 본학습** (MODEL=parvo = v15b+no-Sobel, gate=10, EMA 0.996, 50ep × **part1**(로그 확인 35560151, 기존 "part1-5"는 오류), lr 2e-4). Paper 2 scaffold 검증. ckpt → checkpoints/parvo/ | PENDING. abort: ep12-18 trivial collapse(cos>0.99&L_pred<0.01)/발산 |

### 2026-06-10 v15b student-anchor 재학습 (main 브랜치, catalyst 최종 검증)

**배경**: 논문 v15(teacher-anchor)는 V-JEPA P anchor=`teacher_p(frame_t).detach()`라 P encoder가 V-JEPA gradient를 못 받음 → **M stream이 P 학습에 영향 0**. `0fb74c8`에서 anchor를 student P encoder로 변경(표준 V-JEPA 복원) → P·M 모두 motion routing gradient 수신. `b41b177` v15b = 동일 아키텍처 + collapse 방지 레시피(① recon-first hard-gate ② EMA 0.996 ⑤ lr scaling). 이번 재학습으로 M→P catalyst 가설 최종 검증.

**코드 변경 (2026-06-10)**:
- `scripts/cluster/pretrain.sbatch`: v15 분기가 `two-stream-v15b`도 매칭. `V15_GATE_EPOCHS`(default 0) + 모델별 EMA init default(v15b=0.996) 노출. CKPT_DIR `${MODEL//-/_}`로 v15/v15b 분리.
- `scripts/cluster/sanity_v15.sbatch`: `MODEL` override + `V15_GATE_EPOCHS` + 모델별 EMA/CKPT 분리. (v15 기존 동작 불변.)

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 35478663 | AIP 1×1 H100 | 02:00:00 | v15b sanity (student-anchor, gate=0, 50vid × 5ep, batch=8, nw=4). loss 규모·per-ep 시간·collapse 진단 → 본학습 파라미터 조정용 | ✅ COMPLETED 9m11s (0.15 GPU·h). ~93s/ep, 53.7 samp/s. **구조 안정**(NaN/발산 없음), **P MAE 건강**(L_t 0.049→0.0186, std_p 0.06→0.45, cos_intra_p 0.996→0.66). ⚠️ **L_pred trivial collapse**(0.044→0.0014@ep2, cos(pred,tgt) 0.955→0.998) — catalyst 채널 신호 ~0. ⚠️ std_m ep2-3 near-collapse(0.010)→ep5 0.118 회복. L_compose ~0.42 stuck(total의 87%). **단, gate=0이라 V-JEPA가 미성숙 P에서 켜진 preview** — gate=10 본학습과 timing 다름 |

성공 기준: ep2+에서 L_pred/L_m_jepa/L_compose nonzero·하강, total loss 발산/NaN 없음, cls_p·cls_m std uniform collapse 없음. **판정**: 구조/P MAE는 통과, 그러나 catalyst 핵심인 L_pred가 trivial → 본학습 직행 전 추가 진단/파라미터 검토 필요 (save-interval 999라 ckpt 미저장 → diagnose 불가).

| 35481545 | AIP 1×1 H100 | 02:00:00 | v15b sanity #2 진단 (gate=3 본학습 timing 모사, 200vid × 8ep, batch=8, nw=4, SAVE_INTERVAL=8 ckpt 저장). L_pred trivial이 P 미성숙 탓인지 과제 자체 trivial인지 분리 + diagnose_vjepa_p_trivial(M=0 vs M-on ablation) 용 | PENDING |

**코드 변경 (sanity #2)**: `sanity_v15.sbatch` `--save-interval` env 노출(`SAVE_INTERVAL`, default 999).

**sanity #2 결과 (35481545 COMPLETED 50m38s, 0.84 GPU·h)**: gate=3가 trivial collapse 방어 성공. gate 중(λ_pred=0) baseline cos(pred,tgt)≈0.77 = **과제 intrinsic trivial 아님** (sanity #1 0.998 collapse는 미성숙 P에서 V-JEPA 조기 점화 탓). gate 후 L_pred ~0.08 / cos ~0.94 plateau (sanity #1 0.002/0.998과 질적으로 다름). P 최종 건강(std_p 0.53, cos_intra_p 0.52). L_compose 0.43→0.32 학습됨. ⚠️ gate가 L_pred·L_mj·L_compose 셋 다 막아 M이 gate 동안 gradient 0(std_m flat 0.185) → 본학습 gate 설계 재고 필요(L_pred만 gate, M은 조기 성숙).

| 35493291 | AIP 1×1 H100 | 00:20:00 | diagnose_vjepa_p_trivial (sanity#2 ep8 ckpt). baseline cos + **M=0 vs M-on ablation** = M routing 실제 기여 측정 → 본학습 최종 분기 | ✅ COMPLETED 1m6s (0.02 GPU·h). **baseline cos 0.9015** (프레임 유사), predictor 0.9279, M=0 0.9147 → **Δ(M routing 기여)=+0.0132**. trivial collapse 아님(0.928<1.0). M 기여 작으나 ep8 미성숙(M 5ep만) — teacher-anchor ep50은 +0.31였음. gap별 baseline: gap0-9 0.92 → gap30 0.81 (큰 gap=motion 많음). **판정: collapse 없음 + M 양수(미성숙 한정) → 본학습 진행** |

### 2026-06-10 v15b 8-GPU 본학습 (student-anchor, gate=10)

sanity 2회 + diagnose 통과 후 본학습. 파라미터: 8 GPU(2×4) global batch 256, lr 2e-4(원래 v15 동일), V15_GATE_EPOCHS=10(sanity#2 검증), V15_EMA_INIT=0.996, warmup-start=0/epochs=10(gate→ramp), nw=8, MAX_GAP=30(원래 v15 유지). shared gate(pred/mj/compose 공통) 유지. ckpt → `/proj/external_group/mrg/checkpoints/two_stream_v15b/`.

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 35493293 | AIP_long 2×4 H100 | 5-00:00:00 | **v15b 본학습 1차** (50ep, student-anchor, gate=10). 63min/ep 실측 | ❌ CANCELLED 34m39s = 8 GPU × 0.58h = **4.6 GPU·h**. forward 최적화 적용 위해 조기 중단 → 캐시 검증 후 재제출 |

### 2026-06-11 v15b forward 무손실 최적화 (중복 unmasked P-encoder 캐시)

**병목 진단**: 실행 중 잡 GPU util 88-98% = **compute-bound** (데이터 로딩/3-frame 추출 아님, 프레임은 사전 추출 JPEG). 모델 forward가 step당 full unmasked depth-12 P-encoder를 **6회** (V-JEPA P 3 segment × {student anchor, teacher target}) 호출하는데, 그중 2회가 중복(student P(t) ×2, teacher P(t+m) ×2). 인코더에 dropout/droppath 없음(`drop_path_rate=0.0` 미사용) → unmasked forward deterministic → **gradient 합산 동치로 무손실 캐시 가능**.

**수정** (`src/models/two_stream_v15.py`): forward에서 unique frame당 1회만 인코딩(student {t,t+n}, teacher {t+n,t+m})해 `_vjepa_p_one_segment`에 전달. full P forward 6→4 (~30% P 연산↓, wall-clock ~15-20% 예상). batch는 32 유지(원래 v15 비교 보존 — batch 키우면 update수·LR 변해 comparability 깨짐 → 미적용).

| JobID | 자원 | --time | 목적 | 결과 |
|-------|------|--------|------|------|
| 35493303 | AIP 1×1 H100 | 02:00:00 | 캐시 forward smoke sanity (gate=0, 50vid×3ep — sanity#1 동일조건). loss 규모가 sanity#1과 일치하는지 검증 | ✅ COMPLETED 4m37s (0.08 GPU·h). **무손실 확인**: well-conditioned 항 L_t 0.0497/L_cp 0.408/std_p 0.058 ≈ sanity#1(0.0493/0.418/0.059) 1-3% 이내, total 궤적 동일, NaN 없음. L_pred/L_mj 미세차는 trivial-collapse chaotic+bf16 비결정성(버그 아님) |

**⏸ 본학습 2차 보류 (2026-06-11)**: forward 최적화 검증 통과했으나, 사용자가 **추가 리팩토링을 다른 워크스테이션에서 진행 후** 재제출 예정. 현재 작업 commit+push 후 대기. (재제출 명령은 `docs/v15b_retraining_status.md` §6 참조 — 캐시 코드 반영본.)

---

## 이전 월 archive

| 월 | Archive 위치 | 핵심 산출물 |
|----|------------|------------|
| 2026-04 | [`docs/archive/cluster_sessions_2026-04.md`](archive/cluster_sessions_2026-04.md) | v4/v6/v10/v11 사전학습 + BC-T 1~4차 + Phase 2.5 value alignment + Phase 2 보강 LIBERO probing |
| 2026-05 | [`docs/archive/cluster_sessions_2026-05.md`](archive/cluster_sessions_2026-05.md) | v15 V-from-M ablation(C1) + C10 CALVIN + C12 view-sensitivity + v13/v14 + V3 BC-T 매트릭스 + representation viz prototype |

---

## 기록 절차

### 1. 잡 제출 시
즉시 "진행 중" 표에 행 추가:
```
| <JobID> | YYYY-MM-DD HH:MM | <파티션> | <노드>N × <자원> | <한 줄 목적> |
```

### 2. 잡 종료 확인 시
sacct로 정확한 시각 조회 → "진행 중"에서 "완료" 표로 이동:
```bash
sacct -j <JobID> --format=JobID,JobName,Partition,AllocTRES,Start,End,Elapsed,State
```
**자원·시간** 계산 후 기입 (GPU: `n_gpus × elapsed_h`, CPU: `n_nodes × elapsed_h`).
비용은 월말에 누적 합산 후 한 번에 계산.

### 3. 저장소 증설 시에만
mrg 그룹 할당 범위(50 TB) 내 사용은 추적 불필요. **추가 증설한 경우에만** 저장소 표에 1줄 추가.

### 4. 다중 작업 묶음
sbatch array는 부모 JobID 1줄 + 비고에 array 범위.

### 5. 비정상 종료
`TIMEOUT`, `FAILED`, `CANCELLED`, `OUT_OF_MEMORY` 명시 + 짧은 원인 기입.

### 6. 문서 비대화 방지
- 반복되는 variant probing 등 취소선 누적되면 과감히 삭제 (git history가 archive 역할)
- 매월 말 직전 월 entries는 `docs/archive/cluster_sessions_YYYY-MM.md`로 분리

---

## 누적 사용량 (월별 요약)

매월 말 "완료 세션"의 자원·시간을 합산 → 일수 환산 → ceil.

```
H100·일수 = ceil(월 H100·hours 합 / 24)
CPU·일수  = ceil(월 노드·hours 합 / 24)
H100 비용 = H100·일수 × 61,000원
CPU 비용  = CPU·일수 × 7,000원
```

| 월 | H100·hours 합 | H100·일수 (ceil) | 노드·hours 합 | CPU·일수 (ceil) | 비용 추정 (원, VAT 별도) | 비고 |
|----|--------------|-----------------|--------------|-----------------|--------------------------|------|
| 2026-04 | ~3,200 (예상, v10 종료 + v11 진행 중) | 134 (예상) | ~1.5 | 1 | ~8,181,000 (예상) | v4/v6/v7big/v8/v9/v10/v11 + 50TB 저장소 증설 + BC-T 1~4차 (cancel 손실 ~108 GPU·h 포함) |

(월말 확정 숫자로 갱신 필요)
