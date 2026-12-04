"""RoPE §8-9 판정 집계 — RoPE-DN 대 C1-DN (docs/rope_encoder_plan.md §8-9 · 결과 전 고정).
dev 조작화 = docs/VAULT_SYNC_TODO.md "▶ dev 측정 전 ⚠ (2026-12-05)".

자 1  못 본 장면 복원 4 칸 = (help · mB) × (libero · calvin) · 값 = 낙폭(EgoDex base 대비 · 클수록 나쁨)
      칸별 하한 = max(그 항 base 값의 두 모델 평균 × 5 % · |C1-DN 낙폭 − A0 낙폭|)
      이긴 칸 = 짝 차 CI 가 0 을 제외 ∧ 점추정 차 ≥ 하한 (그 밖 = 같음) · 유효 칸 = dev ⓕ(help 자 불성립이면 help 두 칸 무효)
      복원 판정 "X 가 낫다" = X 이긴 칸 ≥ 3 ∧ 반대 칸 0 ∧ base 에서 X 가 하한 넘게 나쁘지 않음
                                (base 하한 = max(5 % · |C1-DN base − A0 base|) · 나쁨 = 짝 차 CI 하한 > 하한 = 8-5 구현)
      유효 칸 < 4 → 판정 보류(표의 줄을 정하지 않음)
자 2  토큰 등변성 M "높음" = RoPE-DN frac_moved CI 하한 > C1-DN CI 상한 (position_<arm>.json)
가드  건강 관문 판독기 측 위치 임베딩 판(pc_pe_*) seed 3 산술평균: P identity ≥ 0.95 ∧ M motion ≥ C1-DN − 0.05
      ∧ M identity 잔여 ≤ C1-DN + 0.05 (문턱과 같은 값 = 통과)
읽는 법 = §8-9 표를 위에서 아래로 · 먼저 맞는 줄 하나.
보고 행(판정에 안 씀) = 원판 건강 관문 · 분포 밖 4 벤치 attentive(PE 판 · 원판) · 평행이동 낙폭(원판 m_act_pos) · 위치 판독 · 복원 보고 12 칸.
출력 = paper_artifacts/rope_judge/judge89.{md,json} · 칸이 빠지면 그 자는 '미완'.
사용: python scripts/cluster/rope/judge89_summary.py
"""
import json

import numpy as np

from judge_summary import CAL, LIB, OUT, POS_ID, POS_MOTION, _summary, fmt, pos_r2
from recon_summary import JUDGE, REPORT, TOL, arm_table, boot_idx, ci, drop_samples, load, stat

R, C, A = "RDN", "C1DN", "A0"          # 복원 npz 이름 (RoPE-DN · C1-DN · 하한용 A0)
PR = {R: "RDN", C: "fdn"}              # 프로브 · position 파일의 모델 태그
SEEDS = (0, 1, 2)
GATE = {"M motion Δ": ("m_act_pos", lambda c: pos_r2(c) - POS_MOTION),
        "M identity 잔여": ("m_id_pos", lambda c: c["accuracy"] - POS_ID),
        "P identity": ("pt_id", lambda c: c["accuracy"]),
        "P_t motion Δ": ("pt_act_pos", lambda c: pos_r2(c) - POS_MOTION)}


def sign(t):
    return -1.0 if t == "help" else 1.0


def drop(r, c, t):
    return sign(t) * (stat(r[c], t) - stat(r["base"], t))


def restoration(rr):
    ra, rb, r0 = rr[R], rr[C], rr[A]
    base = {}
    for t in ("help", "mB"):
        va, vb, v0 = (stat(x["base"], t) for x in (ra, rb, r0))
        fl = max(TOL * (abs(va) + abs(vb)) / 2, abs(vb - v0))
        idx = list(boot_idx(ra["base"]["group"], np.random.default_rng(0)))
        worse = np.array([sign(t) * (stat(ra["base"], t, i) - stat(rb["base"], t, i)) for i in idx])   # 양수 = RoPE-DN 이 나쁨 (recon_summary 와 같은 식)
        lo, hi = ci(worse)
        base[t] = {R: va, C: vb, A: v0, "floor": fl, "worse_ci": [lo, hi], "R_worse": bool(lo > fl), "C_worse": bool(hi < -fl)}
    void_help = all(abs(stat(x["base"], "help")) < TOL * stat(x["base"], "Lpred") for x in (ra, rb))
    cells = []
    for t in ("help", "mB"):
        for c in JUDGE + REPORT:
            pa, pb, p0 = drop(ra, c, t), drop(rb, c, t), drop(r0, c, t)
            lo, hi = ci(drop_samples(ra, c, t) - drop_samples(rb, c, t))   # 음수 = RoPE-DN 이 덜 나빠짐
            row = {"term": t, "cond": c, "drop": {R: pa, C: pb, A: p0}, "diff_ci": [lo, hi], "judge": c in JUDGE}
            if c in JUDGE:
                fl = max(TOL * (abs(base[t][R]) + abs(base[t][C])) / 2, abs(pb - p0))
                v = R if (hi < 0 and pb - pa >= fl) else C if (lo > 0 and pa - pb >= fl) else "같음"
                lv = {x: stat(rr[x][c], t) for x in (R, C)}
                good_lv = sign(t) * -(lv[R] - lv[C])      # 양수 = 절대 수준에서 RoPE-DN 이 좋음
                row.update(floor=fl, level=lv, verdict=v, valid=not (t == "help" and void_help),
                           mismatch=bool(good_lv * (pb - pa) < 0))
            cells.append(row)
    kept = [x for x in cells if x["judge"] and x["valid"]]
    nr, nc = sum(x["verdict"] == R for x in kept), sum(x["verdict"] == C for x in kept)
    if len(kept) < 4:
        read = "보류"
    elif nr >= 3 and nc == 0 and not any(b["R_worse"] for b in base.values()):
        read = "RoPE-DN 이 낫다"
    elif nc >= 3 and nr == 0 and not any(b["C_worse"] for b in base.values()):
        read = "C1-DN 이 낫다"
    else:
        read = "못 가름"
    return {"base": base, "void_help": void_help, "cells": cells, "valid": len(kept), "n_R": nr, "n_C": nc, "reading": read}


def probe(prefix, m, name, f, base=LIB, gap=20):
    v = [(lambda x: None if x is None else f(x))(_summary(base, f"{prefix}_{m}_{name}_s{s}", gap)) for s in SEEDS]
    return None if any(x is None for x in v) else v


def guard():
    g = {k: {m: probe("pc_pe", PR[m], n, f) for m in (R, C)} for k, (n, f) in GATE.items()}
    mean = {k: {m: (None if v is None else float(np.mean(v))) for m, v in d.items()} for k, d in g.items()}
    need = [mean[k][m] for k in ("M motion Δ", "M identity 잔여", "P identity") for m in (R, C)]
    if None in need:
        return g, mean, None
    ok = (mean["P identity"][R] >= 0.95 and mean["M motion Δ"][R] >= mean["M motion Δ"][C] - 0.05
          and mean["M identity 잔여"][R] <= mean["M identity 잔여"][C] + 0.05)
    return g, mean, bool(ok)


def equiv():
    q = {m: OUT / f"position_{PR[m]}.json" for m in (R, C)}
    if not all(p.exists() for p in q.values()):
        return None, None
    e = {m: json.load(open(p))["equivariance"]["M"] for m, p in q.items()}
    hi = e[R]["frac_ci"][0] > e[C]["frac_ci"][1]
    lo = e[R]["frac_ci"][1] < e[C]["frac_ci"][0]
    return e, ("높음" if hi else "비중첩으로 낮음" if lo else "CI 겹침")


def table_row(gd, ev, rs):
    if gd is None or ev is None:
        return "미완", "가드 또는 등변성 칸이 빠짐"
    if not gd:
        return "1", "LIBERO 건강 관문이 허용 폭을 벗어났다 — 위치 정보에 기대던 몫을 잃었다 (후보 아님 · 기록)"
    if ev != "높음":
        return "2", f"M 토큰 등변성의 우위를 확인하지 못했다 ({ev}) (닫음 · 수치만 기록)"
    if rs == "보류":
        return "—", "복원 유효 칸 < 4 → 판정 보류 (줄을 정하지 않음 · 수치만 Vault)"
    return {"RoPE-DN 이 낫다": ("3", "LIBERO 건강 관문은 허용 폭 안이고, M 토큰 등변성이 높고, 못 본 장면 복원이 C1-DN 보다 낫다 (SC 후보로 통보)"),
            "못 가름": ("4", "LIBERO 건강 관문은 허용 폭 안이고 M 토큰 등변성은 높았다. 못 본 장면 복원의 우열은 가르지 못했다 (SC 대체 후보로 통보)"),
            "C1-DN 이 낫다": ("5", "M 토큰 등변성은 높았으나 못 본 장면 복원을 잃었다 (후보 아님 · 기록)")}[rs]


def main():
    rr = {x: load(x) for x in (R, C, A)}
    rs = restoration(rr)
    g, gm, gd = guard()
    e, ev = equiv()
    line, sentence = table_row(gd, ev, rs["reading"])
    md = ["# RoPE §8-9 판정 — RoPE-DN 대 C1-DN (자동 생성 · scripts/cluster/rope/judge89_summary.py)", "",
          f"**읽는 법 표 = {line} 줄** — {sentence}", "",
          "## 자 1 — 못 본 장면 복원 (낙폭 = 클수록 나쁨 · 차 = RoPE-DN − C1-DN · 음수 = RoPE-DN 이 덜 나빠짐)", "",
          "base: " + " · ".join(f"{t} RoPE-DN {b[R]:.5f} / C1-DN {b[C]:.5f} / A0 {b[A]:.5f} · 하한 {b['floor']:.6f} · "
                                f"RoPE-DN 이 나쁜 쪽 차 CI [{b['worse_ci'][0]:+.6f}, {b['worse_ci'][1]:+.6f}]"
                                for t, b in rs["base"].items()), "",
          "| 항 | 조건 | RoPE-DN 낙폭 | C1-DN 낙폭 | A0 낙폭 | 차 CI | 하한 | 칸 | 유효 | 절대 수준 RoPE-DN / C1-DN | 방향 어긋남 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rs["cells"]:
        d = x["drop"]
        if x["judge"]:
            md.append(f"| {x['term']} | {x['cond']} | {d[R]:+.6f} | {d[C]:+.6f} | {d[A]:+.6f} | [{x['diff_ci'][0]:+.6f}, {x['diff_ci'][1]:+.6f}] | "
                      f"{x['floor']:.6f} | **{x['verdict']}** | {'예' if x['valid'] else '아니오'} | "
                      f"{x['level'][R]:.5f} / {x['level'][C]:.5f} | {'⚠' if x['mismatch'] else ''} |")
    md += ["", f"유효 칸 {rs['valid']} · RoPE-DN 이긴 칸 {rs['n_R']} · C1-DN 이긴 칸 {rs['n_C']} → **복원 판정 = {rs['reading']}**", "",
           "보고 12 칸(평행이동 · 확대 · 판정에 안 씀):", "", "| 항 | 조건 | RoPE-DN 낙폭 | C1-DN 낙폭 | 차 CI |", "|---|---|---|---|---|"]
    md += [f"| {x['term']} | {x['cond']} | {x['drop'][R]:+.6f} | {x['drop'][C]:+.6f} | [{x['diff_ci'][0]:+.6f}, {x['diff_ci'][1]:+.6f}] |"
           for x in rs["cells"] if not x["judge"]]
    md += ["", "## 자 2 — 토큰 등변성 M (frac_moved [CI])", ""]
    md += ["미완"] if e is None else [" · ".join(f"{n} {e[m]['frac_moved']:.3f} [{e[m]['frac_ci'][0]:.3f}, {e[m]['frac_ci'][1]:.3f}]"
                                               for m, n in ((R, "RoPE-DN"), (C, "C1-DN"))) + f" → **{ev}**"]
    md += ["", "## 가드 — 건강 관문 (판독기 측 위치 임베딩 판 · seed 3 평균 [최솟값, 최댓값])", "",
           "| 값 | RoPE-DN | C1-DN | 문턱 |", "|---|---|---|---|"]
    thr = {"M motion Δ": lambda c: f"≥ {c - 0.05:.4f}", "M identity 잔여": lambda c: f"≤ {c + 0.05:.4f}", "P identity": lambda c: "≥ 0.95",
           "P_t motion Δ": lambda c: "(보고)"}
    for k in GATE:
        md.append(f"| {k} | {fmt(g[k][R])} | {fmt(g[k][C])} | {thr[k](gm[k][C]) if gm[k][C] is not None else '미완'} |")
    md += ["", f"가드 = **{'미완' if gd is None else '통과' if gd else '위반'}**", "", "## 보고 행 (판정에 안 씀)", "",
           "| 값 | RoPE-DN | C1-DN |", "|---|---|---|"]
    rep = {}
    for k, (n, f) in GATE.items():
        rep[f"원판 {k}"] = {m: probe("rj", PR[m], n, f) for m in (R, C)}
    for b in ("calvin", "spatial", "object", "goal"):
        base, gap = (CAL, 30) if b == "calvin" else (LIB, 20)
        for pre, lab in (("pc_pe", "PE"), ("rj", "원판")):
            rep[f"OOD {b} attn {lab}"] = {m: probe(pre, PR[m], f"ood_{b}_attn", pos_r2, base, gap) for m in (R, C)}
    for k in (8, 16, 32):
        rep[f"평행이동 {k} px 낙폭 (원판)"] = {m: probe("rj", PR[m], "m_act_pos", lambda c, k=k: None if not c.get("perturb") else
                                                 pos_r2(c) - float(np.mean(c["perturb"]["shift"][str(k)]["r2_per_dim"][:3]))) for m in (R, C)}
    for m in (R, C):
        p = OUT / f"position_{PR[m]}.json"
        rep.setdefault("위치 판독 top-1", {})[m] = [x["top1"] for x in json.load(open(p))["position_readout"]["per_seed"]] if p.exists() else None
    md += [f"| {k} | {fmt(v[R])} | {fmt(v[C])} |" for k, v in rep.items()]
    md += ["", "## 절대 값 표", ""] + [arm_table(n, rr[x])[0] for x, n in ((R, "RoPE-DN"), (C, "C1-DN"), (A, "A0"))]
    (OUT / "judge89.md").write_text("\n".join(md))
    json.dump({"table_row": line, "sentence": sentence, "restoration": rs, "equiv_M": e, "equiv_read": ev,
               "guard": {"values": g, "mean": gm, "pass": gd}, "report": rep}, open(OUT / "judge89.json", "w"), indent=1)
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
