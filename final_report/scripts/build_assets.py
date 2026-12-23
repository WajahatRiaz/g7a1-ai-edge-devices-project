#!/usr/bin/env python3
"""Rebuild every number, table and figure of the report from the archived results.

Usage: python final_report/scripts/build_assets.py      (needs matplotlib only)
Reads  docs/data/** and writes final_report/{data,tables,figures}. Nothing measured is typed in here,
apart from the exact GGUF sizes, which are recorded in docs/Presentation.md (Reproducibility).
"""
import csv, json
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

OUT = Path(__file__).resolve().parents[1]
DOCS = OUT.parent / "docs/data"
load = lambda p: json.loads((DOCS / p).read_text(encoding="utf-8"))
GIB = 2**30
FILE_BYTES = {"BF16": 4069679488, "FP16": 4069679488, "Q8_0": 2165039488, "Q4_K_M": 1282439552}
KV16 = 2 * 28 * 8 * 128 * 2          # bytes per token with a 16 bit cache
KVQ8 = KV16 * 34 / 64                # q8_0 stores 32 values in 34 bytes
NOMINAL_BW = 17.1e9

# ------------------------------------------------------------------ Pi runs
RUNS = {r["id"]: r for r in load("dashboard.json")["runs"]}
PI = dict(  # short key: run id. All are task 118 unless noted
    bf16="2026-11-27T09-37-23Z", bf16_cache="2026-11-30T11-25-16Z", fp16="2026-12-01T05-44-58Z",
    bf16_kv="2026-12-01T19-15-19Z", bf16_kv_cache="2026-12-17T19-02-38Z",
    q8="2026-12-01T13-57-18Z", q8_cache="2026-12-02T12-07-02Z", q8_nothink="2026-12-18T04-58-00.295424Z",
    q8_full32="2026-12-18T09-17-59.443145Z", q8_filter32="2026-12-18T10-27-17.414184Z",
    q4="2026-12-08T09-36-12Z", q4_im="2026-12-19T06-51-40Z",
    q8_12="2026-12-19T23-20-58Z", ft_12="2026-12-22T13-16-51.802931Z")
SWEEP = dict(bf16="2026-11-29T05-25-53Z", bf16_cache="2026-11-30T13-23-44Z", bf16_kv="2026-12-02T07-54-34Z",
    bf16_kv_cache="2026-12-18T04-08-19.860327Z", fp16="2026-12-01T07-07-46Z", q8="2026-12-01T14-59-32Z",
    q8_cache="2026-12-02T12-37-57Z", q4="2026-12-08T10-19-04Z", q4_im="2026-12-19T07-24-09Z")
NAME = dict(bf16="BF16 baseline", bf16_cache="BF16, cache", fp16="FP16", bf16_kv="BF16, KV q8", bf16_kv_cache="BF16, KV q8, cache",
    q8="Q8", q8_cache="Q8, cache", q8_nothink="Q8, cache, no thinking", q8_full32="Q8, cache, 32k, full outputs",
    q8_filter32="Q8, cache, 32k, filter", q4="Q4", q4_im="Q4, imatrix", q8_12="Q8, cache", ft_12="Tuned Q4, filter, checker")


def summarise(key):
    r = RUNS[PI[key]]; d = r["device"]; ss = r["sessions"]; t = [x for s in ss for x in s["turns"]]
    acc = [s.get("accuracy") or {} for s in ss]
    ok = [a["turns_ok"] for a in acc if a.get("turns_total")]
    wall = (datetime.fromisoformat(r["ended_at"]) - datetime.fromisoformat(r["started_at"])).total_seconds()
    return dict(key=key, run_id=r["id"], sessions=len(ss), wall_min=wall / 60, requests=len(t),
        first_s=ss[0]["turns"][0]["wall_ms"] / 1e3 if len(ss) == 1 else max(s["turns"][0]["prefill_ms"] + s["turns"][0]["decode_ms"] for s in ss) / 1e3,
        prefill_med_s=median(x["prefill_ms"] for x in t) / 1e3, decode_med_s=median(x["decode_ms"] for x in t) / 1e3,
        prefill_total_s=sum(x["prefill_ms"] for x in t) / 1e3, decode_total_s=sum(x["decode_ms"] for x in t) / 1e3,
        generated=sum(x["completion_tokens"] for x in t), max_prompt=max(x["prompt_tokens"] for x in t),
        rss_gib=d["peak_memory_bytes"] / GIB, energy_kj=d["energy_j"] / 1e3, power_w=d["energy_j"] / d["duration_s"],
        temp_c=d["temp_c_max"], throttled="+".join(d.get("throttled_during") or []) or "none", power_interval_s=d["interval_s"],
        calls_ok=sum(s["calls_ok"] for s in ss), calls=sum(s["calls_total"] for s in ss),
        turns_ok=sum(ok) if ok else None, turns=sum(a.get("turns_total") or 0 for a in acc) if ok else None,
        sessions_strict=sum(a["turns_ok"] == a["turns_total"] for a in acc if a.get("turns_total")) if ok else None,
        sessions_flag=sum(bool(s["success"]) for s in ss) if ok else None)


S = {k: summarise(k) for k in PI}
SW = {k: [dict(ctx=m["tokens_evaluated"], n=m["prompt_n"], pre=m["prompt_per_second"], dec=m["predicted_per_second"])
          for m in RUNS[i]["characterization"]["measurements"]] for k, i in SWEEP.items()}


def fit(p):
    X = [m["ctx"] for m in p]; Y = [1e3 / m["dec"] for m in p]; mx, my = sum(X) / len(X), sum(Y) / len(Y)
    b = sum((x - mx) * (y - my) for x, y in zip(X, Y)) / sum((x - mx) ** 2 for x in X)
    return my - b * mx, b * 1e3


def kvb(k): return KVQ8 if "kv" in k else KV16
def weights(k): return FILE_BYTES[RUNS[PI[k]]["stack"]["weights"]]
def traffic(k, m): return (weights(k) + kvb(k) * m["ctx"]) * m["dec"] / 1e9


FT = {k: fit(v) for k, v in SW.items()}


def task118(key):
    """Cost of task 118 inside a 12 task run. It ran first, on a fresh server, so its window starts at t=0."""
    r = RUNS[PI[key]]; s = next(s for s in r["sessions"] if s["task_id"].endswith("_118")); w = s["session_wall_ms"] / 1e3
    p = [x for x in r["device"]["series"] if x["t_s"] <= w + 30]
    return dict(wall_min=w / 60, energy_kj=sum((a["power_w"] + b["power_w"]) / 2 * (b["t_s"] - a["t_s"]) for a, b in zip(p, p[1:])) / 1e3,
                rss_gib=max(x.get("rss_bytes") or 0 for x in p) / GIB, generated=sum(t["completion_tokens"] for t in s["turns"]))


FT118 = task118("ft_12")


def tasks(key):
    o = {}
    for s in RUNS[PI[key]]["sessions"]:
        t = s["turns"]; a = s["accuracy"]
        o[s["task_id"]] = dict(ok=a["turns_ok"], n=a["turns_total"], flag=bool(s["success"]), min=s["session_wall_ms"] / 6e4, req=len(t),
            gen=sum(x["completion_tokens"] for x in t), blocked=sum(len(x.get("blocked_calls") or []) for x in t), nudged=sum(bool(x.get("nudged")) for x in t),
            first_s=t[0]["wall_ms"] / 1e3, first_new=t[0]["tokens_reprocessed"],
            raw=sum(x.get("tool_chars_raw") or 0 for x in t), sent=sum(x.get("tool_chars_sent") or 0 for x in t))
    return o


T8, TF = tasks("q8_12"), tasks("ft_12")

# ---------------------------------------------------------------- host tests
colab, loc, loc32 = load("host_accuracy/colab_t4_2026-12-18.json")["summary"], load("local_tasks/summary.json"), load("local_tasks/summary_32k.json")
ck = {(r, k): v for r, f in (("r1", "train"), ("r2", "train"), ("r3", "train"), ("r4", "train"), ("final", "test")) for k, v in load(f"checker/{r}/summary_{f}.json").items()}
think = load("thinking_limits/summary.json")
HOST = []


def exact(per_seed, n):
    if not per_seed: return None, None
    v = [round(p * n) / n for p in per_seed]
    return mean(v), (stdev(v) if len(v) > 1 else None)


def host(group, where, setup, split, window, seeds, v, verdict, key):
    if "per_turn_accuracy" in v:
        ta, sa, sd, ssd, cv, gen, per = v["per_turn_accuracy"], v["strict"] / v["tasks"], None, None, None, None, [v["per_turn_accuracy"]]
    else:
        g = lambda n: (v.get(n) or {}); per = g("turn_accuracy")["per_seed"]
        n_turns, n_sessions = (50, 12) if split == "test" else (95, 26)
        ta, sd = exact(per, n_turns)                       # stored values are rounded to 4 digits, so go back to counts
        sa, ssd = exact(g("session_success").get("per_seed"), n_sessions)
        cv, gen = g("call_validity").get("mean"), g("generated_tokens").get("mean")
    HOST.append(dict(id=f"{'C' if where == 'Colab' else 'L'}{sum(h['machine'] == where for h in HOST) + 1}", group=group, machine=where, setup=setup, split=split, window=window, seeds=seeds,
        turn_acc=ta, turn_sd=sd, turn_seeds=per, session_acc=sa, session_sd=ssd, validity=cv, generated=gen, verdict=verdict, key=key))


C = "configs/"
g = "Serving stacks, short outputs"
host(g, "Colab", "BF16 baseline", "test", "16k", 1, colab[C + "baseline.yaml"], "reference", "c_bf16")
host(g, "Colab", "Q8, cache", "test", "16k", 1, colab[C + "experiments/q8_prompt_cache.yaml"], "to Pi", "c_q8")
host(g, "Colab", "Q4 without imatrix", "test", "16k", 1, colab[C + "experiments/q4_k_m.yaml"], "dropped", "c_q4")
host(g, "Colab", "Q8, cache, thinking off", "test", "16k", 1, colab[C + "experiments/thinking_off_q8_cache.yaml"], "dropped", "c_nothink")
g = "Single turn against session (Q8, cache)"
host(g, "Local", "Short outputs, session", "test", "16k", 3, loc["free_short"]["test"], "analysis", "short")
host(g, "Local", "Short outputs, earlier turns corrected", "test", "16k", 3, loc["isolated_short"]["test"], "analysis", "short_iso")
host(g, "Local", "Long outputs, session", "test", "16k", 3, loc["free_long_full"]["test"], "dropped", "long")
host(g, "Local", "Long outputs, earlier turns corrected", "test", "16k", 3, loc["isolated_long_full"]["test"], "analysis", "long_iso")
host(g, "Local", "Long outputs, session", "test", "32k", 3, loc32["free_long_full"]["test"], "dropped", "long32")
host(g, "Local", "Long outputs, earlier turns corrected", "test", "32k", 3, loc32["isolated_long_full"]["test"], "analysis", "long32_iso")
g = "Context filter and weight formats (long outputs, filter on)"
host(g, "Local", "Q8, filter", "test", "16k", 3, loc["free_long_filter"]["test"], "kept", "q8_f")
host(g, "Local", "Q4 without imatrix, filter", "test", "16k", 3, loc["q4_filter"]["test"], "dropped", "q4_f")
host(g, "Local", "Q4 with own imatrix, filter", "test", "16k", 3, loc["q4_imatrix_filter"]["test"], "kept", "q4i_f")
g = "Layer removal (Q8, filter on)"
host(g, "Local", "2 of 28 blocks removed", "test", "16k", 3, loc["drop2_filter"]["test"], "dropped", "drop2")
host(g, "Local", "2 blocks removed, LoRA recovery", "test", "16k", 3, loc["drop2_recovered_filter"]["test"], "dropped", "drop2r")
g = "Limits on thinking (Q4 with own imatrix, filter on)"
for k, n in (("q4", "No limit"), ("q4_t512", "512 tokens"), ("q4_t256", "256 tokens"), ("q4_t128", "128 tokens")):
    host(g, "Local", n, "practice", "16k", 3, think[k]["train"], "reference" if k == "q4" else "dropped", k)
g = "Rules, checker, retry (Q8, filter on)"
for r, k, n, v in (("r1", "q8", "Round 1: filter only", "reference"), ("r1", "q8_checker", "Round 1: rules, checker", "revised"), ("r1", "q8_checker_nudge", "Round 1: rules, checker, retry", "revised"),
                   ("r2", "q8_checker_nudge", "Round 2: rules, checker, retry", "revised"), ("r3", "q8_rules", "Round 3: rules only", "dropped"), ("r3", "q8_checker_nudge", "Round 3: rules, checker, retry", "kept"),
                   ("final", "q8_checker_nudge", "Final code: rules, checker, retry", "kept")):
    host(g, "Local", n, "test" if r == "final" else "practice", "16k", ck[r, k]["seeds"], ck[r, k], v, f"{r}_{k}")
g = "Checker with Q4 and with LoRA fine tuning (filter on)"
for r, k, n, v in (("r3", "q4_checker_nudge", "Q4 imatrix, checker", "kept"), ("r3", "ft_q8_rules", "Tuned Q8, rules only", "dropped"),
                   ("r3", "ft_q8_checker_nudge", "Tuned Q8, checker", "dropped"), ("r4", "ft_q4_checker_nudge", "Tuned Q4 imatrix, checker", "to Pi")):
    host(g, "Local", n, "practice", "16k", 3, ck[r, k], v, f"{r}_{k}")
H = {h["key"]: h for h in HOST}

# --------------------------------------------------------------------- csv
def write_csv(name, rows):
    with open(OUT / "data" / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


write_csv("pi_runs.csv", list(S.values()))
write_csv("pi_sweeps.csv", [dict(stack=k, context_tokens=m["ctx"], tokens_prefilled=m["n"], prefill_tok_s=m["pre"], decode_tok_s=m["dec"], decode_traffic_gb_s=traffic(k, m)) for k, v in SW.items() for m in v])
write_csv("pi_decode_fit.csv", [dict(stack=k, intercept_ms=a, slope_ms_per_1000_tokens=b) for k, (a, b) in FT.items()])
write_csv("pi_final_tasks.csv", [dict(stack=n, task=t, **v) for n, d in (("Q8, cache", T8), ("Tuned Q4, filter, checker", TF)) for t, v in d.items()])
write_csv("host_tests.csv", [{k: ("|".join(map(str, v)) if isinstance(v, list) else v) for k, v in h.items()} for h in HOST])

# ------------------------------------------------------------------ tables
NM = r"\nm"
def tab(name, spec, head, rows, size="small", sep=None):
    body = "\n".join(r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows)
    (OUT / "tables" / f"{name}.tex").write_text((f"\\setlength{{\\tabcolsep}}{{{sep}}}\n" if sep else "") + f"\\{size}\n\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


pm = lambda m, sd: NM if m is None else f"{100 * m:.1f}" + ("" if sd is None else f" $\\pm$ {100 * sd:.1f}")
frac = lambda a, b: NM if a is None else f"{a}/{b}"
THR = {"none": "no", "soft_temp_limit": "soft limit"}
def pirow(k, bold=False):
    s = S[k]; c = [NAME[k], f"{s['wall_min']:.1f}", f"{s['first_s']:,.0f}", f"{s['prefill_med_s']:,.1f}", f"{s['decode_med_s']:.1f}", f"{s['rss_gib']:.2f}", f"{s['energy_kj']:.1f}",
        f"{s['temp_c']:.0f}", THR.get(s["throttled"], "yes"), frac(s["calls_ok"], s["calls"]), frac(s["turns_ok"], s["turns"])]
    return [f"\\textbf{{{x}}}" if bold else x for x in c]
PIH = (r"Stack & Session & Cold first & Prefill & Decode & Peak & Energy & Max & Throt- & Valid & Correct \\" "\n" r" & min & call, s & s & s & GiB & kJ & \textdegree C & tled & calls & turns")
tab("pi_bf16_fp16", "l" + "r" * 7 + "lrr", PIH, [pirow(k) for k in ("bf16", "bf16_cache", "bf16_kv", "bf16_kv_cache", "fp16")], "footnotesize", "3.2pt")
tab("pi_q8", "l" + "r" * 7 + "lrr", PIH, [pirow("bf16"), r"\midrule", pirow("q8"), pirow("q8_cache", True), pirow("q8_nothink")], "footnotesize", "3pt")
tab("pi_q4", "l" + "r" * 7 + "lrr", PIH, [pirow("q8"), r"\midrule", pirow("q4"), pirow("q4_im")], "footnotesize", "3.2pt")

rows, last = [], None
for h in HOST:
    if h["group"] != last:
        rows += ([r"\addlinespace[2pt]"] if last else []) + [f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{h['group']}}}}} \\\\"]; last = h["group"]
    b = (lambda x: f"\\textbf{{{x}}}") if h["verdict"] == "to Pi" else (lambda x: x)
    rows.append([h["id"], h["machine"], b(h["setup"]), h["split"], h["window"], str(h["seeds"]), pm(h["turn_acc"], h["turn_sd"]), pm(h["session_acc"], h["session_sd"]), b(h["verdict"])])
tab("host_all", "lllllrrrl", r"ID & Machine & Setup & Tasks & Window & Seeds & Correct turns, \% & Sessions, \% & Outcome", rows, "scriptsize", "4pt")


def hostsel(name, keys):
    tab(name, "llllrrr", r"ID & Setup & Tasks & Machine & Correct turns, \% & Sessions, \% & Tokens written", [[H[k]["id"], H[k]["setup"], H[k]["split"], H[k]["machine"], pm(H[k]["turn_acc"], H[k]["turn_sd"]), pm(H[k]["session_acc"], H[k]["session_sd"]),
        NM if H[k]["generated"] is None else f"{H[k]['generated']:,.0f}"] for k in keys], "footnotesize", "4pt")
hostsel("host_q8", ["c_bf16", "c_q8", "c_nothink", "short", "long", "q8_f", "final_q8_checker_nudge", "r3_q8_rules", "r3_q8_checker_nudge", "r3_ft_q8_rules", "r3_ft_q8_checker_nudge", "drop2", "drop2r"])
hostsel("host_q4", ["c_q4", "q4_f", "q4i_f", "q4", "q4_t512", "q4_t256", "q4_t128", "r3_q4_checker_nudge", "r4_ft_q4_checker_nudge"])

a, b = S["q8_full32"], S["q8_filter32"]
tab("pi_long", "lrr", " & Full outputs & Filter", [["Outcome", "overflow, failed", "all 4 turns correct"], ["Session, min", f"{a['wall_min']:.1f}", f"{b['wall_min']:.1f}"],
    ["Largest prompt, tokens", f"{a['max_prompt']:,}", f"{b['max_prompt']:,}"], ["Peak memory, GiB", f"{a['rss_gib']:.2f}", f"{b['rss_gib']:.2f}"], ["Energy, kJ", f"{a['energy_kj']:.1f}", f"{b['energy_kj']:.1f}"],
    ["Maximum temperature, \\textdegree C", f"{a['temp_c']:.1f}", f"{b['temp_c']:.1f}"], ["Throttled", "yes", "no"]])


def finals(k, T):
    s = S[k]; warm = [v["first_s"] for v in T.values() if v["first_new"] < 100]; cold = [v["first_s"] for v in T.values() if v["first_new"] > 5000]
    return s, sum(v["min"] for v in T.values()), median(warm), len(warm), cold[0]
q, qm, qw, qn, qc = finals("q8_12", T8); f, fm, fw, fn, fc = finals("ft_12", TF); h = H["c_bf16"]; base = S["bf16"]
R = lambda n, *v: [n, *v]
tab("pi_final", "lrrr", r" & BF16 & Q8, & Tuned Q4, \\" "\n" r" & baseline & cache & filter, checker", [
    r"\multicolumn{4}{@{}l}{\textit{Accuracy, 12 test tasks, 50 turns}} \\",
    R("Correct turns", r"29/50 (58\%)$^{a}$", f"{q['turns_ok']}/50 ({2 * q['turns_ok']}\\%)", f"\\textbf{{{f['turns_ok']}/50 ({2 * f['turns_ok']}\\%)}}"),
    R("Sessions, every turn correct", "3/12$^{a}$", f"{q['sessions_strict']}/12", f"\\textbf{{{f['sessions_strict']}/12}}"),
    R("Sessions, harness flag", "3/12$^{a}$", f"{q['sessions_flag']}/12", f"{f['sessions_flag']}/12"),
    R("Valid calls", r"\nm", f"{q['calls_ok']}/{q['calls']}", f"{f['calls_ok']}/{f['calls']}"),
    r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Cost of all 12 test tasks on the Pi}} \\",
    R("Total time, h", r"\nm", f"{qm / 60:.2f}", f"{fm / 60:.2f}"), R("Mean session, min", r"\nm", f"{qm / 12:.1f}", f"{fm / 12:.1f}"),
    R("Energy, total and per session, kJ", r"\nm", f"{q['energy_kj']:.1f} / {q['energy_kj'] / 12:.1f}$^{{b}}$", f"{f['energy_kj']:.1f} / {f['energy_kj'] / 12:.1f}"),
    R("Requests, tokens written", r"\nm", f"{q['requests']}, {q['generated']:,}", f"{f['requests']}, {f['generated']:,}"),
    R("Decode speed, tokens/s", r"\nm", f"{q['generated'] / q['decode_total_s']:.2f}", f"{f['generated'] / f['decode_total_s']:.2f}"),
    R("First call, cold / warm, s", r"\nm", f"{qc:.0f} / {qw:.0f}", f"{fc:.0f} / {fw:.0f}"),
    R("Peak memory, GiB", r"\nm", f"{q['rss_gib']:.2f}", f"{f['rss_gib']:.2f}"),
    R("Maximum temperature, throttled", r"\nm", f"{q['temp_c']:.0f}\\,\\textdegree C, no", f"{f['temp_c']:.0f}\\,\\textdegree C, yes"),
    r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Cost of the same single task (118) on a fresh server}} \\",
    R("Session, min", f"{base['wall_min']:.1f}", f"{S['q8_cache']['wall_min']:.1f}", f"\\textbf{{{FT118['wall_min']:.1f}}}"),
    R("Energy, kJ", f"{base['energy_kj']:.1f}", f"{S['q8_cache']['energy_kj']:.1f}$^{{b}}$", f"\\textbf{{{FT118['energy_kj']:.1f}}}"),
    R("Peak memory, GiB", f"{base['rss_gib']:.2f}", f"{S['q8_cache']['rss_gib']:.2f}", f"\\textbf{{{FT118['rss_gib']:.2f}}}")], "small", "6pt")

tn = lambda t: t.replace("multi_turn_long_context_", "BFCL ").replace("long_extra_01_early_price", "Early price").replace("long_extra_02_early_order_id", "Early order ID")
tab("pi_final_tasks", "lrrrrrrrr", r" & \multicolumn{3}{c}{Q8, cache} & \multicolumn{5}{c}{Tuned Q4, filter, checker} \\" "\n" r"\cmidrule(lr){2-4}\cmidrule(l){5-9}" "\n" "Task & Turns & Min & Tokens & Turns & Min & Tokens & Stopped & Retries",
    [[tn(t), f"{T8[t]['ok']}/{T8[t]['n']}", f"{T8[t]['min']:.1f}", f"{T8[t]['gen']:,}", f"{TF[t]['ok']}/{TF[t]['n']}", f"{TF[t]['min']:.1f}", f"{TF[t]['gen']:,}", str(TF[t]["blocked"]), str(TF[t]["nudged"])] for t in T8]
    + [r"\midrule", ["Total", f"{q['turns_ok']}/50", f"{qm:.1f}", f"{q['generated']:,}", f"{f['turns_ok']}/50", f"{fm:.1f}", f"{f['generated']:,}", str(sum(v["blocked"] for v in TF.values())), str(sum(v["nudged"] for v in TF.values()))]], "footnotesize", "5pt")

tab("sweep", "lrrrrrr", r" & \multicolumn{3}{c}{Prefill, tokens/s} & \multicolumn{3}{c}{Decode, tokens/s} \\" "\n" r"\cmidrule(lr){2-4}\cmidrule(l){5-7}" "\n" "Context & 488 & 1,951 & 3,901 & 488 & 1,951 & 3,901",
    [[NAME[k], *(f"{m['pre']:.2f}" for m in SW[k]), *(f"{m['dec']:.2f}" for m in SW[k])] for k in SW], "footnotesize")
tab("fit", "lrrrr", r"Stack & $a$, ms & $b$, ms per & \multicolumn{2}{c}{Implied traffic, GB/s} \\" "\n" r" & & 1,000 tokens & at 488 & at 3,901", [[NAME[k] + ("$^{c}$" if k == "bf16" else ""), f"{FT[k][0]:,.0f}", f"{FT[k][1]:.1f}", f"{traffic(k, SW[k][0]):.1f}", f"{traffic(k, SW[k][-1]):.1f}"] for k in SW], "footnotesize")
mem = []
for k in ("bf16", "bf16_kv", "fp16", "q8", "q8_cache", "q4", "q4_im"):
    w, c = weights(k) / GIB, 16384 * kvb(k) / GIB; mem.append((k, w, c, S[k]["rss_gib"]))
tab("memory", "lrrrrr", r"Stack & Weights & KV cache & Sum & Measured & Difference", [[NAME[k], f"{w:.2f}", f"{c:.2f}", f"{w + c:.2f}", f"{r:.2f}", f"${r - w - c:+.2f}$"] for k, w, c, r in mem], "footnotesize")

# ----------------------------------------------------------------- figures
# Black and white print style: white, hatched or solid black fills with black edges, boxed axes, serif type.
INK = "black"
PLAIN, FOCUS, SOLID = (dict(facecolor="white"), dict(facecolor="white", hatch="//////"), dict(facecolor="black"))
EDGE = dict(edgecolor=INK, lw=.8)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": INK, "axes.linewidth": .8, "axes.titlesize": 9.5, "axes.axisbelow": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "hatch.linewidth": .6, "legend.fontsize": 8.5, "legend.frameon": False,
    "pdf.fonttype": 42, "lines.linewidth": 1.1, "lines.color": INK})


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / "figures" / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None}); plt.close(fig)


def hbars(ax, labels, vals, colors, fmt=lambda v: f"{v:.1f}", log=False, sd=None, seeds=None):
    y = range(len(vals)); ax.barh(y, vals, height=.6, facecolor="white", hatch=[c.get("hatch", "") for c in colors], xerr=[s or float("nan") for s in sd] if sd else None, error_kw=dict(ecolor=INK, lw=.9, capsize=2), **EDGE)
    ax.set_yticks(list(y), labels); ax.set_ylim(len(vals) - .45, -.55); ax.tick_params(axis="y", length=0)
    if log: ax.set_xscale("log"); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for i, v in enumerate(vals):
        edge = max([v + ((sd[i] or 0) if sd else 0)] + (seeds[i] if seeds else []))
        if seeds and len(seeds[i]) > 1: ax.plot(seeds[i], [i] * len(seeds[i]), "o", color=INK, ms=3, mec="white", mew=.5)
        ax.annotate(fmt(v), (edge, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)


def stacked(ax, keys, title):
    y = range(len(keys)); p = [S[k]["prefill_total_s"] / 60 for k in keys]; d = [S[k]["decode_total_s"] / 60 for k in keys]
    ax.barh(y, p, height=.6, label="prefill", **SOLID, **EDGE); ax.barh(y, d, left=p, height=.6, label="decode", **PLAIN, **EDGE)
    ax.set_yticks(list(y), [NAME[k] for k in keys]); ax.set_ylim(len(keys) - .45, -.55); ax.tick_params(axis="y", length=0)
    for i, k in enumerate(keys): ax.annotate(f"{p[i] + d[i]:.1f}", (p[i] + d[i], i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set(title=title, xlabel="minutes, task 118", xlim=(0, max(a + b for a, b in zip(p, d)) * 1.25)); ax.legend(loc="upper center", bbox_to_anchor=(.45, -.24), ncol=2)


def acc(ax, items, title, focus=()):
    hh = [H[k] for k, _ in items]
    hbars(ax, [n for _, n in items], [100 * x["turn_acc"] for x in hh], [FOCUS if k in focus else PLAIN for k, _ in items], sd=[100 * x["turn_sd"] if x["turn_sd"] else None for x in hh], seeds=[[100 * z for z in x["turn_seeds"]] for x in hh])
    ax.set(title=title, xlabel="correct turns, %", xlim=(0, 118), xticks=range(0, 101, 25))


# 1. Accepted path on one task
fig, ax = plt.subplots(1, 2, figsize=(6.6, 1.75), sharey=True)
path = [("BF16 baseline", S["bf16"]), ("+ prompt cache", S["bf16_cache"]), ("+ Q8 weights", S["q8_cache"]), ("Tuned Q4, filter, checker", FT118)]
for a, m, t, x in ((ax[0], "wall_min", "Session time, minutes (log)", (10, 2600)), (ax[1], "energy_kj", "Energy, kJ (log)", (5, 900))):
    hbars(a, [n for n, _ in path], [v[m] for _, v in path], [PLAIN] * 3 + [FOCUS], log=True); a.set(title=t, xlim=x)
save(fig, "accepted_path")

# 2. BF16 and FP16
fig, ax = plt.subplots(1, 2, figsize=(6.6, 1.9), sharey=True); ks = ("bf16", "bf16_kv", "bf16_cache", "bf16_kv_cache", "fp16")
hbars(ax[0], [NAME[k] for k in ks], [S[k]["wall_min"] for k in ks], [PLAIN, PLAIN, FOCUS, PLAIN, PLAIN], log=True); ax[0].set(title="Session time, minutes (log)", xlim=(40, 2600))
hbars(ax[1], [NAME[k] for k in ks], [S[k]["energy_kj"] for k in ks], [PLAIN, PLAIN, FOCUS, PLAIN, PLAIN], log=True); ax[1].set(title="Energy, kJ (log)", xlim=(8, 900)); save(fig, "bf16_fp16")

# 3. Requests
fig, ax = plt.subplots(1, 4, figsize=(6.6, 1.75))
for a, k in zip(ax, ("bf16", "bf16_cache", "fp16", "q8_cache")):
    t = RUNS[PI[k]]["sessions"][0]["turns"]; x = range(1, len(t) + 1); p = [v["prefill_ms"] / 6e4 for v in t]; d = [v["decode_ms"] / 6e4 for v in t]
    a.bar(x, p, width=.72, label="prefill", **SOLID, **EDGE); a.bar(x, d, bottom=p, width=.72, label="decode", **PLAIN, **EDGE); a.set(title=NAME[k], xlabel="request", xticks=[1, 5, 10])
ax[0].set_ylabel("minutes (scales differ)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, -.09)); save(fig, "requests")

# 4. Q8 family
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35), width_ratios=[1, 1.15]); stacked(ax[0], ("q8", "q8_cache", "q8_nothink"), "Pi: where the time goes")
acc(ax[1], [("c_nothink", "Thinking off (Colab)"), ("c_q8", "Short outputs (Colab)"), ("short", "Short outputs"), ("long", "Long, no filter"), ("q8_f", "Long, filter"), ("final_q8_checker_nudge", "Long, filter, checker"), ("drop2", "2 blocks removed"), ("drop2r", "2 blocks removed, LoRA")], "Host: Q8 on the test tasks", ("final_q8_checker_nudge",)); save(fig, "q8_family")

# 5. Long trace
fig, ax = plt.subplots(1, 2, figsize=(6.6, 1.8))
for k, st, n in (("q8_full32", dict(ls="-", lw=.7), "full outputs"), ("q8_filter32", dict(ls=(0, (3, 1.2)), lw=1.2), "filter")):
    p = RUNS[PI[k]]["device"]["series"]; X = [v["t_s"] / 60 for v in p]
    ax[0].plot(X, [v["temp_c"] for v in p], color=INK, label=n, **st); m = max(1, len(p) // 90); ax[1].plot(X[::m], [sum(v["power_w"] or 0 for v in p[i:i + m]) / len(p[i:i + m]) for i in range(0, len(p), m)], color=INK, **st)
ax[0].set(title="Chip temperature, °C", xlabel="minutes", ylim=(40, 90)); ax[1].set(title="Rail power, W", xlabel="minutes", ylim=(0, 12)); ax[0].legend(loc="lower right")
save(fig, "long_trace")

# 6. Q4 family
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35), width_ratios=[1, 1.15]); stacked(ax[0], ("q8", "q4", "q4_im"), "Pi, no prompt cache")
acc(ax[1], [("q8_f", "Test: Q8 (reference)"), ("q4_f", "Test: Q4, no imatrix"), ("q4i_f", "Test: Q4, imatrix"), ("q4", "Practice: Q4, imatrix"), ("q4_t256", "Practice: thinking ≤ 256"), ("r3_q4_checker_nudge", "Practice: + checker"), ("r4_ft_q4_checker_nudge", "Practice: + tuning")], "Host: Q4 with the filter", ("r4_ft_q4_checker_nudge",)); save(fig, "q4_family")

# 7. Checker and tuning
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2), width_ratios=[1.25, 1])
acc(ax[0], [("r3_q8_rules", "Q8, rules only"), ("r3_q8_checker_nudge", "Q8, checker"), ("r3_q4_checker_nudge", "Q4, checker"), ("r3_ft_q8_rules", "Tuned Q8, rules only"), ("r3_ft_q8_checker_nudge", "Tuned Q8, checker"), ("r4_ft_q4_checker_nudge", "Tuned Q4, checker")], "Host: practice tasks", ("r3_q8_checker_nudge", "r3_q4_checker_nudge", "r3_ft_q8_checker_nudge", "r4_ft_q4_checker_nudge"))
ft = load("finetune/finetune.json"); tr = ft["train"]; ax[1].plot(range(10, len(tr) + 1), [sum(tr[i - 10:i]) / 10 for i in range(10, len(tr) + 1)], color=INK, lw=.7, label="train, 10 step mean"); ax[1].plot(*zip(*ft["validation"]), color=INK, ls="--", marker="o", mfc="white", ms=4.5, label="validation")
ax[1].set(title="LoRA fine tuning loss", xlabel="step", ylim=(0, .12)); ax[1].legend(loc="lower left"); save(fig, "checker_tuning")

# 8. Final stacks per task
fig, ax = plt.subplots(1, 2, figsize=(6.6, 4.1), sharey=True); ts = list(T8); y = range(len(ts))
for T, st, o, n in ((T8, PLAIN, -.19, "Q8, cache"), (TF, FOCUS, .19, "Tuned Q4, filter, checker")):
    v = [100 * T[t]["ok"] / T[t]["n"] for t in ts]; ax[0].barh([i + o for i in y], v, height=.34, label=n, **st, **EDGE); ax[1].barh([i + o for i in y], [T[t]["min"] for t in ts], height=.34, label=n, **st, **EDGE)
    for i, t in enumerate(ts): ax[0].annotate(f"{T[t]['ok']}/{T[t]['n']}", (v[i], i + o), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5); ax[1].annotate(f"{T[t]['min']:.0f}", (T[t]["min"], i + o), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5)
ax[0].set_yticks(list(y), [tn(t) for t in ts]); ax[0].set_ylim(len(ts) - .4, -.6); ax[0].set(title="Pi: correct turns, %", xlim=(0, 115), xticks=range(0, 101, 25)); ax[1].set(title="Pi: session time, minutes", xlim=(0, 62))
for a in ax: a.tick_params(axis="y", length=0)
hd, lb = ax[0].get_legend_handles_labels(); fig.legend(hd, lb, loc="lower center", ncol=2, bbox_to_anchor=(.55, -.05)); save(fig, "final_tasks")

# 9. Final stacks over time
fig, ax = plt.subplots(1, 2, figsize=(6.6, 1.8))
for k, n, st in (("q8_12", "Q8, cache (one sample per 10 min)", dict(ls="--", lw=1, marker="o", mfc="white", ms=3.5, zorder=3)), ("ft_12", "Tuned Q4, filter, checker", dict(ls="-", lw=.7))):
    p = RUNS[PI[k]]["device"]["series"]; X = [v["t_s"] / 3600 for v in p]; ax[0].plot(X, [v["temp_c"] for v in p], color=INK, label=n, **st)
    ax[1].plot(*zip(*[(v["t_s"] / 3600, v["rss_bytes"] / GIB) for v in p if v.get("rss_bytes")]), color=INK, **st)
ax[0].set(title="Chip temperature, °C", xlabel="hours", ylim=(40, 90)); ax[1].set(title="Server memory, GiB", xlabel="hours", ylim=(0, 7), yticks=range(0, 8, 2))
hd, lb = ax[0].get_legend_handles_labels(); fig.legend(hd, lb, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.1)); save(fig, "final_trace")

# 10. Decode model
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
for k, m, mf, ls in (("bf16_cache", "o", INK, "-"), ("bf16_kv", "o", "white", "--"), ("fp16", "^", INK, "-"), ("q8", "s", "white", "-"), ("q4", "D", INK, ":")):
    X = [v["ctx"] for v in SW[k]]; ax[0].plot(X, [1e3 / v["dec"] for v in SW[k]], color=INK, marker=m, mfc=mf, ms=4.5, ls=ls, label="BF16" if k == "bf16_cache" else NAME[k]); ax[1].plot(X, [traffic(k, v) for v in SW[k]], color=INK, marker=m, mfc=mf, ms=4.5, ls=ls)
ax[1].axhline(NOMINAL_BW / 1e9, color=INK, lw=.8, ls=":"); ax[1].annotate("17.1 GB/s, nominal (not measured)", (488, 17.1), xytext=(0, 3), textcoords="offset points", fontsize=8)
ax[0].set(title="Decode time per token, ms", xlabel="context, tokens", ylim=(0, 1180), xticks=[488, 1951, 3901]); ax[1].set(title="Implied memory traffic, GB/s", xlabel="context, tokens", ylim=(0, 20), xticks=[488, 1951, 3901])
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(.5, -.08)); save(fig, "decode_model")

# 11. Memory
fig, ax = plt.subplots(figsize=(5.8, 1.9)); y = range(len(mem))
w, c, r = [m[1] for m in mem], [m[2] for m in mem], [m[3] for m in mem]
ax.barh(y, w, height=.6, label="weights (file)", **SOLID, **EDGE); ax.barh(y, c, left=w, height=.6, label="KV cache, 16k window", **PLAIN, **EDGE); ax.plot(r, y, "D", color=INK, ms=4.5, mec="white", mew=.6, label="measured peak")
ax.set_yticks(list(y), [NAME[m[0]] for m in mem]); ax.set_ylim(len(mem) - .4, -.6); ax.tick_params(axis="y", length=0); ax.set(xlabel="GiB", xlim=(0, 6.5)); fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, -.09)); save(fig, "memory")

# 12. Pareto: cost of task 118 on the Pi, accuracy on the 12 test tasks (Pi where it exists, else Colab)
P = [("BF16 baseline", S["bf16"], 58, "h"), ("Q8, cache", S["q8_cache"], 2 * S["q8_12"]["turns_ok"], "p"), ("Q4 (no cache)", S["q4"], 58, "h"), ("No thinking", S["q8_nothink"], 46, "h"), ("Tuned Q4,\nfilter, checker", FT118, 2 * S["ft_12"]["turns_ok"], "p")]
OFF = {"BF16 baseline": (-4, 7, "right"), "Q8, cache": (6, 0, "left"), "Q4 (no cache)": (6, -9, "left"), "No thinking": (6, 0, "left"), "Tuned Q4,\nfilter, checker": (7, -4, "left")}
fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.2), sharey=True)
for a, m, t, x, lg in zip(ax, ("wall_min", "energy_kj", "rss_gib"), ("Session, min (log)", "Energy, kJ (log)", "Peak memory, GiB"), ((5, 1500), (2.2, 620), (3.4, 6.3)), (1, 1, 0)):
    if lg: a.set_xscale("log"); a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    front = sorted(((s[m], v) for _, s, v, _ in P if not any(o[m] <= s[m] and u >= v and (o[m], u) != (s[m], v) for _, o, u, _ in P))); a.plot(*zip(*front), color=INK, lw=.8, ls="--")
    for n, s, v, w_ in P:
        a.plot(s[m], v, "o", ms=6, color=INK, mfc=INK if w_ == "p" else "white", mew=1.1); dx, dy, hal = OFF[n]
        if m == "rss_gib" and n != "Tuned Q4,\nfilter, checker" and s[m] > 4.9: dx, dy, hal = (-6, 5, "right") if n == "Q8, cache" else (0, -12, "center")
        a.annotate(n, (s[m], v), xytext=(dx, dy), textcoords="offset points", ha=hal, va="center", fontsize=8)
    a.set(xlabel=t, xlim=x, ylim=(34, 100))
ax[0].set_ylabel("correct turns, %"); save(fig, "pareto")

print(json.dumps(dict(ft118=FT118, q8_118={k: S["q8_cache"][k] for k in ("wall_min", "energy_kj", "rss_gib")}, base={k: S["bf16"][k] for k in ("wall_min", "energy_kj", "rss_gib", "prefill_total_s", "decode_total_s")},
    speed=S["bf16"]["wall_min"] / FT118["wall_min"], energy=S["bf16"]["energy_kj"] / FT118["energy_kj"], speedq8=S["bf16"]["wall_min"] / S["q8_cache"]["wall_min"], energyq8=S["bf16"]["energy_kj"] / S["q8_cache"]["energy_kj"],
    warm=(qn, qw, fn, fw), host_n=len(HOST), chars=(sum(v["raw"] for v in TF.values()), sum(v["sent"] for v in TF.values())),
    decode_share=[(k, round(S[k]["decode_total_s"] / (S[k]["decode_total_s"] + S[k]["prefill_total_s"]), 3)) for k in ("bf16", "q8_cache", "q8_12", "ft_12")]), indent=1))
