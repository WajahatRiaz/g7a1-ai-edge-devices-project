#!/usr/bin/env python3
"""Rebuild every number, table and figure of the report from the archived results.

Usage: python docs/final_report/scripts/build_assets.py      (needs matplotlib only)
Reads  docs/data/** and writes docs/final_report/{data,tables,figures}. Nothing measured is typed in here,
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
ROOT = OUT.parents[1]
DOCS = ROOT / "docs" / "data"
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
    q8_12="2026-12-19T23-20-58Z", ft_12="2026-12-22T13-16-51.802931Z",
    q4f_12="2026-12-23T15-51-26.253679Z", q4c_12="2026-12-23T19-59-25.352642Z")
SWEEP = dict(bf16="2026-11-29T05-25-53Z", bf16_cache="2026-11-30T13-23-44Z", bf16_kv="2026-12-02T07-54-34Z",
    bf16_kv_cache="2026-12-18T04-08-19.860327Z", fp16="2026-12-01T07-07-46Z", q8="2026-12-01T14-59-32Z",
    q8_cache="2026-12-02T12-37-57Z", q4="2026-12-08T10-19-04Z", q4_im="2026-12-19T07-24-09Z")
NAME = dict(bf16="BF16 baseline", bf16_cache="BF16, cache", fp16="FP16", bf16_kv="BF16, KV q8", bf16_kv_cache="BF16, KV q8, cache",
    q8="Q8", q8_cache="Q8, cache", q8_nothink="Q8, cache, no thinking", q8_full32="Q8, cache, 32k, full outputs",
    q8_filter32="Q8, cache, 32k, filter", q4="Q4", q4_im="Q4, imatrix", q8_12="Q8 + cache", q4f_12="Q4 + filter", q4c_12="Q4 + checker", ft_12="Tuned Q4 + checker")
FOUR = ("q8_12", "q4f_12", "q4c_12", "ft_12")   # the four 12-task runs. All use the prompt cache; "checker" includes the filter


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


T118 = {k: task118(k) for k in FOUR}; FT118 = T118["ft_12"]


def tasks(key):
    o = {}
    for s in RUNS[PI[key]]["sessions"]:
        t = s["turns"]; a = s["accuracy"]
        o[s["task_id"]] = dict(ok=a["turns_ok"], n=a["turns_total"], flag=bool(s["success"]), min=s["session_wall_ms"] / 6e4, req=len(t),
            gen=sum(x["completion_tokens"] for x in t), blocked=sum(len(x.get("blocked_calls") or []) for x in t), nudged=sum(bool(x.get("nudged")) for x in t),
            first_s=t[0]["wall_ms"] / 1e3, first_new=t[0]["tokens_reprocessed"],
            raw=sum(x.get("tool_chars_raw") or 0 for x in t), sent=sum(x.get("tool_chars_sent") or 0 for x in t))
    return o


T12 = {k: tasks(k) for k in FOUR}; T8, TF = T12["q8_12"], T12["ft_12"]
P12 = dict(zip(("q8_12", "ft_12", "q4f_12", "q4c_12"), load("../plots/pareto_12test.json")))
assert all(P12[k]["turns_ok"] == sum(v["ok"] for v in T12[k].values()) for k in FOUR)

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
write_csv("pi_final_tasks.csv", [dict(stack=n, task=t, **v) for n, d in ((NAME[k], T12[k]) for k in FOUR) for t, v in d.items()])
write_csv("host_tests.csv", [{k: ("|".join(map(str, v)) if isinstance(v, list) else v) for k, v in h.items()} for h in HOST])

# ------------------------------------------------------------------ tables
NM = r"\nm"
def tab(name, spec, head, rows, sep=None):
    body = "\n".join(r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows)
    (OUT / "tables" / f"{name}.tex").write_text((f"\\setlength{{\\tabcolsep}}{{{sep}}}\n" if sep else "") + f"\\tblfont\n\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


pm = lambda m, sd: NM if m is None else f"{100 * m:.1f}" + ("" if sd is None else f" $\\pm$ {100 * sd:.1f}")
frac = lambda a, b: NM if a is None else f"{a}/{b}"
bold = lambda c, on=True: [f"\\textbf{{{x}}}" for x in c] if on else c
head = lambda n, t: f"\\multicolumn{{{n}}}{{@{{}}l}}{{\\textit{{{t}}}}} \\\\"
THR = {"none": "no", "soft_temp_limit": "soft limit"}

# Table: every stack on task 118
def pirow(k, on=False):
    s = S[k]
    return bold([NAME[k], f"{s['wall_min']:.1f}", f"{s['first_s']:,.0f}", f"{s['prefill_med_s']:,.1f}", f"{s['decode_med_s']:.1f}", f"{s['rss_gib']:.2f}", f"{s['energy_kj']:.1f}",
        f"{s['temp_c']:.0f}", THR.get(s["throttled"], "yes"), frac(s["calls_ok"], s["calls"]), frac(s["turns_ok"], s["turns"])], on)
def firstrow(k, on=False):
    x = T118[k]; s = next(s for s in RUNS[PI[k]]["sessions"] if s["task_id"].endswith("_118")); t = s["turns"]
    return bold([NAME[k], f"{x['wall_min']:.1f}", f"{t[0]['wall_ms'] / 1e3:,.0f}", f"{median(v['prefill_ms'] for v in t) / 1e3:.1f}", f"{median(v['decode_ms'] for v in t) / 1e3:.1f}", f"{x['rss_gib']:.2f}", f"{x['energy_kj']:.1f}",
        NM, NM, frac(s["calls_ok"], s["calls_total"]), frac(s["accuracy"]["turns_ok"], s["accuracy"]["turns_total"])], on)
tab("pi_118", "l" + "r" * 7 + "lrr", r"Stack & Session & First call, & Prefill & Decode & Peak & Energy & Max. & Throttled & Valid & Correct \\" "\n" r" & min & cold, s & s & s & GiB & kJ & \textdegree C & & calls & turns",
    [head(11, "BF16 and FP16 weights")] + [pirow(k, k == "bf16_cache") for k in ("bf16", "bf16_cache", "bf16_kv", "bf16_kv_cache", "fp16")]
    + [r"\addlinespace[2pt]", head(11, "Q8 weights")] + [pirow(k, k == "q8_cache") for k in ("q8", "q8_cache", "q8_nothink")]
    + [r"\addlinespace[2pt]", head(11, "Q4 weights, no prompt cache")] + [pirow(k) for k in ("q4", "q4_im")]
    + [r"\addlinespace[2pt]", head(11, "Q4 weights, prompt cache and filter (first task of each 12-task run)")] + [firstrow(k, k == "ft_12") for k in FOUR[1:]], "5pt")

# Table: every host test
rows, last = [], None
for h in HOST:
    if h["group"] != last:
        rows += ([r"\addlinespace[1.5pt]"] if last else []) + [head(10, h["group"])]; last = h["group"]
    on = h["verdict"] == "to Pi"
    rows.append([h["id"], h["machine"], bold([h["setup"]], on)[0], h["split"], h["window"], str(h["seeds"]), pm(h["turn_acc"], h["turn_sd"]), pm(h["session_acc"], h["session_sd"]), NM if h["generated"] is None else f"{h['generated']:,.0f}", bold([h["verdict"]], on)[0]])
tab("host_all", "lllllrrrrl", r"ID & Machine & Setup & Tasks & Window & Seeds & Correct turns, \% & Sessions, \% & Tokens per session & Outcome", rows, "5pt")

a, b = S["q8_full32"], S["q8_filter32"]
tab("pi_long", "lrr", " & Full outputs & Filter", [["Outcome", "overflow, failed", "4/4 turns"], ["Session, min", f"{a['wall_min']:.1f}", f"{b['wall_min']:.1f}"],
    ["Largest prompt, tokens", f"{a['max_prompt']:,}", f"{b['max_prompt']:,}"], ["Peak memory, GiB", f"{a['rss_gib']:.2f}", f"{b['rss_gib']:.2f}"], ["Energy, kJ", f"{a['energy_kj']:.1f}", f"{b['energy_kj']:.1f}"],
    ["Maximum temperature, \\textdegree C", f"{a['temp_c']:.1f}", f"{b['temp_c']:.1f}"], ["Throttled", "yes", "no"]])

# Table: the four 12-task runs
def finals(k):
    s, T = S[k], T12[k]; warm = [v["first_s"] for v in T.values() if v["first_new"] < 100]; cold = [v["first_s"] for v in T.values() if v["first_new"] > 5000]
    return dict(s, min=sum(v["min"] for v in T.values()), warm=median(warm), n_warm=len(warm), cold=cold[0], stopped=sum(v["blocked"] for v in T.values()), nudged=sum(v["nudged"] for v in T.values()), avg=P12[k]["temp_c_avg"])
F = {k: finals(k) for k in FOUR}; base = S["bf16"]
def line(n, first, f, best=None): return [n, first] + [bold([f(k, F[k])], k == best)[0] for k in FOUR]
tab("pi_final", "l" + "r" * 5, r" & BF16 & Q8 + & Q4 + & Q4 + & Tuned Q4 \\" "\n" r" & baseline & cache & filter & checker & + checker", [
    head(6, "Accuracy, 12 test tasks and 50 turns"),
    line("Correct turns", r"29 (58\%)$^{a}$", lambda k, s: f"{s['turns_ok']} ({2 * s['turns_ok']}\\%)", "ft_12"),
    line("Sessions, every turn correct", "3$^{a}$", lambda k, s: str(s["sessions_strict"]), "ft_12"),
    line("Valid calls", NM, lambda k, s: f"{s['calls_ok']}/{s['calls']}"),
    line("Calls stopped, forced retries", NM, lambda k, s: NM if "filter" in NAME[k] or k == "q8_12" else f"{s['stopped']}, {s['nudged']}"),
    r"\addlinespace[2pt]", head(6, "Cost of all 12 test tasks"),
    line("Total time, h", NM, lambda k, s: f"{s['min'] / 60:.2f}", "q4f_12"), line("Mean session, min", NM, lambda k, s: f"{s['min'] / 12:.1f}", "q4f_12"),
    line("Energy, kJ", NM, lambda k, s: f"{s['energy_kj']:.1f}" + ("$^{b}$" if k == "q8_12" else ""), "q4f_12"), line("Energy per session, kJ", NM, lambda k, s: f"{s['energy_kj'] / 12:.1f}" + ("$^{b}$" if k == "q8_12" else ""), "q4f_12"),
    line("Requests", NM, lambda k, s: str(s["requests"])), line("Tokens written", NM, lambda k, s: f"{s['generated']:,}"),
    line("Decode, tokens/s", NM, lambda k, s: f"{s['generated'] / s['decode_total_s']:.2f}", "q4f_12"),
    line("First call, cold / warm, s", NM, lambda k, s: f"{s['cold']:.0f} / {s['warm']:.0f}"),
    line("Peak memory, GiB", NM, lambda k, s: f"{s['rss_gib']:.2f}", "q4c_12"),
    line("Mean / maximum temperature, \\textdegree C", NM, lambda k, s: f"{s['avg']:.0f} / {s['temp_c']:.0f}"),
    line("Thermal flags", NM, lambda k, s: {"none": "none$^{b}$", "soft_temp_limit": "soft limit"}.get(s["throttled"], "throttled")),
    r"\addlinespace[2pt]", head(6, "Cost of task 118 alone, on a fresh server"),
    ["Session, min", f"{base['wall_min']:.1f}", f"{S['q8_cache']['wall_min']:.1f}"] + [f"{T118[k]['wall_min']:.1f}" for k in FOUR[1:]],
    ["Energy, kJ", f"{base['energy_kj']:.1f}", f"{S['q8_cache']['energy_kj']:.1f}$^{{b}}$"] + [f"{T118[k]['energy_kj']:.1f}" for k in FOUR[1:]],
    ["Peak memory, GiB", f"{base['rss_gib']:.2f}", f"{S['q8_cache']['rss_gib']:.2f}"] + [f"{T118[k]['rss_gib']:.2f}" for k in FOUR[1:]]], "7pt")

tn = lambda t: t.replace("multi_turn_long_context_", "BFCL ").replace("long_extra_01_early_price", "Early price").replace("long_extra_02_early_order_id", "Early order ID")
cell = lambda v: (lambda x: f"\\textbf{{{x}}}" if v["ok"] == v["n"] else x)(f"{v['ok']}/{v['n']}")
tab("pi_tasks", "lrrrr", r" & Q8 + & Q4 + & Q4 + & Tuned Q4 \\" "\n" r"Task & cache & filter & checker & + checker", [[tn(t)] + [cell(T12[k][t]) for k in FOUR] for t in T8] + [r"\midrule", ["All turns"] + [f"{F[k]['turns_ok']}/50" for k in FOUR], ["Sessions"] + [f"{F[k]['sessions_strict']}/12" for k in FOUR]])

# Table: sweep and fit
tab("sweep", "l" + "r" * 10, r" & \multicolumn{3}{c}{Prefill, tokens/s} & \multicolumn{3}{c}{Decode, tokens/s} & \multicolumn{2}{c}{Fit $\tau=a+bn$} & \multicolumn{2}{c}{Traffic, GB/s} \\" "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}" "\n" r"Context, tokens & 488 & 1951 & 3901 & 488 & 1951 & 3901 & $a$, ms & $b$, ms/1000 & 488 & 3901",
    [[NAME[k] + ("$^{c}$" if k == "bf16" else ""), *(f"{m['pre']:.2f}" for m in SW[k]), *(f"{m['dec']:.2f}" for m in SW[k]), f"{FT[k][0]:,.0f}", f"{FT[k][1]:.1f}", f"{traffic(k, SW[k][0]):.1f}", f"{traffic(k, SW[k][-1]):.1f}"] for k in SW], "5pt")
mem = [(k, weights(k) / GIB, 16384 * kvb(k) / GIB, S[k]["rss_gib"]) for k in ("bf16", "bf16_kv", "fp16", "q8", "q8_cache", "q4", "q4_im")]

# Energy per generated token. The values come from scripts/energy_per_token.py; they are stored in run order, so match them to turns in that order.
ORDER = ("_118", "_145", "_107", "_127", "_120", "_132", "_146", "_131", "_138", "_100", "early_price", "early_order_id")
EN = {}
for x, k in zip(load("../plots/energy_per_token.json")["stacks"], ("q8_12", "ft_12", "q4f_12", "q4c_12")):
    ss = sorted(RUNS[PI[k]]["sessions"], key=lambda s: next(i for i, o in enumerate(ORDER) if s["task_id"].endswith(o)))
    n = [t["completion_tokens"] for s in ss for t in s["turns"]]; assert abs(sum(a * b for a, b in zip(n, x["values"])) / 1e3 - S[k]["energy_kj"]) < .1, k
    EN[k] = dict(x, tokens=n)
RHO = {k: row[-1] for k, row in zip(("q8_12", "ft_12", "q4f_12", "q4c_12"), load("../plots/corr_length_energy.json")["pearson_r"])}
tab("energy", "lrrrrr", r" & & \multicolumn{3}{c}{J per generated token} & \\" "\n" r"\cmidrule(lr){3-5}" "\n" r"Stack & Requests & Median & Mean $\pm$ SD & Whole run & $r$", [[NAME[k], str(EN[k]["n"]), f"{EN[k]['median']:.2f}", f"{EN[k]['mean']:.2f} $\\pm$ {EN[k]['std']:.2f}", f"{EN[k]['exam_j_per_token']:.2f}", f"{RHO[k]:.2f}"] for k in FOUR], "4pt")

# ----------------------------------------------------------------- figures
# Black and white print style at final IEEE width (3.5 in column, 7.16 in page): white, hatched or solid black fills with black edges, boxed axes, serif type.
COL, FULL, INK = 3.5, 7.16, "#08306B"
SC = dict(q8_12="#9ECAE1", q4f_12="#6BAED6", q4c_12="#2171B5", ft_12="#08306B")
PLAIN, FOCUS, SOLID = dict(facecolor="#DEEBF7"), dict(facecolor="#6BAED6", hatch="//////"), dict(facecolor="#2171B5")
EDGE = dict(edgecolor=INK, lw=.7)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.edgecolor": "black", "axes.linewidth": .7, "axes.titlesize": 9, "axes.axisbelow": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "hatch.linewidth": .5, "legend.fontsize": 8.5, "legend.frameon": False,
    "pdf.fonttype": 42, "lines.linewidth": 1, "lines.color": INK})
STY = dict(q8_12=dict(ls="--", marker="o", mfc="white"), q4f_12=dict(ls=":", marker="^", mfc="white"), q4c_12=dict(ls="-.", marker="s", mfc="white"), ft_12=dict(ls="-", marker="o", mfc=INK))
plain_log = lambda ax: (ax.set_xscale("log"), ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")), ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()))
note = lambda ax, t, xy, d=(4, 0), **k: ax.annotate(t, xy, xytext=d, textcoords="offset points", va=k.pop("va", "center"), fontsize=8, **k)


def save(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=.01, metadata={"CreationDate": None}); plt.close(fig)


def new(w, h, *shape, **k): return plt.subplots(*(shape or (1, 1)), figsize=(w, h), layout="constrained", **k)


def hbars(ax, labels, vals, focus, fmt=lambda v: f"{v:.1f}", log=False, sd=None, seeds=None):
    y = range(len(vals)); ax.barh(y, vals, height=.62, color=["#6BAED6" if f else "#C6DBEF" for f in focus], hatch=["//////" if f else "" for f in focus], xerr=[s or float("nan") for s in sd] if sd else None, error_kw=dict(ecolor=INK, lw=.8, capsize=1.8), **EDGE)
    ax.set_yticks(list(y), labels); ax.set_ylim(len(vals) - .4, -.6); ax.tick_params(axis="y", length=0)
    if log: plain_log(ax)
    for i, v in enumerate(vals):
        edge = max([v + ((sd[i] or 0) if sd else 0)] + (seeds[i] if seeds else []))
        if seeds and len(seeds[i]) > 1: ax.plot(seeds[i], [i] * len(seeds[i]), "o", color=INK, ms=2.8, mec="white", mew=.4)
        note(ax, fmt(v), (edge, i))


def acc(ax, items, title, focus=()):
    hh = [H[k] for k, _ in items]
    hbars(ax, [n for _, n in items], [100 * x["turn_acc"] for x in hh], [k in focus for k, _ in items], sd=[100 * x["turn_sd"] if x["turn_sd"] else None for x in hh], seeds=[[100 * z for z in x["turn_seeds"]] for x in hh])
    ax.set(title=title, xlabel="correct turns, %", xlim=(0, 122), xticks=range(0, 101, 25))


# 1. All stacks on task 118: time, energy, memory
ks = ["bf16", "bf16_cache", "bf16_kv", "bf16_kv_cache", "fp16", "q8", "q8_cache", "q8_nothink", "q4", "q4_im"]; kept = {"bf16_cache", "q8_cache", "ft_12"}
lab = [NAME[k] for k in ks] + [NAME[k] for k in FOUR[1:]]; al = ks + list(FOUR[1:]); val = lambda k, m: (S[k] if k in ks else T118[k])[m]
fig, ax = new(FULL, 2.75, 1, 3, sharey=True)
for a, m, t, x in zip(ax, ("wall_min", "energy_kj", "rss_gib"), ("Session time, min (log scale)", "Energy, kJ (log scale)", "Peak memory, GiB"), ((4, 4000), (2, 1700), (0, 7.4))):
    hbars(a, lab, [val(k, m) for k in al], [k in kept for k in al], log=m != "rss_gib", fmt=(lambda v: f"{v:.2f}") if m == "rss_gib" else (lambda v: f"{v:.1f}")); a.set(title=t, xlim=x)
    for y in (4.5, 7.5): a.axhline(y, color=INK, lw=.5, ls=":")
save(fig, "task118")

# 2. Requests
fig, ax = new(FULL, 1.75, 1, 4)
for a, k in zip(ax, ("bf16", "bf16_cache", "fp16", "q8_cache")):
    t = RUNS[PI[k]]["sessions"][0]["turns"]; x = range(1, len(t) + 1); p = [v["prefill_ms"] / 6e4 for v in t]; d = [v["decode_ms"] / 6e4 for v in t]
    a.bar(x, p, width=.72, label="prefill", **SOLID, **EDGE); a.bar(x, d, bottom=p, width=.72, label="decode", **PLAIN, **EDGE); a.set(title=NAME[k], xlabel="request", xticks=[1, 5, 10])
ax[0].set_ylabel("minutes (scales differ)"); ax[3].legend(loc="upper right"); save(fig, "requests")

# 3. Host ablations and LoRA loss
fig, ax = new(FULL, 2.2, 1, 3, width_ratios=[1.1, 1.1, .8])
acc(ax[0], [("long", "Q8, full outputs"), ("q8_f", "Q8, filter"), ("q4_f", "Q4, filter"), ("q4i_f", "Q4 imatrix, filter"), ("final_q8_checker_nudge", "Q8, checker"), ("drop2", "Q8, 2 blocks cut"), ("drop2r", "same, LoRA")], "(a) Test tasks", ("final_q8_checker_nudge",))
acc(ax[1], [("q4", "Q4, filter"), ("q4_t256", "Q4, thinking ≤ 256"), ("r3_q8_rules", "Q8, rules only"), ("r3_q8_checker_nudge", "Q8, checker"), ("r3_q4_checker_nudge", "Q4, checker"), ("r3_ft_q8_checker_nudge", "Tuned Q8, checker"), ("r4_ft_q4_checker_nudge", "Tuned Q4, checker")], "(b) Practice tasks", ("r3_q8_checker_nudge", "r3_q4_checker_nudge", "r3_ft_q8_checker_nudge", "r4_ft_q4_checker_nudge"))
ft = load("finetune/finetune.json"); tr = ft["train"]; ax[2].plot(range(10, len(tr) + 1), [sum(tr[i - 10:i]) / 10 for i in range(10, len(tr) + 1)], color="#6BAED6", lw=.7, label="training"); ax[2].plot(*zip(*ft["validation"]), color=INK, ls="--", marker="o", mfc="white", ms=4, label="validation")
ax[2].set(title="(c) LoRA loss", xlabel="step", ylim=(0, .12)); ax[2].legend(loc="lower left"); save(fig, "host")

# 4. Long trace
fig, ax = new(COL, 2.7, 2, 1, sharex=True)
for k, st, n in (("q8_full32", dict(ls="-", lw=.6, color="#6BAED6"), "full outputs"), ("q8_filter32", dict(ls=(0, (3, 1.2)), lw=1.1, color="#08306B"), "filter")):
    p = RUNS[PI[k]]["device"]["series"]; X = [v["t_s"] / 60 for v in p]
    ax[0].plot(X, [v["temp_c"] for v in p], label=n, **st); m = max(1, len(p) // 90); ax[1].plot(X[::m], [sum(v["power_w"] or 0 for v in p[i:i + m]) / len(p[i:i + m]) for i in range(0, len(p), m)], **st)
ax[0].set(ylabel="chip, °C", ylim=(40, 92)); ax[1].set(ylabel="rail power, W", xlabel="minutes", ylim=(0, 12)); ax[0].legend(loc="lower right"); save(fig, "long_trace")

# 5. Pareto plots of the 12-task runs
SHORT = {"q8_12": "Q8 + cache", "q4f_12": "Q4 + filter", "q4c_12": "Q4 + checker", "ft_12": "Tuned Q4 + checker"}
AX = [("time, h", lambda k: F[k]["min"] / 60, (3.95, 5.15), 1), ("energy, kJ", lambda k: F[k]["energy_kj"], (95, 124), 1), ("peak memory, GiB", lambda k: F[k]["rss_gib"], (5.42, 6.09), 1),
      ("mean temperature, °C", lambda k: F[k]["avg"], (67.6, 70.6), 1), ("decode, tokens/s", lambda k: F[k]["generated"] / F[k]["decode_total_s"], (1.66, 1.97), -1)]
PO = [dict(q8_12=(0, -9, "center"), q4f_12=(6, 0, "left"), q4c_12=(7, -5, "left"), ft_12=(8, 9, "right")), dict(q8_12=(5, -7, "left"), q4f_12=(6, 0, "left"), q4c_12=(7, -5, "left"), ft_12=(8, 9, "right")),
      dict(q8_12=(-2, -9, "center"), q4f_12=(6, 0, "left"), q4c_12=(-1, -9, "left"), ft_12=(0, 9, "center")), dict(q8_12=(2, -9, "left"), q4f_12=(5, 5, "left"), q4c_12=(7, -2, "left"), ft_12=(8, 9, "right")),
      dict(q8_12=(0, -9, "left"), q4f_12=(-6, 0, "right"), q4c_12=(-6, -5, "right"), ft_12=(-8, 9, "center"))]
FRONT = {}
fig, ax = new(FULL, 3.5, 2, 3, sharey=True); ax = ax.ravel()
for a, (t, g, x, sign), off in zip(ax, AX, PO):
    pts = {k: (g(k), 2 * F[k]["turns_ok"]) for k in FOUR}
    front = [k for k in FOUR if not any(sign * pts[o][0] <= sign * pts[k][0] and pts[o][1] >= pts[k][1] and pts[o] != pts[k] for o in FOUR)]; FRONT[t] = front
    a.plot(*zip(*sorted((pts[k] for k in front), key=lambda q: q[1])), color="#6BAED6", lw=.8, ls="--")
    for k in FOUR: a.plot(*pts[k], "o", ms=5.5, color=INK, mfc=INK if k in front else "white", mew=1); note(a, SHORT[k], pts[k], off[k][:2], ha=off[k][2], linespacing=.9)
    a.set(xlabel=t, xlim=x, ylim=(52, 104), yticks=range(60, 101, 10))
for i in (0, 3): ax[i].set_ylabel("correct turns, %")
ax[2].tick_params(labelbottom=True); ax[5].axis("off")
ax[5].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=INK, ms=5.5, label="on the Pareto front"), plt.Line2D([], [], marker="o", ls="", color=INK, mfc="white", ms=5.5, label="dominated"), plt.Line2D([], [], color="#6BAED6", lw=.8, ls="--", label="Pareto front")], loc="center")
save(fig, "pareto12")

# 6. Pareto plots of task 118: all formats. Accuracy is from the 12 test tasks, on the Pi (p) where it exists, else on Colab (h)
P = [("BF16", S["bf16"], 58, "h"), ("Q8 + cache", S["q8_cache"], 74, "p"), ("Q4, no cache", S["q4"], 58, "h"), ("No thinking", S["q8_nothink"], 46, "h"), ("Q4 + filter", T118["q4f_12"], 60, "p"), ("Q4 + checker", T118["q4c_12"], 82, "p"), ("Tuned Q4 + checker", FT118, 92, "p")]
assert [v for *_, v, w_ in P if w_ == "p"] == [2 * F[k]["turns_ok"] for k in ("q8_12", "q4f_12", "q4c_12", "ft_12")]
OFF = {"BF16": (0, 8, "center"), "Q8 + cache": (6, 0, "left"), "Q4, no cache": (6, -5, "left"), "No thinking": (6, -1, "left"), "Q4 + filter": (6, 5, "left"), "Q4 + checker": (6, -3, "left"), "Tuned Q4 + checker": (4, 7, "left")}
fig, ax = new(FULL, 2.1, 1, 3, sharey=True); FRONT118 = {}
for a, m, t, x in zip(ax, ("wall_min", "energy_kj", "rss_gib"), ("session time, min (log scale)", "energy, kJ (log scale)", "peak memory, GiB"), ((5, 1700), (2.2, 700), (3.15, 6.2))):
    if m != "rss_gib": plain_log(a)
    front = [n for n, s, v, _ in P if not any(o[m] <= s[m] and u >= v and (o[m], u) != (s[m], v) for _, o, u, _ in P)]; FRONT118[m] = front
    a.plot(*zip(*sorted((s[m], v) for n, s, v, _ in P if n in front)), color="#6BAED6", lw=.8, ls="--")
    for n, s, v, w_ in P:
        dx, dy, hal = OFF[n]
        if m == "rss_gib": dx, dy, hal = {"No thinking": (0, -9, "center"), "Q4, no cache": (0, -9, "center"), "Q4 + filter": (6, 5, "left")}.get(n, (dx, dy, hal))
        a.plot(s[m], v, "o", ms=5.5, color=INK, mfc=INK if w_ == "p" else "white", mew=1); note(a, n, (s[m], v), (dx, dy), ha=hal)
    a.set(xlabel=t, xlim=x, ylim=(35, 102))
ax[0].set_ylabel("correct turns, %"); save(fig, "pareto118")

# 7. The four 12-task runs over time
fig, ax = new(FULL, 1.95, 1, 2)
for k, n, st in (("q8_12", "Q8 + cache (one sample per 10 min)", dict(ls="--", lw=.9, marker="o", mfc="white", ms=3, zorder=3, color="#6BAED6")), ("ft_12", "Tuned Q4 + checker", dict(ls="-", lw=.6, color="#08306B"))):
    p = RUNS[PI[k]]["device"]["series"]; ax[0].plot([v["t_s"] / 3600 for v in p], [v["temp_c"] for v in p], label=n, **st)
for k in FOUR:
    p = [(v["t_s"] / 3600, v["rss_bytes"] / GIB) for v in RUNS[PI[k]]["device"]["series"] if v.get("rss_bytes")]; ax[1].plot(*zip(*p), color=SC[k], lw=.9, ms=3.4, markevery=max(1, len(p) // 9), label=NAME[k], **STY[k])
ax[0].set(title="(a) Chip temperature, °C", xlabel="hours", ylim=(40, 92)); ax[1].set(title="(b) Server memory, GiB", xlabel="hours", ylim=(0, 7), yticks=range(0, 8, 2)); ax[0].legend(loc="lower right"); ax[1].legend(loc="lower right", ncol=2); save(fig, "trace12")

# 8. Decode model
fig, ax = new(FULL, 2.1, 1, 2)
for (k, m, mf, ls), C in zip((("bf16_cache", "o", INK, "-"), ("bf16_kv", "o", "white", "--"), ("fp16", "^", INK, "-"), ("q8", "s", "white", "-"), ("q4", "D", INK, ":")), ("#08306B", "#4292C6", "#2171B5", "#6BAED6", "#08519C")):
    X = [v["ctx"] for v in SW[k]]; ax[0].plot(X, [1e3 / v["dec"] for v in SW[k]], color=C, marker=m, mfc=(C if mf == INK else "white"), ms=4, ls=ls, label="BF16" if k == "bf16_cache" else NAME[k]); ax[1].plot(X, [traffic(k, v) for v in SW[k]], color=C, marker=m, mfc=(C if mf == INK else "white"), ms=4, ls=ls)
ax[1].axhline(NOMINAL_BW / 1e9, color=INK, lw=.7, ls=":"); note(ax[1], "17.1 GB/s, nominal (not measured)", (488, 17.1), (0, 6))
ax[0].set(title="(a) Decode time per token, ms", xlabel="context, tokens", ylim=(0, 1180), xticks=[488, 1951, 3901]); ax[1].set(title="(b) Implied memory traffic, GB/s", xlabel="context, tokens", ylim=(0, 20), xticks=[488, 1951, 3901])
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=5); save(fig, "decode_model")

# 9. Memory
fig, ax = new(COL, 2.1); y = range(len(mem)); w, c, r = [m[1] for m in mem], [m[2] for m in mem], [m[3] for m in mem]
ax.barh(y, w, height=.6, label="weights", **SOLID, **EDGE); ax.barh(y, c, left=w, height=.6, label="KV cache, 16k", **PLAIN, **EDGE); ax.plot(r, y, "D", color=INK, ms=4.2, mec="white", mew=.5, label="measured peak")
ax.set_yticks(list(y), [NAME[m[0]] for m in mem]); ax.set_ylim(len(mem) - .4, -.6); ax.tick_params(axis="y", length=0); ax.set(xlabel="GiB", xlim=(0, 6.5)); fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, columnspacing=1, handletextpad=.4); save(fig, "memory")

# 10. Energy per token
fig, ax = new(FULL, 2.1, 1, 2, width_ratios=[1, 1.25])
ax[0].boxplot([EN[k]["values"] for k in FOUR], tick_labels=["Q8 +\ncache", "Q4 +\nfilter", "Q4 +\nchecker", "Tuned Q4\n+ checker"], widths=.5, patch_artist=True, boxprops=dict(lw=.8, facecolor="#C6DBEF", edgecolor=INK), medianprops=dict(color=INK, lw=1.6), whiskerprops=dict(lw=.8), capprops=dict(lw=.8), flierprops=dict(marker="o", ms=2.6, mfc="white", mew=.6))
for k in FOUR: ax[1].plot(EN[k]["tokens"], EN[k]["values"], ls="", color=SC[k], marker=STY[k]["marker"], mfc=STY[k]["mfc"], ms=3, mew=.6, label=NAME[k])
for a in ax: a.set_yscale("log"); a.set_yticks([3, 5, 10, 30, 100], ["3", "5", "10", "30", "100"]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_ylim(2.4, 120)
plain_log(ax[1]); ax[0].set(title="(a) Distribution over requests", ylabel="J per generated token"); ax[1].set(title="(b) Against the length of the answer", xlabel="tokens generated in the request"); ax[1].legend(loc="upper right"); save(fig, "energy")

show = ("min", "energy_kj", "rss_gib", "avg", "temp_c", "generated", "requests", "max_prompt", "cold", "warm", "n_warm", "stopped", "nudged", "throttled")
print(json.dumps(dict(final={k: {m: F[k][m] for m in show} | dict(decode_share=F[k]["decode_total_s"] / (F[k]["decode_total_s"] + F[k]["prefill_total_s"]), raw=sum(v["raw"] for v in T12[k].values()), sent=sum(v["sent"] for v in T12[k].values())) for k in FOUR},
    task118=T118, front=FRONT, front118=FRONT118, speed=S["bf16"]["wall_min"] / FT118["wall_min"], energy=S["bf16"]["energy_kj"] / FT118["energy_kj"]), indent=1))
