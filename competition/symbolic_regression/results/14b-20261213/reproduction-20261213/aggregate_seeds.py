import csv, json, statistics, sys
from pathlib import Path
W = Path.home()/"Documents/Stanford/halo-forecast-pilot-runs/sr-repro"
seeds = {20261214: W/"scores", 20261215: W/"scores-seed-20261215", 20261216: W/"scores-seed-20261216"}
names = {"wine":"Wine Quality","yacht":"Yacht","building":"Building","auto":"Auto MPG","abalone":"Abalone","power":"Power Plant","forest":"Forest Fires","appliances":"Appliances","traffic":"Traffic","co2":"CO2"}
out = {}
for s, d in seeds.items():
    for c in ("original", "sft_grpo"):
        sm = json.load(open(d/c/"summary.json"))
        per = {}
        for t in sm["tasks"]:
            key = t.get("source_task") or t.get("task")
            per[key] = t["selected_test"]["nmse"]
        out[(s, c)] = {"mean": sm["all_tasks"]["mean_selected_nmse"], "per": per}
for (s, c), v in sorted(out.items()):
    nb = [x for k, x in v["per"].items() if k != "building"]
    print(s, c, round(v["mean"], 6), "noB", round(sum(nb)/len(nb), 6) if None not in nb else nb)
for c in ("original", "sft_grpo"):
    m = [out[(s, c)]["mean"] for s in seeds]
    print(c, "mean", round(statistics.mean(m), 6), "sd", round(statistics.stdev(m), 6))
json.dump({f"{s}:{c}": v for (s, c), v in out.items()}, open(W/"three-seed.json", "w"), indent=1)
