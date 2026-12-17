"""Rebuild the FEAD stopping-policy decisions (Table 6) from the stored Schur trajectories."""
import csv
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / "data" / "recorded"
def main():
    history = json.loads((data / "elastic_history.json").read_text())
    with (data / "elastic_stopping.csv").open(newline="") as f:
        recorded = list(csv.DictReader(f))
    out = []
    for r in recorded:
        a, b = [history[r["mesh"]][str(float(r[k]))] for k in ("da", "db")]
        mode, region = r["rule"], r["region"]
        for i in range(max(len(a), len(b))):
            x, y = a[min(i, len(a)-1)], b[min(i, len(b)-1)]
            qa, la, ha, _ = x[region]
            qb, lb, hb, _ = y[region]
            lo, hi = lb-ha, hb-la
            if mode == "global":
                ok = all(p["global_relative"] is not None and p["global_relative"] <= .005 for p in (x,y))
            elif mode == "local":
                ok = lo > 0 or hi < 0 or hi-lo <= .005
            else:
                ok = max(x["relative_residual"], y["relative_residual"]) <= float(mode)
            if not ok:
                continue
            sign = "positive" if lo>0 else "negative" if hi<0 else "unresolved"
            assert i == int(r["update_round"]) and sign == r["certified_sign"], r
            assert x["pcg_completed"] + y["pcg_completed"] == int(r["pcg_completed"]), r
            assert abs(lo-float(r["lo"])) < 1e-12 and abs(hi-float(r["hi"])) < 1e-12, r
            g = "Equal" if r["da"] == r["db"] else "Wide" if (float(r["da"]),float(r["db"])) == (.75,1.25) else "Near tie"
            out.append((mode,g,i,sign,x["pcg_completed"]+y["pcg_completed"]))
            break
        else:
            raise RuntimeError(f"No recorded stop meets gate: {r}")
    writer=csv.writer(sys.stdout)
    writer.writerow(["rule","group","certified","cases","min_round","max_round","min_pcg","max_pcg"])
    for mode in ("global","0.01","0.001","1e-06","1e-08","local"):
        group_rows=[t for t in out if t[0]==mode]
        for group in ("Wide","Near tie","Equal"):
            rs=[t for t in group_rows if t[1]==group]
            writer.writerow([mode,group,sum(t[3]!="unresolved" for t in rs),len(rs),min(t[2] for t in rs),max(t[2] for t in rs),min(t[4] for t in rs),max(t[4] for t in rs)])
        writer.writerow([mode,"All","","","","",min(t[4] for t in group_rows),max(t[4] for t in group_rows)])
    print(f"Verified {len(out)} archived stopping decisions",file=sys.stderr)
if __name__ == "__main__":
    main()
