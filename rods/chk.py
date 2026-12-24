"""Test of the solvers for the rods against stored numbers, about a minute on a GPU: python chk.py NAME (NAME is only printed). CPU=1 in the environment: without a GPU, several minutes."""
import sys, json, os, subprocess, torch
gpu = torch.cuda.is_available(); print(sys.argv[1], *((torch.cuda.get_device_name(0), "memory %.0f GB" % (torch.cuda.get_device_properties(0).total_memory/1e9)) if gpu else ("none",)), flush=True); bad = not (gpu or os.environ.get("CPU")); f = "check_%s.jsonl" % sys.argv[1]
for nm, cmd, env, want in json.load(open("data/ref.json")):
    if os.path.exists(f): os.remove(f)
    p = subprocess.run([sys.executable]+cmd.replace("OUT", f).split(), env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); o = [json.loads(l) for l in open(f)] if os.path.exists(f) else []; ok = len(o) == len(want)
    for a, b in zip(o, want):
        for k, v in b.items(): x = a[k][0] if isinstance(a[k], list) else a[k]; good = abs(x-v[0]) <= v[1]; ok &= good; print("%s %s %s %.6g, stored %.6g +- %.1g %s" % (sys.argv[1], nm, k, x, *v, "ok" if good else "WRONG"), flush=True)
    if not ok: bad = True; print(sys.argv[1], nm, "FAILED", p.stdout[-1500:], flush=True)
if os.path.exists(f): os.remove(f)
raise SystemExit(int(bad))
