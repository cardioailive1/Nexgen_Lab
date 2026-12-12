#!/usr/bin/env python3
"""Ramp concurrency against a NexGen endpoint and report latency / throughput, so plan limits
(requests/min, concurrent) can be set from measured capacity instead of guesses.

  export NEXGEN_URL=https://<endpoint>/v1/chat/completions   # or the gateway URL
  export NEXGEN_TOKEN=<endpoint token>        # read from env; never pass tokens on the command line
  python loadtest.py --model nexgen-pro-v1 --levels 1,2,4,8,16,32 --requests-per-level 16
"""
import argparse, json, os, statistics, sys, threading, time, urllib.request, urllib.error

PROMPT = "Explain in about 150 words how a hospital can reduce readmissions for heart-failure patients."

def one(url, token, model, max_tokens):
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 0.3,
                       "messages": [{"role": "user", "content": PROMPT}]}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
        u = d.get("usage", {})
        out = u.get("completion_tokens") or u.get("output_tokens") or 0
        return time.time() - t, out, None
    except urllib.error.HTTPError as e:
        return time.time() - t, 0, "HTTP %d" % e.code
    except Exception as e:
        return time.time() - t, 0, type(e).__name__

def level(url, token, model, conc, n, max_tokens):
    results, lock, idx = [], threading.Lock(), [0]
    def worker():
        while True:
            with lock:
                if idx[0] >= n: return
                idx[0] += 1
            r = one(url, token, model, max_tokens)
            with lock: results.append(r)
    t0 = time.time()
    ts = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in ts]; [t.join() for t in ts]
    wall = time.time() - t0
    ok = [r for r in results if not r[2]]
    lat = sorted(r[0] for r in ok)
    return {"conc": conc, "ok": len(ok), "fail": len(results) - len(ok),
            "p50": statistics.median(lat) if lat else None, "p95": lat[int(len(lat) * .95) - 1] if lat else None,
            "tok_s": sum(r[1] for r in ok) / wall, "req_min": len(ok) / wall * 60}

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--url", default=os.environ.get("NEXGEN_URL"))
    a.add_argument("--model", default="nexgen-pro-v1")
    a.add_argument("--levels", default="1,2,4,8,16,32")
    a.add_argument("--requests-per-level", type=int, default=16)
    a.add_argument("--max-tokens", type=int, default=256)
    a.add_argument("--max-p95", type=float, default=30.0, help="seconds; highest level under this is 'safe'")
    a = a.parse_args()
    token = os.environ.get("NEXGEN_TOKEN")
    if not a.url or not token: sys.exit("Set NEXGEN_URL and NEXGEN_TOKEN in the environment.")
    safe, rows = None, []
    print("conc  ok fail   p50s   p95s  tok/s  req/min")
    for c in [int(x) for x in a.levels.split(",")]:
        r = level(a.url, token, a.model, c, max(a.requests_per_level, c), a.max_tokens); rows.append(r)
        f = lambda v: "   -  " if v is None else "%6.1f" % v
        print("%4d %3d %4d %s %s %6.1f %8.1f" % (c, r["ok"], r["fail"], f(r["p50"]), f(r["p95"]), r["tok_s"], r["req_min"]))
        if r["fail"] == 0 and r["p95"] is not None and r["p95"] <= a.max_p95: safe = r
        elif r["fail"]: break
    if safe:
        print("\nSafe concurrency (no failures, p95 <= %.0fs): %d  ->  about %.0f requests/min, %.0f tokens/s" % (a.max_p95, safe["conc"], safe["req_min"], safe["tok_s"]))
        print("Org-level concurrent limits across ALL customers should sum to roughly this number.")
    else: print("\nNo level met the target; check the endpoint is warm and reachable.")
if __name__ == "__main__": main()
