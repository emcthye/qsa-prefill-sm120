"""Send prompts [0, n) of data/e2e/prompts-2x126000.json one at a time (1 output token each) and wait for each."""
import json, sys, time, urllib.request
port, n = int(sys.argv[1]), int(sys.argv[2])
ps = json.load(open(sys.argv[3]))[:n]
for i, p in enumerate(ps):
    t = time.time()
    body = json.dumps({"model": "qwen4-35b-a3b", "prompt": p["ids"], "max_tokens": 1}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body, {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=1800).read()
    ntok, dom = len(p["ids"]), p["domain"]
    print(f"prompt {i} ({ntok} tokens, {dom}) done in {time.time() - t:.1f} s", flush=True)
