#!/usr/bin/env python3
"""Out-of-band correctness gate for sparse attention (QSA) prefill kernels: the cases that the six benchmark inputs miss.

Every case compares the candidate to the fp32 reference with the same gate as bench/qsa_bench.py (rel L2 <= 0.01 and
|diff| <= 0.01 + 0.02 |ref|). Rows come from the recorded selections (selection.npz).
  n_<k>          the first k rows of the d69k chunk (k = 1, 2, 7, 127, 128, 129, 1000, 4097, 7616)
  pos0_<k>       the first k rows of the d0k chunk: positions from 0, fewer than 512 visible blocks, -1 padding, tails
  two_req_8192   8192 rows in one call: the 7616 d69k rows (request 0) + the first 576 d0k rows (request 1), each
                 request with its own pages in one shared kv and its own block-table row
  permuted_pages d69k with kv pages stored in a random order and the block table mapping them back
  q_x8           d69k with q scaled by 8 (large scores: the softmax must stay stable)
  pad_warmup     vLLM's start-up warm-up call: 128 rows, every token_to_req -1, indices -1, positions 0..1, a
                 64-row all-zero block table: the output must be exactly 0 and nothing may be read
  pad_mixed      2048 d46k rows (request 0) with 133 padding rows (token_to_req -1, random indices and
                 positions) at the end and in 5 places inside: padding rows exactly 0, the others as usual
  deterministic  d69k twice: outputs must be bitwise equal
  graph_new_sel  capture the call on d69k inputs, write d46k's indices/positions/q/gate into the same buffers, replay
Usage: bench/qsa_gate.py file:<kernel.py> | stock | triton_tuned
"""
import json
import sys

import torch

import qsa_bench as qb

qin, qref = qb.qin, qb.qref
KEYS = ("q", "kv", "indices", "positions", "block_table", "token_to_req", "output_gate")


def run_ref(inp):
    return qref.Model()(*[inp[k] for k in KEYS])


def candidate(impl):
    if impl.startswith("file:"):
        m = qb.load(impl[5:])().cuda()
        return lambda inp: m(*[inp[k] for k in KEYS])
    return lambda inp: qb.make(impl, inp)()


def rows(inp, k):
    out = dict(inp)
    for key in ("q", "indices", "positions", "token_to_req", "output_gate"):
        out[key] = inp[key][:k].contiguous()
    return out


def two_requests(a, b, kb):
    pa, pb = a["kv"].shape[0], b["kv"].shape[0]
    kv = torch.cat([a["kv"], b["kv"]])
    bt = torch.zeros(2, max(pa, pb), dtype=torch.int32, device="cuda")
    bt[0, :pa] = torch.arange(pa, dtype=torch.int32, device="cuda")
    bt[1, :pb] = torch.arange(pa, pa + pb, dtype=torch.int32, device="cuda")
    cat = lambda k: torch.cat([a[k], b[k][:kb]]).contiguous()
    return {"q": cat("q"), "kv": kv, "indices": cat("indices"), "positions": cat("positions"), "block_table": bt,
            "token_to_req": torch.cat([a["token_to_req"], torch.ones(kb, dtype=torch.int32, device="cuda")]),
            "output_gate": cat("output_gate")}


def permuted(inp, seed=7):
    nb = inp["kv"].shape[0]
    perm = torch.randperm(nb, generator=torch.Generator().manual_seed(seed)).cuda()
    kv = torch.empty_like(inp["kv"])
    kv[perm] = inp["kv"]
    return {**inp, "kv": kv, "block_table": perm.to(torch.int32)[None, :].contiguous()}


def pad_warmup(d0):
    n = 128
    return {"q": d0["q"][:n].contiguous(), "kv": d0["kv"][:2].contiguous(),
            "indices": torch.full((n, qin.TOPK_BLOCKS), -1, dtype=torch.int32, device="cuda"),
            "positions": (torch.arange(n, device="cuda") % 2).to(torch.int64),
            "block_table": torch.zeros(64, 122, dtype=torch.int32, device="cuda"),
            "token_to_req": torch.full((n,), -1, dtype=torch.int32, device="cuda"),
            "output_gate": d0["output_gate"][:n].contiguous()}


def pad_mixed(d46, seed=11):
    g = torch.Generator(device="cuda").manual_seed(seed)
    real = rows(d46, 2048)
    k = 133
    pad = {"q": torch.randn(k, qin.HQ, qin.D, device="cuda", generator=g).to(torch.bfloat16),
           "indices": torch.randint(-1, 1 << 20, (k, qin.TOPK_BLOCKS), device="cuda", generator=g, dtype=torch.int32),
           "positions": torch.randint(0, 1 << 22, (k,), device="cuda", generator=g),
           "token_to_req": torch.full((k,), -1, dtype=torch.int32, device="cuda"),
           "output_gate": torch.randn(k, qin.HQ, qin.D, device="cuda", generator=g).to(torch.bfloat16)}
    order = torch.cat([torch.arange(0, 2048), torch.arange(2048, 2048 + k)])
    for at in (5, 300, 1031, 1032, 2040):   # move 5 padding rows inside (two of them adjacent)
        order = torch.cat([order[:at], order[-1:], order[at:-1]])
    order = order.cuda()
    out = {key: torch.cat([real[key], pad[key]])[order].contiguous() for key in pad}
    return {**out, "kv": real["kv"], "block_table": real["block_table"]}, (out["token_to_req"] < 0)


def main():
    impl = sys.argv[1]
    f = candidate(impl)
    d69, d0, d46 = (qin.make_inputs(s, qb.SEEDS[s]) for s in ("d69k", "d0k", "d46k"))
    cases = [(f"n_{k}", rows(d69, k)) for k in (1, 2, 7, 127, 128, 129, 1000, 4097, 7616)]
    cases += [(f"pos0_{k}", rows(d0, k)) for k in (1, 7, 129, 1000)]
    cases += [("two_req_8192", two_requests(d69, d0, 576)), ("permuted_pages", permuted(d69)),
              ("q_x8", {**d69, "q": (d69["q"].float() * 8).to(torch.bfloat16)})]
    ok_all = True
    for name, (inp, padmask) in (("pad_warmup", (pad_warmup(d0), None)), ("pad_mixed", pad_mixed(d46))):
        try:
            out = f(inp).clone()
            torch.cuda.synchronize()
            ref = run_ref(inp)
            zero = padmask if padmask is not None else torch.ones(len(out), dtype=torch.bool, device="cuda")
            pad_zero = int(torch.count_nonzero(out[zero])) == 0
            rest = qb.errors(out[~zero], ref[~zero]) if bool((~zero).any()) else None
            ok = pad_zero and (rest is None or qb.passes(rest))
            extra = {} if rest is None else {"rel_l2": round(rest["rel_l2"], 5)}
            print(json.dumps({"case": name, "pass": ok, "padding_rows_zero": pad_zero, **extra}), flush=True)
        except Exception as ex:  # noqa: BLE001  (a fault fails the case; later cases cannot run on a faulted context)
            print(json.dumps({"case": name, "pass": False, "error": repr(ex)[:300]}), flush=True)
            print(json.dumps({"impl": impl, "ALL_PASS": False}), flush=True)
            sys.exit(1)
        ok_all &= ok
    for name, inp in cases:
        e = qb.errors(f(inp).clone(), run_ref(inp))
        ok = qb.passes(e)
        ok_all &= ok
        print(json.dumps({"case": name, "pass": ok, "rel_l2": round(e["rel_l2"], 5),
                          "atol_needed": round(e["atol_needed_at_rtol_0.02"], 5)}), flush=True)
    a, b = f(d69).clone(), f(d69).clone()
    det = bool(torch.equal(a, b))
    ok_all &= det
    print(json.dumps({"case": "deterministic", "pass": det}), flush=True)
    # graph replay with new selections written into the same buffers (d46k's context fits in d69k's kv)
    static = {k: v.clone() for k, v in d69.items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f(static)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = f(static)
    for k in ("q", "indices", "positions", "output_gate"):
        static[k].copy_(d46[k])
    g.replay()
    torch.cuda.synchronize()
    e = qb.errors(out.clone(), run_ref({**static}))
    ok = qb.passes(e)
    ok_all &= ok
    print(json.dumps({"case": "graph_new_sel", "pass": ok, "rel_l2": round(e["rel_l2"], 5)}), flush=True)
    print(json.dumps({"impl": impl, "ALL_PASS": ok_all}), flush=True)


if __name__ == "__main__":
    main()
