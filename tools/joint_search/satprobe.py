#!/usr/bin/env python3
"""satprobe.py — C-026 Python seat: DAG -> SAT vertex-separation probe
(rustsat-CaDiCaL binary) -> order/peak/witness/intervals, with
peakpos.py kept as the cross-validation oracle (any disagreement =
encoding bug, stop and fix).

The encoding lives in satprobe-rs (rustsat + rustsat-cadical): ordering
vars + transitivity + WEIGHTED separation rows (pb
DynamicPolyWatchdog; bytes, not vertex counts). This wrapper owns the
DAG->JSON marshalling and the cross-validation gates.
"""

import json
import os
import subprocess
import sys
import time as time_mod

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402
import peakpos  # noqa: E402

BIN = os.path.join(HERE, "satprobe-rs", "target", "release", "satprobe")


def dag_to_input(problem, cand, ext, cap=None, mode="cap", cap0=None):
    n, deps, succ, out_b, resident, is_output = \
        peakpos.dag_from_candidate(problem, cand, ext)
    edges = [[i, c] for i in range(n) for c in succ[i]]
    sinks = [i for i in range(n) if not succ[i]]
    return {"n": n, "edges": edges, "out_b": out_b, "resident": resident,
            "outputs": sinks, "cap": cap, "mode": mode, "cap0": cap0}


def run_sat(inp, time_limit=300):
    """Run the satprobe binary (external timeout — CaDiCaL has no
    native clock here). Returns the parsed output dict (+ 'timeout'
    status on timeout)."""
    path = os.path.join("/tmp", f"satprobe_{os.getpid()}.json")
    with open(path, "w") as fh:
        json.dump(inp, fh)
    t0 = time_mod.time()
    try:
        r = subprocess.run([BIN, path], capture_output=True, text=True,
                           timeout=time_limit)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall_s": time_mod.time() - t0}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if r.returncode != 0:
        return {"status": "error", "stderr": r.stderr[-500:],
                "stdout": r.stdout[-500:]}
    out = json.loads(r.stdout)
    out["wall_s"] = time_mod.time() - t0
    return out


def cap_probe(problem, cand, ext, cap, time_limit=300):
    return run_sat(dag_to_input(problem, cand, ext, cap=int(cap),
                                mode="cap"), time_limit)


def minwidth(problem, cand, ext, cap0, time_limit=1200):
    return run_sat(dag_to_input(problem, cand, ext, mode="minwidth",
                                cap0=int(cap0)), time_limit)


def direct_peak_of(cand_order_result, problem, cand, ext):
    """serial_peak_direct of a SAT-returned order (oracle check)."""
    n, deps, succ, out_b, resident, is_output = \
        peakpos.dag_from_candidate(problem, cand, ext)
    return peakpos.serial_peak_direct(
        cand_order_result["order"], out_b, succ, resident,
        include_outputs=True)


if __name__ == "__main__":
    prob = sys.argv[1]
    cand = sys.argv[2]
    ext = {0: 16, 1: 64}
    problem = json.load(open(prob))
    c = json.load(open(cand))
    n, deps, succ, out_b, resident, is_output = \
        peakpos.dag_from_candidate(problem, c, ext)
    pk = peakpos.serial_peak_direct(list(range(n)), out_b, succ,
                                    resident, include_outputs=True)
    print(f"n={n} emitted peak {pk} ({pk/2**20:.1f}MB)")
    r = cap_probe(problem, c, ext, cap=pk)
    print("cap=emit:", r.get("status"), f"{r.get('wall_s', 0):.1f}s",
          "peak", r.get("peak"))
    if r.get("order"):
        print("direct-peak-of-order:", direct_peak_of(r, problem, c,
                                                      ext))


# ----------------------------------------------------------------------
# gate (a): cross-validation vs the position-ILP oracle (peakpos)
# ----------------------------------------------------------------------

def xval_gate(ext=None, time_limit=180):
    """C-026 gate (a): min-width byte-exactness vs peakpos where
    peakpos solves (n <= 29). Per DAG: SAT min-width (with the
    bisection certificate: largest infeasible cap), direct peak of
    the SAT order (serial_peak_direct — the shared exact currency),
    pinned-ILP evaluation of the SAT order (the ILP MODEL's price of
    the same order — must equal byte-exactly), and the ILP free-order
    result. PASS iff sat == direct == pinned on every DAG and
    sat <= ilp-free (the ILP may stop above within HiGHS tolerance —
    recorded, since its objective is float-valued)."""
    ext = ext or {0: 16, 1: 64}
    ok = True
    recs = []
    for p in ("mp3", "ccd", "adc2"):
        for sym in (False, True):
            tag = f"{p}{'_sym' if sym else ''}"
            prob = f"{ROOT}/benches/chemistry/{p}.json"
            cand = os.path.join(HERE, "out", f"egraph_{p}_egraph"
                                   f"{'_sym' if sym else ''}.json")
            problem = json.load(open(prob))
            c = json.load(open(cand))
            n, deps, succ, out_b, resident, is_output = \
                peakpos.dag_from_candidate(problem, c, ext)
            pk = peakpos.serial_peak_direct(list(range(n)), out_b,
                                            succ, resident,
                                            include_outputs=True)
            t0 = time_mod.time()
            r = minwidth(problem, c, ext, cap0=pk)
            t_sat = time_mod.time() - t0
            cert = max((b["cap"] for b in r.get("bisect", [])
                        if b["status"] == "Unsat"), default=None)
            direct = peakpos.serial_peak_direct(
                r["order"], out_b, succ, resident,
                include_outputs=True)
            pos_of = [0] * n
            for pp, v in enumerate(r["order"]):
                pos_of[v] = pp
            pin = peakpos.position_peak_ilp(
                n, deps, succ, out_b, resident, is_output,
                pinned=pos_of, include_outputs=True,
                time_limit=time_limit)
            fr = peakpos.position_peak_ilp(
                n, deps, succ, out_b, resident, is_output,
                include_outputs=True, time_limit=time_limit)
            ilp_direct = peakpos.serial_peak_direct(
                fr["order"], out_b, succ, resident,
                include_outputs=True) if fr.get("order") else None
            row_ok = (r["peak"] == direct == int(pin["peak"])
                      and cert == r["peak"] - 1
                      and r["peak"] <= (ilp_direct or r["peak"]))
            ok = ok and row_ok
            recs.append({"tag": tag, "n": n, "sat_min": r["peak"],
                         "cert_max_unsat": cert, "direct": direct,
                         "pinned_ilp": pin["peak"],
                         "ilp_free_obj": fr["peak"],
                         "ilp_free_direct": ilp_direct,
                         "sat_s": t_sat, "ok": row_ok})
            print(f"{tag:10s} n={n:3d} sat {r['peak']} (cert unsat@"
                  f"{cert}) direct {direct} pinned {int(pin['peak'])} "
                  f"ilp-free-direct {ilp_direct} ({t_sat:.1f}s) "
                  f"-> {'OK' if row_ok else 'FAIL'}")
    line = {"kind": "c026_gate_a", "results": recs}
    path = os.path.join(HERE, "trials",
                        time_mod.strftime("%Y%m%d-%H%M%S") + ".jsonl")
    with open(path, "a") as fh:
        fh.write(json.dumps(line) + "\n")
    print("logged to", path)
    print("gate(a):", "all pass" if ok else "FAILURES")
    return ok
