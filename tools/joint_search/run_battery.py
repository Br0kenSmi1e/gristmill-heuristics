#!/usr/bin/env python3
"""The challenger-arm battery: solve + emit + verify + price the train
problems and fixtures, append one JSON line to trials/.

Usage (from the worktree root):
  /path/to/venv/bin/python tools/joint_search/run_battery.py [label]

Gates per LOOP.md: emission self-check (objective vs priced), harness
check (truthmill validate + numerical oracle at (3,5)), budget check.
Never run under load > 8 (shared machine; the mainline times things).
"""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import proto  # noqa: E402

HARNESS = os.path.join(ROOT, "target", "debug", "harness")
TRIALS = os.path.join(HERE, "trials")
OUT = os.path.join(HERE, "out")
os.makedirs(TRIALS, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

TRAIN = ["mp3", "ccd", "ccsd", "adc2"]
# held-out problems: MEASUREMENT ONLY (never tuned against) — included per
# the B-008 lesson: train-closed bugs can silently regress on held-out.
HELDOUT = ["ccsd_lambda", "eom_ccsd", "ccsd_t"]
FIXTURES = ["antisym_test", "antisym_test2", "ccsd_energy",
            "ccsd_doubles_38_39_40_42_43", "ccsd_doubles_36_37_50_51"]


def load1():
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def git_head():
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                   cwd=ROOT).decode().strip()


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def harness_check(problem_json, cand_json):
    r = run([HARNESS, "check", problem_json, "--sizes", "0=3,1=5",
             "--candidate", cand_json])
    if r.returncode != 0:
        return {"pass": False, "error": (r.stderr or r.stdout).strip()[:200]}
    d = json.loads(r.stdout)
    return {"pass": d["pass"], "worst_rel_diff": d["worst_rel_diff"]}


def one(problem_path, tag, sizes, sym):
    """Solve + emit + price + check one problem. Returns a record."""
    t0 = time.time()
    problem = json.load(open(problem_path))
    if sym:
        proto.SYMS = problem["symmetries"]
    else:
        proto.SYMS = {}
    pack = proto.solve_problem(problem, sizes)
    prog = proto.emit_global(pack, sizes)
    cand_path = os.path.join(OUT, f"{tag}.json")
    json.dump(prog, open(cand_path, "w"))
    priced = proto.price_candidate(prog, sizes)
    priced_wall = proto.wallmodel.price_candidate_wall(
        prog, sizes, proto.wall_rates())
    check = harness_check(problem_path, cand_path)
    # C-020 extended emission self-check (hard gate): the ILP's byte
    # accounting must agree with the emitted program's ACTUAL traffic
    # and live-bytes upper bound exactly; a divergence is a pricing bug.
    tr_actual, tr_in, _tr_out = proto.traffic_candidate(prog, sizes)
    lv_actual = proto.live_ub_candidate(prog, sizes) + \
        pack["stats"]["resident_bytes"]
    tr_delta = pack["stats"]["traffic_model_bytes"] - tr_actual
    lv_delta = pack["stats"]["live_ub_model_bytes"] - lv_actual
    flop_delta = pack["stats"]["flops_emitted_exact"] - priced
    return {"tag": tag, "ilp_objective_wall_s": pack["obj"],
            "ilp_objective_flops": pack["stats"]["flops_at_solution"],
            "flop_model_minus_emitted": flop_delta,
            "emitted_priced": priced, "emitted_wall_s": priced_wall,
            "wall_check_delta_s": priced_wall - pack["obj"],
            "traffic_model_bytes": pack["stats"]["traffic_model_bytes"],
            "traffic_actual_bytes": tr_actual,
            "traffic_in_l3_bytes": pack["stats"]["traffic_in_l3_bytes"],
            "traffic_check_delta": tr_delta,
            "live_ub_model_bytes": pack["stats"]["live_ub_model_bytes"],
            "live_ub_actual_bytes": lv_actual,
            "live_ub_check_delta": lv_delta,
            "check": check, "solve_s": round(time.time() - t0, 2)}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else ""
    load = load1()
    if load > 8:
        print(f"load {load} > 8, refusing (shared machine)")
        sys.exit(1)

    venv_py = os.path.join(HERE, ".venv", "bin", "python")
    run([venv_py if os.path.exists(venv_py) else sys.executable,
        os.path.join(HERE, "make_fixtures.py")], cwd=ROOT)

    record = {"git": git_head(), "note": label, "load": load,
              "kind": "battery", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "results": []}

    for p in TRAIN:
        for sym in (False, True):
            tag = f"{p}_global{'_sym' if sym else ''}"
            rec = one(f"{ROOT}/benches/chemistry/{p}.json", tag,
                      {0: 16, 1: 64}, sym)
            base = proto.price_candidate(
                json.load(open(f"{ROOT}/benches/candidates/"
                               f"{p}_gristmill.json")), {0: 16, 1: 64})
            rec["gristmill_flops"] = base
            rec["ratio"] = rec["emitted_priced"] / base
            rec["gristmill_wall_s"] = proto.wallmodel.price_candidate_wall(
                json.load(open(f"{ROOT}/benches/candidates/"
                               f"{p}_gristmill.json")), {0: 16, 1: 64},
                proto.wall_rates())
            rec["wall_ratio_model"] = rec["emitted_wall_s"] / rec["gristmill_wall_s"]
            record["results"].append(rec)
            print(f"{tag}: flop-ratio {rec['ratio']:.4f} "
                  f"wall-ratio(model) {rec['wall_ratio_model']:.4f} "
                  f"pass {rec['check']['pass']} "
                  f"traffic-delta {rec['traffic_check_delta']:.0f}B "
                  f"live-delta {rec['live_ub_check_delta']:.0f}B")

    for f in FIXTURES:
        rec = one(os.path.join(HERE, "fixtures", f + ".json"),
                  f, {0: 16, 1: 64}, True)
        record["results"].append(rec)
        print(f"{f}: pass {rec['check']['pass']}")

    for p in HELDOUT:
        tag = f"{p}_heldout"
        rec = one(f"{ROOT}/benches/chemistry/{p}.json", tag,
                  {0: 16, 1: 64}, True)
        base = proto.price_candidate(
            json.load(open(f"{ROOT}/benches/candidates/"
                           f"{p}_gristmill.json")), {0: 16, 1: 64})
        rec["gristmill_flops"] = base
        rec["ratio"] = rec["emitted_priced"] / base
        rec["gristmill_wall_s"] = proto.wallmodel.price_candidate_wall(
            json.load(open(f"{ROOT}/benches/candidates/"
                           f"{p}_gristmill.json")), {0: 16, 1: 64},
            proto.wall_rates())
        rec["wall_ratio_model"] = rec["emitted_wall_s"] / rec["gristmill_wall_s"]
        record["results"].append(rec)
        print(f"{tag}: flop-ratio {rec['ratio']:.4f} "
              f"wall-ratio(model) {rec['wall_ratio_model']:.4f} "
              f"pass {rec['check']['pass']}")

    line = json.dumps(record)
    path = os.path.join(TRIALS,
                        time.strftime("%Y%m%d-%H%M%S") + ".jsonl")
    with open(path, "a") as fh:
        fh.write(line + "\n")
    print("logged to", path)

    fails = [r["tag"] for r in record["results"]
             if not r["check"]["pass"]]
    # C-020 hard gate: byte accounting must match emission exactly
    # (allow only a tiny float-level residue, bytes); flop accounting
    # likewise (flops_emitted_exact vs priced)
    fails += [r["tag"] + "(traffic)" for r in record["results"]
              if abs(r.get("traffic_check_delta", 0.0)) > 1.0]
    fails += [r["tag"] + "(live_ub)" for r in record["results"]
              if abs(r.get("live_ub_check_delta", 0.0)) > 1.0]
    fails += [r["tag"] + "(flops)" for r in record["results"]
              if abs(r.get("flop_model_minus_emitted", 0.0)) > 1.0]
    print("FAILURES:" if fails else "all pass",
          ", ".join(fails) if fails else "")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
