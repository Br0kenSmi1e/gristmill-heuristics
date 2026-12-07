//! satprobe — C-026: SAT vertex-separation probe engine
//! (rustsat + CaDiCaL).
//!
//! Vertex separation = the literature name for min-peak ordering
//! (pathwidth; Lodha-Ordyniak-Szeider SAT 2017 encoding family;
//! reference: github.com/nehal73/SATencoding). Weighted-bytes
//! adaptation (user-flagged): the cap is BYTES, so separation bounds
//! are pseudo-boolean rows (sum weight_i * live_i <= cap), built with
//! rustsat's pb::DynamicPolyWatchdog (incremental enforce_ub as
//! assumptions for the decreasing-cap / bisection loop).
//!
//! Liveness convention (byte-exact vs peakpos.serial_peak_direct,
//! include_outputs=true): value i is live while step v executes iff
//! pos(i) <= pos(v) AND some consumer of i has pos >= pos(v); sinks
//! (outputs) ride a forced-last dummy vertex (live to the end).
//! Row at v: b_v (own output, always live during its step) is folded
//! into the RHS constant.
//!
//! Input (JSON, argv[1]):
//!   {"n", "edges": [[producer,consumer]...], "out_b": [bytes...],
//!    "resident": int, "outputs": [i...] (sinks), "cap": int|null,
//!    "mode": "cap"|"minwidth", "cap0": int (minwidth: a known-
//!    feasible starting cap)}
//! Output (JSON, stdout):
//!   {"status": "sat"|"unsat", "order": [...], "peak": int,
//!    "colive_at_peak": [ids...], "intervals": [[birth,last]...],
//!    "nvars", "nclauses", "encode_s", "solve_s", "bisect": [...]}

use rustsat::encodings::pb::{BoundUpper, DynamicPolyWatchdog};
use rustsat::instances::BasicVarManager;
use rustsat::solvers::{Solve, SolveIncremental, SolverResult};
use rustsat::types::Clause;
use rustsat::types::{Lit, Var};
use rustsat_cadical::CaDiCaL;
use serde::Deserialize;
use serde_json::json;
use std::time::Instant;

#[derive(Deserialize)]
struct Input {
    n: usize,
    edges: Vec<(usize, usize)>,
    out_b: Vec<usize>,
    resident: usize,
    outputs: Vec<usize>,
    cap: Option<usize>,
    mode: String,
    cap0: Option<usize>,
}

struct Enc {
    n: usize,          // real vertices
    dum: usize,        // dummy last vertex index (= n)
    x: Vec<Var>,     // flat pair-indexed (i<j over 0..=dum): i before j
    live: Vec<Var>,  // flat i*n+v; i!=v used
    nvars: usize,
    nclauses: usize,
}

fn idx(nv: usize, i: usize, j: usize) -> usize {
    // index of pair (i<j) in a flat array
    i * nv - i * (i + 1) / 2 + (j - i - 1)
}

impl Enc {
    fn xvar(&self, i: usize, j: usize) -> Lit {
        // o(i,j): i before j
        let nv = self.dum + 1;
        if i == j {
            panic!("o(i,i)");
        }
        if i < j {
            self.x[idx(nv, i, j)].pos_lit()
        } else {
            self.x[idx(nv, j, i)].neg_lit()
        }
    }
}

fn build(inp: &Input) -> (Enc, CaDiCaL<'static, 'static>, Vec<DynamicPolyWatchdog>) {
    let n = inp.n;
    let dum = n;
    let nv = n + 1;
    let npair = nv * (nv - 1) / 2;
    let mut next = 0u32;
    let mut new_var = || {
        let v = Var::new(next);
        next += 1;
        v
    };
    let x: Vec<Var> = (0..npair).map(|_| new_var()).collect();
    // live[i][v] flat i*n+v, only i!=v used
    let live: Vec<Var> = (0..n * n).map(|_| new_var()).collect();

    let mut s: CaDiCaL = CaDiCaL::default();
    let mut nclauses = 0usize;

    // transitivity: for all ordered distinct (i,j,k):
    // o(i,j) & o(j,k) -> o(i,k)
    let enc_x = |i: usize, j: usize| -> Lit {
        if i < j {
            x[idx(nv, i, j)].pos_lit()
        } else {
            x[idx(nv, j, i)].neg_lit()
        }
    };
    for a in 0..nv {
        for b in 0..nv {
            if b == a {
                continue;
            }
            let o_ab = enc_x(a, b);
            for c in 0..nv {
                if c == a || c == b {
                    continue;
                }
                // o(a,b) & o(b,c) -> o(a,c)
                s.add_clause(
                    rustsat::clause![!o_ab, !enc_x(b, c), enc_x(a, c)],
                )
                .unwrap();
                nclauses += 1;
            }
        }
    }
    // precedence units (producer before consumer) + dummy last
    for &(d, c) in &inp.edges {
        s.add_unit(enc_x(d, c)).unwrap();
        nclauses += 1;
    }
    for i in 0..n {
        s.add_unit(enc_x(i, dum)).unwrap();
        nclauses += 1;
    }

    // consumers-with-dummy: outputs (sinks) ride the dummy
    let is_output = |i: usize| inp.outputs.contains(&i);

    // liveness Tseitin: live[i][v] <-> o(i,v) AND OR_{c in S(i)} !o(c,v)
    for i in 0..n {
        let succs: Vec<usize> = if is_output(i) {
            vec![dum]
        } else {
            inp.edges
                .iter()
                .filter(|(p, _)| *p == i)
                .map(|&(_, c)| c)
                .collect()
        };
        for v in 0..n {
            if v == i {
                continue;
            }
            let lv = live[i * n + v].pos_lit();
            let o_iv = enc_x(i, v);
            // (1) live -> o(i,v)
            s.add_clause(rustsat::clause![!lv, o_iv]).unwrap();
            // (2) live -> OR_c !o(c,v)
            let mut cl = vec![!lv];
            for &c in &succs {
                cl.push(!enc_x(c, v));
            }
            s.add_clause(Clause::from_iter(cl)).unwrap();
            // (3) per c: o(i,v) & !o(c,v) -> live
            for &c in &succs {
                s.add_clause(rustsat::clause![!o_iv, enc_x(c, v), lv])
                    .unwrap();
                nclauses += 1;
            }
            nclauses += 2;
        }
    }

    // PB row per cut position v: sum_{i!=v} b_i live[i][v]
    //                       <= cap - resident - b_v
    let mut encs = Vec::with_capacity(n);
    for v in 0..n {
        let enc: DynamicPolyWatchdog = (0..n)
            .filter(|&i| i != v)
            .map(|i| (live[i * n + v].pos_lit(), inp.out_b[i]))
            .collect();
        encs.push(enc);
    }
    (Enc { n, dum, x, live, nvars: next as usize, nclauses }, s, encs)
}

fn solve_at_cap(
    inp: &Input,
    enc: &Enc,
    s: &mut CaDiCaL<'static, 'static>,
    encs: &mut Vec<DynamicPolyWatchdog>,
    cap: usize,
    vm: &mut BasicVarManager,
    encoded: &mut bool,
) -> (SolverResult, f64) {
    // encode PB rows once (range wide enough for any cap <= cap0)
    if !*encoded {
        for enc_v in encs.iter_mut() {
            enc_v.encode_ub(.., s, vm).expect("pb encode");
        }
        *encoded = true;
    }
    let t0 = Instant::now();
    let mut assumps: Vec<Lit> = Vec::new();
    for (v, enc_v) in encs.iter().enumerate() {
        let rhs = cap as i128 - inp.resident as i128 - inp.out_b[v] as i128;
        if rhs < 0 {
            return (SolverResult::Unsat, 0.0);
        }
        let units = enc_v.enforce_ub(rhs as usize).expect("enforce");
        assumps.extend(units);
    }
    let res = s.solve_assumps(&assumps).expect("solve");
    (res, t0.elapsed().as_secs_f64())
}

fn extract_order(enc: &Enc, s: &CaDiCaL<'static, 'static>) -> Vec<usize> {
    let sol = s.full_solution().expect("solution");
    // position of i = count of j with j before i
    let mut pos = vec![0usize; enc.n];
    for i in 0..enc.n {
        let mut p = 0;
        for j in 0..enc.n {
            if i != j {
                let before = if i < j {
                    sol.var_value(enc.x[idx(enc.dum + 1, i, j)])
                        != rustsat::types::TernaryVal::True
                } else {
                    sol.var_value(enc.x[idx(enc.dum + 1, j, i)])
                        == rustsat::types::TernaryVal::True
                };
                if before {
                    p += 1;
                }
            }
        }
        pos[i] = p;
    }
    let mut order: Vec<usize> = (0..enc.n).collect();
    order.sort_by_key(|&i| pos[i]);
    order
}

fn peak_and_witness(
    inp: &Input,
    order: &[usize],
) -> (usize, Vec<usize>, Vec<(usize, usize)>) {
    let n = inp.n;
    let mut pos = vec![0usize; n];
    for (p, &v) in order.iter().enumerate() {
        pos[v] = p;
    }
    let mut last_use = vec![usize::MAX; n]; // sinks: live to end
    for i in 0..n {
        let mut lu = None;
        for &(_, c) in inp.edges.iter().filter(|(p, _)| *p == i) {
            lu = Some(lu.map_or(pos[c], |m: usize| m.max(pos[c])));
        }
        if let Some(l) = lu {
            last_use[i] = l;
        }
    }
    let mut peak = inp.resident;
    let mut witness: Vec<usize> = vec![];
    let mut intervals = vec![(0usize, 0usize); n];
    for i in 0..n {
        intervals[i] = (pos[i], last_use[i].min(n - 1));
    }
    for p in 0..n {
        let cur: usize = inp.resident
            + (0..n)
                .filter(|&j| pos[j] <= p && last_use[j] >= p)
                .map(|j| inp.out_b[j])
                .sum::<usize>();
        if cur > peak {
            peak = cur;
            witness = (0..n)
                .filter(|&j| pos[j] <= p && last_use[j] >= p)
                .collect();
        }
    }
    (peak, witness, intervals)
}

fn main() {
    let path = std::env::args().nth(1).expect("input json path");
    let inp: Input = serde_json::from_str(
        &std::fs::read_to_string(path).expect("read input"),
    )
    .expect("parse input");

    let t0 = Instant::now();
    let (enc, mut s, mut encs) = build(&inp);
    let mut vm = BasicVarManager::from_next_free(Var::new(enc.nvars as u32));
    let encode_s = t0.elapsed().as_secs_f64();
    let nclauses = enc.nclauses; // base clauses (pb encoding adds more)

    if inp.mode == "cap" {
        let cap = inp.cap.expect("cap");
        let mut encoded = false;
        let (res, solve_s) =
            solve_at_cap(&inp, &enc, &mut s, &mut encs, cap, &mut vm,
                         &mut encoded);
        let mut out = json!({
            "status": match res {
                SolverResult::Sat => "sat",
                SolverResult::Unsat => "unsat",
                _ => "unknown",
            },
            "nvars": enc.nvars, "nclauses": nclauses,
            "encode_s": encode_s, "solve_s": solve_s,
        });
        if res == SolverResult::Sat {
            let order = extract_order(&enc, &s);
            let (peak, witness, intervals) =
                peak_and_witness(&inp, &order);
            out["order"] = json!(order);
            out["peak"] = json!(peak);
            out["colive_at_peak"] = json!(witness);
            out["intervals"] = json!(intervals);
        }
        println!("{}", serde_json::to_string(&out).unwrap());
        return;
    }

    // minwidth: bisection between a sound lower bound and a
    // known-feasible cap; max_unsat = largest cap proven infeasible
    // (certificate), feas_best = best achieved peak
    let lb0 = inp.resident + inp.out_b.iter().max().copied().unwrap_or(0);
    let cap0 = inp.cap0.expect("cap0");
    let mut encoded = false;
    let mut trace = vec![];
    let (res, dt) = solve_at_cap(&inp, &enc, &mut s, &mut encs, cap0,
                                 &mut vm, &mut encoded);
    trace.push(json!({"cap": cap0, "status": format!("{:?}", res),
                      "solve_s": dt}));
    if res != SolverResult::Sat {
        println!("{}", json!({"status": "cap0-infeasible",
                              "encode_s": encode_s}));
        std::process::exit(2);
    }
    let order = extract_order(&enc, &s);
    let (peak, witness, _i) = peak_and_witness(&inp, &order);
    let mut feas_best = peak;
    let mut best = (order, peak, witness);
    let mut max_unsat = lb0.saturating_sub(1); // sentinel: unproven floor
    while feas_best > max_unsat + 1 {
        let mid = max_unsat + (feas_best - max_unsat) / 2;
        let (res, dt) = solve_at_cap(&inp, &enc, &mut s, &mut encs,
                                     mid, &mut vm, &mut encoded);
        trace.push(json!({"cap": mid, "status": format!("{:?}", res),
                          "solve_s": dt}));
        if res == SolverResult::Sat {
            let order = extract_order(&enc, &s);
            let (peak, witness, _i) = peak_and_witness(&inp, &order);
            if peak < best.1 {
                best = (order, peak, witness);
            }
            feas_best = feas_best.min(peak);
            feas_best = feas_best.min(mid.max(best.1));
            feas_best = best.1.min(mid);
            // feasible at mid: anything <= best peak is the new target
            feas_best = best.1;
            if mid <= best.1 {
                feas_best = mid.min(best.1).max(best.1);
            }
            feas_best = best.1;
            // tighten: search strictly below the best achieved peak
            if best.1 == 0 { break; }
            // continue while gap between proven-unsat and best
        } else if res == SolverResult::Unsat {
            max_unsat = mid;
        } else {
            break; // unknown: stop, report best
        }
        // fix loop bounds: we search caps in (max_unsat, best_peak)
        feas_best = best.1;
    }
    let (order, peak, witness) = best;
    let intervals = {
        let (_, _, iv) = peak_and_witness(&inp, &order);
        iv
    };
    println!(
        "{}",
        serde_json::to_string(&json!({
            "status": "sat",
            "order": order,
            "peak": peak,
            "colive_at_peak": witness,
            "intervals": intervals,
            "min_peak_lower_bound": max_unsat, // infeasible at this cap (when converged: peak-1)
            "nvars": enc.nvars, "nclauses": nclauses,
            "encode_s": encode_s,
            "bisect": trace,
        }))
        .unwrap()
    );
}
