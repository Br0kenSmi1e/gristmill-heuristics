# satprobe-rs — C-026 SAT vertex-separation probe (rustsat + CaDiCaL)

Encoding: pairwise ordering vars + full transitivity + DAG precedence
units + Tseitin liveness (live[i][v] <-> o(i,v) AND OR_c !o(c,v),
sinks ride a forced-last dummy) + WEIGHTED pseudo-boolean separation
rows per cut (bytes, not vertex counts; pb::DynamicPolyWatchdog with
incremental enforce_ub as assumptions for the bisection loop).
Liveness convention is byte-exact vs peakpos.serial_peak_direct
(include_outputs=true); the row at v folds b_v into the RHS.

Rebuild (this machine; bindgen needs these):
  LIBCLANG_PATH=/usr/lib/llvm-21/lib \
  BINDGEN_EXTRA_CLANG_ARGS="-I/usr/lib/gcc/x86_64-linux-gnu/15/include" \
  cargo build --release

Usage: satprobe <input.json> — see satprobe.py (the Python seat:
DAG marshalling + cross-validation gates).
