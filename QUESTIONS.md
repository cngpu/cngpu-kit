# Open Questions & Honest Probe Downgrades

Items deferred or intentionally downgraded to `probe: none` during the `cngpu selftest` / `cngpu fix` rollout so that our baseline version matrix never emits false `absent` verdicts:

1. **4 micro-repros downgraded to `probe: none` (failed positive calibration on MUSA 5.2.0)**:
   - The 3 `mcc` probes below (`S5000-MCC-001`, `S5000-MCC-003`, `S5000-MCC-004`) are **kept wired via `probe.experimental_impl`** and executed only when passing `cngpu selftest --experimental` (reported in a separate `experimental` block, never mixed into main matrix `counts`) so they stay tested and ready to retry after future MUSA SDK upgrades (e.g. MUSA 5.3):
   - `S5000-MCC-001` (`experimental_impl: micro_mcc_noninlined_bool`, non-inlined `bool` return/arg): a minimal `<40`-line `__attribute__((noinline))` helper returned exact results on `mcc 5.2.0` (`b.mu`), whereas real-world BVH traversal functions in `cycles_musa` hit `ret zeroext i1` miscompilation. Rather than emit a false `absent`, this entry is `probe: none`; use `cngpu inspect-elf --strict` to statically catch `NONINLINED_BOOL_*` on real `.mubin` files.
   - `S5000-MCC-003` (`experimental_impl: micro_mcc_reg240_spill`, `temp_regs>=240 + private spill`): a small synthetic loop only reached `temp_regs=44, priv=256 B`. Kept `probe: none`; use `cngpu inspect-elf --strict` for `REG240_SPILL_FAULT` on compiled binaries.
   - `S5000-MCC-004` (`experimental_impl: micro_mcc_early_inline_sroa`, `mtgpu-early-inline-all` SROAPass compile hang): a 3-level `<35`-line struct helper compiled in `401 ms` vs `466 ms` (`0.86x`), far below real `collision_flex` / `ccd_kernel` explosion. Kept `probe: none`; `cngpu fix show/apply S5000-MCC-004` still exports the exact `-mllvm` build flags and Warp patch `0006`.
   - `S5000-COMM-003` (`MUSA_USERQ=1` multi-stream `mudnnNonzero` deadlock): 4-stream `torch.nonzero` over 60 iterations completed cleanly in `4.38 s` on MUSA 5.2.0 (intermittent prefill deadlock requires heavier concurrent workload). Kept `probe: none`; `cngpu fix apply S5000-COMM-003` sets `MUSA_USERQ=0`.

2. **`S5000-COMM-002` (`mt_peermem` boot order)**:
   - On containerized S5000 hosts where `dmesg` ring buffer has rotated or `/var/log/kern.log` lacks `mtgpu`/`mt_peermem` insertion timestamps, `static_peermem_boot_order` returns `inconclusive` (and never touches `/sys/kernel/mm/memory_peers/mt_peermem/*`). Should we accept `/proc/modules` presence alone as `absent`, or keep `inconclusive` unless boot order is proven? Currently kept strict (`inconclusive`).

3. **`S5000-SIM-001` (Warp MUSA mempool growth)**:
   - Live-run on MTT S5000 in the robotics venv (`warp-lang==1.21.0.dev0+musa52.mp31`, `559.7 ms`): 50 fixed-size `wp.empty(4_000_000)` alloc/free cycles stayed flat (`rss0=313.8 MiB`, `rss1=313.8 MiB`, `delta=0.0 MiB` → `absent`, recorded in `baselines/s5000-musa520-2026-12.json` under `environment.probe_envs`). Fixed-size reuse stays in a single mempool slab, whereas full `mjlab` RL training allocates varied buffer sizes and DRI mmaps; keep `wp.config.enable_mempools_at_init = False` for long RL runs.
