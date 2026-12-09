# Open Questions & Honest Probe Downgrades

Items deferred or intentionally downgraded to `probe: none` during the `cngpu selftest` / `cngpu fix` rollout so that our baseline version matrix never emits false `absent` verdicts:

1. **4 micro-repros downgraded to `probe: none` (failed positive calibration on MUSA 5.2.0)**:
   - `S5000-MCC-001` (non-inlined `bool` return/arg): a minimal `<40`-line `__attribute__((noinline))` helper returned exact results on `mcc 5.2.0` (`b.mu`), whereas real-world BVH traversal functions in `cycles_musa` hit `ret zeroext i1` miscompilation. Rather than emit a false `absent`, this entry is `probe: none`; use `cngpu inspect-elf --strict` to statically catch `NONINLINED_BOOL_*` on real `.mubin` files.
   - `S5000-MCC-003` (`temp_regs>=240 + private spill`): a small synthetic loop only reached `temp_regs=44, priv=256 B`. Kept `probe: none`; use `cngpu inspect-elf --strict` for `REG240_SPILL_FAULT` on compiled binaries.
   - `S5000-MCC-004` (`mtgpu-early-inline-all` SROAPass compile hang): a 3-level `<35`-line struct helper compiled in `401 ms` vs `466 ms` (`0.86x`), far below real `collision_flex` / `ccd_kernel` explosion. Kept `probe: none`; `cngpu fix show/apply S5000-MCC-004` still exports the exact `-mllvm` build flags and Warp patch `0006`.
   - `S5000-COMM-003` (`MUSA_USERQ=1` multi-stream `mudnnNonzero` deadlock): 4-stream `torch.nonzero` over 60 iterations completed cleanly in `4.38 s` on MUSA 5.2.0 (intermittent prefill deadlock requires heavier concurrent workload). Kept `probe: none`; `cngpu fix apply S5000-COMM-003` sets `MUSA_USERQ=0`.

2. **`S5000-COMM-002` (`mt_peermem` boot order)**:
   - On containerized S5000 hosts where `dmesg` ring buffer has rotated or `/var/log/kern.log` lacks `mtgpu`/`mt_peermem` insertion timestamps, `static_peermem_boot_order` returns `inconclusive` (and never touches `/sys/kernel/mm/memory_peers/mt_peermem/*`). Should we accept `/proc/modules` presence alone as `absent`, or keep `inconclusive` unless boot order is proven? Currently kept strict (`inconclusive`).

3. **`S5000-SIM-001` (Warp MUSA mempool growth)**:
   - `micro_warp_mempool_growth` is registered and ready, and returns `skipped` in environments without `warp-lang` installed (e.g., LLM serving venvs). In robotics venvs with `warp-lang` installed, it runs live against `wp.empty(...)`.
