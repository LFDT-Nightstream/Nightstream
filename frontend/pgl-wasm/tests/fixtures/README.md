# Fixtures

`starstream_utxo_public.wat` is copied unchanged from SuperNeo-deprecated at commit `730c07e9`
(Apache-2.0; see `NOTICE`), `crates/neo-wasm/tests/fixtures/starstream_utxo_public.wat`. That
repository added it in `1b39c4cc` and has no generator for it. It is the WAT of a Starstream
counter UTXO, and `wasm_starstream_counter.rs` traces its `counter#get-storage` export.

`wasm_sizes_lean.rs` reads `../../pgl-application/tests/fixtures/nebula-gate-parity-v1.json`,
whose provenance is in that directory's README.
