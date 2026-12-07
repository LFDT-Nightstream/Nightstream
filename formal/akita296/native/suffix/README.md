# What verify_suffix carries after a fold

Pinned Akita `d50f700` sets all six fields of the next `SuffixVerifierState` after a successful `verify_fold`. The constructor copies the new point, claimed opening, next witness and setup-prefix opening from the returned value. It sets the basis to Lagrange and takes the new witness length from the current schedule step. This is the normal continuation of the recursive fold loop. [Rust source](https://github.com/LayerZero-Labs/akita/blob/d50f700fb1a292395a717cef0e6f437c7ce2cdb1/crates/akita-verifier/src/fold/suffix.rs#L316-L324)

The projector reads the pinned Charon body of `verify_suffix` (function 488). It checks the calls to `verify_fold` (615) and `Try::branch` (442), selects the `Continue` variant and projects the succeeding assignments through its loop back-edge. `layouts.json` records the original Charon field and variant names. The projector treats normal copies and moves as value reads. It skips storage markers and the drop of the old destination before its replacement. The proof covers the ordinary value transfer after a successful return. It does not model destruction, unwind, borrows, or the behavior inside `verify_fold`.

`carry` verifies the field mapping for arbitrary old locals, schedule parameters and fold results. `rewind_point` shows that different returned points must produce different next input points. `tensor_inputs` uses the existing W24 `tensorFrame` theorem. At its three trace levels the next tensor check names the same `fused.point` and `witness_evaluation` keys used to populate the projected state when the outputs agree. This last theorem does not establish that Rust computed those outputs from the same transcript.

`project_suffix.py` accepts either the compressed structure or the full pinned `batched.llbc` (`775b5c6803c9415bf8a5fde19f12273dba7722a0479d0dfbf34c2fb96ae6c9d1`). The input snapshot and its field layouts derive from the Apache-2.0-or-MIT Akita sources. Run `formal/scripts/check_fresh_akita.sh` to regenerate the projection and check the Lean declarations.

`public_w24_calls` proves that a projected suffix path returning the terminal result calls the prefix preparation and recursive fold five times each, followed by the terminal check. The projection keeps both normal successors of every guard and interprets iteration using the Rust slice iterator contract. It treats the callees as opaque. [Loop proof](../../Fresh24SuffixLoopDispatch.lean)

The Charon snapshot used the verifier-only PGL crate and a monomorphic entry point with arguments `(&AkitaVerifier<Config>, &[u8], &[u8], GroupBatchStatement<'_, Extension, Base>)`. The entry point calls `verifier.batched_verify(proof, session, statement, BasisMode::Lagrange, SetupPolicy::Check(None)).is_ok()`. The extraction command ran in `crates/protogalattice` with Charon 0.1.329 and Rust nightly-2026-11-25.

```sh
charon cargo --preset=aeneas \
  --start-from protogalattice::compress::akita::verifier::extract_batched \
  --include akita_verifier::fold --include akita_transcript --include akita_types::setup_claims \
  --opaque '{impl core::fmt::Debug for _}' --opaque '{impl core::fmt::Display for _}' \
  --dest-file batched.llbc
```

The committed snapshot fixes Charon’s item IDs and spans. A new extraction in a different source tree can assign different IDs. The automated check regenerates Lean from the pinned snapshot.
