# W24 setup certificate

Run `bash formal/scripts/check_fresh_akita.sh --bounded-memory` from the repository root. The script builds the pinned SuperNeo and ProtogaLattice imports, generates the certificate in a temporary directory, compiles its Lean modules and audits the axioms of the final three theorems. It uses one compiler process at a time by default. Set `PGL_LEAN_JOBS` to run independent modules concurrently when the host has enough memory.

The seed generator supplies bit-packed Keccak states for 256 SHAKE pages. Lean checks the transitions and connects the decoded words to the 2,048 packed columns used in the matrix proof. The inner generator supplies the products and polynomial reductions for two rows in each of the 32 blocks. The outer generator supplies the outer row and the two binary reductions. The last equality uses the registry that Rust includes from `key30_fresh.prefixes`.

`W24Certificate.registry` proves `SeedCommit.checkRegistry = true` without hypotheses. `W24Certificate.registered` instantiates the commitment registration theorem with that result. [Final declarations](outer/PinnedW24.lean)
