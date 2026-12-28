# W24 setup certificate

Run `bash formal/scripts/check_fresh_akita.sh` from the repository root. The script builds the local Akita model and ProtogaLattice imports, generates the certificate in a temporary directory, compiles its Lean modules and audits the axioms of the final three theorems. It respects `LEAN_NUM_THREADS` when checking independent pages.

The seed generator supplies bit-packed Keccak states for 256 SHAKE pages. Lean checks the transitions and connects the decoded words to the 2,048 packed columns used in the matrix proof. The inner generator supplies the products and polynomial reductions for two rows in each of the 32 blocks. The outer generator supplies the outer row and the two binary reductions. The last equality uses the registry that Rust includes from `key30_fresh.prefixes`.

`W24Certificate.registry` proves `SeedCommit.checkRegistry = true` without hypotheses. `W24Certificate.registered` instantiates the commitment registration theorem with that result. [Final declarations](outer/PinnedW24.lean)
