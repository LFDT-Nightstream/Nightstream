# Akita runtime sources

Nightstream pins the CPU/Metal prover and the verifier to separate source
trees. The pins record each public Git base, the ordered patches, the Git tree
after applying the patches, and the SHA-256 fingerprint of this runtime export.
[Source pins](pins.json)

Cargo uses the local runtime packages on a normal build. The prover and
verifier have distinct package versions and dependency graphs. When both
trees have identical bytes for a crate's complete source directory, its
verifier manifest points to the same files. The algebra, serialization
and error crates come directly from each pinned public base. The upstream
licenses apply to both source trees. [MIT](LICENSE-MIT) · [Apache 2.0](LICENSE-APACHE)

Run `python3 scripts/vendor_akita.py check` from the Nightstream checkout to
check the export. To reproduce it, check out each base in a separate clean
checkout and apply every patch in order with `git apply --index`. Then run
`python3 scripts/vendor_akita.py export <patched-prover> <patched-verifier> <new-directory>`.
The exporter checks both staged Git trees and the hash of the exported
sources. It includes the upstream build script and platform kernels.
Planner and development targets and two SIS audit reports live in the
full patched checkouts.
