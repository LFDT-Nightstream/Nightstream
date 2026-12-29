# DR-029: Starstream on ProtogaLattice's prover

**Proposed 2026-11-19.** Prove Starstream's coordinator WASM, UTXO
WASM and interleaving runs, compress them together, and verify the
exported transaction in a fresh ledger process. The reference was
Enzo's Starstream change at `5f5e305` with SuperNeo `e57744b`.

Each circuit took four state words, private inputs and four output
words. This matched the recursive step interface. The ledger must
still check the registered programs, endpoints and links across runs.
A valid prefix alone need not represent a finished transaction.
See the [live benchmark](../../crates/pgl-starstream/live/README.md).

## Small profile for live create

The original Small profile used tag 1, 8,192 ROM cells and 1,024 RAM
cells. At SuperNeo `730c07e9b` a 512-row segment covered both the
63-row coordinator and the 204-row UTXO individually. Each run
contributed one fresh claim alongside the interleaving claim.

For this geometry, `WasmSize.maxTuples_eq` gives 13,312 tuples per segment. For two different multisets of at most that size whose tuples fit the geometry, `WasmSize.fits` and `copiesBadChallenges_frequency` bound the probability that their fingerprints agree under three independent uniform challenges from the v1 field. Across up to 19 segments, `WasmSize.segmentBits_eq` gives 146 bits. [Lean geometry and bounds](../../formal/ProtogaLattice/Spec/Parameters/Memory.lean) · [Fingerprint frequency](../../formal/ProtogaLattice/Proofs/Nebula/Fingerprint/Fingerprint.lean)

The first live Small package used 256 rows per segment. Verifying a historical proof requires the package and verifier parameters for its geometry. [Package hashes](https://github.com/LFDT-Nightstream/Nightstream/blob/923b4cdaccde03afb920c10a5b0a1764e9bc9343c57980c1e513aa8660376561/vectors/memory_package/blocks.json)

## Size and cost

The S4 estimate translated the builders at the reference revisions
without running them. DR-010's one-element-per-column encoding put
one 800-row Micro WASM segment at 4.67 to 6.77 million rows. The
interleaving segment fit, but a WASM segment needed six to eight
steps. These estimates were never pinned by a SuperNeo test.
DR-030's lane layout addressed the capacity limit. DR-033 changed
packing and the choice of geometry.

On 2026-12-06 a live default create on an Apple M5 Ultra measured
338 to 345 ms warm from capture through first verification, with a
76,173-byte joint proof. A fresh ledger verified the export.
This predates DR-038's joint memory step.

### What a fold costs, and why

SuperNeo packed 64 ternary columns per ring element. DR-010 gave even
a single bit a whole element. The resulting commitment dominated
full steps. With `X^64 + 1 = (X^32 − r)(X^32 + r)`, the prover can
split products into halves, apply Karatsuba and delay reduction across
columns. [The CRT identities](../../formal/ProtogaLattice/Foundations/Ring/Rq/Crt.lean)
give the conditions for recombination and the wrap counts.

In six alternating pairs under load the original full fold median
fell from 5.32 s to 2.58 s even though an isolated ring product got
slower. The [original measurements](README.md#decision-history) cover that
implementation and the other changes to the prover.

## S3. Memory checking in Lean

The model and circuit ported SuperNeo's Nebula work at `4630ccf`,
including `Spec/Nebula`, `Lifecycle/Nebula/RunLink.lean` and `Lifecycle/Nebula/Carry.lean`. `MemoryEventBinding`
connects catalog events and the final catalog state to memory.
The application carried a four-word digest of its state and memory
carry. On a reachable carry, `MemoryStepInvoke` relates satisfying
rows to the modeled invocation. `MemoryRunLink` requires the block
refinement and keeps digest collisions, chain collisions and bad
challenges as alternatives.

The original check used two independent pairs in the quadratic
extension. DR-033 item 2 replaced them with three independent copies
over the base field. DR-037 replaced segmented memory and
[DR-038](DR-038-incremental-memory.md) replaced DR-037's Rust path.

## Open

The challenge game fixes roots before draws and admits records
afterward. A retry with different records requires a chain collision
under the game's binding conditions (`MemoryGame`). Applying uniform
draws to the deployed Poseidon2 transcript remains an assumption.

The reference Starstream revision applied Goldilocks's canonical-root
rule in `starstream-interleaving-prover/src/commitment.rs`. It rejected
some valid words for `2^64 − 59` when the high half was maximal.
The proposal left upstream changes to the respective projects.
