# DR-011: The setup: the commitment key from a seed, and the public-parameter digest

Status: **Accepted** by the user, 2026-10-24. Proposed 2026-10-22, and implemented in Lean then because the user asked for the golden vector (DR-009), which needs both. The layout below follows SuperNeo's key setup. Rust implements them (`protogalattice::setup`) and reproduces the golden vector's key. **Amended by DR-012**: 42 coefficients per element and κ = 29 since 2026-10-27 (from 2026-10-22, 54 coefficients, with κ = 15 and then 22). **Amended by DR-014**, 2026-10-27: `pp/ccs` ends with the CCS's state width `w` when `w > 0`. **Amended** 2026-11-02 by the owner ("Yes, key change"): a key element samples 8-byte words with rejection, under the setup id `ProtogaLattice/v1/ajtai/shake128-reject64`, in place of reducing 32-byte integers, so it costs 2 Keccak-f permutations instead of 8 (decision items 2 and 3, Consequences). Deriving the key was 43% of the prover's samples at `2^19` (measured, `crates/protogalattice/examples/memory/profile.py`). "History" keeps the earlier derivation. Not confirmed with the paper's authors. **Amended by DR-022**, 2026-11-13: a key element has 64 coefficients below `q = 2^64 − 59`, kept by rejection from the first 84 words of SHAKE128 (672 bytes), and κ = 18. At v1's `m = 2^23` the key is `18 · 2^23` ring elements of 512 bytes, 72 GiB, and at the golden vector's `m = 256` 4,608 elements, 2.25 MiB (computed). **Amended by DR-026**, 2026-11-14: v1's largest size is `m = 2^22`, where the key is `18 · 2^22` ring elements of 512 bytes, 36 GiB (computed).

The record marks where its claims come from. "Read" means a cited source says it. "Computed" means a figure computed for this record. "Inferred" means this record derives it. "Lean" means a Lean target proves it.

## Problem

- **The key is too large to ship.** The Ajtai key A has κ · m ring elements. At v1's m = 2²³ that is 29 · 2²³ elements of 336 bytes each, about 76.1 GiB. At the golden vector's m = 256 (DR-009, DR-010) it is 7424 elements, 2.38 MiB (computed). Lean and Rust must derive the same key from something short.
- **The statement's `pgl/pp` is undefined.** DR-007 and DR-008 absorb "a digest of the public parameters, the commitment key A and the constraint system", and leave its definition to the setup. The existing vectors absorb random bytes there.

## What others do

- **SuperNeo** (`NightstreamFPrime/Spec/AjtaiSetupV1.lean`, Apache-2.0, read): setup `nightstream-ajtai-shake128-wide256-v1`. Key element (row, block) is SHAKE128 of the setup id, a 32-byte seed, the row as 4 bytes and the block as 8 bytes, little-endian. Coefficient t is output bytes 32t to 32t + 31 as a little-endian integer, reduced modulo the field's prime. There is no rejection: each element is a function of its index.
- **ML-KEM and ML-DSA** (FIPS 203 and 204, read) expand their public matrices from a 32-byte seed with SHAKE128, one element per call with its indices in the input. They reject out-of-range samples instead of reducing wide integers. v1 does the same since 2026-11-02, with 8-byte samples.

## Decision

1. **The seed.** A 32-byte public seed. How a deployment chooses it (for example from public randomness, so nobody knows a trapdoor) is open. Test vectors state their seed.
2. **Key element (i, j)**, for i < κ and j < m:
   - Its input is the ASCII setup id `ProtogaLattice/v1/ajtai/shake128-reject64`, then the seed, then i as 4 bytes and j as 8 bytes, little-endian: 85 bytes, one block.
   - SHAKE128 of that input gives its stream: 84 little-endian 8-byte words, 672 bytes, four blocks of the 168-byte rate.
   - Coefficient t is the t-th word of the stream below q, counting from 0, and 0 when fewer than t + 1 words are.
3. **Why 8-byte words with rejection.**
   - **Exactly uniform.** A word below q is kept as it is, so each value below q has exactly one kept word (Lean, `count_reject`), and kept words are uniform on [0, q), given SHAKE128 as a random oracle.
   - **The fallback is negligible.** A word is rejected with probability (2⁶⁴ − q)/2⁶⁴ = 59/2⁶⁴ ≈ 2⁻⁵⁸·¹. A coefficient falls back to 0 only when 21 or more of an element's 84 words are rejected: probability 2⁻¹¹⁵⁵·⁶ per element, and 2⁻¹¹²⁸·⁵ across v1's whole key of 18 · 2²³ elements (computed, `paper/checks/v1_security.py`). That is far below DR-012's 2⁻¹²⁰ target. The bound of 84 words keeps every element a total function of its index.
   - **Cheaper.** 64 words are 512 bytes, more than three blocks' 504, so an element costs 4 Keccak-f permutations, and 84 words fill those four blocks exactly, so a rejection never reads a fifth. Reducing 32-byte integers would read 2,048 bytes, 13 permutations (computed).
   - Each element is still computed on its own, so a prover or verifier can derive any part of the key, in any order, in parallel. Rejection branches on the stream, which is public for the key. The prover's blinding mask (`commit_blinded`) is derived the same way from a secret seed, and there the number of rejections says nothing about the kept words.
4. **The public-parameter digest.** DR-008's sponge hash with the domain `ProtogaLattice/v1/pp/poseidon2` and the step's parameter words. It absorbs `pp/setup` and then `pp/ccs`, and squeezes `pp/digest` (4 elements of F_q). Its 4 elements, as DR-008's 8-byte words, are the statement's `pgl/pp`.
   - `pp/setup` is 10 elements: the seed as 8 four-byte little-endian words, then κ and m.
   - `pp/ccs` is the CCS's encoding as elements of F_q: n, M, s, the number of terms, then each term (its coefficient, |S_j| and the indices of S_j), then each matrix (its number of cells, then each cell's row, column and value). Cells are in the order the CCS lists them. Amended by DR-014 (2026-10-27): when the CCS's state width `w` is not 0, one more word, `w`, ends the encoding, so `pgl/pp` binds the public columns. It goes last because the decoder accepts nothing left over after the matrices, so one trailing word decodes uniquely; at `w = 0` the encoding is unchanged.
   - Every entry is below q, so the encoding is injective for a given length. The I/O pattern, and so the tag, holds the length.
5. **Lean.**
   - `Implementation/Transcript/Hash/Keccak.lean` gains SHAKE128 (rate 168) beside SHAKE256.
   - `Foundations/Ring/Rq/Setup.lean` derives key elements and the digest.
   - `Implementation/Transcript/FiatShamir/Seeded.lean` (2026-10-24): the verifier of a seeded setup, `fsVerifySeeded`, derives `pgl/pp` from the seed and the CCS itself, so a caller cannot supply another digest. Rust's `Setup` with a seeded key does the same.
   - The golden vector (DR-009) uses a fixed seed, given in its files, and its steps are verified by `fsVerifySeeded`.

## Consequences

- **The verifier's key is lazy.** A verifier computes only the key elements it needs. The final check's opening needs all κ · m of them, which costs κ · m · 4 Keccak-f permutations, 603,979,776 at v1's full size (computed).
- **The digest binds the CCS.** The encoding of a CCS as numbers is injective and begins with the CCS's shape (Lean, `ccsWords_injective`, `ccsWords_heq`), and the digest's whole input determines the seed, κ, m, the shape and the CCS when every word is below q (Lean, `ppInput_injective`). So two setups of any shapes with the same digest are the same, or DR-008's sponge maps two different inputs to the same digest (Lean, `PPBindsSetup`). For the golden circuit, the word bound is checked by a compiled `#guard`. Strong Fiat–Shamir covers the relation as well as the instance, up to a collision of the sponge. The CCS of a recursion circuit can be large, so its digest is computed once per setup.
- **Rust** can implement the derivation now. Rust's standard SHA-3 crates provide SHAKE128.

## Verification

- `tests/Exec/ExecHash.lean` checks SHAKE128 against 9 known answers from Python's `hashlib.shake_128` by `#guard`, around its 168-byte rate.
- `tests/Exec/ExecGolden.lean`, `KeyFromSeed` (Lean): key element (i, j)'s coefficient t is the t-th of the first 84 words of SHAKE128 of its input below q, or 0 (`coeff_keyElement`), and for q ≤ 2⁶⁴ each value below q is exactly one kept word (`count_reject`). Its `#guard` lines check coefficients 0 and 63 of key elements (0, 0) and (14, 511) of the golden vector's seed against Python. Coefficient 63 is word 63, from the fourth block.
- `vectors/golden/poseidon2/setup.json` records seven key elements and the digest, and Rust's `setup_json` test checks them. `vectors/golden_check.py` recomputes them with Python's `hashlib.shake_128` and DR-008's sponge, and derives the whole golden key, 18 · 256 = 4,608 elements, to check the run's commitments.

## History

- **Until 2026-11-02, 32 bytes per coefficient.** Under the setup id `ProtogaLattice/v1/ajtai/shake128-wide256`, SHAKE128 gave 32 · N = 1344 bytes, and coefficient t was bytes 32t to 32t + 31 as a little-endian integer reduced modulo q, SuperNeo's derivation. The whole key was within 2⁻¹⁵⁸ of uniform (inferred, from a Lean count of each residue's preimages below 2²⁵⁶, removed with it), at 8 Keccak-f permutations per element.

## Open

- **How a deployment chooses the seed.**
- **Hashing the key instead of the seed.** The digest binds the seed, and the key is a function of it. A setup that does not come from a seed would need a digest of the key itself.
