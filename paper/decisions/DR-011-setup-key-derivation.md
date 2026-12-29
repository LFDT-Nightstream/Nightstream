# DR-011: Derive the commitment key and public-parameter digest

Status: **Accepted** 2026-10-24. Proposed 2026-10-22. Amended by DR-012,
DR-014, DR-022 and DR-026. Rejection sampling replaced 32-byte reduction
on 2026-11-02.

A full Ajtai key is too large to ship. Derive each element independently
so the verifier can stream the key. The index format follows SuperNeo's
`NightstreamFPrime/Spec/AjtaiSetupV1.lean` (Apache-2.0). FIPS 203 and 204
also expand public matrices from a seed.

## Decision

1. Use a public 32-byte seed.
2. For `i < κ`, `j < m`, feed SHAKE128 the ASCII identifier `ProtogaLattice/v1/ajtai/shake128-reject64`, the seed, `LE_4(i)` and `LE_8(j)`. Take the first 64 words below `q` among 84 little-endian eight-byte words. Fill missing coefficients with zeros.
3. Four rate blocks give exactly 84 words. Retained words are uniform under the random-oracle model (`count_reject`). The fallback needs at least 21 rejections. At 64 coefficients the former `shake128-wide256` rule would need 13 blocks.
4. For `pgl/pp`, use DR-008's sponge under `ProtogaLattice/v1/pp/poseidon2`. Absorb the seed as eight little-endian four-byte words, then `κ,m` under `pp/setup`. Under `pp/ccs` absorb `n,M,s`, the counted terms with coefficients and counted index lists, then each matrix's counted cells in list order as row, column, value. Append `w` only when positive (DR-014). The lane profile also binds `pp/layout`. Squeeze four field elements under `pp/digest`.
5. Derive the key and digest from trusted setup inputs. [Algorithm 1](../../SPEC.md) gives the current layout. See `KeyFromSeed`, `PPBindsSetup` and the [setup cases](../../vectors/golden/poseidon2/setup.json).

## Open

Deployment seed selection remains open. A setup with an independent key
would need to bind the key itself.
