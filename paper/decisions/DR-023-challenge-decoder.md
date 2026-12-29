# DR-023: SuperNeo's challenge decoder

**Accepted 2026-11-13.** Adopt SuperNeo PR 266's `PiRlcSampler.sample`
for DR-008 and the former DR-020 refresh. DR-024 through DR-026 changed
the surrounding circuits and counts without changing this decoder.

## Five field elements per challenge

For `k` challenges squeeze `5k` field elements. For challenge `i`, take
the five consecutive elements starting at `5i`. Form `N = Σ x_j q^j`
with the first element least significant. Coefficient `h` is digit `h`
of `N mod 5^64` in base five, minus two. The pattern records challenge
counts, so the tags stayed the same. The squeezed stream and transcripts
changed. SuperNeo reported that `decode_pi_rlc_coefficients` matched
all 162 [test draws](../../vectors/rq/challenge.json) on 2026-11-14.

The old sampler decomposed one field element per coefficient. For five
independent uniform elements, [`v1_drawDistance_lt`](../../formal/ProtogaLattice/Proofs/Transcript/Encoding/Law.lean)
bounds the distance to uniform by `2^−173`. In the same file,
`v1_prob_challengeOfDraw_mem_le` bounds the probability of any finite
set `B` by `(1 + 2^−171)·|B|/5^64`. The law follows SuperNeo's
`Law.lean` (Apache-2.0). It concerns uniform inputs to the decoder.

## Checking the reduction

The original cubic circuit used five canonical decompositions, 109
ternary digits for the quotient and a range check on each output.
Seven moduli near `2^50` had a product larger than both sides of
`N = Q·5^64 + Σ 5^h D_h`, so the modular checks fixed the integer
identity. Package expression `Expr.ofLimbs` (tag 8) supplied the digits.
For any assignment satisfying the circuit specification,
[`drawFC_sound`](../../formal/ProtogaLattice/Implementation/Circuits/Gadgets/Sampler.lean)
identifies the output with `challengeOfDraw`.

Under DR-019 the cost fell from 5,056 to 628 rows per draw.
The [M5 Pro comparison](README.md#decision-history) found a smaller 66-step proof
and faster refresh. The light-step change was within the spread of two
runs. Those counts precede DR-032's gate.
