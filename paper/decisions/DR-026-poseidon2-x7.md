# DR-026: SuperNeo's Poseidon2 instance, `x^7` at 8 + 22

**Accepted 2026-11-14.** Adopt SuperNeo's `x^7` permutation and give
DR-019's row a fourth form. This replaced DR-025's per-project exponent
and amended DR-020 and DR-022's maximum size.

## One permutation

Use eight full rounds and 22 partial rounds, the reference Grain
generator for `(8, 22)` and [DR-025's diagonal and matrices](DR-025-shared-poseidon2.md).
For input `(0, …, 15)`, the [known answer](../../vectors/poseidon2/v1.json)
begins `0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d`. On 2026-11-15
SuperNeo reported the same first three words and SHA-256 of the 1,328
bytes encoding the constants and diagonal (`92cf8267…b8fc`). The
original record left publication of SuperNeo's vector open. Its sponge
pads with `10*`. ProtogaLattice keeps DR-008's duplex.

## One row per S-box

The old cubic row would have required 300 rows for the shared permutation.
Adding `s⁷` gave `a·b·b + s⁷ = c`. A seventh power then took one row and
all other builders could set `s = 0`. For a permutation block,
[`permBlockFC_sized`](../../formal/ProtogaLattice/Proofs/Circuits/Gadgets/GadgetSize.lean)
counts 150 rows and 150 columns. [DR-032](DR-032-superneo-gate.md) later
removed the repeated factor `b` and kept the fourth form.

The fourth matrix and degree seven doubled each position message to
eight elements of `E`. At `2^20` the original light verifier made 278
permutation calls instead of 231. Its circuit grew from 128,666 to
135,363 rows despite the cheaper permutation. Two 66-step runs per
revision on an M5 Pro gave overlapping light-step times within the
observed spread. See the [historical measurements](README.md#decision-history).

The refresh budget at `2^23` exceeded the selection target
(historical `V1RefreshErrors`), so the maximum fell to `2^22`.
The binding route remained the basis for the knowledge claim
(ERR-PGL-015). DR-027 stacked the claims and removed refresh.
DR-028 set a single size, later revised by DR-030 and DR-033.
