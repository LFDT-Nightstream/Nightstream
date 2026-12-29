# DR-008: A transcript for the recursive verifier, Poseidon2 over F_q

Status: **Accepted** 2026-10-21. Replaces DR-007's hash, framing and
samplers. DR-010, DR-014, DR-015, DR-018 and DR-027 amend the schedule.
DR-027 removed DR-020's refresh pattern as amended by DR-024.
DR-022 replaced DR-012's field. DR-023 sets the decoder and DR-026
sets the permutation under DR-025's rule.

Use the same field transcript in Rust and in the recursive verifier.
Definition 15 leaves the hash open. SHAKE256 would require bit operations
inside a field circuit. SuperNeo also moves the checks into the field
and uses a width-16 Poseidon2 duplex.

## The permutation

Use Poseidon2 (Grassi, Khovratovich and Schofnegger, ePrint 2023/323)
over `q = 2^64 − 59` with `x^7`, eight full rounds and 22 partial rounds.
DR-025 takes the larger of the reference count with margin and the
ePrint 2026/1905 bound. DR-026 fits one S-box per row. The
[parameter checker](../checks/poseidon2_params.py) reproduces known
answers from HorizenLabs and Plonky3. It checks the Grain constants,
SuperNeo's diagonal and the external matrix against the
[permutation vector](../../vectors/poseidon2/v1.json).

## The sponge

Follow SAFE (ePrint 2023/522). Put the tag at capacity positions 12
and 13 and zero the remaining state. The rate is 12, the capacity four.
Absorb by addition. A squeeze after absorption permutes first.
Consecutive squeezes share a block. Absorbing after a squeeze starts
again at position zero.

Compute the tag outside the circuit. Frame the domain, parameter words
and operation pattern as in DR-007. Absorbs specify an element count.
Squeezes specify sample kind and count. Read the first 16 SHAKE256 bytes
as two little-endian words modulo `q`. This fixes labels and lengths
without absorbing them in the circuit.

## The statement

The verifier computes `acc/digest` from the accumulator it folds.
It cannot trust a prover-supplied digest. Reuse that digest in DR-018's
state hash `H(pp, i, z₀, z_i, acc/digest(U_i))` to avoid hashing the
full accumulator twice. Binding relies on collision resistance.
[Section 5 of SPEC.md](../../SPEC.md) gives the domains and schedule.

## Challenges from field elements

Use two words for an element of `E`, constant coordinate first.
DR-023 maps five field elements to 64 centered base-five digits.
For uniform draws and `q^5 = a · 5^64 + r`, each output has `a` or
`a + 1` preimages (`card_fiber_challengeOfDraw`). The uniform-challenge
model and its decoder adjustment remain distinct.

## Open

DR-013 assumes the Fiat-Shamir step. The permutation model is also
an assumption. The margin beyond 22 partial rounds remains a review
question (ePrint 2025/954 and 2026/1792, abstracts only).
