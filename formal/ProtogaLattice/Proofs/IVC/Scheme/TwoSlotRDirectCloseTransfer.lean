import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveStage
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target
import ProtogaLattice.Implementation.Circuits.Gadgets.SpongeGen
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRDirectClose

/-!
# The direct close of variant R: its open security obligation

Decision record: `paper/decisions/DR-044-direct-close.md`.

`two_slot_direct_close_transfer` is the obligation of variant R with the direct close as its
final verifier. `Claims.OpenSecurity` exports it beside `two_slot_recursion_transfer`. Knowledge soundness is proved for the ideal direct close alone, whose refresh
circuit checks no certificate and whose final verifier is given every exported certificate, in
the random permutation model of the certificates and of the spot-check deciders
(`VariantR.directClose_knowledgeSound_trace`). No probability is proved for the deployed step
circuits with the clear direct close, whose refresh circuit computes Poseidon2 and whose final
verifier reads no exported certificate. `two_slot_direct_close_transfer` states that scheme's
knowledge soundness up to collisions of its fixed sponges, with a free error. It is the sibling
of `two_slot_recursion_transfer` for the new final verifier and transfers nothing by its
statement: the ideal theorem is evidence for it and not a premise. It is the heuristic step of
recursive proof composition and is unproved for every error below one. The collisions are those
of `two_slot_ideal_sponge_collision`: the direct close hashes the digests that the final
verifier with tail certificates hashes.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- Knowledge soundness of the deployed step circuits of variant R with the clear direct close
as final verifier, up to collisions of its fixed sponges, for machines within `attackCost` and
extractors within `extractCost`, over a family of instances that a sampled seed keys. It is
`two_slot_recursion_transfer` with `VariantR.DirectCloseAccepts` in place of
`VariantR.RAccepts`. The proposition transfers nothing: it states this scheme's knowledge
soundness outright with a free `ε`, and nothing in it refers to the ideal direct close or to
its bound. `VariantR.directClose_knowledgeSound_trace` is evidence for it and not a premise.

`X` and `R` give a two-slot instance and variant R's parameters for each seed, `Ds` gives each
seed's two spot-check deciders, and each `R seed` is the deployed scheme. The first seven
hypotheses are those of `two_slot_recursion_transfer`, the first two and the last four for every
seed: the
instance's parameter words are `base` and then the seed's bytes; the state hash has at least
one output element, `0 < w`; `q ≤ 2^64`; each kind's step circuit is sound for its layout with
`VariantR.Certified` on Poseidon2; the layouts read depths below `q`; each kind's compiled step
is on the equation system of that kind's deployed circuit (`Compiles`); and each kind's
compiled step is sound within `err kind` on a random permutation (`SoundWithin`).

The eighth is on the deciders: each opens at least `directClosePositions = 134` positions.
Without it the proposition is false for small `ε`: a decider with no opened position accepts
every accumulator whose claim holds of some message, whatever the root commits to.

The experiment is that of `two_slot_recursion_transfer`. Fixed before the adversary: the
family, `base`, the deciders, the encodings of claims, `depth`, both profiles and the Poseidon2
permutation, which is never sampled. Sampled: a uniform 32-byte seed and the two machines'
tapes. The adversary `A` runs on the seed with a uniform tape. The extractor `E` is chosen after
`A` and reads the seed, `A`'s tape and its own coins. The probability of the following event is
at most `ε`: the output of `A` decodes under `claim seed` to a claim of at most `depth` steps
that the clear direct close `VariantR.DirectCloseAccepts` accepts on Poseidon2, and the output
of `E` is neither the bits of the 8-byte words of the witnesses of a run on the schedule of the
claim's length from `z_0` to `z_n`, nor the bits of the 8-byte words of `a ++ b` for a collision of
a fixed sponge as in `two_slot_ideal_sponge_collision`.

What differs from `two_slot_recursion_transfer`. The final verifier checks no tail certificate
and no lattice witness. It checks the circuits of the uncertified steps on assignments in the
clear and decides each kind's hash accumulator at the positions that a Poseidon2 sponge draws
from the accumulator and its message. So the heuristic step covers two uses of Poseidon2 as the
ideal permutation: the certificates that the refresh circuits verify, as before, and the
drawing of the opened positions, which is a Fiat–Shamir challenge of the final verifier and of
no circuit. The lattice accumulators are not decided, and the proposition asks nothing of them:
the ideal theorem reads no property of the lattice fold.

`V1RDirectCloseTransferPremises` (`tests/V1R/TwoSlotRDirectCloseTransfer.lean`) proves that the
eight hypotheses hold together at the deployed v1 instance with the deciders `rSpot`, with one
`err` for all seeds, so the proposition is not empty there. `V1RDirectCloseTransferGives` in
the same file adds that at that instance the proposition holds exactly when its conclusion
does. That is a fact about the hypotheses. It does not prove the proposition and nothing
assumes it.

Scope. The remarks of `two_slot_recursion_transfer` on constant collisions, constant claims,
the bound on the steps, the free `err` and the encodings hold here word for word; an accepted
claim of the direct close exists for every number of steps below `q` at v1's sizes
(`V1RDirectCloseNonVacuous`). No `ε` is tied to the number of positions beyond the eighth
hypothesis.

The proposition is a knowledge assumption and not a falsifiable one: it asserts an extractor
for every machine. It is unproved for every `ε` below one. -/
def two_slot_direct_close_transfer {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Fintype K] [DecidableEq K]
    [Algebra (ZMod q) K] {ν lam l₂ sp tq ρ : ℕ}
    (X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K 4 ν lam l₂ sp tq ρ)
    (Ds : List UInt8 → Protocols.TwoSlot.CircuitKind →
      Protocols.HashAccumulation.SpotDecider (ZMod q) 4)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (err : Protocols.TwoSlot.CircuitKind → ℕ → ℝ)
    (claim : ∀ seed, Encoding ((R seed).DirectCloseClaim (Ds seed)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  (∀ seed, (X seed).params = base ++ seed.map UInt8.toNat) → (∀ seed, 0 < (X seed).w) →
    q ≤ 2 ^ 64 →
    (∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q))) →
    (∀ seed kind, (R seed).StepRanged kind (lay seed kind)) →
    (∀ seed, (X seed).Compiles (R seed).steps) →
    (∀ seed kind, ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind)) →
    (∀ seed kind, directClosePositions ≤ (Ds seed kind).queries) →
    ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
      ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
        advantage 32 (fun seed attackOutput extracted =>
          ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
            (R seed).DirectCloseAccepts (Ds seed) (Exec.Duplex.poseidonZ q) c ∧
            ¬ ((∃ ws : List (Fin (X seed).ww → Fin q),
                extracted = seedBits (Exec.Duplex.bytesOfElems (ws.flatMap List.ofFn)) ∧
                  ws.length = c.steps ∧ (R seed).ScheduledRun Protocols.TwoSlot.base c.z0 ws ∧
                  ws.foldl (R seed).scheme.step c.z0 = c.zn) ∨
              ∃ a b : List (Fin q), extracted = seedBits (Exec.Duplex.bytesOfElems (a ++ b)) ∧
                a.length = b.length ∧
                ((Exec.Duplex.HashCollision (X seed).sponge (R seed).stateTag (X seed).w a b ∧
                    ∃ x y, a = (R seed).stateElems x ∧ b = (R seed).stateElems y) ∨
                  (Exec.Duplex.HashCollision (X seed).sponge (X seed).digestTag 4 a b ∧
                    ∃ x y, a = (X seed).digestInput x ∧ b = (X seed).digestInput y) ∨
                  (Exec.Duplex.HashCollision (X seed).sponge (R seed).pendTag 4 a b ∧
                    ∃ x y, a = (R seed).pendInput x ∧ b = (R seed).pendInput y) ∨
                  (∃ kind,
                    Exec.Duplex.HashCollision (X seed).sponge ((R seed).accTag kind) 4 a b ∧
                      ∃ x y, a = (R seed).accInput kind x ∧ b = (R seed).accInput kind y) ∨
                  (Exec.Duplex.HashCollision (X seed).sponge (R seed).expTag 4 a b ∧
                    ∃ kind x y,
                      a = (R seed).expInput kind x ∧ b = (R seed).expInput kind y)))) A E ≤ ε

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
