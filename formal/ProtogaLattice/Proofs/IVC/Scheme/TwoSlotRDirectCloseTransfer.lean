import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveStage
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target
import ProtogaLattice.Implementation.Circuits.Gadgets.SpongeGen
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRDirectClose
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.ClassLimits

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
recursive proof composition, and no theorem proves it at an error below one at an instance that
meets its hypotheses. The collisions are those
of `two_slot_ideal_sponge_collision`: the direct close hashes the digests that the final
verifier with tail certificates hashes.

* `CompiledStep.not_soundWithin_of_neg`: a compiled step is sound within no error that is
  negative at a number of queries some adversary keeps.
* `VariantR.HonestOutput`, `VariantR.DirectCloseHonestOutput`: a machine's output that decodes
  to an accepted claim with a run on the schedule, for each of the two final verifiers.
* `two_slot_direct_close_transfer`: **the open proposition**: seven hypotheses and then four
  conclusions, that the compiled steps are sound within `err`, that `ε` is not negative, that
  the adversary's class holds an honest machine, and the bound.
* `direct_close_transfer_one`: it holds at `ε = 1` where the compiled steps are sound within
  `err`, the class holds an honest machine and the extractor's profile has a machine.
* `direct_close_transfer_false_of_no_control`, `direct_close_transfer_false_of_neg`,
  `direct_close_transfer_false_of_unsound`: **what refutes it** where its seven hypotheses hold:
  an adversary's profile with no control, a negative `ε`, or a compiled step that is not sound
  within `err`, as at an `err` with a negative value.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

omit [Fintype K] in
/-- **A compiled step is sound within no error that is negative** at a number of queries that
some adversary keeps: the share of the permutations on which it fails is not negative. -/
theorem not_soundWithin_of_neg (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)) {err : ℕ → ℝ} {Q : ℕ}
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c)
      (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (bounded : A.QueryBound Q)
    (neg : err Q < 0) : ¬ Z.SoundWithin C₀ ec r err :=
  fun sound => absurd ((sound Q A bounded).trans_lt neg) (not_lt.mpr (by positivity))

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- **An honest output for the final verifier with tail certificates**: it decodes under `claim`
to a claim of at most `depth` steps that `VariantR.RAccepts` accepts on Poseidon2 and that has a
run on the schedule of its length from `z_0` to `z_n`. -/
def VariantR.HonestOutput {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K]
    {ν lam l₂ sp tq ρ : ℕ} {X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (R : X.VariantR K 4 ν lam l₂ sp tq ρ)
    (claim : Encoding (Claim R.types (Protocols.TwoSlot.Slots X.shape.AccWitness × R.Final)))
    (depth : ℕ) (output : List Bool) : Prop :=
  ∃ c, claim.decode output = some c ∧ c.steps ≤ depth ∧ R.RAccepts (Exec.Duplex.poseidonZ q) c ∧
    ∃ ws : List (Fin X.ww → Fin q), ws.length = c.steps ∧
      R.ScheduledRun Protocols.TwoSlot.base c.z0 ws ∧ ws.foldl R.scheme.step c.z0 = c.zn

/-- **An honest output for the clear direct close**: it decodes under `claim` to a claim of at
most `depth` steps that `VariantR.DirectCloseAccepts` accepts on Poseidon2 and that has a run on
the schedule of its length from `z_0` to `z_n`. -/
def VariantR.DirectCloseHonestOutput {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K]
    {ν lam l₂ sp tq ρ : ℕ} {X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (R : X.VariantR K 4 ν lam l₂ sp tq ρ)
    (Ds : Protocols.TwoSlot.CircuitKind → Protocols.HashAccumulation.SpotDecider (ZMod q) 4)
    (claim : Encoding (R.DirectCloseClaim Ds)) (depth : ℕ) (output : List Bool) : Prop :=
  ∃ c, claim.decode output = some c ∧ c.steps ≤ depth ∧
    R.DirectCloseAccepts Ds (Exec.Duplex.poseidonZ q) c ∧
    ∃ ws : List (Fin X.ww → Fin q), ws.length = c.steps ∧
      R.ScheduledRun Protocols.TwoSlot.base c.z0 ws ∧ ws.foldl R.scheme.step c.z0 = c.zn

/-- Knowledge soundness of the deployed step circuits of variant R with the clear direct close
as final verifier, up to collisions of its fixed sponges, for machines within `attackCost` and
extractors within `extractCost`, over a family of instances that a sampled seed keys. It is
`two_slot_recursion_transfer` with `VariantR.DirectCloseAccepts` in place of
`VariantR.RAccepts`. The proposition transfers nothing: it states this scheme's knowledge
soundness outright with a free `ε`, and nothing in it refers to the ideal direct close or to
its bound. `VariantR.directClose_knowledgeSound_trace` is evidence for it and not a premise.

`X` and `R` give a two-slot instance and variant R's parameters for each seed, `Ds` gives each
seed's two spot-check deciders, and each `R seed` is the deployed scheme. The first six
hypotheses are those of `two_slot_recursion_transfer`, the first two and the last three for
every seed: the
instance's parameter words are `base` and then the seed's bytes; the state hash has at least
one output element, `0 < w`; `q ≤ 2^64`; each kind's step circuit is sound for its layout with
`VariantR.Certified` on Poseidon2; the layouts read depths below `q`; and each kind's compiled
step is on the equation system of that kind's deployed circuit (`Compiles`).

The seventh is on the deciders: each opens at least `directClosePositions = 134` positions.
Without it the proposition is false for small `ε`: a decider with no opened position accepts
every accumulator whose claim holds of some message, whatever the root commits to.

The four conclusions. Each kind's compiled step is sound within `err kind` on a random
permutation (`SoundWithin`), at every seed. `ε` is not negative. The class of `attackCost`
holds an honest machine (`HonestWithin` at `VariantR.DirectCloseHonestOutput`): one machine
within the profile whose output, at every seed and tape, decodes to a claim of at most `depth`
steps that the clear direct close accepts on Poseidon2 and that has a run on the schedule. And
the bound of the experiment below. `SoundWithin` was a hypothesis: at an `err` with a negative
value it is false (`CompiledStep.not_soundWithin_of_neg`), so the proposition held there at
every `ε`. Without the second and the third the bound holds at every `ε`, a negative one
included, at a profile that admits no machine (`direct_close_transfer_false_of_no_control`,
`direct_close_transfer_false_of_neg`, `direct_close_transfer_false_of_unsound`).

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
seven hypotheses and the soundness of the compiled steps hold together at the deployed v1
instance with the deciders `rSpot`, with one `err` for all seeds, so the proposition is not
empty there. `V1RDirectCloseTransferGives` in the same file adds that at that instance the
proposition holds exactly when its last three conclusions do. That is a fact about the
hypotheses. It does not prove the proposition and nothing assumes it.

Scope. The remarks of `two_slot_recursion_transfer` on constant collisions, constant claims,
the bound on the steps, the free `err` and the encodings hold here word for word; an accepted
claim of the direct close exists for every number of steps below `q` at v1's sizes
(`V1RDirectCloseNonVacuous`). No `ε` is tied to the number of positions beyond the eighth
hypothesis.

The proposition is a knowledge assumption and not a falsifiable one: it asserts an extractor
for every machine. No theorem proves it at an `ε` below one at an instance that meets its seven
hypotheses. It holds at `ε = 1` where the compiled steps are sound within `err`, the class holds
an honest machine and `extractCost` has a machine (`direct_close_transfer_one`). The honest
machine is asked of the named profile: for every family of accepted claims with runs some
profile has one (`exists_honestWithin`), and that profile's control holds a table over the
seeds. -/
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
    (∀ seed kind, directClosePositions ≤ (Ds seed kind).queries) →
    (∀ seed kind, ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind)) ∧ 0 ≤ ε ∧
    HonestWithin attackCost
      (fun seed output => (R seed).DirectCloseHonestOutput (Ds seed) (claim seed) depth output) ∧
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

section Limits

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Fintype K] [DecidableEq K]
  [Algebra (ZMod q) K] {ν lam l₂ sp tq ρ : ℕ}
  {X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K 4 ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → Protocols.TwoSlot.CircuitKind →
    Protocols.HashAccumulation.SpotDecider (ZMod q) 4}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {err : Protocols.TwoSlot.CircuitKind → ℕ → ℝ}
  {claim : ∀ seed, Encoding ((R seed).DirectCloseClaim (Ds seed))}
  {depth : ℕ} {attackCost extractCost : MachineProfile}

/-- **The proposition holds at `ε = 1`** where each kind's compiled step is sound within
`err kind` at every seed, the class of `attackCost` holds an honest machine and `extractCost`
has a machine: the extractor is any machine of its profile, and a chance is at most one. -/
theorem direct_close_transfer_one
    (sound : ∀ seed kind, ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind))
    (honest : HonestWithin attackCost
      (fun seed output => (R seed).DirectCloseHonestOutput (Ds seed) (claim seed) depth output))
    (extractors : extractCost.HasMachine) :
    two_slot_direct_close_transfer X R Ds lay base C₀ ec err claim depth attackCost
      extractCost 1 :=
  fun _ _ _ _ _ _ _ =>
    let ⟨eBits, E, admitted⟩ := extractors
    ⟨sound, zero_le_one, honest, fun _ A _ => ⟨eBits, E, admitted, advantage_le_one 32 _ A E⟩⟩

/-- **The proposition is false at an adversary's profile with no control**, at every `ε`,
where its seven hypotheses hold: the class is empty, so it holds no honest machine. Before the
honest machine was asked, the proposition held there at every `ε`. -/
theorem direct_close_transfer_false_of_no_control {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps)
    (positions : ∀ seed kind, directClosePositions ≤ (Ds seed kind).queries)
    (tape time : Polynomial ℕ) :
    ¬ two_slot_direct_close_transfer X R Ds lay base C₀ ec err claim depth ⟨0, tape, time⟩
      extractCost ε :=
  fun transfer => not_honestWithin_of_no_control tape time _
    (transfer params outputs word stepSound ranged compiles positions).2.2.1

/-- **The proposition is false at a negative `ε`**, where its seven hypotheses hold. -/
theorem direct_close_transfer_false_of_neg {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps)
    (positions : ∀ seed kind, directClosePositions ≤ (Ds seed kind).queries) (neg : ε < 0) :
    ¬ two_slot_direct_close_transfer X R Ds lay base C₀ ec err claim depth attackCost
      extractCost ε :=
  fun transfer => absurd
    (transfer params outputs word stepSound ranged compiles positions).2.1 (not_le.mpr neg)

/-- **The proposition is false where a compiled step is not sound within `err`**, at every
`ε` and every pair of profiles, where its seven hypotheses hold. An `err` with a negative value
at a number of queries that some adversary keeps is one (`CompiledStep.not_soundWithin_of_neg`).
While `SoundWithin` was a hypothesis the proposition held there. -/
theorem direct_close_transfer_false_of_unsound {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps)
    (positions : ∀ seed kind, directClosePositions ≤ (Ds seed kind).queries)
    {seed : List UInt8} {kind : Protocols.TwoSlot.CircuitKind}
    (unsound : ¬ ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind)) :
    ¬ two_slot_direct_close_transfer X R Ds lay base C₀ ec err claim depth attackCost
      extractCost ε :=
  fun transfer => unsound
    ((transfer params outputs word stepSound ranged compiles positions).1 seed kind)

end Limits

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
