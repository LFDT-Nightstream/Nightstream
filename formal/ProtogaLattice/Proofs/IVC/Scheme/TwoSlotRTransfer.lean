import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseTransfer
import ProtogaLattice.Proofs.Folding.TwoSlot.Coverage
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotLongRun
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR

/-!
# Variant R and the fixed sponges: three open security obligations and their limits

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 8.

`Claims.OpenSecurity` exports the three propositions of this file. None is proved at an error
below one at an instance that meets its hypotheses.

* `two_slot_sponge_collision`: collision resistance of the state sponge and digest sponge of a
  fixed two-slot instance.
* `two_slot_ideal_sponge_collision`: collision resistance of the fixed sponges of variant R over
  a sampled seed.
* `two_slot_recursion_transfer`: knowledge soundness of the deployed scheme of variant R up to
  collisions of its fixed sponges.
* `sponge_collision_one`, `ideal_sponge_collision_one`, `recursion_transfer_one`: where each
  holds at the error 1.
* `sponge_collision_false_of_no_control`, `sponge_collision_false_of_neg`,
  `ideal_sponge_collision_false_of_no_control`, `ideal_sponge_collision_false_of_neg`,
  `recursion_transfer_false_of_no_control`, `recursion_transfer_false_of_neg`,
  `recursion_transfer_false_of_unsound`: what refutes each: a profile with no control, a
  negative error, and for the transfer a step error that the compiled steps do not meet.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- Collision resistance of the fixed state sponge and digest sponge of a two-slot instance, for
machines within `attackCost`. The machine runs on the empty input with a uniform tape and wins
when its output decodes under `pair` to two hash inputs that are a
`LaneTwoSlotIVC.SpongeCollision`: both in range, with one state hash, and with one output of the
state sponge or of the digest sponge on two different element lists. Three statements: `δ` is
not negative, some machine is within `attackCost` (`MachineProfile.HasMachine`), and every
admitted machine wins with probability at most `δ`. Without the first two the third holds at
every `δ`, a negative one included, at a profile that admits no machine
(`TwoAccumulator.sponge_collision_false_of_no_control`, `sponge_collision_false_of_neg`). The
class is asked to hold a machine and nothing of it: the machines of this class are the
adversaries, and none of them is honest. The instance is fixed and there is no seed. A machine
that holds a collision in its control would win on every tape, and no theorem here says which
profiles allow such a machine. No theorem proves the proposition at a `δ` below one. It holds at
`δ = 1` at a profile with a machine (`TwoAccumulator.sponge_collision_one`). -/
def two_slot_sponge_collision {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    (X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) [Fact (Exec.NonSquare q r)] [NeZero N]
    (pair : Encoding (HashInput X.types × HashInput X.types)) (attackCost : MachineProfile)
    (δ : ℚ) : Prop :=
  0 ≤ δ ∧ attackCost.HasMachine ∧
    ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      evidenceChance 0 A (fun _ output =>
        ∃ a b, pair.decode output = some (a, b) ∧ X.SpongeCollision a b) ≤ δ

/-- Collision resistance of the fixed sponges of variant R, for machines within `attackCost`,
over a family of instances that a sampled seed keys.

`X` and `R` give a two-slot instance and variant R's parameters for each seed. There are three
hypotheses. Each instance's parameter words are `base` and then the seed's bytes. Every tag
below is DR-008's `Duplex.tag` of a label, these words and a pattern, so the seed is in the
input of all of them. Each instance's state hash has at least one output element, `0 < w`. And
`q ≤ 2^64`, so an element fits one 8-byte word. The experiment samples a uniform 32-byte seed,
as `adaptive_ivc` does, and runs the machine on the seed with a uniform tape. The machine wins
when its output is the bits of the 8-byte words of `a ++ b`, for two different lists `a` and `b`
of field elements of one length that one of the scheme's sponges absorbs and on which it gives
one output: the state sponge at `stateTag` with `w` output elements on the `stateElems` of two
hash inputs, the lattice accumulator's digest sponge on two `digestInput`s, the pending sponge
on two `pendInput`s, a kind's accumulator sponge on two `accInput`s of that kind, or the export
sponge on two `expInput`s, each of the last four with 4 output elements. The proposition states three
things under the three hypotheses: `δ` is not negative, some machine is within `attackCost`
(`MachineProfile.HasMachine`), and every admitted machine wins with probability at most `δ`.
Without the first two the third holds at every `δ`, a negative one included, at a profile that
admits no machine (`TwoAccumulator.ideal_sponge_collision_false_of_no_control`,
`ideal_sponge_collision_false_of_neg`). The class is asked to hold a machine and nothing of it:
its machines are the adversaries, and none of them is honest.

Why the last two hypotheses. With `w = 0` the state hash has no output, every two different
lists have one hash, and the proposition would be false for every `δ` below one. With
`q > 2^64` two elements can have one 8-byte word, so the code would not determine the lists.

The output is read by this one fixed code and not by an encoding that is a parameter, because a
decoder that is chosen with the seed can return a collision on every string. The two lists have
one length because the sponge does not pad: a list and the same list with zeros after it can
have one hash. The lists are inputs that the sponge absorbs in the scheme and not any two lists
of field elements, so the proposition does not ask for collision resistance on inputs that no
hash of variant R is computed on. It still asks more than the extraction needs: a state
collision of `VariantR.SpongeCollision` is also between hash inputs in range with one state
hash, and neither is asked here.

Scope. A machine that prints a constant wins only on the seeds whose tag is the one of the
collision it holds, so a collision in the control does not give `δ = 1`. That rests on the
seed's share of each tag: no theorem here bounds how many seeds have one tag under SHAKE256,
and a table of collisions pays one entry a tag. A machine that guesses may win, so nothing is
claimed at `δ = 0`. For a family that does not meet the first hypothesis the proposition says
nothing: with tags that do not depend on the seed, one collision in the control wins on every
seed. The deployed v1 instance is a family of this form: its parameter words are a base list
and then its seed's bytes (`v1Instance_params` and `V1RTransferPremises` in
`tests/V1R/TwoSlotRTransferPremises.lean`). A deployment that fixes
its seed is one seed of this experiment, so the bound is an average over seeds and not a
statement about that deployment. No theorem proves the proposition at a `δ` below one for a
family that meets its hypotheses, it holds at `δ = 1` at a profile with a machine
(`TwoAccumulator.ideal_sponge_collision_one`), and no theorem derives from it the hypothesis of
`VariantR.ideal_history_trace`. -/
def two_slot_ideal_sponge_collision {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K]
    {cp ν lam l₂ sp tq ρ : ℕ}
    (X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ) (base : List ℕ)
    (attackCost : MachineProfile) (δ : ℚ) : Prop :=
  (∀ seed, (X seed).params = base ++ seed.map UInt8.toNat) → (∀ seed, 0 < (X seed).w) →
    q ≤ 2 ^ 64 →
    0 ≤ δ ∧ attackCost.HasMachine ∧
    ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      evidenceChance 32 A (fun seed output =>
        ∃ a b : List (Fin q), output = seedBits (Exec.Duplex.bytesOfElems (a ++ b)) ∧
          a.length = b.length ∧
          ((Exec.Duplex.HashCollision (X seed).sponge (R seed).stateTag (X seed).w a b ∧
              ∃ x y, a = (R seed).stateElems x ∧ b = (R seed).stateElems y) ∨
            (Exec.Duplex.HashCollision (X seed).sponge (X seed).digestTag 4 a b ∧
              ∃ x y, a = (X seed).digestInput x ∧ b = (X seed).digestInput y) ∨
            (Exec.Duplex.HashCollision (X seed).sponge (R seed).pendTag 4 a b ∧
              ∃ x y, a = (R seed).pendInput x ∧ b = (R seed).pendInput y) ∨
            (∃ kind, Exec.Duplex.HashCollision (X seed).sponge ((R seed).accTag kind) 4 a b ∧
              ∃ x y, a = (R seed).accInput kind x ∧ b = (R seed).accInput kind y) ∨
            (Exec.Duplex.HashCollision (X seed).sponge (R seed).expTag 4 a b ∧
              ∃ kind x y, a = (R seed).expInput kind x ∧ b = (R seed).expInput kind y))) ≤ δ

/-- Knowledge soundness of the deployed scheme of variant R up to collisions of its fixed
sponges, for machines within `attackCost` and extractors within `extractCost`, over a family of
instances that a sampled seed keys. The name is kept from an earlier statement. The proposition
transfers nothing: it states the deployed scheme's knowledge soundness outright with a free
`ε`, and nothing in it refers to the ideal scheme or to its bound.
`VariantR.ideal_knowledgeSound_trace` is evidence for it and not a premise.

`X` and `R` give a two-slot instance and variant R's parameters for each seed, and each `R seed`
is the deployed scheme. The six hypotheses, the first two and the last three for every seed:
the instance's parameter words are `base` and then the seed's bytes, so the seed is in the input
of every tag of a fixed sponge; the state hash has at least one output element, `0 < w`;
`q ≤ 2^64`, so an element fits one 8-byte word and the fixed code below determines the lists it
writes; each kind's step circuit is sound for its layout with `VariantR.Certified` on Poseidon2, so a
satisfying assignment of the refresh circuit holds a certificate that the compiled verifier
accepts on DR-008's Poseidon2 `Duplex.poseidonZ q`, a function on the sponge's states that is a
permutation at v1's `q`; the layouts read depths below `q`; and each kind's compiled step is on
the equation system of that kind's deployed circuit (`Compiles`).

The four conclusions. Each kind's compiled step is sound within `err kind` on a random
permutation (`SoundWithin`), at every seed, as `VariantR.ideal_knowledgeSound_trace` assumes.
`ε` is not negative. The class of `attackCost` holds an honest machine (`HonestWithin` at
`VariantR.HonestOutput`): one machine within the profile whose output, at every seed and tape,
decodes to a claim of at most `depth` steps that the deployed final verifier accepts on
Poseidon2 and that has a run on the schedule. And the bound of the experiment below.
`SoundWithin` was a seventh hypothesis: at an `err` with a negative value it is false
(`CompiledStep.not_soundWithin_of_neg`), so the proposition held there at every `ε`. Without
the second and the third the bound holds at every `ε`, a negative one included, at a profile
that admits no machine (`TwoAccumulator.recursion_transfer_false_of_no_control`,
`recursion_transfer_false_of_neg`, `recursion_transfer_false_of_unsound`).

The experiment. Fixed before the adversary: the family, `base`, the encodings of claims,
`depth`, both profiles and the Poseidon2 permutation, which is never sampled. Sampled: a uniform
32-byte seed, as in `adaptive_ivc`, and the two machines' tapes. The adversary `A` runs on the
seed with a uniform tape. The extractor `E` is chosen after `A` and reads the seed, `A`'s tape
and its own coins. The probability of the following event is at most `ε`: the output of `A`
decodes under `claim seed` to a claim of at most `depth` steps that the deployed final verifier
`VariantR.RAccepts` accepts on Poseidon2, and the output of `E` is neither of two strings. The
first is the bits of the 8-byte words of the witnesses of a run on the schedule of the claim's
length from `z_0` to `z_n` (`VariantR.ScheduledRun`): an application step at each light step and
a rest at each refresh step. The second is the bits of the 8-byte words of `a ++ b` for a collision of
a fixed sponge as in `two_slot_ideal_sponge_collision`: two different lists of one length that
the state, digest, pending, accumulator or export sponge absorbs in the scheme, with one output
at the seed's tags.

Without the second hypothesis the proposition would hold for a reason that is no extraction:
with `w = 0` every two different inputs of the state hash collide, and an extractor that
prints two of them is right on every seed. `V1RTransferPremises`
(`tests/V1R/TwoSlotRTransferPremises.lean`) proves that the six hypotheses and the soundness of
the compiled steps hold together at the deployed v1 instance, which its seed keys, with one
`err` for all seeds, so the proposition is not empty there. `V1RTransferGives` in the same file
adds that at that instance the proposition holds exactly when its last three conclusions do,
and writes the bound out as `V1RDeployedKnowledgeSound`.
That is a fact about the hypotheses. It does not prove the proposition and nothing assumes it.

This is the standard heuristic step of recursive proof composition. It cannot be proved in the
random permutation model: the deployed refresh circuit computes the permutation, so its
equation system is not defined for a permutation that is sampled after the circuit is fixed.
The ideal and the deployed scheme use different refresh circuits, and hence different equation
systems: the ideal refresh circuit has no verifier block, and the certificates of the ideal
scheme are for the ideal systems while those of the deployed scheme are for the deployed ones.
So `VariantR.ideal_knowledgeSound_trace` over the ideal circuits is a statement about another
instance, and no theorem relates the two. The deployed final verifier reads no exported
certificate, and no theorem turns an accepted deployed claim into the certificates that
`VariantR.idealAccepts_of_rAccepts` takes as a hypothesis.

Scope, one check a sentence. An extractor that prints a constant collision is right only on
the seeds whose tag is the collision's, since the seed is in every tag and the output is read
by a fixed code, so a collision in the control gives no `ε` below one. An adversary that prints
a constant accepted claim is accepted only where the claim's state hashes are those of the
seed's tags, or at the claim of no step, whose run is the empty one; and an extractor
chosen after it may hold that one claim's witnesses, which is what `depth` and `extractCost`
pay for. `ε = 0` needs an extractor that finds a run or a collision at every seed within
`extractCost`, and `ε` below one fails only for an adversary within `attackCost` that finds
accepted claims with neither, so no counting argument forces `ε` to `0` or to `1`. The bound on
the steps is needed: an accepted deployed claim exists for every number of steps below `q` at
v1's sizes (`V1RCompleteNonVacuous`), the first string holds one witness a step, and the
extractor's budget is fixed. The conclusion `SoundWithin` makes the proposition false of a
compiled step that is not sound within `err`. `err` is still free and no `ε` is tied
to it: at an `err` of one or more `SoundWithin` holds of every compiled step, so the content is
in an `err` and an `ε` stated together. The encodings `claim` are parameters and nothing is asked of
them: a decoder chosen with the seed can read one string as an accepted claim with no valid
run wherever one exists, so the proposition has meaning only for encodings that one machine
computes. For a family that does not meet the first hypothesis the proposition says nothing.
The deployed v1 instance meets it, and a deployment that fixes its seed is one seed of this
experiment.

The proposition is a knowledge assumption and not a falsifiable one: it asserts an extractor
for every machine. The hypotheses on sizes of `VariantR.ideal_knowledgeSound_trace` are not
repeated here. No theorem proves the proposition at an `ε` below one at an instance that meets
its six hypotheses. It holds at `ε = 1` where the compiled steps are sound within `err`, the
class holds an honest machine and `extractCost` has a machine
(`TwoAccumulator.recursion_transfer_one`). The honest machine is asked of the named profile: for
every family of accepted claims with runs some profile has one (`exists_honestWithin`), and
that profile's control holds a table over the seeds. -/
def two_slot_recursion_transfer {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Fintype K] [DecidableEq K]
    [Algebra (ZMod q) K] {ν lam l₂ sp tq ρ : ℕ}
    (X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (R : ∀ seed, (X seed).VariantR K 4 ν lam l₂ sp tq ρ)
    (lay : ∀ seed kind, (R seed).Layout kind) (base : List ℕ)
    (C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (err : Protocols.TwoSlot.CircuitKind → ℕ → ℝ)
    (claim : ∀ seed, Encoding
      (Claim (R seed).types (Protocols.TwoSlot.Slots (X seed).shape.AccWitness × (R seed).Final)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  (∀ seed, (X seed).params = base ++ seed.map UInt8.toNat) → (∀ seed, 0 < (X seed).w) →
    q ≤ 2 ^ 64 →
    (∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q))) →
    (∀ seed kind, (R seed).StepRanged kind (lay seed kind)) →
    (∀ seed, (X seed).Compiles (R seed).steps) →
    (∀ seed kind, ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind)) ∧ 0 ≤ ε ∧
    HonestWithin attackCost
      (fun seed output => (R seed).HonestOutput (claim seed) depth output) ∧
    ∀ (aBits : ℕ → ℕ) (A : Run aBits), attackCost.Admits aBits A →
      ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
        advantage 32 (fun seed attackOutput extracted =>
          ∃ c, (claim seed).decode attackOutput = some c ∧ c.steps ≤ depth ∧
            (R seed).RAccepts (Exec.Duplex.poseidonZ q) c ∧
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

section Sponge

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  (X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) [Fact (Exec.NonSquare q r)] [NeZero N]
  (pair : Encoding (HashInput X.types × HashInput X.types))

/-- `two_slot_sponge_collision` holds at the bound 1 at a profile with a machine: a
chance is at most one. -/
theorem sponge_collision_one {attackCost : MachineProfile} (attackers : attackCost.HasMachine) :
    two_slot_sponge_collision X pair attackCost 1 :=
  ⟨zero_le_one, attackers, fun _ A _ => evidenceChance_le_one 0 A _⟩

/-- `two_slot_sponge_collision` is false at a profile with no control, at every
bound: no machine is within that profile. -/
theorem sponge_collision_false_of_no_control (tape time : Polynomial ℕ) (δ : ℚ) :
    ¬ two_slot_sponge_collision X pair ⟨0, tape, time⟩ δ :=
  fun resistant => MachineProfile.not_hasMachine_of_no_control tape time resistant.2.1

/-- `two_slot_sponge_collision` is false at a negative bound. -/
theorem sponge_collision_false_of_neg (attackCost : MachineProfile) {δ : ℚ} (neg : δ < 0) :
    ¬ two_slot_sponge_collision X pair attackCost δ :=
  fun resistant => absurd resistant.1 (not_le.mpr neg)

end Sponge

section IdealSponge

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Algebra (ZMod q) K]
  {cp ν lam l₂ sp tq ρ : ℕ}
  (X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
  (R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ) (base : List ℕ)

/-- `two_slot_ideal_sponge_collision` holds at the bound 1 at a profile with a
machine: a chance is at most one. -/
theorem ideal_sponge_collision_one {attackCost : MachineProfile}
    (attackers : attackCost.HasMachine) :
    two_slot_ideal_sponge_collision X R base attackCost 1 :=
  fun _ _ _ => ⟨zero_le_one, attackers, fun _ A _ => evidenceChance_le_one 32 A _⟩

/-- `two_slot_ideal_sponge_collision` is false at a profile with no control, at
every bound, where its three hypotheses hold: no machine is within that profile. -/
theorem ideal_sponge_collision_false_of_no_control
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64) (tape time : Polynomial ℕ) (δ : ℚ) :
    ¬ two_slot_ideal_sponge_collision X R base ⟨0, tape, time⟩ δ :=
  fun resistant =>
    MachineProfile.not_hasMachine_of_no_control tape time (resistant params outputs word).2.1

/-- `two_slot_ideal_sponge_collision` is false at a negative bound, where its three
hypotheses hold. -/
theorem ideal_sponge_collision_false_of_neg
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64) (attackCost : MachineProfile)
    {δ : ℚ} (neg : δ < 0) :
    ¬ two_slot_ideal_sponge_collision X R base attackCost δ :=
  fun resistant => absurd (resistant params outputs word).1 (not_le.mpr neg)

end IdealSponge

section Transfer

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (Exec.NonSquare q r)] [NeZero N] {K : Type} [Field K] [Fintype K] [DecidableEq K]
  [Algebra (ZMod q) K] {ν lam l₂ sp tq ρ : ℕ}
  {X : List UInt8 → Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K 4 ν lam l₂ sp tq ρ}
  {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
  {C₀ : RoK.Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {err : Protocols.TwoSlot.CircuitKind → ℕ → ℝ}
  {claim : ∀ seed, Encoding
    (Claim (R seed).types (Protocols.TwoSlot.Slots (X seed).shape.AccWitness × (R seed).Final))}
  {depth : ℕ} {attackCost extractCost : MachineProfile}

/-- `two_slot_recursion_transfer` holds at `ε = 1` where each kind's compiled step
is sound within `err kind` at every seed, the class of `attackCost` holds an honest machine and
`extractCost` has a machine: the extractor is any machine of its profile, and a chance is at
most one. -/
theorem recursion_transfer_one
    (sound : ∀ seed kind, ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind))
    (honest : HonestWithin attackCost
      (fun seed output => (R seed).HonestOutput (claim seed) depth output))
    (extractors : extractCost.HasMachine) :
    two_slot_recursion_transfer X R lay base C₀ ec err claim depth attackCost
      extractCost 1 :=
  fun _ _ _ _ _ _ =>
    let ⟨eBits, E, admitted⟩ := extractors
    ⟨sound, zero_le_one, honest, fun _ A _ => ⟨eBits, E, admitted, advantage_le_one 32 _ A E⟩⟩

/-- `two_slot_recursion_transfer` is false at an adversary's profile with no
control, at every `ε`, where its six hypotheses hold: the class is empty, so it holds no honest
machine. -/
theorem recursion_transfer_false_of_no_control {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps) (tape time : Polynomial ℕ) :
    ¬ two_slot_recursion_transfer X R lay base C₀ ec err claim depth
      ⟨0, tape, time⟩ extractCost ε :=
  fun transfer => not_honestWithin_of_no_control tape time _
    (transfer params outputs word stepSound ranged compiles).2.2.1

/-- `two_slot_recursion_transfer` is false at a negative `ε`, where its six
hypotheses hold. -/
theorem recursion_transfer_false_of_neg {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps) (neg : ε < 0) :
    ¬ two_slot_recursion_transfer X R lay base C₀ ec err claim depth attackCost
      extractCost ε :=
  fun transfer => absurd
    (transfer params outputs word stepSound ranged compiles).2.1 (not_le.mpr neg)

/-- `two_slot_recursion_transfer` is false where a compiled step is not sound
within `err`, at every `ε` and every pair of profiles, where its six hypotheses hold. An `err`
with a negative value at a number of queries that some adversary keeps is one
(`CompiledStep.not_soundWithin_of_neg`). -/
theorem recursion_transfer_false_of_unsound {ε : ℚ}
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (outputs : ∀ seed, 0 < (X seed).w) (word : q ≤ 2 ^ 64)
    (stepSound : ∀ seed kind,
      (R seed).StepSound kind (lay seed kind) ((R seed).Certified (Exec.Duplex.poseidonZ q)))
    (ranged : ∀ seed kind, (R seed).StepRanged kind (lay seed kind))
    (compiles : ∀ seed, (X seed).Compiles (R seed).steps)
    {seed : List UInt8} {kind : Protocols.TwoSlot.CircuitKind}
    (unsound : ¬ ((R seed).steps kind).SoundWithin C₀ ec 12 (err kind)) :
    ¬ two_slot_recursion_transfer X R lay base C₀ ec err claim depth attackCost
      extractCost ε :=
  fun transfer => unsound ((transfer params outputs word stepSound ranged compiles).1 seed kind)

end Transfer

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
