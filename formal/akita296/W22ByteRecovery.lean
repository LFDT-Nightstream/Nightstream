import W22ByteAcceptance
import W22SubmittedSubprobability

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W22 W22.Native
open Fresh24.W24Terminal (Last)
open Fresh24.Factored.Small.Ideal.Short (tag_array)
local notation "digestTag" => Fresh24.Factored.Small.Ideal.Short.tag
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "K" => BodyCodec.E
noncomputable section

open Ledger
open W22.BodyCodec (reader)
attribute [local instance low] Classical.propDecidable

variable (d : Authorized.Setup) {Tape : Type} (p : Producers d Tape)
local notation "reg" => registry d

variable (pad : Padding (registry d) BodyCodec.width) (test : Test)

def allResults : Test := fun _ _ _ => True

def recovered :=
  Submitted.recovered d (run d p) (project d) (present d pad) (observed d test) pad

theorem verifies :
    Submitted.Verifies d (run d p) (project d) (present d pad) (observed d test) := by
  intro a s z hash table aux fs result clean accepted
  obtain ⟨v, found, ok, _⟩ := accepted
  rw [found]
  exact transfer d p a s z hash table aux (v := v) found clean ok

variable [Fintype Tape] [Nonempty Tape]

def failure :=
  Submitted.jointFailure d (run d p) (project d) (present d pad) (observed d test) pad

theorem split_probability :
    probability d p test = chance reg (recovered d p pad test) + failure d p pad test :=
  Submitted.mean_eq d (run d p) (project d) (present d pad) (observed d test) pad (fibres d)

omit [Nonempty Tape] in
theorem no_false_recovery :
    chance reg (recovered d p pad (falseOutput d)) = 0 := by
  have never : recovered d p pad (falseOutput d) = fun _ _ _ _ => False := by
    funext a s t b
    exact propext ⟨fun got => by
      let v := Submitted.evaluation d (run d p) (project d) a s t b
      have bad : observed d (falseOutput d) a s v := got.1.2
      obtain ⟨r, found, _, wrong⟩ := bad
      obtain ⟨_, realized⟩ := got.2.1
      rw [got.2.2] at realized
      change Realizes _ _ (directOutput _ _ (present d pad a s v).output) _ at realized
      rw [found] at realized
      exact wrong ⟨_, realized⟩, False.elim⟩
  rw [never]
  simp [chance]

theorem false_eq :
    probability d p (falseOutput d) = failure d p pad (falseOutput d) := by
  rw [split_probability d p pad, no_false_recovery, zero_add]

theorem recovery_ten (lim : Bounded d p)
    (akita : directAdvantage reg reader (family d p pad) pad ≤ 1 / 2 ^ 12)
    (hash : chance reg (directCollision reg reader (family d p pad) pad) ≤ 1 / 2 ^ 13) :
    probability d p test = chance reg (recovered d p pad test) + failure d p pad test ∧
    0 ≤ failure d p pad test ∧
    failure d p pad test ≤ 1 / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 ∧
    (1 : ℝ) / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 < 1 / 2 ^ 10 ∧
    Ledger.Work reg reader (family d p pad) pad none := by
  obtain ⟨loss, _, num, work⟩ :=
    Submitted.recovery_ten d (run d p) (project d) (present d pad) (observed d test) pad
      (bound d p lim) (fibres d) (verifies d p pad test) akita hash
  refine ⟨split_probability d p pad test, Submitted.failure_nonneg d (run d p) (project d)
    (present d pad) (observed d test) pad, ?_, num, work⟩
  exact (Submitted.failure_eq d (run d p) (project d) (present d pad)
    (observed d test) pad (fibres d)).le.trans loss

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.verifies
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.split_probability
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.no_false_recovery
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.false_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.recovery_ten
