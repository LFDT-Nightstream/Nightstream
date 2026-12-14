import W22SubmittedLoss

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.Submitted

open Exec Ledger
open W22
open W22.BodyCodec (reader)
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Setup)
local notation "R" => registry d
local notation "bytes" => W22.BodyCodec.width

variable {Tape B A : Type} (p : Experiments d Tape B A) (φ : Mask d B)
  (output : Output d A) (accept : Bad A) (pad : Padding (registry d) bytes)

def Verifies : Prop :=
  ∀ a s z hash table aux,
    let fs := simulated d p φ a s z hash table aux
    let result := (p a s z).eval fs hash
    Short.Clean (p a s z) fs hash → accept a s result →
      W22.Public.verify ((R).direct a) ((R).shape a) (R).tx reader s (output a s result) table

def evaluation (a : Seed) (s : Supply) (t : ∀ a, Coins d Tape B a) (b : Bank R a bytes) : A :=
  let fs := simulated d p φ a s (t a).1 (t a).2.1 (oracle R a b none) (t a).2.2
  (p a s (t a).1).eval fs (t a).2.1

def recovered : Event R bytes (∀ a, Coins d Tape B a) :=
  fun a s t b =>
    Embedded.event d (score d p φ accept) a s t b ∧
    DirectReceipt R schedule reader (family d p φ output) pad a s t b ∧
    Ledger.original R (family d p φ output) a s t b =
      directOutput R a (output a s (evaluation d p φ a s t b)).output

theorem original_evaluation (a : Seed) (s : Supply) (t : ∀ a, Coins d Tape B a) (b : Bank R a bytes) :
    Ledger.original R (family d p φ output) a s t b =
      directOutput R a (output a s (evaluation d p φ a s t b)).output := by
  refine (Embedded.original_eq d (compile d p φ output) a s t b).trans ?_
  exact congrArg (fun q : Public.Proof ((R).direct a) bytes => directOutput R a q.output)
    (Short.compile_run (φ a) (t a).2.2 (t a).2.1 (p a s (t a).1) (output a s) (oracle R a b none))

theorem compiled_verifies (verifies : Verifies d p φ output accept)
    (a : Seed) (s : Supply) (t : Coins d Tape B a) (table : Public.Oracle ((R).direct a) bytes)
    (scored : score d p φ accept a s t table) :
    Public.verify ((R).direct a) ((R).shape a) (R).tx reader s
      ((compile d p φ output a s t).run table) table := by
  rw [compile, Short.compile_run]
  exact verifies a s t.1 t.2.1 table t.2.2 scored.1 scored.2

theorem accepted_of_score (verifies : Verifies d p φ output accept)
    (a : Seed) (s : Supply) (t : ∀ a, Coins d Tape B a) (b : Bank R a bytes)
    (scored : Embedded.event d (score d p φ accept) a s t b) :
    Ledger.accepted R schedule reader (family d p φ output) a s t b := by
  refine ⟨⟨schedule, header none⟩, ?_⟩
  unfold submitted family
  rw [Embedded.compile_run]
  exact ⟨direct_metadata d, compiled_verifies d p φ output accept verifies a s (t a) _ scored⟩

theorem recovery_or_failure (verifies : Verifies d p φ output accept)
    (a : Seed) (s : Supply) (t : ∀ a, Coins d Tape B a) (b : Bank R a bytes)
    (scored : Embedded.event d (score d p φ accept) a s t b) :
    recovered d p φ output accept pad a s t b ∨
      directFailure R schedule reader (family d p φ output) pad a s t b := by
  by_cases receipt : DirectReceipt R schedule reader (family d p φ output) pad a s t b
  · exact .inl ⟨scored, receipt, original_evaluation d p φ output a s t b⟩
  · exact .inr ⟨accepted_of_score d p φ output accept verifies a s t b scored, receipt⟩

variable [Fintype Tape] [Nonempty Tape] [Fintype B] [Nonempty B]

theorem recovery_loss (bounded : Bounded d p) (fibres : Fibres d φ)
    (verifies : Verifies d p φ output accept) :
    mean d p accept ≤ 1 / 2 ^ 200 + chance R (recovered d p φ output accept pad) +
      chance R (directFailure R schedule reader (family d p φ output) pad) := by
  refine (simulation d p φ accept bounded fibres).trans ?_
  rw [← Embedded.chance_eq, add_assoc]
  exact add_le_add le_rfl ((Automatic.mono R
    (recovery_or_failure d p φ output accept pad verifies)).trans (Automatic.union R _ _))

theorem recovery_gap (bounded : Bounded d p) (fibres : Fibres d φ)
    (verifies : Verifies d p φ output accept) :
    mean d p accept - chance R (recovered d p φ output accept pad) ≤
      1 / 2 ^ 200 + chance R (directFailure R schedule reader (family d p φ output) pad) := by
  rw [sub_le_iff_le_add, add_right_comm]
  exact recovery_loss d p φ output accept pad bounded fibres verifies

theorem recovery_ten (bounded : Bounded d p) (fibres : Fibres d φ)
    (verifies : Verifies d p φ output accept)
    (akita : directAdvantage R reader (family d p φ output) pad ≤ 1 / 2 ^ 12)
    (hash : chance R (directCollision R reader (family d p φ output) pad) ≤ 1 / 2 ^ 13) :
    mean d p accept - chance R (recovered d p φ output accept pad) ≤
      1 / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 ∧
    chance R (directFailure R schedule reader (family d p φ output) pad) ≤
      1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 ∧
    (1 : ℝ) / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 < 1 / 2 ^ 10 ∧
    Ledger.Work R reader (family d p φ output) pad none := by
  obtain ⟨_, bound, _, work⟩ := Authorized.ledger_ten d reader (family d p φ output) pad
    (Embedded.compile_bound d _ (compile_bound d p φ output bounded)) akita hash
  refine ⟨?_, bound, numerical, work⟩
  rw [add_assoc, add_assoc, ← add_assoc (1 / 2 ^ 35 : ℝ)]
  exact (recovery_gap d p φ output accept pad bounded fibres verifies).trans (add_le_add le_rfl bound)

end
end ProtogaLattice.Akita.Automatic.Authorized.Submitted

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.original_evaluation
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.compiled_verifies
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.accepted_of_score
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.recovery_or_failure
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.recovery_loss
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.recovery_gap
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.recovery_ten
