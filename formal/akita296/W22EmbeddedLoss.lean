import W22Embedded
import K30ChoiceMean

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.Embedded

open Exec Ledger
open W22.BodyCodec (reader)
local notation "bytes" => W22.BodyCodec.width
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Setup)
local notation "R" => registry d

private theorem marginal {I : Type} [Fintype I] [DecidableEq I] {A : I → Type}
    [∀ i, Fintype (A i)] [∀ i, Nonempty (A i)] (i : I) (f : A i → ℝ) :
    (𝔼 t : ∀ j, A j, f (t i)) = 𝔼 x, f x := by
  rw [K30.Families.resample i]
  simp only [Function.update_self, Finset.expect_const Finset.univ_nonempty]

private theorem first_mean {A B : Type} [Fintype A] [Fintype B] [Nonempty B]
    (f : A → ℝ) : (𝔼 t : A × B, f t.1) = 𝔼 x, f x := by
  rw [← Finset.univ_product_univ, Finset.expect_product]
  simp only [Finset.expect_const Finset.univ_nonempty]

theorem oracle_mean (a : Seed) (f : W22.Public.Oracle ((R).direct a) bytes → ℝ) :
    (𝔼 b : Bank R a bytes, f (oracle R a b none)) = 𝔼 fs, f fs := by
  refine (marginal (A := Coins R a bytes) none (fun c => f (read R a bytes none c))).trans ?_
  exact first_mean (B := _) f

abbrev Score (Tape : Seed → Type) :=
  ∀ a, Supply → Tape a → W22.Public.Oracle ((R).direct a) bytes → Prop

variable {Tape : Seed → Type} (p : Producers d Tape) (score : Score d Tape)

def event : Event R bytes (∀ a, Tape a) :=
  fun a s t b => score a s (t a) (oracle R a b none)

def Hit : Prop :=
  ∀ a s t fs, score a s t fs →
    W22.Public.verify ((R).direct a) ((R).shape a) (R).tx reader s ((p a s t).run fs) fs ∧
      ¬∃ w, Realizes R schedule (directOutput R a ((p a s t).run fs).output) w

theorem forgery_of_score (hit : Hit d p score) (a : Seed) (s : Supply) (t : ∀ a, Tape a)
    (b : Bank R a bytes) (scored : event d score a s t b) :
    Ledger.forgery R schedule reader (compile d p) a s t b := by
  obtain ⟨verified, falseOutput⟩ := hit a s (t a) (oracle R a b none) scored
  constructor
  · refine ⟨⟨schedule, header none⟩, ?_⟩
    unfold submitted
    rw [compile_run]
    exact ⟨direct_metadata d, verified⟩
  · rw [original_eq]
    exact falseOutput

variable [∀ a, Fintype (Tape a)]

def mean : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 t : Tape a, 𝔼 fs, if score a s t fs then (1 : ℝ) else 0

variable [∀ a, Nonempty (Tape a)]

theorem chance_eq : chance R (event d score) = mean d score := by
  unfold chance event mean
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ => ?_
  refine (marginal (A := Tape) a (fun t => 𝔼 b : Bank R a bytes,
    if score a s t (oracle R a b none) then (1 : ℝ) else 0)).trans ?_
  refine Finset.expect_congr rfl fun t _ => ?_
  exact oracle_mean d a (fun fs => if score a s t fs then (1 : ℝ) else 0)

theorem loss (hit : Hit d p score) :
    mean d score ≤ chance R (Ledger.forgery R schedule reader (compile d p)) := by
  rw [← chance_eq]
  exact Automatic.mono R (forgery_of_score d p score hit)

theorem ledger_ten (hit : Hit d p score) (pad : Padding R bytes)
    (budget : ∀ a s t, (p a s t).QueryBound (2^20 + 507))
    (akita : directAdvantage R reader (compile d p) pad ≤ 1 / 2^12)
    (hash : chance R (directCollision R reader (compile d p) pad) ≤ 1 / 2^13) :
    mean d score ≤ chance R (directFailure R schedule reader (compile d p) pad) ∧
    chance R (directFailure R schedule reader (compile d p) pad) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧
    Ledger.Work R reader (compile d p) pad none := by
  obtain ⟨bound, rest⟩ := Authorized.ledger_ten d reader (compile d p) pad
    (compile_bound d p budget) akita hash
  exact ⟨(loss d p score hit).trans bound, rest⟩

end
end ProtogaLattice.Akita.Automatic.Authorized.Embedded

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.oracle_mean
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.forgery_of_score
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.chance_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.loss
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Embedded.ledger_ten
