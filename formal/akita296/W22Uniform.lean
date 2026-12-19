import W22Report

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.W22.Uniform

open NightstreamFPrime.Spec.Compression.Akita
open Fresh24.W24 (Located)
open scoped BigOperators

noncomputable section

abbrev Index := W22.Index

theorem card : Fintype.card Index = 35 := (Fintype.card_fin _).trans occurrences

abbrev inventory := views.get

theorem inventory_fits (i : Index) : (inventory i).size ≤ 2 ^ 24 := fits i

abbrev Challenge (i : Index) :=
  Matrix (Fin (inventory i).rows) (Fin (inventory i).cols) (Rq (inventory i).degree)

abbrev Report (Ω : Type) := (s : Supply) → Ω → Option (Located s views)

variable {Ω : Type}

def ofBreak (attempt : (s : Supply) → Ω → Option (Break s)) : Report Ω :=
  fun s aux => (attempt s aux).bind (W22.report s)

theorem ofBreak_iff (attempt : (s : Supply) → Ω → Option (Break s)) (s : Supply) (aux : Ω) :
    (ofBreak attempt s aux).isSome ↔ ∃ z, attempt s aux = some z ∧ Held s z := by
  unfold ofBreak
  cases attempt s aux <;> simp [report_iff]

variable (report : Report Ω)

def solver (i : Index) (M : Challenge i) (coins : Supply × Ω) :
    Option ((inventory i).Kernel M) :=
  Setup.embedded inventory_fits report i M coins

theorem solver_isSome (i : Index) (M : Challenge i) (coins : Supply × Ω) :
    (solver report i M coins).isSome ↔
      ∃ z, report (Setup.embed (inventory i) M coins.1) coins.2 = some z ∧ z.1 = i :=
  Setup.embedded_isSome inventory_fits report i M coins

variable [Fintype Ω]

def advantage (i : Index) : ℝ :=
  𝔼 M : Challenge i, 𝔼 coins : Supply × Ω,
    if (solver report i M coins).isSome then (1 : ℝ) else 0

theorem shared_eq :
    (𝔼 s : Supply, 𝔼 aux : Ω, if (report s aux).isSome then (1 : ℝ) else 0) =
      ∑ i, advantage report i :=
  Setup.shared_setup_eq inventory_fits report

theorem shared_le (bound : ℝ) (h : ∀ i, advantage report i ≤ bound) :
    (𝔼 s : Supply, 𝔼 aux : Ω, if (report s aux).isSome then (1 : ℝ) else 0) ≤
      35 * bound := by
  rw [shared_eq]
  refine (Finset.sum_le_sum (fun i _ => h i)).trans ?_
  rw [Finset.sum_const, Finset.card_univ, card, nsmul_eq_mul]
  norm_num

end
end ProtogaLattice.Akita.W22.Uniform

#audit_axioms ProtogaLattice.Akita.W22.Uniform.card
#audit_axioms ProtogaLattice.Akita.W22.Uniform.inventory_fits
#audit_axioms ProtogaLattice.Akita.W22.Uniform.ofBreak_iff
#audit_axioms ProtogaLattice.Akita.W22.Uniform.solver_isSome
#audit_axioms ProtogaLattice.Akita.W22.Uniform.shared_eq
#audit_axioms ProtogaLattice.Akita.W22.Uniform.shared_le
