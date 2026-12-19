import K30SetupAll

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.K30.Uniform

open NightstreamFPrime.Spec.Compression.Akita
open K30Schedule (Registered)
open Fresh24.W24 (Located)
open scoped BigOperators

noncomputable section

instance registeredFintype : Fintype Registered :=
  Fintype.ofList Registered.all (by intro r; cases r <;> decide)

abbrev Index := Σ r : Registered, Fin (view r).views.length

theorem card : Fintype.card Index = 324 := by
  have six : Fintype.card Registered = 6 := by decide
  rw [Fintype.card_sigma]
  simp only [Fintype.card_fin, occurrences, Finset.sum_const, Finset.card_univ, six]
  decide

def inventory (i : Index) : Setup.Instance := (view i.1).views.get i.2

theorem inventory_fits (i : Index) : (inventory i).size ≤ 2 ^ 24 :=
  (fits i.1 _ (List.get_mem _ i.2)).trans (setup_le i.1)

abbrev Challenge (i : Index) :=
  Matrix (Fin (inventory i).rows) (Fin (inventory i).cols) (Rq (inventory i).degree)

abbrev Report (Ω : Type) :=
  (s : Supply) → Ω → Option (Σ r : Registered, Located s (view r).views)

variable {Ω : Type} (report : Report Ω)

def finder : Setup.Finder inventory (2 ^ 24) Ω := fun s aux =>
  (report s aux).map fun z => ⟨⟨z.1, z.2.1⟩, z.2.2⟩

theorem finder_isSome (s : Supply) (aux : Ω) :
    (finder report s aux).isSome = (report s aux).isSome :=
  Option.isSome_map

def solver (i : Index) (M : Challenge i) (coins : Supply × Ω) :
    Option ((inventory i).Kernel M) :=
  Setup.embedded inventory_fits (finder report) i M coins

theorem solver_isSome (i : Index) (M : Challenge i) (coins : Supply × Ω) :
    (solver report i M coins).isSome ↔
      ∃ z, report (Setup.embed (inventory i) M coins.1) coins.2 = some z ∧
        (⟨z.1, z.2.1⟩ : Index) = i := by
  rw [solver, Setup.embedded_isSome]
  unfold finder
  cases report (Setup.embed (inventory i) M coins.1) coins.2 <;> simp

variable [Fintype Ω]

def advantage (i : Index) : ℝ :=
  𝔼 M : Challenge i, 𝔼 coins : Supply × Ω,
    if (solver report i M coins).isSome then (1 : ℝ) else 0

theorem shared_eq :
    (𝔼 s : Supply, 𝔼 aux : Ω, if (report s aux).isSome then (1 : ℝ) else 0) =
      ∑ i, advantage report i := by
  refine Eq.trans ?_ (Setup.shared_setup_eq inventory_fits (finder report))
  simp only [finder_isSome]

theorem shared_le (bound : ℝ) (h : ∀ i, advantage report i ≤ bound) :
    (𝔼 s : Supply, 𝔼 aux : Ω, if (report s aux).isSome then (1 : ℝ) else 0) ≤
      324 * bound := by
  rw [shared_eq]
  refine (Finset.sum_le_sum (fun i _ => h i)).trans ?_
  rw [Finset.sum_const, Finset.card_univ, card, nsmul_eq_mul]
  norm_num

end
end ProtogaLattice.Akita.K30.Uniform

#audit_axioms ProtogaLattice.Akita.K30.Uniform.card
#audit_axioms ProtogaLattice.Akita.K30.Uniform.inventory_fits
#audit_axioms ProtogaLattice.Akita.K30.Uniform.finder_isSome
#audit_axioms ProtogaLattice.Akita.K30.Uniform.solver_isSome
#audit_axioms ProtogaLattice.Akita.K30.Uniform.shared_eq
#audit_axioms ProtogaLattice.Akita.K30.Uniform.shared_le
