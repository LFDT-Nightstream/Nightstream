import K30RomLaw

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Change.Rom

open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

variable {I R D H X : Type}

noncomputable def fill (log : List ((I × R) ⊕ (D × H))) (aux : I → R) : I → R :=
  fun i => log.foldr (fun entry rest => match entry with
    | .inl (j, r) => if i = j then r else rest
    | .inr _ => rest) (aux i)

variable (p : Digest.Run I R D H X) (fs : I → R) (hash : D → H) (g : I → R)

private theorem fill_eq (i : I) :
    fill (p.answered fs hash) g i = if Sum.inl i ∈ p.trace fs hash then fs i else g i := by
  unfold fill
  induction p with
  | done => simp [Digest.Run.answered, Digest.Run.trace]
  | challenge j next ih =>
    by_cases h : i = j <;> simp [Digest.Run.answered, Digest.Run.trace, h, ih]
  | digest msg next ih =>
    simp [Digest.Run.answered, Digest.Run.trace, ih]

private theorem answered_eq (agree : ∀ i, Sum.inl i ∈ p.trace fs hash → g i = fs i) :
    p.answered g hash = p.answered fs hash := by
  induction p with
  | done => rfl
  | challenge i next ih =>
    rw [Digest.Run.answered, Digest.Run.answered, agree i (by simp [Digest.Run.trace])]
    exact congrArg (List.cons _) (ih (fs i) fun j h => agree j (List.mem_cons_of_mem _ h))
  | digest msg next ih =>
    exact congrArg (List.cons _) (ih (hash msg) fun j h => agree j (List.mem_cons_of_mem _ h))

theorem fill_preserves :
    p.answered (fill (p.answered fs hash) g) hash = p.answered fs hash := by
  exact answered_eq p fs hash _ fun i h => (fill_eq p fs hash g i).trans (ite_eq_left h)

private noncomputable def exchange (z : (I → R) × (I → R)) : (I → R) × (I → R) :=
  (fill (p.answered z.1 hash) z.2, fun i =>
    if Sum.inl i ∈ p.trace z.1 hash then z.2 i else z.1 i)

private theorem exchange_twice : Function.Involutive (exchange p hash) := by
  rintro ⟨a, b⟩
  have same := fill_preserves p a hash b
  have path := Digest.Run.trace_congr same
  simp only [exchange, same, path, Prod.mk.injEq]
  constructor <;> funext i <;> by_cases h : Sum.inl i ∈ p.trace a hash <;>
    simp [fill_eq, h]

theorem fill_law [Fintype I] [Fintype R] [Nonempty R] (score : (I → R) → ℝ) :
    (𝔼 fs : I → R, 𝔼 g : I → R, score (fill (p.answered fs hash) g)) =
      𝔼 fs : I → R, score fs := by
  have law := Fintype.expect_equiv (exchange_twice p hash).toPerm
    (fun z => score (fill (p.answered z.1 hash) z.2)) (fun z => score z.1) (fun _ => rfl)
  rw [← Finset.univ_product_univ, Finset.expect_product, Finset.expect_product] at law
  simpa using law

end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.fill
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.fill_preserves
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.fill_law
