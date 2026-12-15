import K30FreshReadings

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

namespace Seal

variable {K : Type} [Field K] {m : ℕ} {nodes : Fin 17 ↪ K} {samples : Fin (32 * m + 1) ↪ K}
    (P : Seal K m nodes samples) (y : Curve.Hint K m)

def conflict (a : Fin 17 → K) (c : P.Certificate) : Prop :=
  PCS.differentImage P.pcs P.readings.fixed c.root (P.readings.vector a) c.fixed
    (P.readings.fixed (P.readings.table y).grid)
    (P.pcs.link P.readings.fixed (P.readings.table y))

def agreement (x : K) (r : P.Root) (proof : P.Link) : Prop :=
  r ≠ P.commit y ∧ P.pcs.verifyMap (P.readings.single x) r
    (P.readings.single x (P.readings.table y).grid) proof = true

theorem dispute (x : K) (a : Fin 17 → K) (c : P.Certificate)
    (ok : P.checks x a c) (matchAt : c.value = (Curve.fit samples y).eval x)
    (wrong : a ≠ fun i => (Curve.fit samples y).eval (nodes i)) :
    P.conflict y a c ∨ P.agreement y x c.root c.opening := by
  by_cases same : c.root = P.commit y
  · left
    refine ⟨?_, ok.1, ?_⟩
    · rw [P.readings.fixed_eq]
      exact P.readings.vector_injective.ne wrong
    · rw [same]
      exact P.pcs.completeMap _ _
  · right
    refine ⟨same, ?_⟩
    rw [P.readings.single_eq, ← matchAt]
    exact ok.2

theorem many (w : PCS.Rows Width) (xs : Finset K) (proof : K → P.Link)
    (matchesAt : ∀ x ∈ xs, P.agreement y x (P.pcs.commit w) (proof x)) :
    xs.card < 2 ^ 24 ∨ ∃ x ∈ xs, PCS.differentImage P.pcs (P.readings.single x)
      (P.pcs.commit w) (P.readings.single x (P.readings.table y).grid) (proof x)
      (P.readings.single x w.grid) (P.pcs.link (P.readings.single x) w) := by
  by_cases ne : xs.Nonempty
  · obtain ⟨x, hx⟩ := ne
    have diff : w ≠ P.readings.table y :=
      fun eq => (matchesAt x hx).1 (congrArg P.pcs.commit eq)
    by_cases agree : ∀ t ∈ xs, P.readings.single t w.grid =
        P.readings.single t (P.readings.table y).grid
    · exact .inl (P.readings.sparse w y diff xs agree)
    push Not at agree
    obtain ⟨t, ht, off⟩ := agree
    exact .inr ⟨t, ht, Ne.symm off, (matchesAt t ht).2, P.pcs.completeMap _ _⟩
  · rw [Finset.not_nonempty_iff_eq_empty.mp ne, Finset.card_empty]
    exact .inl (by decide)

end Seal

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.conflict
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.agreement
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.dispute
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Seal.many
