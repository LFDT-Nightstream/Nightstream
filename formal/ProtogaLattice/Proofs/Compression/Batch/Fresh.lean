import ProtogaLattice.Proofs.Compression.Batch.Rows

/-! # Exact fresh-instance equations for the existing lane verifier -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Relations Exec Exec.IVC Exec.IVC.Lane Exec.Compress.Lane Matrix

abbrev FreshIndex (κ n l : ℕ) :=
  ((Fin κ × Fin (2^n)) ⊕ (Fin (2^l) × Fin (2^n))) ⊕ (Fin (n+l) → Bool)

noncomputable section

variable {q r κ n l e s p t : ℕ} [NeZero q] [Fact q.Prime]
  (X : LaneIVC q r (2^n) (2^n) κ n l e s p t) (a : X.types.Fresh)
  (w u : Fin (2^l) → NegaQ q (2^n))

def freshEq : FreshIndex κ n l → ZMod q
  | .inl (.inl (i,j)) => Nega.cf (ZMod q) (2^n) ((X.key.map RqC.toRq *ᵥ w) i) j -
      Nega.cf (ZMod q) (2^n) (RqC.toRq (a.1 i)) j
  | .inl (.inr (i,j)) => ternary (Nega.cf (ZMod q) (2^n) (w i) j)
  | .inr i => X.dk.cs.toSpec.rowVal
      (pubSubst X.dk.cs.pubSet (X.dk.cs.pubVals a.2) (freshZ X.lay.span w)) i

theorem fresh_degree (small : X.dk.cs.toSpec.degree ≤ 7) (i : FreshIndex κ n l) :
    HasDegree 7 fun b : ZMod q => freshEq X a (w + b • u) i := by
  rcases i with (⟨i,j⟩|⟨i,j⟩)|i
  · exact ((commitment_degree _ w u i j).sub (.const _)).mono (by decide)
  · exact (ternary_degree (coefficient_degree (w i) (u i) j)).mono (by decide)
  · let z (b : ZMod q) := pubSubst X.dk.cs.pubSet (X.dk.cs.pubVals a.2)
      (freshZ X.lay.span (w + b • u))
    refine (row_degree X.dk.cs.toSpec z i ?_).mono small
    intro k
    by_cases h : k ∈ X.dk.cs.pubSet
    · simp only [z,pubSubst,h,↓reduceIte]
      exact .const _
    · simp only [z,pubSubst,h,↓reduceIte]
      exact decoding_degree _ _ _ _

theorem fresh_iff (base : X.b = 2) :
    (∀ i, freshEq X a w i = 0) ↔ FreshOK X a (fun j => RqC.ofRq (w j)) := by
  constructor
  · intro h
    apply freshOK_of
    · funext i
      apply (Nega.cf (ZMod q) (2^n)).injective
      funext j
      simp only [RqC.toRq_ofRq]
      exact sub_eq_zero.mp (h (.inl (.inl (i,j))))
    · simp only [RqC.toRq_ofRq,base]
      refine (negaNorm q (2^n)).vecNorm_le_iff.mpr fun i => ?_
      rw [negaNorm_norm,negaInfNorm_le_iff]
      exact fun j => (ternary_iff _).mp (h (.inl (.inr (i,j))))
    · simp only [RqC.toRq_ofRq]
      exact fun i => h (.inr i)
  · intro h
    obtain ⟨commit,norm,sat⟩ := freshOK_spec h
    simp only [RqC.toRq_ofRq,base] at commit norm sat
    rintro ((⟨i,j⟩|⟨i,j⟩)|i)
    · simp only [freshEq,commit,sub_self]
    · have hj := (negaNorm q (2^n)).vecNorm_le_iff.mp norm i
      rw [negaNorm_norm,negaInfNorm_le_iff] at hj
      exact (ternary_iff _).mpr (hj j)
    · exact sat i

end

end ProtogaLattice.RoK.Batch
