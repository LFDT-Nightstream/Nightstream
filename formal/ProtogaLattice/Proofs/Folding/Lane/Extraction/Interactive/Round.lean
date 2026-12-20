import ProtogaLattice.Foundations.Sumcheck.Rounds
import ProtogaLattice.Proofs.Folding.Range.Count

/-! # A fixed candidate through each sum-check message and challenge -/

namespace ProtogaLattice.RoK.SumcheckSegment
open MvPolynomial Finset
open scoped Classical
variable {E : Type*} [Field E] (S : Finset E) {n : ℕ} (D : Fin (n+1) → ℕ)
  (Q : MvPolynomial (Fin (n+1)) E) (c : E) (g : Polynomial E)

noncomputable def bad :=
  if c ≠ cubeSum Q ∧ g.natDegree ≤ D 0 ∧ g.eval 0 + g.eval 1 = c then
    S.filter fun a => (g - firstMsg Q).eval a = 0
  else ∅

theorem bound (deg : ∀ i, Q.degreeOf i ≤ D i) :
    (bad S D Q c g).card ≤ D 0 := by
  unfold bad
  split
  next checks =>
    have ne : g - firstMsg Q ≠ 0 := fun h => checks.1 (by
      rw [←checks.2.2,sub_eq_zero.mp h,cubeSum_succ])
    exact (Polynomial.card_roots_le_natDegree (Protocols.sampling_field S) ne).trans
      ((Polynomial.natDegree_sub_le _ _).trans
        (max_le checks.2.1 ((natDegree_firstMsg_le Q).trans (deg 0))))
  next => simp

theorem persists (wrong : c ≠ cubeSum Q) (degree : g.natDegree ≤ D 0)
    (sum : g.eval 0 + g.eval 1 = c) {a : E} (mem : a ∈ S) (outside : a ∉ bad S D Q c g) :
    g.eval a ≠ cubeSum (fixFirst Q a) := by
  intro eq
  apply outside
  rw [bad,ite_eq_left ⟨wrong,degree,sum⟩]
  exact mem_filter.mpr ⟨mem,by rw [Polynomial.eval_sub,eq,eval_firstMsg,sub_self]⟩

noncomputable def hit : {k : ℕ} → (Fin k → ℕ) → MvPolynomial (Fin k) E → E →
    SumcheckProver E k → (Fin k → E) → Prop
  | 0,_,_,_,_,_ => False
  | _+1,d,q,v,p,r => r 0 ∈ bad S d q v (p.msgs 0 0) ∨
      hit (Fin.tail d) (fixFirst q (r 0)) ((p.msgs 0 0).eval (r 0)) (p.tail (r 0)) (Fin.tail r)

theorem detected : ∀ {k : ℕ} (d : Fin k → ℕ) (q : MvPolynomial (Fin k) E) (v : E)
    (p : SumcheckProver E k) (r : Fin k → E), (∀ i, r i ∈ S) → v ≠ cubeSum q →
    SumcheckPassesAt d q v p r → hit S d q v p r
  | 0,_,q,v,_,r,_,wrong,ok => by
    have hv := ok.2
    rw [reducedClaim_zero] at hv
    exact (wrong (hv.trans (cubeSum_zero q r).symm)).elim
  | _+1,d,q,v,p,r,mem,wrong,ok => by
    rw [hit]
    by_cases root : r 0 ∈ bad S d q v (p.msgs 0 0)
    · exact .inl root
    obtain ⟨degree,sum,rest⟩ := (sumcheckPassesAt_cons (D := d) (Q := q) (c := v)
      (P := p) (r 0) (Fin.tail r)).mp (by simpa using ok)
    exact .inr (detected _ _ _ _ _ (fun i => mem i.succ)
      (persists S d q v _ wrong degree sum (mem 0) root) rest)

end ProtogaLattice.RoK.SumcheckSegment
