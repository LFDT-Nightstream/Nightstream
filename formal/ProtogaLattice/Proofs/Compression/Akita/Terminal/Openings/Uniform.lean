import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.Columns
import ProtogaLattice.Foundations.Sumcheck.Count

/-!
# Counting false terminal openings under independent uniform scalar challenges

Akita Theorem 5.1 (ePrint 2026/1983), with one quadratic-extension claim and sixteen
sumcheck rounds. The evaluation trace partials are tied to the same source across draws.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalUniform

open CompressedArgument AkitaTerminalCheck AkitaTerminalColumns AkitaTerminalInterpolation
open AkitaRecursiveExtension AkitaScalarTree RoK Fintype Finset
attribute [local instance] Circuit.fact_nonSquare_v1

def paths (S : Finset E) := piFinset (fun _ : Fin 16 => S)

def EndsAt (source : Fin 5 → Z) (tail : Fin 16 → E) (a b : E) (s : E → Strategy 16)
    (eta : E) (r : Fin 16 → E) : Prop :=
  AkitaStageThree.finish (steps (s eta) r) (mixed eta a b) =
    factor (List.ofFn tail) eta (List.ofFn r) * AkitaTerminalPacking.blockEvaluation (List.ofFn r) source

theorem one_row (S : Finset E) (a b c d : E) (wrong : ¬(a=c ∧ b=d)) :
    (S.filter fun eta => mixed eta a b = mixed eta c d).card ≤ 1 := by
  apply card_le_one.mpr
  intro e he f hf
  by_contra ne
  exact wrong (separate _ _ _ _ _ _ ne (mem_filter.mp he).2 (mem_filter.mp hf).2)

theorem false_row (S : Finset E) (source : Fin 5 → Z) (tail : Fin 16 → E) (a b eta : E)
    (s : E → Strategy 16) (wrong : mixed eta a b ≠ mixed eta (column tail source false) (column tail source true)) :
    letI := Classical.decPred (EndsAt source tail a b s eta)
    ((paths S).filter (EndsAt source tail a b s eta)).card ≤ 32 * S.card^15 := by
  classical
  let Q := integrand tail eta source
  let c := mixed eta a b
  have degree (i : Fin 16) : Q.degreeOf i ≤ 2 := (MvPolynomial.degreeOf_mul_le ..).trans
    (add_le_add (AkitaTensorPolynomial.polynomial_degree ..) (AkitaTensorPolynomial.source_degree ..))
  have bad : c ≠ cubeSum Q := fun eqn => wrong (eqn.trans (root_mixture ..))
  have count := sumcheck_count (S := S) (fun _ _ _ _ ne => mem_nonZeroDivisors_iff_ne_zero.mpr (sub_ne_zero.mpr ne))
    degree bad (prover (s eta) c)
  apply le_trans _ count
  apply card_le_card
  intro r hr
  obtain ⟨sample,last⟩ := mem_filter.mp hr
  obtain ⟨checks,endEq⟩ := verified_rounds (s eta) c r
  refine mem_filter.mpr ⟨sample,checks,endEq.trans ?_⟩
  simpa only [EndsAt,c,Q,integrand,map_mul,AkitaTensorPolynomial.polynomial_eval,AkitaTensorPolynomial.source_eval] using last

theorem count (S : Finset E) (source : Fin 5 → Z) (tail : Fin 16 → E) (a b x : E)
    (s : E → Strategy 16) (wrong : interp x a b ≠ interp x (column tail source false) (column tail source true)) :
    letI := Classical.decPred (fun p : E × (Fin 16 → E) => EndsAt source tail a b s p.1 p.2)
    ((S ×ˢ paths S).filter fun p => EndsAt source tail a b s p.1 p.2).card ≤ 33 * S.card^16 := by
  classical
  let good := fun eta => mixed eta a b = mixed eta (column tail source false) (column tail source true)
  have one : (S.filter good).card ≤ 1 := one_row S _ _ _ _ fun ⟨h,k⟩ => wrong (congrArg₂ (interp x) h k)
  let g := fun eta => ((paths S).filter (EndsAt source tail a b s eta)).card
  have total := sum_le_card_filter_mul_add S good g (M := S.card^16) (m := 32*S.card^15)
    (fun _ _ _ => (card_filter_le ..).trans (by simp [paths])) (fun eta _ h => false_row S source tail a b eta s h)
  rw [card_filter_product]
  calc
    _ ≤ _ := total
    _ ≤ 1*S.card^16 + S.card*(32*S.card^15) := Nat.add_le_add_right (Nat.mul_le_mul_right _ one) _
    _ = 33*S.card^16 := by ring

open AkitaTerminalComparison AkitaTerminalPacking AkitaTerminalSources AkitaTerminalReplay

def CheckedAt (source : Fin 5 → Z) (tail : Fin 16 → E) (x a b : E)
    (s : E → Strategy 16) (budget : Nat) (eta : E) (r : Fin 16 → E) : Prop :=
  ∃ u : Child, u.Checked budget ∧ u.pre.openingPoint = x :: List.ofFn tail ∧
    (∀ k, eTarget u.prepared (source k) = fullE u.prepared u.reply u.z k) ∧
    ∃ v : ScalarReplay, v.ReadFrom u.entry ∧ v.parts 0 = a ∧ v.parts 1 = b ∧ v.eta = eta ∧
      v.point = List.ofFn r ∧ v.trace.rounds.map (fun t => (t.body,t.challenge)) = steps (s eta) r

theorem checked_ends (source : Fin 5 → Z) (tail : Fin 16 → E) (x a b : E)
    (s : E → Strategy 16) (budget : Nat) (eta : E) (r : Fin 16 → E)
    (ok : CheckedAt source tail x a b s budget eta r) : EndsAt source tail a b s eta r := by
  obtain ⟨u,accept,point,partials,v,read,pa,pb,row,atPoint,body⟩ := ok
  obtain ⟨_,_,_,eqs⟩ := u.checked_facts budget accept
  have last : sourceTrace u.prepared source = u.prepared.target := by
    unfold sourceTrace
    simp only [partials]
    exact eqs.2.2.2.2.2
  obtain ⟨z,ys,v',hp,_,read',_,_,out,heval⟩ := replay_evaluation _ _ accept.2.1
  cases same_replay read' read
  have hy := (List.cons.inj (hp.symm.trans point)).2
  have init : v.input = mixed eta a b := by rw [ScalarReplay.input,pa,pb,row]
  unfold EndsAt
  rw [← body,← init,← out,← last,heval,hy,row,atPoint]

theorem checked_count (S : Finset E) (source : Fin 5 → Z) (tail : Fin 16 → E) (x a b : E)
    (s : E → Strategy 16) (budget : Nat)
    (wrong : interp x a b ≠ interp x (column tail source false) (column tail source true)) :
    letI := Classical.decPred (fun p : E × (Fin 16 → E) => CheckedAt source tail x a b s budget p.1 p.2)
    ((S ×ˢ paths S).filter fun p => CheckedAt source tail x a b s budget p.1 p.2).card ≤ 33 * S.card^16 := by
  classical
  apply le_trans _ (count S source tail a b x s wrong)
  apply card_le_card
  intro p hit
  obtain ⟨sample,ok⟩ := mem_filter.mp hit
  exact mem_filter.mpr ⟨sample,checked_ends source tail x a b s budget p.1 p.2 ok⟩

theorem checked_fraction (S : Finset E) (nonempty : S.Nonempty) (source : Fin 5 → Z) (tail : Fin 16 → E)
    (x a b : E) (s : E → Strategy 16) (budget : Nat)
    (wrong : interp x a b ≠ interp x (column tail source false) (column tail source true)) :
    letI := Classical.decPred (fun p : E × (Fin 16 → E) => CheckedAt source tail x a b s budget p.1 p.2)
    (((S ×ˢ paths S).filter fun p => CheckedAt source tail x a b s budget p.1 p.2).card : ℚ) /
      (S.card : ℚ)^17 ≤ 33 / S.card := by
  classical
  have count := checked_count S source tail x a b s budget wrong
  have pos : (0 : ℚ) < S.card := by exact_mod_cast Finset.card_pos.mpr nonempty
  apply (div_le_iff₀ (pow_pos pos 17)).mpr
  rw [pow_succ,← mul_rotate']
  field_simp
  rw [Nat.mul_comm 33] at count
  exact_mod_cast count

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalUniform
