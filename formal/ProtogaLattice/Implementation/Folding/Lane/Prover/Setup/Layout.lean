import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Preparation

/-!
# Preservation of column reads across v1 span layouts
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup

open Circuit

variable {e e' m N w head q : ℕ} [NeZero N] [Fact q.Prime] {ss : List Span}
    {c : Fin (2^e)} {d : Fin (2^e')}

omit [NeZero N] in
theorem span_width_congr (h : c.val = d.val) :
    spanWidth e m N w head ss ((binEquiv e).symm c) = spanWidth e' m N w head ss ((binEquiv e').symm d) := by
  simp only [spanWidth,Equiv.apply_symm_apply,h]

theorem span_lane_congr (h : c.val = d.val) (k : Fin (spanWidth e m N w head ss ((binEquiv e).symm c))) :
    spanLane e m N w head ss ⟨(binEquiv e).symm c,k⟩ =
      spanLane e' m N w head ss ⟨(binEquiv e').symm d,k.cast (span_width_congr h)⟩ := by
  apply Prod.ext <;> apply Fin.ext <;> simp only [spanLane,Equiv.apply_symm_apply,Fin.val_cast,h]

theorem ring_column (h : c.val = d.val) (u : RqC q N) (ws : Fin m → RqC q N) :
    (spanLayoutC e m N w head ss).colDigC u ws c = (spanLayoutC e' m N w head ss).colDigC u ws d := by
  simp only [LaneLayoutC.colDigC,h,spanLayoutC_width_apply]
  split_ifs
  · rfl
  · let equiv := finCongr (span_width_congr (m:=m) (N:=N) (w:=w) (head:=head) (ss:=ss) h)
    apply Finset.sum_equiv equiv (fun _ => ⟨fun _ => Finset.mem_univ _,fun _ => Finset.mem_univ _⟩)
    intro k _
    have pos := span_lane_congr (m:=m) (N:=N) (w:=w) (head:=head) (ss:=ss) h k
    change RqC.scale _ (negaTwRC (fun t => if t = (spanLane _ _ _ _ _ _ _).2 then 1 else 0) *
       ws (spanLane _ _ _ _ _ _ _).1) = _
    rw [pos]
    rfl

theorem decode_column (h : c.val = d.val) (ws : Fin m → RqC q N) :
    (spanLayoutC e m N w head ss).decodeLaneC ws c = (spanLayoutC e' m N w head ss).decodeLaneC ws d := by
  have zero (a : ℕ) (i : Fin (2^a)) : ((binEquiv a).symm i = fun _ => false) ↔ i.val=0 := by
    simpa only [Equiv.apply_symm_apply] using (binEquiv_eq_zero_iff a ((binEquiv a).symm i)).symm
  simp only [LaneLayoutC.decodeLaneC,LaneLayoutC.decodeAt,zero,h,spanLayoutC_width_apply]
  split_ifs
  · rfl
  · let size := span_width_congr (m:=m) (N:=N) (w:=w) (head:=head) (ss:=ss) h
    apply toZ_injective
    rw [toZ_sumFin,toZ_sumFin]
    apply Finset.sum_equiv (finCongr size) (fun _ => ⟨fun _ => Finset.mem_univ _,fun _ => Finset.mem_univ _⟩)
    intro k _
    have pos := span_lane_congr (m:=m) (N:=N) (w:=w) (head:=head) (ss:=ss) h k
    change toZ (_ * (ws (spanLane _ _ _ _ _ _ _).1).coeff (spanLane _ _ _ _ _ _ _).2) = _
    rw [pos]
    rfl

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup
