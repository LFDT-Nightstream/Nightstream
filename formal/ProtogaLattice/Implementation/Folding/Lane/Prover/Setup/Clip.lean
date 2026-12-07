import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Claims

/-!
# The original and normalized circuits produce the same honest claims
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup

open Circuit KeyCCSAssembly Math Protocols

attribute [local instance] fact_nonSquare_v1

abbrev Q := Params.v1Modulus

theorem application_pad (a b : KeyInput) (same : a.app.block = b.app.block)
    (h : Cols a ≤ Cols b) (l : Fin 4) :
    appCells b l = (appCells a l).map fun c => ⟨c.row,c.col.castLE h,c.val⟩ := by
  have narrow (s : KeyInput) := linRows_castLE (n:=2^25)
    (show occupied s ≤ Cols s from ((v1LaneFits_iff_first s.app.room _ _).mp s.app.fits).2.1)
    (show 0 < occupied s by unfold occupied v1LaneFirstColumn; omega) v1LaneFirstRow (forms s l) (form_support s l)
  change linRows v1LaneFirstRow (forms b l) = (linRows v1LaneFirstRow (forms a l)).map _
  rw [narrow a,narrow b,List.map_map]
  rcases a with ⟨seed,⟨e,ha,block,sa,fa,ca⟩⟩
  rcases b with ⟨seed',⟨e',hb,block',sb,fb,cb⟩⟩
  change block = block' at same
  subst block'
  rfl

theorem ccs_pad (a b : KeyInput) (same : a.app.block = b.app.block) (h : Cols a ≤ Cols b) :
    b.lane.dk.cs = a.lane.dk.cs.padCols h := by
  have ext {q n M s : ℕ} {A B : FqCCS q n M s} (m : A.mats=B.mats) (t : A.terms=B.terms) (w : A.w=B.w) : A=B := by
    cases A; cases B; simp_all
  refine ext (A:=b.lane.dk.cs) (B:=a.lane.dk.cs.padCols h) ?_ rfl rfl
  funext l
  change b.lane.dk.cs.mats l = (a.lane.dk.cs.mats l).map _
  rw [matrix,matrix,List.map_append,application_pad a b same h l]
  simp only [package,FqCCS.padCols,List.map_map]
  rfl

abbrev acc := LaneAccC (RqC Q 64) (Fq2 Q 2) 17 6 19 4 3 1 64
abbrev witness := Fin (2^19) → RqC Q 64

def claims {e : ℕ} (C : FqCCS Q (2^(6+19)) (2^e) 4) (ss : List Span)
    (x : Fin 8 → Fin Q) (a : acc) (w0 w1 : witness) :=
  laneHonestClaimsC 2 (spanLayoutC e (2^19) 64 41 v1LaneFirstColumn ss)
    (binEquiv 6) (binBits (by decide : 4+2≤2^3)) {C with w:=4} x a w0 w1

theorem claims_original (s : KeyInput) (x : Fin 8 → Fin Q) (a : acc) (w0 w1 : witness) :
    laneHonestClaimsC s.lane.b s.lane.lay s.lane.idx s.lane.bits s.lane.dk.cs x a w0 w1 =
      claims (clipped s).val.lane.dk.cs s.app.spans x a w0 w1 := by
  change claims s.lane.dk.cs s.app.spans x a w0 w1 = _
  rcases le_total (Cols s) (Cols (clipped s).val) with small|large
  · rw [ccs_pad s (clipped s).val rfl small]
    symm
    apply honest_pad
  · rw [ccs_pad (clipped s).val s rfl large]
    apply honest_pad

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup
