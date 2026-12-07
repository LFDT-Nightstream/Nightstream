import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Layout

/-!
# Honest claim polynomials under zero padding of the circuit columns
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup

open Math Protocols

section Pad

variable {q r N M k lo hi e e' n s u t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (w head : ℕ) (ss : List Span) (C : FqCCS q (2^(lo+hi)) (2^e) s) (h : 2^e ≤ 2^e')
    (idx : (Fin lo → Bool) ≃ Fin M) (sel : Fin (s+2) ↪ (Fin u → Bool))

local notation "L" => spanLayoutC e (2^hi) N w head ss
local notation "L'" => spanLayoutC e' (2^hi) N w head ss

omit [Fact (NonSquare q r)] in
theorem private_rows_pad (slack : RqC q N) (ws : Fin (2^hi) → RqC q N) (l : Fin s) :
    mulVecRing (privCCS (C.padCols h)) l ((L').colDigC slack ws) = mulVecRing (privCCS C) l ((L).colDigC slack ws) := by
  funext i
  unfold mulVecRing privCCS FqCCS.padCols
  change ((((C.mats l).map _).filter _).filter _).foldr _ _ = _
  rw [List.filter_map,List.filter_map,List.foldr_map]
  have read (a : FqCell q (2^(lo+hi)) (2^e)) : (L').colDigC slack ws (a.col.castLE h) = (L).colDigC slack ws a.col :=
    ring_column (c:=a.col.castLE h) (d:=a.col) rfl slack ws
  simp only [read]
  rfl

omit [Fact (NonSquare q r)] in
theorem decoded_rows_pad (x : Fin (C.w+C.w) → Fin q) (ws : Fin (2^hi) → RqC q N) (l : Fin s) :
    mulVecTab (r:=r) (C.padCols h) l (pubZC L' (C.padCols h) x ws) = mulVecTab C l (pubZC L C x ws) := by
  funext row
  unfold mulVecTab FqCCS.mulVecC
  change Fq2.ofBase ((((C.mats l).map _).filter _).foldr _ _) = _
  rw [List.filter_map,List.foldr_map]
  have read (a : FqCell q (2^(lo+hi)) (2^e)) :
      pubZC L' (C.padCols h) x ws (a.col.castLE h) = pubZC L C x ws a.col := by
    unfold pubZC
    rw [show (L').decodeLaneC ws (a.col.castLE h) = (L).decodeLaneC ws a.col from decode_column (c:=a.col.castLE h) (d:=a.col) rfl ws]
    rfl
  simp only [read]
  rfl

theorem value_pad (ρ : Fin (lo+hi) → Fq2 q r) (slack : RqC q N) (ws : Fin (2^hi) → RqC q N) :
    laneValC L' (C.padCols h) ρ slack ws = laneValC L C ρ slack ws := by
  funext i
  simp only [laneValC,withTab,private_rows_pad]

theorem sumcheck_pad (b : ℕ) (x : Fin (C.w+C.w) → Fin q) (lin : AccLin (RqC q N) (Fq2 q r) (lo+hi) ((s+1)*2))
    (w0 w1 : Fin (2^hi) → RqC q N) (α : Fin (lo+hi) → Fq2 q r) (β : Fin lo → Fq2 q r) (γ : Fq2 q r) :
    laneScC b L' idx (C.padCols h) x lin w0 w1 α β γ = laneScC b L idx C x lin w0 w1 α β γ := by
  have expr : laneTExpr b (C.padCols h) γ = laneTExpr b C γ := rfl
  simp only [laneScC,withTab,withTab₂,private_rows_pad,decoded_rows_pad,expr]

theorem honest_pad (b : ℕ) (x : Fin (C.w+C.w) → Fin q) (acc : LaneAccC (RqC q N) (Fq2 q r) k lo hi s u t N)
    (w0 w1 : Fin (2^hi) → RqC q N) :
    laneHonestClaimsC b L' idx sel (C.padCols h) x acc w0 w1 = laneHonestClaimsC b L idx sel C x acc w0 w1 := by
  simp only [laneHonestClaimsC,withTab,value_pad]
  congr 1
  funext α β γ
  exact sumcheck_pad ..

end Pad

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup
