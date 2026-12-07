import ProtogaLattice.Proofs.History.Checkpoint.Tree.Rows

/-! # Comparing interpolated predecessor candidates across two checked pairs -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairComparison

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryByteSubmission HistoryAddressResume
  CheckpointSupport HistoryJointOracle OracleComp CheckpointPredecessor CheckpointKernelCheck
open Math Protocols
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet
set_option maxRecDepth 5000

variable (a : Application) (seed : List UInt8)

theorem collinear (l v x y : Leaf) (unit : IsUnit (x.1-y.1))
    (left : CheckpointTreeRows.OnLine l v x) (right : CheckpointTreeRows.OnLine l v y) :
    candidate x y = candidate l v := by
  let uv := candidate l v
  change x.2 = uv.1 + x.1 • uv.2 at left
  change y.2 = uv.1 + y.1 • uv.2 at right
  have slope : (candidate x y).2 = uv.2 := by
    change Ring.inverse (x.1-y.1) • (x.2-y.2) = _
    rw [left,right,add_sub_add_left_eq_sub,← sub_smul,smul_smul,Ring.inverse_mul_cancel _ unit,one_smul]
  apply Prod.ext _ slope
  change x.2 - x.1 • (candidate x y).2 = uv.1
  rw [left,slope,add_sub_cancel_right]

theorem third (f : File a seed) (l v z : Leaf) (bl : Bounded a seed f l) (bv : Bounded a seed f v)
    (bz : Bounded a seed f z) (ne : l.1 ≠ v.1) :
    CheckpointTreeRows.OnLine l v z ∨ kernel a seed (difference l v z) = true := by
  rcases three_openings Params.nega64ChallengeSet ((a.lane seed).key.map RqC.toRq) 16384 bl.1 bv.1 bz.1
    bl.2.1 bv.2.1 bz.2.1 bl.2.2 bv.2.2 bz.2.2 with zero | sol
  · exact Or.inl ((on_line _ _ _ _ _ _ (Params.nega64ChallengeSet.isUnit_sub _ bl.1 _ bv.1 ne)).mp zero)
  · apply Or.inr
    apply (kernel_iff a seed _).mpr
    change Relations.IsMSISSolution _ _ _ (fun i => RqC.toRq (difference l v z i))
    simp only [difference,RqC.toRq_ofRq]
    exact ⟨sol.1,sol.2.1,sol.2.2.trans radius⟩

theorem bounded_pairs (f : File a seed) (l v x y : Leaf) (bl : Bounded a seed f l) (bv : Bounded a seed f v)
    (bx : Bounded a seed f x) (by' : Bounded a seed f y) (ne : l.1 ≠ v.1) (distinct : x.1 ≠ y.1) :
    candidate x y = candidate l v ∨ kernel a seed (difference l v x) = true ∨ kernel a seed (difference l v y) = true := by
  rcases third a seed f l v x bl bv bx ne with line | hit
  · rcases third a seed f l v y bl bv by' ne with line' | hit
    · exact Or.inl (collinear l v x y (Params.nega64ChallengeSet.isUnit_sub _ bx.1 _ by'.1 distinct) line line')
    · exact Or.inr (Or.inr hit)
  · exact Or.inr (Or.inl hit)

theorem checked_at_gamma (H : Fin 4 → Oracle) (s : Fin 4 → Submission a seed)
    (checkedRows : ∀ i, evalWithAnswerFn (answer (H i)) (check a seed (s i)) = true)
    (same : ∀ i, HistoryReplayGammaLimit.address a seed (s i).1 = HistoryReplayGammaLimit.address a seed (s 0).1)
    (first : (CheckpointLeaf.read a seed (H 0) (s 0)).1 ≠ (CheckpointLeaf.read a seed (H 1) (s 1)).1)
    (second : (CheckpointLeaf.read a seed (H 2) (s 2)).1 ≠ (CheckpointLeaf.read a seed (H 3) (s 3)).1) :
    let z := fun i => CheckpointLeaf.read a seed (H i) (s i)
    (∃ i, (s 0).1.running ≠ (s i).1.running ∧ (a.lane seed).xof.digest (s 0).1.running = (a.lane seed).xof.digest (s i).1.running) ∨
      candidate (z 2) (z 3) = candidate (z 0) (z 1) ∨ kernel a seed (difference (z 0) (z 1) (z 2)) = true ∨
        kernel a seed (difference (z 0) (z 1) (z 3)) = true := by
  classical
  intro z
  have common i := CheckpointGammaFork.same_inputs a seed _ _ (same i)
    (CheckpointTreeRows.depth a seed _ _ (checkedRows i)) (CheckpointTreeRows.depth a seed _ _ (checkedRows 0))
  by_cases run : ∀ i, (s 0).1.running = (s i).1.running
  · right
    have bs i : Bounded a seed (s 0).1 (z i) := by
      have b := CheckpointLeaf.bounded a seed _ _ (checkedRows i)
      exact ⟨b.1,by rw [run i,← (common i).2.1]; exact b.2.1,b.2.2⟩
    exact bounded_pairs a seed _ _ _ _ _ (bs 0) (bs 1) (bs 2) (bs 3) first second
  · push Not at run
    obtain ⟨i,ne⟩ := run
    exact Or.inl ⟨i,ne,(common i).2.2.symm⟩

theorem checked_pairs (j : Fin 25) (H : Fin 4 → Oracle) (s : Fin 4 → Submission a seed)
    (checkedRows : ∀ i, evalWithAnswerFn (answer (H i)) (check a seed (s i)) = true)
    (same : ∀ i, CheckpointRound.addr a seed (s i).1 j = CheckpointRound.addr a seed (s 0).1 j)
    (first : (CheckpointLeaf.read a seed (H 0) (s 0)).1 ≠ (CheckpointLeaf.read a seed (H 1) (s 1)).1)
    (second : (CheckpointLeaf.read a seed (H 2) (s 2)).1 ≠ (CheckpointLeaf.read a seed (H 3) (s 3)).1) :
    let z := fun i => CheckpointLeaf.read a seed (H i) (s i)
    (∃ i, (s 0).1.running ≠ (s i).1.running ∧ (a.lane seed).xof.digest (s 0).1.running = (a.lane seed).xof.digest (s i).1.running) ∨
      candidate (z 2) (z 3) = candidate (z 0) (z 1) ∨ kernel a seed (difference (z 0) (z 1) (z 2)) = true ∨
        kernel a seed (difference (z 0) (z 1) (z 3)) = true :=
  checked_at_gamma a seed H s checkedRows (fun i => (CheckpointRound.compatible a seed _ _ j (same i)).1) first second

end ProtogaLattice.Exec.IVC.CheckpointPairComparison
