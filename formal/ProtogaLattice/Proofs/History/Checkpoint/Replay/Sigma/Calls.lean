import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Trial

/-! # Four-leaf child invocations in the sampled sigma retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointSigmaCalls
open AdaptiveFoldGame CheckpointBlockChosen CheckpointBlockWork CheckpointBlockVisit
  CheckpointBlockExposure CheckpointAlphaBlock CheckpointNestedBlock CheckpointSampledWork
  CheckpointFourExperiment CheckpointSigmaTrial CheckpointSigmaBlock CheckpointStageCharge
open CheckpointPermutation CheckpointFinalBlock HistoryAdaptiveFork.ChosenFile OracleComp OracleSpec Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus

variable (a : Application) (seed : List UInt8)

open scoped Classical in
noncomputable def counted {x : Block} {h : List (Block × Block)} (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Q^5) (child : World → Option (Four a seed)) (slack k : ℕ)
    (tape : Retry.Tape (Coin slack) k) (p : World) :
    Option (Four a seed × World × Four a seed) × ℕ :=
  let read := fun w : World => atInput a seed x child (w.trans exchange.symm)
  let w := p.trans exchange
  if ok : RoK.Agrees w (swapLog h) then
    match read w with
    | none => (none,1)
    | some original =>
      let retry := trial ⟨w,ok⟩ (fresh_swap h fresh) (swapRoom room) read slack k tape
      (retry.1.map (fun hit => (original,hit)),1+retry.2)
  else (none,0)

theorem counted_value {x : Block} {h : List (Block × Block)} (f : x ∉ h.map Prod.fst)
    (r : h.length < Q^5) (child : World → Option (Four a seed)) (slack k : ℕ)
    (tape : Retry.Tape (Coin slack) k) (p : World) :
    (counted a seed f r child slack k tape p).1 = outer a seed f r child slack k tape p := by
  classical
  unfold counted outer branch
  dsimp only
  by_cases yes : RoK.Agrees (p.trans exchange) (swapLog h)
  · simp only [dite_eq_left yes]
    split
    next eq => rw [eq]; rfl
    next value eq =>
      rw [eq]
      cases (trial ⟨p.trans exchange,yes⟩ (fresh_swap h f) (swapRoom r)
        (fun w => atInput a seed x child (w.trans exchange.symm)) slack k tape).1 <;> rfl
  · simp only [dite_eq_right yes]

noncomputable def childCalls (child : World → Option (Four a seed)) (slack k : ℕ) : Meter a seed :=
  fun _ _ _ f r p => 𝔼 tape, ((counted a seed f r child slack k tape p.val).2 : ℝ)

theorem fixed {x : Block} {h : List (Block × Block)} (f : x ∉ h.map Prod.fst)
    (r : h.length < Q^5) (child : World → Option (Four a seed)) (slack k : ℕ)
    (p₀ : Completion h) :
    (𝔼 p : Completion h, 𝔼 tape, ((counted a seed f r child slack k tape p.val).2 : ℝ)) ≤
      2 + workBias k slack := by
  classical
  let e := worldEquiv h
  let : Nonempty (Completion (swapLog h)) := ⟨e p₀⟩
  let read := fun w : World => atInput a seed x child (w.trans exchange.symm)
  let f' := fresh_swap h f
  let r' := swapRoom r
  have value (p : Completion h) (tape : Retry.Tape (Coin slack) k) :
      ((counted a seed f r child slack k tape p.val).2 : ℝ) =
        1 + if (read (e p).val).isSome then ((trial (e p) f' r' read slack k tape).2 : ℝ) else 0 := by
    unfold counted
    dsimp only
    have ok : RoK.Agrees (p.val.trans exchange) (swapLog h) := (e p).property
    rw [dite_eq_left ok]
    change (↑(match read (e p).val with
      | none => (none,1)
      | some original => let retry := trial (e p) f' r' read slack k tape
                         (retry.1.map (fun hit => (original,hit)),1+retry.2)).2 : ℝ) = _
    cases read (e p).val <;> simp
  let score (p : Completion (swapLog h)) := 𝔼 tape : Retry.Tape (Coin slack) k,
    if (read p.val).isSome then ((trial p f' r' read slack k tape).2 : ℝ) else 0
  have avg (p : Completion h) :
      (𝔼 tape, ((counted a seed f r child slack k tape p.val).2 : ℝ)) = 1 + score (e p) := by
    simp_rw [value]
    rw [expect_add_distrib,Fintype.expect_const]
  simp_rw [avg]
  rw [Fintype.expect_equiv e _ (fun p => 1 + score p) (fun _ => rfl),
    expect_add_distrib,Fintype.expect_const]
  dsimp only [score]
  have bound := finite_work (e p₀) f' r' read slack k
  linarith

theorem selected (A : Producer a seed) (child : World → Option (Four a seed)) (slack k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p : World, measured a seed (rawInput a seed) A (childCalls a seed child slack k) p) ≤
      N * (2 + workBias k slack) := by
  apply original_mean a seed (rawInput a seed) A (childCalls a seed child slack k)
  · intro x l h f r p
    exact expect_nonneg fun _ _ => Nat.cast_nonneg _
  · linarith [workBias_nonneg k slack]
  · exact budget
  · exact room
  · intro x l h f r live size
    exact fixed a seed f r child slack k live.some

theorem selected_with_probe (A : Producer a seed) (child : World → Option (Four a seed)) (slack k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p : World, (1 + measured a seed (rawInput a seed) A (childCalls a seed child slack k) p)) ≤
      1 + N * (2 + workBias k slack) := by
  rw [expect_add_distrib,Fintype.expect_const]
  have bound := selected a seed A child slack k N budget room
  exact add_le_add (le_refl (1 : ℝ)) bound

end ProtogaLattice.Exec.IVC.CheckpointSigmaCalls
