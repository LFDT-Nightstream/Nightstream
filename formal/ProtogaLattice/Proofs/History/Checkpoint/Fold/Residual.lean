import ProtogaLattice.Proofs.History.Checkpoint.Tree.JointSum

/-! # Ring residuals at a returned pair of final fold replies -/

namespace ProtogaLattice.Exec.IVC.CheckpointFoldResidual
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointJointSum HistoryAddressResume HistoryByteSubmission CheckpointSupport
  HistoryJointOracle HistoryFoldCollision CheckpointRoundCausal Math Protocols Relations OracleComp
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

theorem checked (H : Oracle) (r : Submission a seed) (ok : evalWithAnswerFn (answer H) (check a seed r) = true)
    (u v : CheckpointTrueRound.Witness) (line : (CheckpointLeaf.read a seed H r).2 = u + (CheckpointLeaf.read a seed H r).1 • v) :
    let c := ch a seed H r.1
    let x := RqC.toRq c.c
    let weight := fun j : Fin 1 => RqC.toRq ((sigmaVec 1 c.σ j) + c.αF * c.δ ^ 2 ^ j.val)
    ∑ i : Fin 2, pow weight i * (witnessRow a seed H r.1 u false i + x * witnessRow a seed H r.1 v true i) =
      RqC.toRq (r.1.proof.F 0 * c.αF) := by
  intro c x weight
  let X := a.lane seed
  have yes := (decision_iff a seed r.1 r.2 _).2 ((checked_row a seed H r).1 ok)
  simp only [decision,Bool.and_eq_true] at yes
  have eqn := ((laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).mp yes.2).2.2
  simp only [toLaneAcc,laneOut,withTab₂,execVerifier,pointFoldInput,Fin.sum_univ_one,
    zero_add,Fin.val_zero,pow_one] at eqn
  rw [laneCfOf_wtC (by decide : 64 ≤ 64)] at eqn
  change (fun j => RqC.toRq (r.2 j)) = u + x • v at line
  rw [line] at eqn
  simp only [witnessRow,toRqLin_laneToLinC,Bool.false_eq_true,ite_false,ite_true]
  convert eqn using 1
  · apply Finset.sum_congr rfl
    intro i _
    apply congrArg (_ * ·)
    symm
    simp only [Pi.add_apply,Pi.smul_apply,smul_eq_mul,RqC.toRq_add,RqC.toRq_mul]
    have aff := laneStackRow_add_smul Fq2.basis (negaRingTwist Params.v1Modulus 64) (binEquiv 19)
      (X.lay.span.toLayout Params.v1Modulus) (X.dk.cs.toSpec.priv X.dk.cs.pubSet) c.ρ (stackCf X.bits (laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist CheckpointGamma.E 64) X.idx Fq2.basis ((toLaneAcc X.idx X.bits r.1.running).toLin Fq2.basis (negaRingTwist Params.v1Modulus 64)) c.βlo c.ρ) c.lam) i x
      (RqC.toRq r.1.running.u) 1 (fun j => RqC.toRq (r.1.proof.Y0 j)) (fun j => RqC.toRq (r.1.proof.Y1 j)) u v
    rw [mul_one] at aff
    exact aff
  · simp; rfl

open HistoryAddressPrefixes
theorem replay (H : Oracle) (f : File a seed) (y : CheckpointFinalEntry.Words) :
    let G := CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed f) y
    ch a seed G f = {ch a seed H f with c := (ch a seed G f).c} := by
  intro G
  let key := HistoryAdaptiveFork.checkpoint a seed f
  have early (tr : Transcript) (l : String) (sk : UInt8) (k n : ℕ)
      (ne : labelBytes l ≠ LaneFinalFork.request.label) : tr.squeeze G l sk k n = tr.squeeze H l sk k n := by
    have diff : tr ++ [squeeze l sk k] ≠ key := by
      intro eq
      have last := congrArg List.getLast? eq
      simp only [key,HistoryAdaptiveFork.checkpoint,List.getLast?_concat] at last
      exact ne (congrArg Op.label (Option.some.inj last))
    simp only [Transcript.squeeze,G,CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry]
    exact Prod.ext (ite_eq_right diff) rfl
  have rounds (tr : Transcript) (ms : List (List UInt8)) : scRounds (q := Params.v1Modulus) (r := 2) G "sum/round" "sum/r" tr ms =
      scRounds H "sum/round" "sum/r" tr ms := by
    induction ms generalizing tr with
    | nil => rfl
    | cons h t ih => simp only [scRounds,early _ _ _ _ _ (by decide +kernel : labelBytes "sum/r" ≠ LaneFinalFork.request.label),ih]
  simp only [ch,laneChallenges,LaneReplyFork.withOracle_reads,rounds,
    early _ "sum/alpha" _ _ _ (by decide +kernel),early _ "sum/beta" _ _ _ (by decide +kernel),
    early _ "sum/gamma" _ _ _ (by decide +kernel),early _ "sum/lambda" _ _ _ (by decide +kernel),
    early _ "fold/sigma" _ _ _ (by decide +kernel),early _ "fold/delta" _ _ _ (by decide +kernel),
    early _ "fold/alpha" _ _ _ (by decide +kernel)]
  rfl

open CheckpointNestedPair
noncomputable def weighted (H : Oracle) (f : File a seed) (w : CheckpointTrueRound.Witness) (fresh : Bool) :=
  let c := ch a seed H f
  ∑ i : Fin 2, pow (fun j : Fin 1 => RqC.toRq (sigmaVec 1 c.σ j + c.αF * c.δ ^ 2 ^ j.val)) i * witnessRow a seed H f w fresh i

theorem affine (H : Oracle) (r : Submission a seed) (ok : evalWithAnswerFn (answer H) (check a seed r) = true)
    (u v : CheckpointTrueRound.Witness) (line : (CheckpointLeaf.read a seed H r).2 = u + (CheckpointLeaf.read a seed H r).1 • v) :
    weighted a seed H r.1 u false + (CheckpointLeaf.read a seed H r).1 * weighted a seed H r.1 v true =
      RqC.toRq (r.1.proof.F 0 * (ch a seed H r.1).αF) := by
  have eqn := checked a seed H r ok u v line
  rw [← eqn]
  unfold weighted
  simp only [Finset.mul_sum,mul_add,Finset.sum_add_distrib]
  apply congrArg₂ (· + ·) rfl
  apply Finset.sum_congr rfl
  intro i _
  rw [mul_left_comm]
  rfl

attribute [local irreducible] Params.nega64ChallengeSet
theorem pair (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n)
    (p : Pair a seed) (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p) :
    let f := p.1.1
    let w := witnesses a seed H p
    CheckpointTerminalRows.DigestCollision a seed f p.2.2.1 ∨
      (weighted a seed H f w.2 true = 0 ∧ weighted a seed H f w.1 false = RqC.toRq (f.proof.F 0 * (ch a seed H f).αF)) := by
  intro f w
  let g := p.2.2.1
  let G := later a seed H p
  let l := CheckpointLeaf.read a seed H p.1
  let v := CheckpointLeaf.read a seed G p.2.2
  have hit : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some p := by
    simpa only [reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map] using got
  obtain ⟨hr,hs,key,ne⟩ := CheckpointFinalFork.row_evidence a seed id A H n xs p.1 p.2.2 p.2.1 hit
  obtain ⟨idx,fresh,digest⟩ := HistoryCheckpointBytes.same_inputs a seed f key.symm
    (CheckpointTreeRows.depth a seed H _ hr) (CheckpointTreeRows.depth a seed G _ hs)
  by_cases run : f.running = g.running
  · right
    have pr := HistoryCheckpointBytes.same_proof a seed f g key.symm
    have st : fileStatement a seed f = fileStatement a seed g := by simp only [fileStatement,idx,fresh,run,id_eq,g]
    have eq : ch a seed G g = {ch a seed H f with c := (ch a seed G f).c} := by
      change laneChallenges _ (fileStatement a seed g) g.proof = _
      rw [← st,← pr]
      exact replay a seed H f p.2.1
    have same (z : CheckpointTrueRound.Witness) (b : Bool) : weighted a seed G g z b = weighted a seed H f z b := by
      simp only [weighted,witnessRow,eq,← run,← pr]
    have unit := Params.nega64ChallengeSet.isUnit_sub _ (CheckpointLeaf.bounded a seed H p.1 hr).1 _
      (CheckpointLeaf.bounded a seed G p.2.2 hs).1 ne
    have first : l.2 = w.1 + l.1 • w.2 := (sub_add_cancel _ _).symm
    have second : v.2 = w.1 + v.1 • w.2 := by
      change v.2 = l.2 - l.1 • w.2 + v.1 • w.2
      have diff : (l.1-v.1) • w.2 = l.2-v.2 := by
        change (l.1-v.1) • (Ring.inverse (l.1-v.1) • _) = _
        rw [smul_smul,Ring.mul_inverse_cancel _ unit,one_smul]
        rfl
      rw [sub_smul] at diff
      linear_combination (norm := abel) diff
    have left := affine a seed H p.1 hr w.1 w.2 first
    have right := affine a seed G p.2.2 hs w.1 w.2 second
    change weighted a seed G g w.1 false + v.1 * weighted a seed G g w.2 true = (g.proof.F 0 * (ch a seed G g).αF).toRq at right
    rw [same,same,eq,← pr] at right
    change weighted a seed H f w.1 false + l.1 * weighted a seed H f w.2 true = _ at left
    have cancel : (l.1-v.1) * weighted a seed H f w.2 true = 0 := by linear_combination left - right
    have zero := unit.mul_right_inj.mp (cancel.trans (mul_zero _).symm)
    exact ⟨zero,by simpa only [zero,mul_zero,add_zero] using left⟩
  · exact Or.inl ⟨run,digest⟩

theorem weighted_two (H : Oracle) (f : File a seed) (w : CheckpointTrueRound.Witness) (b : Bool) :
    let c := ch a seed H f
    let row := witnessRow a seed H f w b
    weighted a seed H f w b = row 0 + (c.σ.toRq + c.αF.toRq * c.δ.toRq) * row 1 := by
  simp [weighted,Fin.sum_univ_two,Relations.pow,sigmaVec,RqC.toRq_add,RqC.toRq_mul]

open CheckpointFinalEntry Finset Fintype in
open scoped BigOperators in
open Classical in
set_option maxRecDepth 4000 in
theorem affine_atom (u v : NegaQ Params.v1Modulus 64) (ne : u ≠ 0 ∨ v ≠ 0) :
    (𝔼 x : Words, if u + (decode x).toRq * v = 0 then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 := by
  classical
  by_cases hit : ∃ x : Words, u + (decode x).toRq * v = 0
  · obtain ⟨x,hx⟩ := hit
    apply le_trans _ (CheckpointFinalEntry.atom x)
    apply expect_le_expect
    intro y _
    split
    · rename_i hy
      have same : decode y = decode x := by
        by_contra diff
        have mem (z : Words) : (decode z).toRq ∈ Params.nega64ChallengeSet.C := by
          rw [Params.nega64ChallengeSet_C]
          change (RqC.toRq (challengeOfDraw (N := 64) z)) ∈ negaChallenges Params.v1Modulus 64 2
          exact toRq_challengeOfDraw_mem (N := 64) (by decide : 5 ≤ Params.v1Modulus) z
        have unit := Params.nega64ChallengeSet.isUnit_sub _ (mem y) _ (mem x) (fun eq => diff (RqC.toRq_injective eq))
        have prod : ((decode y).toRq-(decode x).toRq)*v = 0 := by linear_combination hy - hx
        have zero := unit.mul_right_inj.mp (prod.trans (mul_zero _).symm)
        exact ne.elim (fun nu => nu (by simpa [zero] using hx)) (fun nv => nv zero)
      simp [same]
    · split <;> norm_num
  · simp only [show ∀ x : Words, u + (decode x).toRq * v ≠ 0 from fun x h => hit ⟨x,h⟩,ite_false,Fintype.expect_const]
    positivity

theorem identities (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n)
    (p : Pair a seed) (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p) :
    let f := p.1.1
    let c := ch a seed H f
    let row := residual a seed H p
    CheckpointTerminalRows.DigestCollision a seed f p.2.2.1 ∨
      ∀ b : Bool, (row b 0 + c.σ.toRq * row b 1) +
        c.αF.toRq * (c.δ.toRq * row b 1 - (if b then 0 else (f.proof.F 0).toRq)) = 0 := by
  intro f c row
  rcases pair a seed H A n xs p got with collision | ⟨fresh,running⟩
  · exact Or.inl collision
  right
  rw [weighted_two] at fresh running
  rw [RqC.toRq_mul] at running
  intro b
  cases b <;> simp only [row,CheckpointJointSum.residual,Bool.false_eq_true,ite_false,ite_true,sub_zero]
  · linear_combination running
  · linear_combination fresh

open CheckpointFinalEntry Fintype Finset in
open scoped BigOperators in
open Classical in
theorem fixed_rows (u v : NegaQ Params.v1Modulus 64) (ne : u ≠ 0 ∨ v ≠ 0)
    (slope : Words → NegaQ Params.v1Modulus 64) :
    (𝔼 s : Words, 𝔼 t : Words, if (u + (decode s).toRq * v) + (decode t).toRq * slope s = 0 then (1:ℝ) else 0) ≤
      2*((1+1/2^171)/5^64) := by
  classical
  let atom : ℝ := (1+1/2^171)/5^64
  have conditional (s : Words) :
      (𝔼 t : Words, if (u + (decode s).toRq * v) + (decode t).toRq * slope s = 0 then (1:ℝ) else 0) ≤
        (if u + (decode s).toRq * v = 0 then (1:ℝ) else 0) + atom := by
    split
    · apply le_trans _ (le_add_of_nonneg_right (by positivity : 0 ≤ (1+1/2^171)/(5:ℝ)^64))
      apply le_trans _ (Fintype.expect_const (ι := Words) (1:ℝ)).le
      apply expect_le_expect
      intro t _
      split <;> norm_num
    · rename_i nz
      simpa only [zero_add,atom] using affine_atom (u + (decode s).toRq * v) (slope s) (Or.inl nz)
  calc
    _ ≤ _ := expect_le_expect (fun s _ => conditional s)
    _ = _ := expect_add_distrib _ _ _
    _ ≤ atom + atom := add_le_add (affine_atom u v ne) (Fintype.expect_const atom).le
    _ = _ := (two_mul atom).symm

end ProtogaLattice.Exec.IVC.CheckpointFoldResidual
