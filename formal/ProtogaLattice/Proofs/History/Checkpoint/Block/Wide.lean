import ProtogaLattice.Proofs.History.Checkpoint.Block.Prior

/-! # Earlier challenges under full final-block replacement -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockWide
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology CheckpointBlockMatch
  CheckpointBlockLeaf CheckpointRoundCausal CheckpointSupport HistoryAddressResume HistoryAddressPrefixes
open OracleComp OracleSpec RoK.SelectedCheckpoint

theorem rounds_equal {q r : ℕ} [NeZero q] (H G : Oracle) (tr : Transcript) (ms : List (List UInt8))
    (eq : ∀ addr n, addr <+: (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr ms).2 → G addr n = H addr n) :
    scRounds (q := q) (r := r) G "sum/round" "sum/r" tr ms = scRounds H "sum/round" "sum/r" tr ms := by
  induction ms generalizing tr with
  | nil => rfl
  | cons m ms ih =>
    let next := ((tr.absorb "sum/round" m).squeeze H "sum/r" kindE 1 16).2
    have same := ih next eq
    have head := eq next 16 (by obtain ⟨t,ht⟩ := LaneFinalFork.rounds_extend (q := q) (r := r) H next ms; exact ⟨t,ht.symm⟩)
    simp only [scRounds, Transcript.squeeze] at ⊢
    simp only [next, Transcript.squeeze] at same head
    rw [same, head]

variable (a : Application) (seed : List UInt8)

theorem prior_fields {q r N κ lo hi s l₂ t w kh J : ℕ} [NeZero q]
    (X : LaneHash q r N κ lo hi s l₂ t) (st : LaneStatement q r N κ lo hi s l₂ t w)
    (proof : StackProof q r N lo hi kh kh J t) (H G : Oracle)
    (eq : ∀ addr n, addr <+: (LaneFinalFork.before X st proof).dropLast.dropLast → G addr n = H addr n) :
    let C := fun O => laneChallenges (LaneReplyFork.withOracle X O) st proof
    C G = {C H with αF := (C G).αF, c := (C G).c} := by
  dsimp only
  let tr₀ := laneStatementTranscript X.digest st
  let tr₁ := (tr₀.squeeze H "sum/alpha" kindE (lo+hi) (16*(lo+hi))).2
  let tr₂ := (tr₁.squeeze H "sum/beta" kindE lo (16*lo)).2
  let tr₃ := (tr₂.squeeze H "sum/gamma" kindE 1 16).2
  let tr₄ := (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr₃ proof.roundBytes).2
  let tr₅ := ((tr₄.absorb "sum/values" proof.valueBytes).squeeze H "sum/lambda" kindE l₂ (16*l₂)).2
  let tr₆ := ((tr₅.absorb "sum/claims" proof.claimBytes).squeeze H "fold/sigma" kindC 1 40).2
  let tr₇ := (tr₆.squeeze H "fold/delta" kindC 1 40).2
  have p12 : tr₁ <+: tr₂ := List.prefix_append _ _
  have p23 : tr₂ <+: tr₃ := List.prefix_append _ _
  have p34 : tr₃ <+: tr₄ := by
    obtain ⟨t, ht⟩ := LaneFinalFork.rounds_extend (q := q) (r := r) H tr₃ proof.roundBytes
    exact ⟨t, ht.symm⟩
  have p45 : tr₄ <+: tr₅ := (List.prefix_append _ _).trans (List.prefix_append _ _)
  have p56 : tr₅ <+: tr₆ := (List.prefix_append _ _).trans (List.prefix_append _ _)
  have p67 : tr₆ <+: tr₇ := List.prefix_append _ _
  have t4 : tr₄ = laneRoundsT X st proof.roundBytes := by
    exact HistoryChallengeSchedule.rounds_transcript H X.toFS.oracle tr₃ proof.roundBytes
  have p7 : tr₇ = (LaneFinalFork.before X st proof).dropLast.dropLast := by
    simp only [tr₇, tr₆, tr₅, t4, LaneFinalFork.before, Transcript.squeeze, Transcript.absorb,
      List.dropLast_append_cons, List.dropLast_singleton, List.append_nil]
  have p7' : tr₇ <+: (LaneFinalFork.before X st proof).dropLast.dropLast := by rw [← p7]
  have p6 := p67.trans p7'
  have p5 := p56.trans p6
  have p4 := p45.trans p5
  have p3 := p34.trans p4
  have p2 := p23.trans p3
  have p1 := p12.trans p2
  have round := rounds_equal H G tr₃ proof.roundBytes (fun addr n h => eq addr n (h.trans p4))
  have e1 := eq _ (16*(lo+hi)) p1
  have e2 := eq _ (16*lo) p2
  have e3 := eq _ 16 p3
  have e5 := eq _ (16*l₂) p5
  have e6 := eq _ 40 p6
  have e7 := eq tr₇ 40 p7'
  simp only [tr₇,tr₆,tr₅,tr₄,tr₃,tr₂,tr₁,tr₀,Transcript.squeeze,Transcript.absorb] at round e1 e2 e3 e5 e6 e7
  have digest (O : Oracle) : (LaneReplyFork.withOracle X O).digest = X.digest := rfl
  simp only [laneChallenges, digest, Nat.reduceMul,LaneReplyFork.withOracle_reads,
    Transcript.squeeze, Transcript.absorb, round,e1,e2,e3,e5,e6,e7]

theorem original_challenges (f : File a seed) (p q : Equiv.Perm Block)
    (logged : ∀ e ∈ (absorbProgram (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).trace p, q e.1 = e.2) :
    let H := leafOracle a seed p
    let G := leafOracle a seed q
    ch a seed G f = {ch a seed H f with
      αF := CheckpointFinalEntry.decode (alphaWords (q (finalInput a seed f p))),
      c := CheckpointFinalEntry.decode (finalWords (q (finalInput a seed f p)))} := by
  intro H G
  have equal := prior_fields (a.lane seed).xof (fileStatement a seed f) f.proof H G (fun addr n incl => CheckpointBlockPrior.earlier_reply
    (tag a seed) addr (CheckpointFileSchedule.absorbTranscript a seed f)
    (incl.trans (List.prefix_append _ _)) p q logged n)
  have outputs := file_challenges q a seed f
  have align : finalInput a seed f q = finalInput a seed f p :=
    replay_input p (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F) q logged
  change (ch a seed G f).αF = CheckpointFinalEntry.decode (alphaWords (q (finalInput a seed f q))) ∧
    (ch a seed G f).c = CheckpointFinalEntry.decode (finalWords (q (finalInput a seed f q))) at outputs
  change ch a seed G f = {ch a seed H f with αF := (ch a seed G f).αF, c := (ch a seed G f).c} at equal
  rw [← align, ← outputs.1, ← outputs.2]
  exact equal

theorem matched_challenges (p q : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (clean : Clean a seed (guardedRun a seed A) p)
    (site : (inspect (finalInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before)
    (key : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed t.1)
    (running : r.1.running = t.1.running) :
    let H := leafOracle a seed p
    let G := leafOracle a seed q
    ch a seed G t.1 = {ch a seed H r.1 with
      αF := CheckpointFinalEntry.decode (alphaWords (q (finalInput a seed r.1 p))),
      c := CheckpointFinalEntry.decode (finalWords (q (finalInput a seed r.1 p)))} := by
  intro H G
  obtain ⟨got,ok⟩ := (verified_row a seed p A r).1 one
  have alt := ((verified_row a seed q A t).1 two).2
  obtain ⟨site',hs,_,_,logged,_,_⟩ := accepted_history a seed p A r got ok clean
  have eq : site' = s := Result.found.inj (hs.symm.trans site)
  subst site'
  have earlier := original_challenges a seed r.1 p q (fun e he => agree e (logged e he))
  obtain ⟨idx,fresh,_⟩ := same_inputs a seed r.1 key
    (CheckpointFileSchedule.accepted_index a seed r.1 ok) (CheckpointFileSchedule.accepted_index a seed t.1 alt)
  have proof := same_proof a seed r.1 t.1 key
  have st : fileStatement a seed r.1 = fileStatement a seed t.1 := by simp only [fileStatement,idx,fresh,running]
  have same : ch a seed G t.1 = ch a seed G r.1 := by simp only [ch,st,proof]
  rw [same]
  exact earlier

end ProtogaLattice.Exec.IVC.CheckpointBlockWide
