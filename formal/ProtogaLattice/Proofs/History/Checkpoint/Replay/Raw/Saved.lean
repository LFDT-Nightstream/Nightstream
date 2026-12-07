import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Work

/-! # Running raw fold retries from a shared byte-oracle checkpoint -/

namespace ProtogaLattice.Exec.IVC.HistoryRawSaved

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryRawPath HistoryRawRetry HistoryFoldFork
  HistoryByteSubmission HistoryCausalFile HistoryAddressResume HistoryTableResume HistoryJointOracle
  HistoryFoldCollision InteractiveGame OracleComp OracleSpec
open Finset Fintype
open scoped BigOperators
attribute [local irreducible] paths
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 5000

theorem save_agrees {α : Type} (H G : Transcript → ℕ → List UInt8) (targets : Transcript → Bool)
    (outside : ∀ tr n, targets tr = false → G tr n = H tr n) (W : Program α) :
    save G targets W = save H targets W := by
  induction W using OracleComp.inductionOn with
  | pure x => rfl
  | query_bind q k ih =>
    rw [save_query,save_query]
    cases h : targets q.1 <;> simp [h,outside q.1 q.2,ih]

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def saved (A : Submitter a seed) :=
  save (a.lane seed).xof.toFS.oracle (fun tr => ((HistoryFileSchedule.reads a seed f).map Prod.fst).contains tr)
    (witnessProgram a seed A)

noncomputable def cache (front : Front) (t : RingTape) :=
  overrides (HistoryFileSchedule.reads a seed f) (reply a seed f front t)

noncomputable def branch (rest : WitnessProgram a seed) (front : Front) (t : RingTape) : Program Bool :=
  simulateQ (handler (cache a seed f front t)) (do
    let w ← rest
    HistoryJointOracle.check a seed (f,w))

variable (A : Submitter a seed)

theorem prefix_replay (front : Front) (t : RingTape) :
    let G := HistoryRawPath.oracle a seed f front t
    let s := saved a seed f A
    let targets := fun tr => ((HistoryFileSchedule.reads a seed f).map Prod.fst).contains tr
    s.1 = (runLog (answer G) (witnessProgram a seed A)).takeWhile (fun e => !targets e.1.1) ∧
    evalWithAnswerFn (answer G) s.2 = evalWithAnswerFn (answer G) (witnessProgram a seed A) ∧
    runLog (answer G) (witnessProgram a seed A) = s.1 ++ runLog (answer G) s.2 := by
  intro G s targets
  let H := (a.lane seed).xof.toFS.oracle
  have outside : ∀ tr n, targets tr = false → G tr n = H tr n := by
    intro tr n miss
    have absent : tr ∉ (HistoryFileSchedule.reads a seed f).map Prod.fst := by simpa [targets] using miss
    simp [G,H,HistoryRawPath.oracle,HistoryChallengeSchedule.patch,List.idxOf_eq_length_iff.mpr absent]
  obtain ⟨out,log,_⟩ := resume H targets (witnessProgram a seed A) G outside
  have eq : save G targets (witnessProgram a seed A) = s := save_agrees H G targets outside _
  have prior := (resume G targets (witnessProgram a seed A) G (fun _ _ _ => rfl)).2.2
  rw [eq] at prior
  exact ⟨prior,out,log⟩

attribute [local irreducible] runLog in
theorem local_check (front : Front) (t : RingTape) (w : HistoryCheckpointGame.W a seed) :
    let G := HistoryRawPath.oracle a seed f front t
    let cached := cache a seed f front t
    ((runLog (answer G) (HistoryJointOracle.check a seed (f,w))).filter (fun e => !cachedRead cached e.1)) = [] := by
  intro G cached
  apply List.filter_eq_nil_iff.mpr
  intro e mem
  rw [HistoryJointOracle.check,runLog_map] at mem
  have loc := List.mem_map_of_mem (f := fun v : Σ q, HistoryAddressResume.Spec.Range q => v.1) mem
  change e.1 ∈ HistoryChallengeSchedule.addresses _ at loc
  have eq : HistoryChallengeSchedule.addresses (runLog (answer G) _) = HistoryFileSchedule.reads a seed f :=
    HistoryChallengeSchedule.run_addresses (a.lane seed).xof (fileStatement a seed f) f.proof G _
  rw [eq] at loc
  have yes := cache_hit _ _ (reply_width a seed f front t) (HistoryFileSchedule.schedule a seed f).1 e.1 loc
  simpa [cached,cache] using yes

theorem saved_attempt (b : Blocks) (y : ↥paths) (cap : f.folds < 64) :
    let H := (a.lane seed).xof.toFS.oracle
    let G := replyOracle a seed f b y.val
    let s := saved a seed f A
    let cached := cache a seed f y.val.1.1 (liftWords b y.val)
    let B := branch a seed f s.2 y.val.1.1 (liftWords b y.val)
    evalWithAnswerFn (answer H) B = Retry.acceptsPath a seed f (plan a seed b A f) y ∧
      (runLog (answer H) B).length = ((runLog (answer G) s.2).filter (fun e => !cachedRead cached e.1)).length := by
  intro H G s cached B
  let W := witness a seed f b A y.val
  have resumed := prefix_replay a seed f A y.val.1.1 (liftWords b y.val)
  change _ ∧ evalWithAnswerFn (answer G) s.2 = W ∧ _ at resumed
  have cost := run_cost H cached (s.2 >>= fun w => HistoryJointOracle.check a seed (f,w))
  have patch : splice H cached = G := table_oracle H _ _
  dsimp only at cost
  have localReads : ((runLog (answer G) (HistoryJointOracle.check a seed (f,W))).filter (fun e => !cachedRead cached e.1)) = [] :=
    local_check a seed f y.val.1.1 (liftWords b y.val) W
  rw [patch,evalWithAnswerFn_bind,runLog_bind,resumed.2.1,List.filter_append,localReads,List.append_nil] at cost
  refine ⟨cost.1.trans ?_,cost.2⟩
  apply Bool.eq_iff_iff.mpr
  rw [checked_row]
  change HistoryCheckpointBytes.checkedUnder a seed (hash a seed f b y.val) f W ↔ _
  rw [check_fixed a seed f b y W]
  simp only [Retry.acceptsPath,decide_eq_true_eq]
  exact (HistoryCausalFile.accepts_iff a seed f _ y.val y.property).trans (Iff.intro And.right (And.intro cap))

def trials {β : Type} (test : β → Program Bool) : (n : ℕ) → Retry.Tape β n → Program (Option β)
  | 0, _ => pure none
  | n+1, (x,xs) => do
    if ← test x then return some x else trials test n xs

theorem trials_cost {β : Type} (H : Transcript → ℕ → List UInt8) (test : β → Program Bool)
    (check : β → Bool) (same : ∀ x, evalWithAnswerFn (answer H) (test x) = check x)
    (m : ℕ) (cost : ∀ x, (runLog (answer H) (test x)).length ≤ m) (n : ℕ) (rs : Retry.Tape β n) :
    evalWithAnswerFn (answer H) (trials test n rs) = (Retry.search check n rs).1 ∧
      (runLog (answer H) (trials test n rs)).length ≤ m * (Retry.search check n rs).2 := by
  induction n with
  | zero => exact ⟨rfl,le_rfl⟩
  | succ n ih =>
    obtain ⟨x,xs⟩ := rs
    obtain ⟨eq,work⟩ := ih xs
    have step := cost x
    cases h : check x <;>
      simp only [trials,evalWithAnswerFn_bind,runLog_bind,same,h,ite_false,ite_true,Bool.false_eq_true,
        Retry.search,List.length_append,runLog_pure,List.length_nil,evalWithAnswerFn_pure,eq,Nat.mul_one,Nat.mul_add,Nat.add_zero]
    · exact ⟨trivial,by omega⟩
    · exact ⟨trivial,step⟩

variable (slack n : ℕ)

noncomputable def trial (rest : WitnessProgram a seed) (b : Blocks) (bits : Retry.Bits slack) :=
  let y := (Retry.draw slack bits).val
  branch a seed f rest y.1.1 (liftWords b y)

noncomputable def retries (rest : WitnessProgram a seed) (z : FrontSample × RingTape) (rs : Retry.Tape (Retry.Bits slack) n) :=
  if rawMatch a seed f A z then trials (trial a seed f slack rest (blocksOf z.2)) n rs else pure none

theorem metered (cap : f.folds < 64) (m : ℕ)
    (budget : ∀ b (y : ↥paths), (runLog (answer (replyOracle a seed f b y.val)) (saved a seed f A).2).length ≤ m)
    (z : FrontSample × RingTape) (rs : Retry.Tape (Retry.Bits slack) n) :
    let H := (a.lane seed).xof.toFS.oracle
    let b := blocksOf z.2
    let R := retries a seed f A slack n (saved a seed f A).2 z rs
    evalWithAnswerFn (answer H) R = (if rawMatch a seed f A z then
      (Retry.search (Retry.acceptsPath a seed f (plan a seed b A f) ∘ Retry.draw slack) n rs).1 else none) ∧
      (runLog (answer H) R).length ≤ m * HistoryRawWork.calls a seed f A slack n z rs := by
  intro H b R
  cases hit : rawMatch a seed f A z
  · simp [R,retries,HistoryRawWork.calls,hit]
  · simp only [R,retries,HistoryRawWork.calls,hit,ite_true]
    apply trials_cost H
    · intro bits
      exact (saved_attempt a seed f A b (Retry.draw slack bits) cap).1
    · intro bits
      have bound := (saved_attempt a seed f A b (Retry.draw slack bits) cap).2
      exact (le_of_eq bound).trans ((List.length_filter_le ..).trans (budget b _))

theorem expected_reads (cap : f.folds < 64) (m : ℕ)
    (budget : ∀ b (y : ↥paths), (runLog (answer (replyOracle a seed f b y.val)) (saved a seed f A).2).length ≤ m) :
    let rest := (saved a seed f A).2
    let H := (a.lane seed).xof.toFS.oracle
    (𝔼 rs, 𝔼 z, ((runLog (answer H) (retries a seed f A slack n rest z rs)).length : ℝ)) ≤
      m * (1+n*(1/2^slack)+n*(1/2^169)) := by
  intro rest H
  have h (rs : Retry.Tape (Retry.Bits slack) n) (z : FrontSample × RingTape) :
      ((runLog (answer H) (retries a seed f A slack n rest z rs)).length : ℝ) ≤
      (m:ℝ) * HistoryRawWork.calls a seed f A slack n z rs := by
    exact_mod_cast (metered a seed f A slack n cap m budget z rs).2
  refine (expect_le_expect fun rs _ => expect_le_expect fun z _ => h rs z).trans ?_
  simp_rw [← mul_expect]
  exact mul_le_mul_of_nonneg_left (HistoryRawWork.uniform_cost a seed f A slack n cap) (by positivity)

open Classical in
theorem fixed_checkpoint (cap : f.folds < 64) (m : ℕ)
    (budget : ∀ b (y : ↥paths), (runLog (answer (replyOracle a seed f b y.val)) (saved a seed f A).2).length ≤ m) :
    let H := (a.lane seed).xof.toFS.oracle
    let run := retries a seed f A slack n (saved a seed f A).2
    (𝔼 rs, (frequency (fun z => rawMatch a seed f A z = true ∧
      (evalWithAnswerFn (answer H) (run z rs)).isNone = true) : ℝ)) ≤ 1/((n:ℝ)+1) + 1/2^slack + 1/2^169 ∧
    (𝔼 rs, 𝔼 z, ((runLog (answer H) (run z rs)).length : ℝ)) ≤ m * (1+n*(1/2^slack)+n*(1/2^169)) := by
  classical
  intro H run
  refine ⟨?_,expected_reads a seed f A slack n cap m budget⟩
  have eq (rs : Retry.Tape (Retry.Bits slack) n) :
      (fun z => rawMatch a seed f A z = true ∧ (evalWithAnswerFn (answer H) (run z rs)).isNone = true) =
      (fun z => exhausted a seed f A slack n z rs = true) := by
    funext z
    have out := (metered a seed f A slack n cap m budget z rs).1
    change evalWithAnswerFn (answer H) (run z rs) = _ at out
    rw [out]
    cases h : rawMatch a seed f A z <;> simp [exhausted,h]
  simp_rw [eq]
  exact uniform_exhaustion a seed f A cap slack n

end ProtogaLattice.Exec.IVC.HistoryRawSaved
