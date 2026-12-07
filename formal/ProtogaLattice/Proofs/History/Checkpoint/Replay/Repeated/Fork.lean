import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Address

/-! # Compatible bounded commitment openings at a producer-selected final query -/

namespace ProtogaLattice.Exec.IVC.CheckpointRepeatedFork
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointRepeatedAddress CheckpointSavedPrediction CheckpointSavedPair CheckpointFinalBlock
  CheckpointBlockExposure CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockFamily
  CheckpointBlockVisit CheckpointBlockVisits RoK.SelectedCheckpoint OracleComp OracleSpec Finset Fintype
open CheckpointBlockChosen (attempt attemptRun attempt_result attempt_miss attempt_cost)
open RoK.PermQuery (answer)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
local notation "Q" => Params.v1Modulus
local notation "pinned" => CheckpointDeployedWorld.world
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "D" => simulateQ (lower k.app seed) A
local notation "P" => forward D

def compatible (x : Block) (h : History) (p : Equiv.Perm Block) (r : Row) : Prop :=
  r.1.folds < 64 ∧ finalInput k.app seed r.1 p = x ∧ predicts k r (finalWords (p x)) ∧
    ∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed r.1) (RqC.encodeVec r.1.proof.F)).trace p, e ∈ h

noncomputable def read (x : Block) (next : Block → Run (Option Row)) (h : History) (p : Equiv.Perm Block) :=
  ((next (p x)).run (answer p)).filter fun r => decide (compatible k x h p r)

noncomputable def resume (x : Block) (s : Site Block (Option Row)) :
    RoK.OracleComp Block Block (Option Row) :=
  .query x fun b => (CheckpointPairOracle.lower (s.next b)).bind fun
    | none => .pure none
    | some r => (fun out =>
        if r.1.folds < 64 ∧ out.1 = x ∧ predicts k r (finalWords b) ∧ (∀ e ∈ out.2, e ∈ s.before)
        then some r else none) <$> CheckpointBlockChosen.record (CheckpointPairOracle.lower (inputProgram k.app seed r.1))

theorem resume_value (p q : Equiv.Perm Block) (x : Block) (s : Site Block (Option Row))
    (found : (locate x P []).run (answer p) = .found s) :
    (resume k x s).run q = read k x s.next s.before q := by
  have valid := CheckpointPairOracle.at_location (CheckpointPairOracle.of_lowered D) [] p s found (q x)
  unfold resume read
  change ((CheckpointPairOracle.lower (s.next (q x))).bind _).run q = _
  rw [RoK.OracleComp.run_bind,(CheckpointPairOracle.lower_law q valid).1]
  cases result : (s.next (q x)).run (answer q) with
  | none => rfl
  | some r =>
    rw [RoK.OracleComp.run_map,CheckpointBlockChosen.record_value,input_log,
      (CheckpointPairOracle.lower_law q (CheckpointPairOracle.input_forward k.app seed r)).1,input_value]
    simp only [Option.filter_some, decide_eq_true_eq]
    unfold compatible
    split <;> rfl


private theorem ensures_run {T F V : Type} {fn : V → Prop} {a : RoK.OracleComp T F V}
    (ok : a.Ensures fn) (oracle : T → F) : fn (a.run oracle) := by
  induction ok with
  | pure valid => exact valid
  | query _ ih => exact ih _

theorem resume_cost (p : Equiv.Perm Block) (x : Block) (s : Site Block (Option Row))
    (found : (locate x P []).run (answer p) = .found s) (S : ℕ) (budget : MixedBound A S) :
    (resume k x s).QueryBound (S + rowCost k.app seed) := by
  have ok := ensures_run (locate_sites x P [] S (mixed_bound k.app seed A S budget)) (answer p)
  rw [found] at ok
  change (RoK.OracleComp.query (.inl x) s.next).QueryBound S at ok
  cases ok with
  | @query _ _ n all =>
    rw [Nat.succ_add]
    apply RoK.OracleComp.QueryBound.query
    intro b
    apply ((all b).mapQuery (Sum.elim id id)).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    rintro (_ | r) _
    · exact .pure _ _
    · exact (record_bound (((input_bound k.app seed r.1).mono (CheckpointSavedLine.input_calls_le_row k r.1)).mapQuery (Sum.elim id id))).map

theorem original (p : Equiv.Perm Block) (r : Row) (s : Site Block (Option Row))
    (returned : (raw k A).run p = some r) :
    let x := finalInput k.app seed r.1 p
    (locate x P []).run (answer p) = .found s → CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p →
    r.1.folds < 64 → predicts k r (finalWords (p x)) → read k x s.next s.before p = some r := by
  intro x found clean small good
  have logged := logged_prefix k A p r returned s found clean
  obtain ⟨old,_,run⟩ := located x P [] p (by simp [RoK.Agrees]) (by simp) s found
  have ret := (run p old).1.symm.trans ((CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered D)).1.symm.trans returned)
  have ok : compatible k x s.before p r := ⟨small,rfl,good,logged⟩
  simp only [read,ret,Option.filter_some,decide_eq_true_eq,ite_eq_left ok]

theorem alternative (p : Equiv.Perm Block) (x : Block) (s : Site Block (Option Row))
    (found : (locate x P []).run (answer p) = .found s) (old : RoK.Agrees p s.before)
    (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
    (n : ℕ) (xs : Retry.Tape (UnusedWords (key x s.before ⟨p,old⟩) s.before) n) (q : Equiv.Perm Block) (r : Row)
    (hit : attempt ⟨p,old⟩ fresh room (read k x s.next s.before) n xs = some (q,r)) :
    (raw k A).run q = some r ∧ compatible k x s.before q r ∧ RoK.Agrees q s.before ∧
    alphaWords (q x) = alphaWords (p x) ∧
    CheckpointFinalEntry.decode (finalWords (q x)) ≠ CheckpointFinalEntry.decode (finalWords (p x)) := by
  obtain ⟨out,prior,alpha,diff⟩ := attempt_result ⟨p,old⟩ fresh room _ n xs q r hit
  obtain ⟨returned,ok⟩ := Option.filter_eq_some_iff.mp out
  have law := (located x P [] p (by simp [RoK.Agrees]) (by simp) s found).2.2 q prior
  exact ⟨(CheckpointPairOracle.lower_law q (CheckpointPairOracle.of_lowered D)).1.trans
    (law.1.trans returned),of_decide_eq_true ok,prior,alpha,diff⟩

theorem distinct_openings (p q : Equiv.Perm Block) (x : Block) (h : History) (r u : Row)
    (left : compatible k x h p r) (right : compatible k x h q u)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (different : CheckpointFinalEntry.decode (finalWords (q x)) ≠ CheckpointFinalEntry.decode (finalWords (p x))) :
    (r.1.running ≠ u.1.running ∧ k.lane.xof.digest r.1.running = k.lane.xof.digest u.1.running) ∨
      (r.1.running = u.1.running ∧ r.1.fresh = u.1.fresh ∧
       Bounded k.app seed r.1 (leaf k (finalWords (q x)) u.2) ∧ r.2 ≠ u.2) := by
  obtain ⟨dr,ar,pr,tr⟩ := left
  obtain ⟨du,au,pu,tu⟩ := right
  have blocks := CheckpointBlockMatch.same_added k.app seed r.1 u.1 p q h unique tr tu (ar.trans au.symm)
  have common := CheckpointBlockMatch.matching_checkpoints k.app seed r.1 u.1 dr du blocks
  obtain ⟨_,fresh,digest⟩ := HistoryCheckpointBytes.same_inputs k.app seed r.1 common dr du
  by_cases same : r.1.running = u.1.running
  · have bound := pu.2
    unfold Bounded at bound
    rw [←same,←fresh] at bound
    refine Or.inr ⟨same,fresh,bound,fun eq => different ?_⟩
    exact RqC.toRq_injective (fixed_vector_challenge k _ _ bound pr.2 (by rw [eq]; rfl) pr.1)
  · exact Or.inl ⟨same,digest⟩

theorem opening_from_retry (p : Equiv.Perm Block) (r : Row) (s : Site Block (Option Row)) :
    let x := finalInput k.app seed r.1 p
    (locate x P []).run (answer p) = .found s → compatible k x s.before p r →
    RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before →
    ∀ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
      (n : ℕ) (xs : Retry.Tape (UnusedWords (key x s.before ⟨p,old⟩) s.before) n) (q : Equiv.Perm Block) (u : Row),
      attempt ⟨p,old⟩ fresh room (read k x s.next s.before) n xs = some (q,u) →
      (raw k A).run q = some u ∧ RoK.Agrees q s.before ∧ alphaWords (q x) = alphaWords (p x) ∧
      CheckpointFinalEntry.decode (finalWords (q x)) ≠ CheckpointFinalEntry.decode (finalWords (p x)) ∧
      ((r.1.running ≠ u.1.running ∧ k.lane.xof.digest r.1.running = k.lane.xof.digest u.1.running) ∨
       (r.1.running = u.1.running ∧ r.1.fresh = u.1.fresh ∧ Bounded k.app seed r.1 (leaf k (finalWords (q x)) u.2) ∧ r.2 ≠ u.2)) := by
  intro x found orig unique old fresh room n xs q u hit
  obtain ⟨out,valid,prior,alpha,diff⟩ := alternative k A p x s found old fresh room n xs q u hit
  exact ⟨out,prior,alpha,diff,distinct_openings k p q x s.before r u orig valid unique diff⟩

noncomputable def selectedStats (p : Equiv.Perm Block) (n : ℕ) : ℝ × ℝ :=
  match (checkpoint k A).run (answer p) with
  | some (_,x,.found s) =>
    if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5 then
      let start : Completion s.before := ⟨p,live.1⟩
      let check := read k x s.next s.before
      if (check p).isSome then
        (𝔼 xs, if (attempt start live.2.1 live.2.2 check n xs).isNone then (1:ℝ) else 0,
         𝔼 xs, ((attemptRun start live.2.1 live.2.2 check n xs).2 : ℝ))
      else (0,0)
    else (0,0)
  | _ => (0,0)

private theorem charges_selected (p : Completion []) (n : ℕ) :
    let valid : Accept (Option Row) := fun x next h q => (read k x next h q).isSome
    (selectedStats k A p.val n).1 ≤ charges (miss valid n) P [] p ∧
    (selectedStats k A p.val n).2 ≤ charges (reruns valid n) P [] p := by
  intro valid
  have mz := CheckpointBlockChosen.charges_nonneg (miss valid n) (CheckpointBlockChosen.miss_nonneg valid n) P [] p
  have wz := CheckpointBlockChosen.charges_nonneg (reruns valid n) (CheckpointBlockChosen.runs_nonneg valid n) P [] p
  simp only [selectedStats,checkpoint,RoK.OracleComp.run_bind]
  cases ret : (selectRow k A).run (answer p.val) with
  | none => exact ⟨mz,wz⟩
  | some z =>
    obtain ⟨r,x⟩ := z
    rw [RoK.OracleComp.run_map]
    cases site : (locate x P []).run (answer p.val) with
    | previous | inverse | absent => exact ⟨mz,wz⟩
    | found s =>
      dsimp only
      split
      next live =>
        split
        next good =>
          have mb := CheckpointBlockChosen.located_charge (miss valid n) (CheckpointBlockChosen.miss_nonneg valid n) x D [] p s live.1 site
          have wb := CheckpointBlockChosen.located_charge (reruns valid n) (CheckpointBlockChosen.runs_nonneg valid n) x D [] p s live.1 site
          dsimp only
          rw [attempt_miss ⟨p.val,live.1⟩ live.2.1 live.2.2 _ good n,attempt_cost ⟨p.val,live.1⟩ live.2.1 live.2.2 _ good n]
          simpa only [atQuery,dite_eq_left live.2.1,dite_eq_left live.2.2,miss,reruns,valid] using And.intro mb wb
        next => exact ⟨mz,wz⟩
      next => exact ⟨mz,wz⟩

theorem ideal_retry (S n : ℕ) (budget : MixedBound A S) (room : S < Q^5) :
    (𝔼 p : Equiv.Perm Block, (selectedStats k A p n).1) ≤ S * loss S n ∧
    (𝔼 p : Equiv.Perm Block, (selectedStats k A p n).2) ≤ S := by
  let valid : Accept (Option Row) := fun x next h q => (read k x next h q).isSome
  have mass := visit_retry valid P S n (mixed_bound k.app seed A S budget) room
  have law (f : (ℝ × ℝ) → ℝ) := Fintype.expect_equiv CheckpointBlockChosen.emptyCompletion.symm
    (fun p => f (selectedStats k A p n)) (fun p => f (selectedStats k A p.val n)) (fun _ => rfl)
  rw [law Prod.fst,law Prod.snd]
  exact ⟨(expect_le_expect fun p _ => (charges_selected k A p n).1).trans mass.1,
    (expect_le_expect fun p _ => (charges_selected k A p n).2).trans mass.2⟩

open CheckpointFailedPrediction CheckpointHistoryReplay HistoryChainSoundness
variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
local notation "F" => CheckpointFailedPrediction.producer k B limits caps tries bits

theorem staged (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned).steps ≤ 64)
    (S : ℕ) (budget : MixedBound B S) :
    let N := S + ∑ j ∈ Finset.range 64, tries j * caps j
    N < Q^5 → repeated k B limits caps tries bits → CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k F) pinned →
    ∃ (r : Row) (s : Site Block (Option Row)),
      let x := finalInput k.app seed r.1 pinned
      (raw k F).run pinned = some r ∧ (checkpoint k F).run (answer pinned) = some (r,x,.found s) ∧
      (locate x (forward (simulateQ (lower k.app seed) F)) []).run (answer pinned) = .found s ∧
      RoK.Agrees pinned s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5 ∧
      RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before ∧ compatible k x s.before pinned r ∧
      read k x s.next s.before pinned = some r ∧
      (resume k x s).QueryBound (N + rowCost k.app seed) := by
  intro N room hit clean
  have seen := ((split_repeated k B limits caps tries bits).mp hit).resolve_right (fun v => escapes k F pinned v clean)
  obtain ⟨r,s,returned,found,report,old,fresh,_,_⟩ := recovered k F pinned seen
  obtain ⟨small,good⟩ := checked_return k B limits caps tries bits inv depth r returned
  have bound : MixedBound F N := (mapBudget ..).2 (CheckpointSavedOpening.calls k limits caps tries _ bits S
    (CheckpointClearFileProducer.budget k B S budget))
  have size := CheckpointBlockChosen.found_length _ _ [] pinned s N (mixed_bound k.app seed F N bound) found
  have valid := original k F pinned r s returned found clean small good
  exact ⟨r,s,returned,report,found,old,fresh,(by simpa only [List.length_nil,zero_add] using size.trans_lt (by simpa using room)),
    unique_prefix k F pinned _ s found clean,(Option.filter_eq_some_iff.mp valid).2 |> of_decide_eq_true,valid,
    resume_cost k F pinned _ s found N bound⟩

end ProtogaLattice.Exec.IVC.CheckpointRepeatedFork
