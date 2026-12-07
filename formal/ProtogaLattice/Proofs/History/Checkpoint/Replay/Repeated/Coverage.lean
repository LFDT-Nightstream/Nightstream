import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Scan
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Certificate

/-! # Checked raw replay coverage for a fixed predecessor candidate -/

namespace ProtogaLattice.Exec.IVC.CheckpointRepeatedCoverage
open Math Relations Protocols Protocols.IVC CheckpointBlockExposure CheckpointBlockChosen AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision LaneCost
  CheckpointRepeatedOpening CheckpointPairCertificate CheckpointPairProgram CheckpointPermutation
  CheckpointNestedBlock CheckpointKernelCheck CheckpointBlockVisit CheckpointInitialWalk
  CheckpointInitialResample OracleSpec OracleComp
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Q" => Params.v1Modulus
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
variable (f : File k.app (List.ofFn k.seed)) (l v : Leaf) (slack n cap : ℕ) (bits : Retry.Tape (Coin slack) n)
local notation "probe" => attemptPair k.app seed A slack n cap bits

noncomputable def covered (q : World) : Bool :=
  ((probe).run q).any fun (pair : Reading k.app seed) =>
    decide (CheckpointPairCertificate.Matches k.app seed f pair.original.1 ∧ CheckpointPairCertificate.Matches k.app seed f pair.alternate.1 ∧
      passes k f (CheckpointPredecessor.candidate (first k.app seed pair) (second k.app seed pair)) q = 1)

noncomputable def evidence (out : Option (Reading k.app seed)) :=
  out.bind fun pair =>
    [difference l v (first k.app seed pair),difference l v (second k.app seed pair)].find? (kernel k.app seed)

noncomputable def bindingReport := evidence k l v <$> probe

theorem report_cost : (bindingReport k A l v slack n cap bits).QueryBound cap :=
  (CheckpointPairFuel.cutoff_bound cap _).map

theorem evidence_wins (out : Option (Reading k.app seed)) (d : CheckpointKernelRetry.Vector)
    (got : evidence k l v out = some d) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec d)) := by
  obtain ⟨u,_,hit⟩ := Option.bind_eq_some_iff.mp got
  exact ⟨d,vectorRoundtrip (by decide) d,Eq.mp (v1Break_eq k.app seed d)
    ((kernel_iff k.app seed d).mp (List.find?_some hit))⟩

theorem report_wins (q : World) (d : CheckpointKernelRetry.Vector)
    (got : (bindingReport k A l v slack n cap bits).run q = some d) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec d)) :=
  evidence_wins k l v _ d ((RoK.OracleComp.run_map ..).symm.trans got)

private theorem neither_found {α β : Type} (test : α → Bool) (a b : β → α) (u : β)
    (miss : (some u).bind (fun v => [a v,b v].find? test) = none) : test (a u) ≠ true ∧ test (b u) ≠ true := by
  have no := List.find?_eq_none.mp (show [a u,b u].find? test = none from miss)
  exact ⟨no _ (List.mem_cons_self ..),no _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))⟩

private theorem missing_evidence (u : Reading k.app seed) (miss : evidence k l v (some u) = none) :
    (kernel k.app seed (difference l v (first k.app seed u)) ≠ true) ∧
      (kernel k.app seed (difference l v (second k.app seed u)) ≠ true) :=
  neither_found (kernel k.app seed) (fun t => difference l v (first k.app seed t))
    (fun t => difference l v (second k.app seed t)) u miss

theorem on_original (q : World) (bl : Bounded k.app seed f l) (bv : Bounded k.app seed f v) (ne : l.1 ≠ v.1)
    (ok : covered k A f slack n cap bits q = true)
    (miss : (bindingReport k A l v slack n cap bits).run q = none) :
    passes k f (CheckpointPredecessor.candidate l v) q = 1 := by
  unfold covered at ok
  cases got : (probe).run q with
  | none => simp [got] at ok
  | some u =>
    simp only [got,Option.any_some,decide_eq_true_eq] at ok
    obtain ⟨bx,by',different,_⟩ := support k.app seed q A slack n bits u (uncapped k.app seed A slack n cap q bits u got)
    have compare := CheckpointPairComparison.bounded_pairs k.app seed f l v _ _ bl bv
      (transport k.app seed ok.1 bx) (transport k.app seed ok.2.1 by') ne different
    have empty := missing_evidence k l v u ((congrArg (evidence k l v) got).symm.trans
      ((RoK.OracleComp.run_map ..).symm.trans miss))
    rcases compare with same | left | right
    · exact same ▸ ok.2.2
    · exact False.elim (empty.1 left)
    · exact False.elim (empty.2 right)

private theorem average_miss {T D : Type} [Fintype T] (report : T → Option D) (cover : T → Bool)
    (score : T → ℝ) (nonneg : ∀ t, 0 ≤ score t)
    (pass : ∀ t, cover t = true → report t = none → score t = 1) (ε : ℝ) (bound : (𝔼 t, score t) ≤ ε) :
    (𝔼 t, if (report t).isNone then (1:ℝ) else 0) ≤ (𝔼 t, if cover t then (0:ℝ) else 1) + ε := by
  have per (t : T) : (if (report t).isNone then (1:ℝ) else 0) ≤ (if cover t then 0 else 1) + score t := by
    cases got : report t with
    | none =>
      cases ok : cover t with
      | false => simpa using nonneg t
      | true => simp [pass t ok got]
    | some d =>
      cases cover t <;> simp <;> linarith [nonneg t]
  calc
    _ ≤ (𝔼 t, ((if cover t then (0:ℝ) else 1) + score t)) := Finset.expect_le_expect (fun t _ => per t)
    _ ≤ _ := by rw [Finset.expect_add_distrib]; exact add_le_add (le_refl _) bound

theorem missing_mass {T : Type} [Fintype T] (world : T → World)
    (bl : Bounded k.app seed f l) (bv : Bounded k.app seed f v) (ne : l.1 ≠ v.1) (ε : ℝ)
    (test : (𝔼 t, passes k f (CheckpointPredecessor.candidate l v) (world t)) ≤ ε) :
    (𝔼 t, if ((bindingReport k A l v slack n cap bits).run (world t)).isNone then (1:ℝ) else 0) ≤
      (𝔼 t, if covered k A f slack n cap bits (world t) then (0:ℝ) else 1) + ε := by
  apply average_miss _ _ _ _ _ ε test
  · intro t
    dsimp only [passes]
    split <;> norm_num
  · exact fun t => on_original k A f l v slack n cap bits (world t) bl bv ne

local notation "scan" => CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)

noncomputable def scanReport := evidence k l v <$> scan

theorem scan_cost : (scanReport k A l v slack n cap bits).QueryBound cap :=
  (CheckpointPairFuel.cutoff_bound cap _).map

theorem scan_wins (q : World) (d : CheckpointKernelRetry.Vector)
    (got : (scanReport k A l v slack n cap bits).run q = some d) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec d)) :=
  evidence_wins k l v _ d ((RoK.OracleComp.run_map ..).symm.trans got)

noncomputable def scanCovered (q : World) : Bool :=
  ((scan).run q).any fun (u : Reading k.app seed) =>
    let a := first k.app seed u
    let b := second k.app seed u
    decide (Bounded k.app seed f a ∧ Bounded k.app seed f b ∧ a.1 ≠ b.1 ∧
      passes k f (CheckpointPredecessor.candidate a b) q = 1)

theorem scan_missing_mass {T : Type} [Fintype T] (world : T → World)
    (bl : Bounded k.app seed f l) (bv : Bounded k.app seed f v) (ne : l.1 ≠ v.1) (ε : ℝ)
    (test : (𝔼 t, passes k f (CheckpointPredecessor.candidate l v) (world t)) ≤ ε) :
    (𝔼 t, if ((scanReport k A l v slack n cap bits).run (world t)).isNone then (1:ℝ) else 0) ≤
      (𝔼 t, if scanCovered k A f slack n cap bits (world t) then (0:ℝ) else 1) + ε := by
  apply average_miss _ _ _ _ _ ε test
  · intro t
    dsimp only [passes]
    split <;> norm_num
  · intro t covered no
    unfold scanCovered at covered
    cases got : (scan).run (world t) with
    | none => simp [got] at covered
    | some u =>
      simp only [got,Option.any_some,decide_eq_true_eq] at covered
      obtain ⟨bx,by',different,pass⟩ := covered
      have empty := missing_evidence k l v u ((congrArg (evidence k l v) got).symm.trans
        ((RoK.OracleComp.run_map ..).symm.trans no))
      rcases CheckpointPairComparison.bounded_pairs k.app seed f l v _ _ bl bv bx by' ne different with same | h | h
      · exact same ▸ pass
      · exact False.elim (empty.1 h)
      · exact False.elim (empty.2 h)

open CheckpointSavedPair CheckpointBlockFamily CheckpointBlockExposure CheckpointBlockVisits
  CheckpointHistoryReplay HistoryChainSoundness CheckpointFinalBlock CheckpointRepeatedFork
  RoK.SelectedCheckpoint RoK.PermQuery

variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (tape : CheckpointCheckedSeeded.Coins limits tries)
local notation "pinned" => CheckpointDeployedWorld.world
local notation "F" => CheckpointFailedPrediction.producer k B limits caps tries tape
local notation "Row" => Submission k.app seed

open CheckpointEmbeddedSite CheckpointSavedLine CheckpointPrefixProjection

open CheckpointRepeatedAddress CheckpointBlockWork CheckpointVerifierBudget in
theorem located_scan (p : World) (r : Row) (x : Block) (s : Site Block (Option Row))
    (selected : (checkpoint k A).run (answer p) = some (r,x,.found s))
    (found : (locate x (forward (simulateQ (lower k.app seed) A)) []).run (answer p) = .found s)
    (start : compatible k x s.before p r) (matched : Matches k.app seed f r.1)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before)
    (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
    (S : ℕ) (budget : MixedBound A S) (q : World) (u : Row) :
    let out := CheckpointNestedBlock.trial ⟨p,old⟩ fresh room (CheckpointRepeatedFork.read k x s.next s.before) slack n bits
    out.1 = some (q,u) → S + rowCost k.app seed + S + 1 + out.2 * (S + rowCost k.app seed) ≤ cap →
    digestCollision k r u ∨
      (scanCovered k A f slack n cap bits p = true ↔
        passes k f (CheckpointPredecessor.candidate (openingAt k x p r) (openingAt k x q u)) p = 1) := by
  intro out hit fits
  have value := CheckpointRepeatedScan.located_run k A p r x s selected found old fresh room S budget slack n bits
  have cut := CheckpointPairFuel.cutoff_value p cap _ (value.2.trans fits)
  obtain ⟨_,other,_,_,ne⟩ := alternative k A p x s found old fresh room n (trialTape ⟨p,old⟩ room slack n bits) q u hit
  rcases distinct_openings k p q x s.before r u start other unique ne with coll | ⟨_,_,bv,_⟩
  · exact Or.inl coll
  right
  let b : Reading k.app seed := ⟨r,x,p x,finalWords (q x),u⟩
  have got : (scan).run p = some b := by
    rw [cut,value.1]
    change out.1.map _ = _
    rw [hit]
    rfl
  have bl := transport k.app seed matched start.2.2.1.2
  have br := transport k.app seed matched bv
  have different : (openingAt k x p r).1 ≠ (openingAt k x q u).1 := fun eq => ne (RqC.toRq_injective eq.symm)
  simp only [scanCovered,got,Option.any_some,decide_eq_true_eq]
  change (_ ∧ _ ∧ _ ∧ _) ↔ _
  exact ⟨fun h => h.2.2.2,fun pass => ⟨bl,br,different,pass⟩⟩

theorem original_probe_empty (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned).steps ≤ 64)
    (failure : CheckpointFailedPrediction.originalFailure k B limits caps tries tape) :
    (attemptPair k.app seed F slack n cap bits).run pinned = none := by
  obtain ⟨x,y,hit,gate⟩ := failure
  obtain ⟨f,W,w,src,saved,checked⟩ := CheckpointFailedPrediction.reached_checked k B limits caps tries tape x y inv depth hit
  have ended := (CheckpointSavedOpening.captured_at k limits caps tries B inv tape x y hit).1
  change (CheckpointFailedPrediction.frame k B limits caps tries tape).1.2 = _ at ended
  have bad : CheckpointFailedPrediction.failed k x y (f,W,w) := by
    by_contra no
    simp only [CheckpointFailedPrediction.report,ended,saved,ite_eq_right no,Option.isSome_none,Bool.false_eq_true] at gate
  obtain ⟨sent,small,_⟩ := checked bad
  cases got : (attemptPair k.app seed F slack n cap bits).run pinned with
  | none => rfl
  | some u =>
    exfalso
    have rawOut := (support k.app seed pinned F slack n bits u (uncapped k.app seed F slack n cap pinned bits u got)).2.2.2.1
    have verified := CheckpointFixedRow.verified_output k.app seed pinned F u.original rawOut
    have returned := (verified_row k.app seed pinned F u.original).mp verified
    have same := Option.some.inj (returned.1.symm.trans ((raw_value k F pinned).symm.trans sent))
    have pass := CheckpointBlockLeaf.verified_check k.app seed pinned F u.original verified
    rw [same] at pass
    let i := ((k.app.relation seed).read w).1
    let file := embeddedFile k i
    let addr := finalInput k.app seed file pinned
    let h := (absorbProgram (tag k.app seed) (beforeF k.app seed file) (RqC.encodeVec i.proof.F)).trace pinned
    have key := bad.1.1
    rw [src.2.2.2.2.2.2.2.2.1] at key
    have site : atSite k h addr i pinned := ⟨key.symm.trans src.2.2.1,small,rfl,fun _ mem => mem⟩
    have statement : CheckpointPrefixRow.transcript k i = fileStatement k.app seed file := by
      simp only [CheckpointPrefixRow.transcript,fileStatement,file,embeddedFile,site.1]
    have alpha : CheckpointFinalEntry.decode (alphaWords (pinned addr)) = (challenges k i pinned).αF := by
      unfold challenges
      rw [statement]
      exact (file_challenges pinned k.app seed file).1.symm
    exact fixed_witness_rejected k f W w src.2.2.2.2.2.2.2.1 h ⟨pinned,fun _ mem =>
      (RoK.OracleComp.eq_of_mem_trace mem).symm⟩ site bad.2.1 bad.2.2.1 bad.2.2.2.1 bad.2.2.2.2 alpha pass

theorem reached_replay (r : Row) (returned : (raw k F).run pinned = some r)
    (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned).steps ≤ 64)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k F) pinned)
    (s : Site Block (Option Row)) :
    let x := finalInput k.app seed r.1 pinned
    (locate x (forward (simulateQ (lower k.app seed) F)) []).run (answer pinned) = .found s →
    compatible k x s.before pinned r → RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before →
    ∀ (old : RoK.Agrees pinned s.before) (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
      (n₀ : ℕ) (xs : Retry.Tape (UnusedWords (key x s.before ⟨pinned,old⟩) s.before) n₀)
      (q : Equiv.Perm Block) (u : Row),
      CheckpointBlockChosen.attempt ⟨pinned,old⟩ fresh room (CheckpointRepeatedFork.read k x s.next s.before) n₀ xs = some (q,u) →
      let l := openingAt k x pinned r
      let v := openingAt k x q u
      let a := CheckpointInitialBlock.rawInput k.app seed r.1 pinned
      CheckpointRepeatedOpening.digestCollision k r u ∨ r.1.Extracted (k.app.relation seed) (asOpening (CheckpointPredecessor.candidate l v)) ∨
        ∃ early : Site Block (Option Row),
          (inspect a (forward (CheckpointEmbeddedSite.guarded k F)) []).run (answer pinned) = .found early ∧
          ∃ prior : RoK.Agrees pinned early.before, ∀ (ok : FreshProfile early.before a (profile pinned a)) (padding : ℕ),
            let world := fun coin : CheckpointWalkTrial.Coin padding => (withRates ok ⟨pinned,prior,rfl⟩ (CheckpointInitialResample.sample padding coin)).val
            (𝔼 coin, if ((scanReport k F l v slack n cap bits).run (world coin)).isNone then (1:ℝ) else 0) ≤
              (𝔼 coin, if scanCovered k F r.1 slack n cap bits (world coin) then (0:ℝ) else 1) + (27/(Q:ℝ)^2 + 1/2^padding) := by
  intro x found first unique old fresh room n₀ xs q u hit l v a
  rcases original_test k B limits caps tries tape r returned inv depth s found first unique old fresh room n₀ xs q u hit with collision | accepted | sparse
  · exact Or.inl collision
  · exact Or.inr (Or.inl accepted)
  obtain ⟨_,second,_,_,diff⟩ := alternative k F pinned x s found old fresh room n₀ xs q u hit
  rcases distinct_openings k pinned q x s.before r u first second unique diff with collision | ⟨_,_,bounded,_⟩
  · exact Or.inl collision
  obtain ⟨early,site,prior,test⟩ := resample_original k F pinned r (CheckpointPredecessor.candidate l v) returned clean sparse
  refine Or.inr (Or.inr ⟨early,site,prior,fun ok padding => ?_⟩)
  exact scan_missing_mass k F r.1 l v slack n cap bits _ first.2.2.1.2 bounded
    (fun same => diff (RqC.toRq_injective same.symm)) _ (test ok padding)

end ProtogaLattice.Exec.IVC.CheckpointRepeatedCoverage
