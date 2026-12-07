import ProtogaLattice.Proofs.History.Checkpoint.Recovery.KernelRetry
import ProtogaLattice.Proofs.History.Extraction.Stages.Coverage

/-! # Predecessor recovery from a logged final pair and fresh raw-path replays -/

namespace ProtogaLattice.Exec.IVC.CheckpointPredecessor

open AdaptiveFoldGame HistoryFoldCollision HistoryFoldFork HistoryAdaptiveFork.ChosenFile HistoryByteSubmission
  HistoryAddressResume HistoryJointOracle InteractiveGame CheckpointSupport OracleComp OracleSpec Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus
attribute [local irreducible] paths Params.nega64ChallengeSet
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Protocols.IVC.FoldClaim.Extracted thirdAnswer Retry.draw HistoryRawRetry.plan
set_option maxRecDepth 4000

variable (a : Application) (seed : List UInt8) (A : Submitter a seed)
  (b : HistoryRawPath.Blocks) (f : File a seed)

noncomputable def pathAccepts (slack : ℕ) := fun coin =>
  (CheckpointPathProbe.probe a seed A b f (Retry.draw slack coin)).isSome

theorem replay_bound (cap : f.folds < 64) (slack m : ℕ) :
    let ρ := Retry.rejects (pathAccepts a seed A b f slack)
    let σ := Retry.rejects (HistoryRawRetry.replayMatches a seed f b A ∘ Retry.draw slack)
    ρ ≤ σ ∧ ρ^m ≤ σ^m ∧ Retry.calls ρ m ≤ Retry.calls σ m := by
  intro ρ σ
  have h : ρ ≤ σ := by
    apply expect_le_expect
    intro coin _
    cases hit : HistoryRawRetry.replayMatches a seed f b A (Retry.draw slack coin) with
    | true => simp [pathAccepts,Function.comp_apply,hit,CheckpointPathProbe.reselected a seed A b f _ cap hit]
    | false => simp only [Function.comp_apply,hit,Bool.false_eq_true,ite_false]; split <;> norm_num
  have nonneg : 0 ≤ ρ := expect_nonneg fun _ _ => by split <;> norm_num
  exact ⟨h,pow_le_pow_left₀ nonneg h m,calls_mono nonneg h m⟩

noncomputable def leafOf (c : RqC Q 64) (r : Submission a seed) : Leaf :=
  (RqC.toRq c,fun i => RqC.toRq (r.2 i))

open scoped Matrix in
def checkOpening (W w : Fin (2^19) → RqC Q 64) : Bool :=
  let X := a.lane seed
  laneDecide X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma f.folds) f.running W &&
    decide (X.key *ᵥ w = f.fresh.1) && decide (∀ j, RqC.infNorm (w j) ≤ 1) &&
    X.dk.cs.satC (pubZC X.lay X.dk.cs f.fresh.2 w)

theorem checkOpening_iff (W w : Fin (2^19) → RqC Q 64) :
    checkOpening a seed f W w = true ↔ f.Extracted (a.relation seed) (.inl (W,w)) := by
  unfold Protocols.IVC.FoldClaim.Extracted
  change _ ↔ _ = true ∧ _ ∧ _ ∧ _ = true
  simp only [checkOpening,Bool.and_eq_true,decide_eq_true_eq,and_assoc]
  rfl

noncomputable def candidate (l v : Leaf) := interpolate l.1 v.1 l.2 v.2

noncomputable def accepts (l v : Leaf) : Bool :=
  let uv := candidate l v
  checkOpening a seed f (fun i => RqC.ofRq (uv.1 i)) (fun i => RqC.ofRq (uv.2 i))

theorem accepts_iff (l v : Leaf) :
    accepts a seed f l v = true ↔ f.Extracted (a.relation seed) (asOpening (candidate l v)) :=
  checkOpening_iff a seed f (fun i => RqC.ofRq ((candidate l v).1 i)) (fun i => RqC.ofRq ((candidate l v).2 i))

attribute [local irreducible] accepts candidate checkOpening

open Classical in
noncomputable def finish (r s : Submission a seed) (x : CheckpointFinalEntry.Words) (original : List UInt8)
    (slack m : ℕ) (bits : Retry.Tape (Retry.Bits slack) m) : Option (Result a seed) × ℕ :=
  if r.1.running ≠ s.1.running then (some (.inr (r.1,s.1)),0)
  else
    let l := leafOf a seed (sampleChallenge Q 64 original) r
    let v := leafOf a seed (CheckpointFinalEntry.decode x) s
    if accepts a seed r.1 l v then (some (.inl (asOpening (candidate l v))),0)
    else CheckpointKernelRetry.search a seed A b r.1 l v slack m bits

noncomputable def extract (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n) (slack m : ℕ)
    (bits : Retry.Tape (Retry.Bits slack) m) : Program (Option (File a seed × Option (Result a seed)) × ℕ × ℕ) := do
  let (pair,calls) ← CheckpointFinalFork.fork a seed id A n xs
  let some (r,x,s) := pair | return (none,calls,0)
  let addr := HistoryAdaptiveFork.checkpoint a seed r.1
  let original ← liftM (Spec.query (addr,40))
  let result := finish a seed A b r s x original slack m bits
  return (some (r.1,result.1),calls,result.2)

def needsReplay (H : Oracle) (r s : Submission a seed) (x : CheckpointFinalEntry.Words) : Prop :=
  let addr := HistoryAdaptiveFork.checkpoint a seed r.1
  let l := leafOf a seed (sampleChallenge Q 64 (H addr 40)) r
  let v := leafOf a seed (CheckpointFinalEntry.decode x) s
  r.1.running = s.1.running ∧ accepts a seed r.1 l v = false

noncomputable def rejection (H : Oracle) (r s : Submission a seed) (x : CheckpointFinalEntry.Words) (slack : ℕ) :=
  let l := leafOf a seed (sampleChallenge Q 64 (H (HistoryAdaptiveFork.checkpoint a seed r.1) 40)) r
  let v := leafOf a seed (CheckpointFinalEntry.decode x) s
  Retry.rejects (CheckpointKernelRetry.hit a seed A b r.1 l v slack)

theorem recorded (H : Oracle) (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n)
    (r s : Submission a seed) (x : CheckpointFinalEntry.Words) (slack m : ℕ)
    (got : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s)) (bits : Retry.Tape (Retry.Bits slack) m) :
    evalWithAnswerFn (answer H) (extract a seed A b n xs slack m bits) = (some (r.1,(finish a seed A b r s x (H (HistoryAdaptiveFork.checkpoint a seed r.1) 40) slack m bits).1),
      (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).2,
      (finish a seed A b r s x (H (HistoryAdaptiveFork.checkpoint a seed r.1) 40) slack m bits).2) := by
    generalize eq : evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs) = pair at got ⊢
    rcases pair with ⟨p,c⟩
    change p = _ at got
    subst p
    simp only [extract,evalWithAnswerFn_bind,eq]
    rfl

open Classical in
theorem retained (H : Oracle) (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n)
    (r s : Submission a seed) (x : CheckpointFinalEntry.Words) (slack m : ℕ)
    (got : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s)) :
    let ρ := rejection a seed A b H r s x slack
    let out := fun bits => evalWithAnswerFn (answer H) (extract a seed A b n xs slack m bits)
    (𝔼 bits, if (out bits).1.any (fun v => decide (v.1 = r.1 ∧ ValidFor a seed r.1 v.2)) then (0:ℝ) else 1) =
      (if needsReplay a seed H r s x then ρ^m else 0) ∧
    (𝔼 bits, ((out bits).2.2 : ℝ)) = if needsReplay a seed H r s x then Retry.calls ρ m else 0 := by
  intro ρ out
  let addr := HistoryAdaptiveFork.checkpoint a seed r.1
  let G := CheckpointFinalFork.replace H addr x
  obtain ⟨hr,hs,ks,diff⟩ := CheckpointFinalFork.row_evidence a seed id A H n xs r s x got
  simp only [out,recorded a seed A b H n xs r s x slack m got]
  by_cases collision : r.1.running ≠ s.1.running
  · have dig := (HistoryAdaptiveFork.checkpoint_commitments a seed r.1 s.1 ks.symm).1
    simp [finish,collision,ValidFor,dig,needsReplay]
  · let l := leafOf a seed (sampleChallenge Q 64 (H addr 40)) r
    let v := leafOf a seed (CheckpointFinalEntry.decode x) s
    by_cases quick : accepts a seed r.1 l v = true
    · have valid := (accepts_iff a seed r.1 l v).mp quick
      dsimp only [l,v,addr] at quick valid
      have skip : ¬ needsReplay a seed H r s x := fun h => Bool.noConfusion (quick.symm.trans h.2)
      simp only [finish,collision,ite_false,quick,ite_true,Option.any_some,eq_self,decide_eq_true_eq,ValidFor,valid,
        Nat.cast_zero,Fintype.expect_const,skip,eq_self,and_self]
    obtain ⟨valid,cost⟩ := CheckpointKernelRetry.exact_loss a seed A b r.1 l v slack m
    have need : needsReplay a seed H r s x := ⟨not_ne_iff.mp collision,Bool.eq_false_iff.mpr quick⟩
    dsimp only [l,v,addr] at quick
    simp only [finish,collision,quick,need,ite_true,ite_false,Option.any_some,eq_self,true_and,decide_eq_true_eq]
    exact ⟨valid,cost⟩

theorem residual_rate (H : Oracle) (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n)
    (r s : Submission a seed) (x : CheckpointFinalEntry.Words) (slack : ℕ)
    (got : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s))
    (need : needsReplay a seed H r s x) :
    rejection a seed A b H r s x slack ≤ Retry.rejects (pathAccepts a seed A b r.1 slack) +
      (3/5^64 + 236/(Q:ℝ)^2 + 1/2^slack) := by
  let addr := HistoryAdaptiveFork.checkpoint a seed r.1
  let G := CheckpointFinalFork.replace H addr x
  let l := leafOf a seed (sampleChallenge Q 64 (H addr 40)) r
  let v := leafOf a seed (CheckpointFinalEntry.decode x) s
  have collision := not_ne_iff.mpr need.1
  obtain ⟨hr,hs,ks,diff⟩ := CheckpointFinalFork.row_evidence a seed id A H n xs r s x got
  have orig : CheckpointLeaf.read a seed H r = l := by
    simp [l,leafOf,CheckpointLeaf.read,CheckpointFinalEntry.value,addr]
  have alt : CheckpointLeaf.read a seed G s = v := by
    simp only [v,leafOf,CheckpointLeaf.read,CheckpointFinalEntry.value,show HistoryAdaptiveFork.checkpoint a seed s.1 = addr from ks]
    have val : G addr 40 = Duplex.bytesOfElems (List.ofFn x) := by
      simp [G,CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry,CheckpointFinalFork.bytes,Circuit.length_bytesOfElems]
    rw [val,show sampleChallenge Q 64 (Duplex.bytesOfElems (List.ofFn x)) = CheckpointFinalEntry.decode x from sampleChallenge_elems (by decide) x]
  obtain ⟨_,verify,_⟩ := (checked_row a seed H r).1 hr
  have cap := ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mp verify).1
  have b0 := CheckpointLeaf.bounded a seed H r hr
  have b1 := (CheckpointLeaf.shared a seed r.1 G s hs ks.symm).resolve_right (fun c => collision c.1)
  rw [orig] at b0
  rw [alt] at b1
  change (CheckpointLeaf.read a seed H r).1 ≠ (CheckpointLeaf.read a seed G s).1 at diff
  rw [orig,alt] at diff
  have invalid : ¬ r.1.Extracted (a.relation seed) (asOpening (candidate l v)) :=
    fun h => Bool.noConfusion (((accepts_iff a seed r.1 l v).2 h).symm.trans need.2)
  unfold candidate at invalid
  exact CheckpointKernelRetry.rate a seed A b r.1 l v b0 b1 diff cap invalid slack

theorem evidence (H : Oracle) (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n) (slack m : ℕ)
    (bits : Retry.Tape (Retry.Bits slack) m) (f : File a seed) (value : Result a seed)
    (got : (evalWithAnswerFn (answer H) (extract a seed A b n xs slack m bits)).1 = some (f,some value)) :
    (∃ r : Submission a seed, evalWithAnswerFn (answer H) A = some r ∧ r.1 = f ∧
      evalWithAnswerFn (answer H) (check a seed r) = true) ∧ ValidFor a seed f (some value) := by
  cases pair : evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs) with
  | mk p calls =>
    cases p with
    | none => simp only [extract,evalWithAnswerFn_bind,pair,evalWithAnswerFn_pure] at got; cases got
    | some p =>
      obtain ⟨r,x,s⟩ := p
      have hit := congrArg Prod.fst pair
      rw [recorded a seed A b H n xs r s x slack m hit bits] at got
      obtain ⟨rfl,found⟩ := Prod.mk.inj (Option.some.inj got)
      have root := (CheckpointFinalFork.retained a seed id A H n xs r s x hit).1
      have original := (CheckpointReportFork.validation a seed id A H r).1 root
      refine ⟨⟨r,original.1,rfl,original.2⟩,?_⟩
      simp only [finish] at found
      split at found
      · rename_i ne
        cases Option.some.inj found
        have key := (CheckpointFinalFork.row_evidence a seed id A H n xs r s x hit).2.2.1
        exact ⟨rfl,ne,(HistoryAdaptiveFork.checkpoint_commitments a seed r.1 s.1 key.symm).1⟩
      · split at found
        · rename_i ok
          cases Option.some.inj found
          exact (accepts_iff a seed r.1 _ _).1 ok
        · exact CheckpointKernelRetry.valid a seed A b r.1 _ _ slack m bits value found

abbrev Pair := Submission a seed × CheckpointFinalEntry.Words × Submission a seed
abbrev Report := File a seed × Option (Result a seed)

open Classical in
noncomputable def credit (original : Option (Submission a seed)) (result : Option (Report a seed)) : ℝ :=
  if original.any (fun r => result.any fun v => decide (v.1 = r.1 ∧ ValidFor a seed r.1 v.2)) then 1 else 0

open Classical in
noncomputable def pathCharge (H : Oracle) (slack m : ℕ) (pair : Option (Pair a seed)) : ℝ :=
  match pair with
  | none => 0
  | some (r,x,s) =>
    let ρ := rejection a seed A b H r s x slack
    if needsReplay a seed H r s x then ρ^m else 0

open Classical in
theorem per_run (H : Oracle) (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n) (slack m : ℕ) :
    let original := evalWithAnswerFn (answer H) (CheckpointReportFork.validate a seed id A)
    let pair := (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1
    let out := fun bits => evalWithAnswerFn (answer H) (extract a seed A b n xs slack m bits)
    (if pair.isSome then (1:ℝ) else 0) - pathCharge a seed A b H slack m pair =
      𝔼 bits, credit a seed original (out bits).1 := by
  intro original pair out
  cases hit : pair with
  | none =>
    simp only [Option.isSome_none,Bool.false_eq_true,ite_false,pathCharge,sub_zero]
    have miss (bits) : (out bits).1 = none := by
      generalize h : evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs) = q at *
      rcases q with ⟨p,c⟩
      change (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = none at hit
      rw [h] at hit
      change p = none at hit
      subst p
      simp only [out,extract,evalWithAnswerFn_bind,h,evalWithAnswerFn_pure]
    cases original <;> simp [credit,miss]
  | some p =>
    obtain ⟨r,x,s⟩ := p
    have orig : original = some r := (CheckpointFinalFork.retained a seed id A H n xs r s x hit).1
    let good := fun bits => (out bits).1.any (fun v => decide (v.1 = r.1 ∧ ValidFor a seed r.1 v.2))
    have fail := (retained a seed A b H n xs r s x slack m hit).1
    have total : (𝔼 bits, if good bits then (0:ℝ) else 1) + (𝔼 bits, credit a seed original (out bits).1) = 1 := by
      rw [← expect_add_distrib]
      refine Eq.trans ?_ (Fintype.expect_const (ι := Retry.Tape (Retry.Bits slack) m) (1:ℝ))
      apply expect_congr rfl
      intro bits _
      simp only [credit,orig,Option.any_some]
      change (if good bits then 0 else 1) + (if good bits then 1 else 0) = (1:ℝ)
      cases good bits <;> norm_num
    simp only [Option.isSome_some,ite_true,pathCharge]
    linarith only [fail,total]

theorem overall (base : Oracle) (n slack m : ℕ) :
    let H := CheckpointTableRetry.oracle _ base (CheckpointFinalEntry.entry a seed)
    let original := fun t => evalWithAnswerFn (answer (H t)) (CheckpointReportFork.validate a seed id A)
    let pair := fun t xs => (evalWithAnswerFn (answer (H t)) (CheckpointFinalFork.fork a seed id A n xs)).1
    let out := fun t xs bits => evalWithAnswerFn (answer (H t)) (extract a seed A b n xs slack m bits)
    (𝔼 t, if (original t).isSome then (1:ℝ) else 0) -
      CheckpointFinalFork.readBound a seed id A base * CheckpointFinalFork.loss n -
      (𝔼 t, 𝔼 xs, pathCharge a seed A b (H t) slack m (pair t xs)) ≤
      𝔼 t, 𝔼 xs, 𝔼 bits, credit a seed (original t) (out t xs bits).1 := by
  intro H original pair out
  have avg := expect_le_expect (s := univ) fun t _ => expect_le_expect (s := univ) fun xs _ =>
    (per_run a seed A b (H t) n xs slack m).le
  simp only [expect_sub_distrib] at avg
  exact (sub_le_sub_right (CheckpointFinalFork.bounded a seed id A base n).1 _).trans avg

open Classical in
noncomputable def pathWork (H : Oracle) (slack m : ℕ) : Option (Pair a seed) → ℝ
  | none => 0
  | some (r,x,s) =>
    if needsReplay a seed H r s x then Retry.calls (rejection a seed A b H r s x slack) m else 0

attribute [local irreducible] CheckpointFinalEntry.keys CheckpointForkStage.fork finish extract pathWork
theorem work (base : Oracle) (n slack m : ℕ) :
    let H := CheckpointTableRetry.oracle _ base (CheckpointFinalEntry.entry a seed)
    let pair := fun t xs => evalWithAnswerFn (answer (H t)) (CheckpointFinalFork.fork a seed id A n xs)
    let out := fun t xs bits => evalWithAnswerFn (answer (H t)) (extract a seed A b n xs slack m bits)
    (𝔼 t, 𝔼 xs, 𝔼 bits, (((out t xs bits).2.1 : ℝ) + (out t xs bits).2.2)) ≤
      CheckpointFinalFork.readBound a seed id A base +
        𝔼 t, 𝔼 xs, pathWork a seed A b (H t) slack m (pair t xs).1 := by
  intro H pair out
  have each (t) (xs : Retry.Tape CheckpointFinalEntry.Words n) :
      (𝔼 bits, (((out t xs bits).2.1 : ℝ) + (out t xs bits).2.2)) ≤
        ((pair t xs).2 : ℝ) + pathWork a seed A b (H t) slack m (pair t xs).1 := by
    cases h : pair t xs with
    | mk p c =>
      change evalWithAnswerFn (answer (H t)) (CheckpointFinalFork.fork a seed id A n xs) = (p,c) at h
      cases p with
      | none => simp only [out,extract,evalWithAnswerFn_bind,h,evalWithAnswerFn_pure,pathWork,Nat.cast_zero,add_zero,Fintype.expect_const,le_refl]
      | some p =>
        obtain ⟨r,x,s⟩ := p
        have got := congrArg Prod.fst h
        have bound := (retained a seed A b (H t) n xs r s x slack m got).2
        have same (bits) : (out t xs bits).2.1 = c := by
          simp only [out,extract,evalWithAnswerFn_bind,h]
          rfl
        simp only [same,expect_add_distrib,Fintype.expect_const,pathWork]
        exact add_le_add_right bound.le _
  have avg := expect_le_expect (s := univ) fun t _ => expect_le_expect (s := univ) fun xs _ => each t xs
  simp only [expect_add_distrib] at avg ⊢
  exact avg.trans (add_le_add_left (CheckpointFinalFork.bounded a seed id A base n).2 _)

end ProtogaLattice.Exec.IVC.CheckpointPredecessor
