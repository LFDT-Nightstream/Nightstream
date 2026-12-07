import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Experiment

/-! # Searching for a second checked submission at the original gamma address -/

namespace ProtogaLattice.Exec.IVC.CheckpointGammaFork

open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile HistoryByteSubmission
  HistoryJointOracle HistoryAddressResume CheckpointSupport CheckpointTableRetry CheckpointGamma OracleComp
open Finset Fintype
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (base : Oracle) (A : Submitter a seed)
abbrev Table := ↥(keys a seed) → E
abbrev Key := ↥(keys a seed)

noncomputable def checkAt (H : Oracle) := evalWithAnswerFn (answer H) (checked a seed A)

noncomputable def outcome (t : Table a seed) (k : Key a seed) (y : E) :=
  checkAt a seed A (CheckpointEntryRetry.replaceEntry k.val (oracle _ base (entry a seed) t) (entry a seed k) y)

noncomputable abbrev accepts (t : Table a seed) (k : Key a seed) (y : E) :=
  CheckpointEntryRetry.selected a seed A 2 k.val (oracle _ base (entry a seed) t) (entry a seed k) y

theorem accepts_iff (t : Table a seed) (k : Key a seed) (y : E) :
    accepts a seed base A t k y = true ↔ ∃ row, outcome a seed base A t k y = some row ∧
      HistoryReplayGammaLimit.address a seed row.1 = k.val := by
  simp only [accepts,CheckpointEntryRetry.selected,outcome,checkAt,beq_iff_eq]
  cases evalWithAnswerFn _ (checked a seed A) <;> simp [CheckpointGamma.stage]

noncomputable def original (t : Table a seed) := checkAt a seed A (oracle _ base (entry a seed) t)

theorem stored_hit (t : Table a seed) (k : Key a seed) :
    accepts a seed base A t k (t k) = true ↔ ∃ row, original a seed base A t = some row ∧
      HistoryReplayGammaLimit.address a seed row.1 = k.val := by
  simp only [accepts_iff,outcome,stored,original]

noncomputable def search (t : Table a seed) (k : Key a seed) :
    (n : ℕ) → Retry.Tape E n → Option (E × Submission a seed) × ℕ
  | 0,_ => (none,0)
  | n+1,(y,ys) =>
    let resume := fun _ : Unit => let (out,cost) := search t k n ys; (out,cost+1)
    match outcome a seed base A t k y with
    | none => resume ()
    | some row => if HistoryReplayGammaLimit.address a seed row.1 = k.val then (some (y,row),1) else resume ()

theorem search_eq (t : Table a seed) (k : Key a seed) (n : ℕ) (ys : Retry.Tape E n) :
    let result := search a seed base A t k n ys
    (result.1.map Prod.fst,result.2) = Retry.search (accepts a seed base A t k) n ys := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rcases ys with ⟨y,ys⟩
    have eq := accepts_iff a seed base A t k y
    cases found : outcome a seed base A t k y with
    | none =>
      have miss : accepts a seed base A t k y = false := Bool.eq_false_iff.mpr (by simp [eq,found])
      simp [search,found,Retry.search,miss,← ih ys]
    | some row =>
      by_cases same : HistoryReplayGammaLimit.address a seed row.1 = k.val
      · have hit := eq.2 ⟨row,found,same⟩
        simp [search,found,same,Retry.search,hit]
      · have miss : accepts a seed base A t k y = false := Bool.eq_false_iff.mpr (by simp [eq,found,same])
        simp [search,found,same,Retry.search,miss,← ih ys]

noncomputable def branch (t : Table a seed) (n : ℕ) (ys : Retry.Tape E n) :
    Option (Submission a seed × E × Submission a seed) × ℕ :=
  match original a seed base A t with
  | none => (none,0)
  | some first =>
    if mem : HistoryReplayGammaLimit.address a seed first.1 ∈ keys a seed then
      let k : Key a seed := ⟨_,mem⟩
      let (res,cost) := search a seed base A t k n ys
      (res.bind (fun p => if p.1 = t k then none else some (first,p)),cost)
    else (none,0)

theorem counted (t : Table a seed) (n : ℕ) :
    (𝔼 ys : Retry.Tape E n, if (original a seed base A t).isSome && (branch a seed base A t n ys).1.isNone
       then (1:ℝ) else 0) = ∑ k, failure _ base (entry a seed) a seed A 2 (fun _ z => z) n t k (t k) ∧
    (𝔼 ys : Retry.Tape E n, ((branch a seed base A t n ys).2 : ℝ)) =
      ∑ k, runs _ base (entry a seed) a seed A 2 n t k (t k) := by
  cases ok : original a seed base A t with
  | none =>
    have no (k : Key a seed) : accepts a seed base A t k (t k) = false := by
      simp [Bool.eq_false_iff,stored_hit,ok]
    unfold accepts at no
    constructor <;> simp [branch,ok,CheckpointTableRetry.failure,runs,no]
  | some first =>
    let k : Key a seed := ⟨_,covered a seed _ A first ok⟩
    have iff (j : Key a seed) : accepts a seed base A t j (t j) = true ↔ k = j := by
      rw [stored_hit,ok]
      simp [k,Subtype.ext_iff]
    have hits := (iff k).2 rfl
    have others (j : Key a seed) (diff : j ≠ k) : accepts a seed base A t j (t j) = false :=
      Bool.eq_false_iff.mpr (fun h => diff ((iff j).1 h).symm)
    unfold accepts at hits others
    have mem := covered a seed _ A first ok
    constructor
    · rw [Finset.sum_eq_single k (fun j _ ne => by simp only [CheckpointTableRetry.failure,others j ne,Bool.false_eq_true,ite_false])
        (by simp)]
      simp only [CheckpointTableRetry.failure,hits,ite_true]
      apply expect_congr rfl
      intro ys _
      simp only [branch,ok,dite_eq_left mem,Option.isSome_some,Bool.true_and]
      rw [← search_eq a seed base A t k n ys]
      cases res : (search a seed base A t k n ys).1 with
      | none => rfl
      | some p =>
        by_cases eq : p.1 = t k <;> simp [eq,Retry.miss,k]
    · rw [Finset.sum_eq_single k (fun j _ ne => by simp only [runs,others j ne,Bool.false_eq_true,ite_false])
        (by simp)]
      simp only [runs,hits,ite_true]
      apply expect_congr rfl
      intro ys _
      simp only [branch,ok,dite_eq_left mem]
      exact congrArg (fun p : Option E × ℕ => (p.2 : ℝ)) (search_eq a seed base A t k n ys)

theorem search_sound (t : Table a seed) (k : Key a seed) (n : ℕ) (ys : Retry.Tape E n)
    (p : E × Submission a seed) (found : (search a seed base A t k n ys).1 = some p) :
    outcome a seed base A t k p.1 = some p.2 ∧ HistoryReplayGammaLimit.address a seed p.2.1 = k.val := by
  induction n with
  | zero => contradiction
  | succ n ih =>
    rcases ys with ⟨y,ys⟩
    cases hit : outcome a seed base A t k y with
    | none => exact ih ys (by simpa [search,hit] using found)
    | some row =>
      by_cases same : HistoryReplayGammaLimit.address a seed row.1 = k.val
      · have eq : (y,row) = p := by simpa [search,hit,same] using found
        subst p
        exact ⟨hit,same⟩
      · exact ih ys (by simpa [search,hit,same] using found)

noncomputable def challenge (H : Oracle) (row : Submission a seed) :=
  (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed row.1) row.1.proof).γ

theorem replaced (H : Oracle) (k : Key a seed) (z : E) (row : Submission a seed)
    (atKey : HistoryReplayGammaLimit.address a seed row.1 = k.val) :
    challenge a seed (CheckpointEntryRetry.replaceEntry k.val H (entry a seed k) z) row = z := by
  change sampleE Params.v1Modulus 2 (CheckpointEntryRetry.replaceEntry k.val H (entry a seed k) z
    (HistoryReplayGammaLimit.address a seed row.1) 16) = z
  simp only [atKey,CheckpointEntryRetry.replaceEntry,ite_true,entry]
  rw [List.take_of_length_le (show (encodeFq2 z).length ≤ 16 by rw [length_encodeFq2])]
  exact HistoryPathFeed.field_one _

theorem sound (t : Table a seed) (n : ℕ) (ys : Retry.Tape E n) (first second : Submission a seed) (y : E)
    (found : (branch a seed base A t n ys).1 = some (first,y,second)) :
    let H := oracle _ base (entry a seed) t
    let addr := HistoryReplayGammaLimit.address a seed first.1
    ∃ k : Key a seed, k.val = addr ∧
      let G := CheckpointEntryRetry.replaceEntry addr H (entry a seed k) y
      checkAt a seed A H = some first ∧ checkAt a seed A G = some second ∧
      HistoryReplayGammaLimit.address a seed second.1 = addr ∧
      challenge a seed G second = y ∧ challenge a seed H first ≠ y := by
  intro H addr
  cases ok : original a seed base A t with
  | none => simp [branch,ok] at found
  | some row =>
    have mem := covered a seed _ A row ok
    let k : Key a seed := ⟨_,mem⟩
    simp only [branch,ok,dite_eq_left mem] at found
    cases res : (search a seed base A t k n ys).1 with
    | none =>
      rw [show (search a seed base A t ⟨_,mem⟩ n ys).1 = none from res] at found
      contradiction
    | some p =>
      have pair := search_sound a seed base A t k n ys p res
      rw [show (search a seed base A t ⟨_,mem⟩ n ys).1 = some p from res] at found
      simp only [Option.bind_some] at found
      split at found
      · contradiction
      · rename_i diff
        have eq := Option.some.inj found
        rcases p with ⟨z,out⟩
        simp only [Prod.mk.injEq] at eq
        obtain ⟨rfl,rfl,rfl⟩ := eq
        refine ⟨k,rfl,ok,pair.1,pair.2,replaced a seed H k _ _ pair.2,?_⟩
        exact (decoded a seed base t _ mem).trans_ne (Ne.symm diff)

theorem same_inputs (f g : File a seed) (same : HistoryReplayGammaLimit.address a seed f =
    HistoryReplayGammaLimit.address a seed g) (left : f.folds < 64) (right : g.folds < 64) :
    f.folds = g.folds ∧ f.fresh = g.fresh ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running := by
  simp only [HistoryReplayGammaLimit.address,LaneGammaFork.before,Transcript.squeeze,List.append_left_inj] at same
  let g' : File a seed := {g with proof := f.proof}
  apply HistoryCheckpointBytes.same_inputs a seed f (g := g') _ left right
  change LaneFinalFork.before (a.lane seed).xof (fileStatement a seed f) f.proof ++ [LaneFinalFork.request] =
    LaneFinalFork.before (a.lane seed).xof (fileStatement a seed g) f.proof ++ [LaneFinalFork.request]
  dsimp only [LaneFinalFork.before,laneRoundsT]
  rw [same]

theorem compatible (t : Table a seed) (n : ℕ) (ys : Retry.Tape E n) (first second : Submission a seed) (y : E)
    (found : (branch a seed base A t n ys).1 = some (first,y,second)) :
    first.1.folds = second.1.folds ∧ first.1.fresh = second.1.fresh ∧
      (first.1.running = second.1.running ∨
        (first.1.running ≠ second.1.running ∧ (a.lane seed).xof.digest first.1.running =
          (a.lane seed).xof.digest second.1.running)) := by
  obtain ⟨_,_,left,right,same,_⟩ := sound a seed base A t n ys first second y found
  have cap (H : Oracle) (s : Submission a seed) (ok : checkAt a seed A H = some s) : s.1.folds < 64 := by
    obtain ⟨out,verify,_⟩ := ((returned a seed H A s).mp ok).2
    exact ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ out).mp verify).1
  obtain ⟨index,fresh,digest⟩ := same_inputs a seed _ _ same.symm (cap _ _ left) (cap _ _ right)
  refine ⟨index,fresh,?_⟩
  by_cases eq : first.1.running = second.1.running
  · exact Or.inl eq
  · exact Or.inr ⟨eq,digest⟩

theorem bound (n : ℕ) :
    let R := (𝔼 t, ((atDepth (stageDepth a seed 2) (reads (oracle _ base (entry a seed) t) A)).length : ℝ))+1
    (𝔼 t, 𝔼 ys : Retry.Tape E n, if (original a seed base A t).isSome && (branch a seed base A t n ys).1.isNone
      then (1:ℝ) else 0) ≤ R*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ∧
    (𝔼 t, 𝔼 ys : Retry.Tape E n, ((branch a seed base A t n ys).2 : ℝ)) ≤ R := by
  intro R
  have h := CheckpointGamma.retry a seed base A n
  constructor
  · exact le_trans (expect_le_expect fun t _ => (counted a seed base A t n).1.le) h.1
  · exact le_trans (expect_le_expect fun t _ => (counted a seed base A t n).2.le) h.2

theorem success (n : ℕ) :
    let R := (𝔼 t, ((atDepth (stageDepth a seed 2) (reads (oracle _ base (entry a seed) t) A)).length : ℝ))+1
    (𝔼 t, if (original a seed base A t).isSome then (1:ℝ) else 0) -
      R*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ≤
      𝔼 t, 𝔼 ys : Retry.Tape E n, if (branch a seed base A t n ys).1.isSome then (1:ℝ) else 0 := by
  intro R
  have law (t : Table a seed) (ys : Retry.Tape E n) :
      (if (original a seed base A t).isSome then (1:ℝ) else 0) ≤
        (if (original a seed base A t).isSome && (branch a seed base A t n ys).1.isNone then 1 else 0) +
        (if (branch a seed base A t n ys).1.isSome then 1 else 0) := by
    cases original a seed base A t <;> cases (branch a seed base A t n ys).1 <;> norm_num
  have sum := expect_le_expect (s := univ) fun t _ =>
    expect_le_expect (s := univ) fun ys _ => law t ys
  simp only [Fintype.expect_const,expect_add_distrib] at sum
  linarith only [sum,(bound a seed base A n).1]

end ProtogaLattice.Exec.IVC.CheckpointGammaFork
