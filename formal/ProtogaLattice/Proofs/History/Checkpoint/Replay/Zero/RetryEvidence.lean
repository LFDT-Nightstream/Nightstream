import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.RetryProfile

/-! # Evidence and pending equations from the finite zero-commitment retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointZeroRetry
open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators
private theorem search_average {α : Type} [Fintype α] [Nonempty α] (test : α → Bool)
    (score : α → ℝ) (pos : ∀ x, 0 ≤ score x) (n : ℕ) :
    (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map score).getD 0) ≤ n * (𝔼 x, score x) := by
  induction n with
  | zero => simp [Retry.search]
  | succ n ih =>
    rw [Retry.mean_step]
    calc
      _ ≤ (𝔼 x : α, (score x + (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map score).getD 0))) := by
        apply expect_le_expect
        intro x _
        cases hx : test x
        · simp [Retry.search,hx,pos]
        · have nn := Finset.expect_nonneg (s := Finset.univ) (fun (t : Retry.Tape α n) _ => show 0 ≤ ((Retry.search test n t).1.map score).getD 0 by
              cases (Retry.search test n t).1 <;> simp [pos])
          simp [Retry.search,hx,nn]
      _ ≤ _ := by rw [expect_add_distrib]; simp only [Fintype.expect_const,Nat.cast_succ,add_mul,one_mul]; linarith

private theorem filtered_le {α β : Type} (out : Option α) (pick : α → Bool) (world : α → β)
    (cost : Option β → ℝ) (score : α → ℝ) (pos : ∀ x, 0 ≤ score x) (zero : cost none = 0)
    (hit : ∀ x, (out.filter pick).map world = some (world x) → cost (some (world x)) ≤ score x) :
    cost ((out.filter pick).map world) ≤ (out.map score).getD 0 := by
  cases out with
  | none => simp [zero]
  | some x =>
    cases h : pick x
    · simp [Option.filter_some,h,zero,pos]
    · simpa [Option.filter_some,h] using hit x (by simp [Option.filter_some,h])

open Protocols.IVC LaneCost AdaptiveFoldGame CheckpointSavedPair CheckpointPermutation CheckpointInitialBlock
  CheckpointBlockExposure CheckpointInitialWalk CheckpointInitialResample CheckpointRepeatedOpening
  CheckpointZeroReplay CheckpointRawReturn CheckpointEmbeddedSite CheckpointShiftedRate RoK.SelectedCheckpoint RoK.PermQuery OracleComp OracleSpec
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))

noncomputable def unexplained (p : Equiv.Perm Block) (r : Row) (out : Option (Equiv.Perm Block)) : ℝ :=
  match out with
  | none => 0
  | some q => if ∃ t, returnsAt k A (rawInput k.app seed r.1 p) q t ∧ explained k r t q then 0 else 1

private theorem hit_le (p q : Equiv.Perm Block) (r : Row) (orig : usable k A p r) (padding n : ℕ)
    (b : Retry.Tape (CheckpointWalkTrial.Coin padding) n) (eq : retry k A p r padding n b = some q) :
    unexplained k A p r (some q) ≤ passes k r.1 (zeroCandidate k r) q := by
  obtain ⟨_,t,atX,alt⟩ := returned k A p q r orig padding n b eq
  unfold unexplained
  dsimp only
  split
  · dsimp only [passes]; split <;> norm_num
  next no =>
    have same := alt.resolve_left (fun ev => no ⟨t,atX,.inl ev⟩)
    have hit : passes k t.1 (zeroCandidate k t) q = 1 := by
      by_contra h
      exact no ⟨t,atX,.inr (CheckpointScanResidual.obstruction k t.1 _ _ h)⟩
    exact le_of_eq (hit.symm.trans same)

theorem unexplained_bound (p : Equiv.Perm Block) (r : Row) (orig : usable k A p r) (padding n : ℕ) :
    (𝔼 b, unexplained k A p r (retry k A p r padding n b)) ≤ n*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) := by
  let x := rawInput k.app seed r.1 p
  let uv := zeroCandidate k r
  have root := CheckpointInitialUniform.invalid_root k.app seed r.1 uv (CheckpointZeroFresh.invalid k.app seed r.1 uv.1)
  obtain ⟨s,found,old,law⟩ := resample_original k A p r uv orig.1 orig.2.2.1 root
  change (inspect x (forward (guarded k A)) []).run (answer p) = .found s at found
  by_cases ok : FreshProfile s.before x (profile p x)
  swap
  · simp only [retry,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,dite_eq_right ok,unexplained,Fintype.expect_const]
    positivity
  let world := fun b => (withRates ok ⟨p,old,rfl⟩ (sample padding b)).val
  let test := fun b => mark k A x (world b)
  let score := fun b => passes k r.1 uv (world b)
  have nn (b) : 0 ≤ score b := by dsimp only [score,passes]; split <;> norm_num
  apply le_trans _ ((search_average test score nn n).trans (mul_le_mul_of_nonneg_left (law ok padding) (by positivity)))
  apply expect_le_expect
  intro b _
  have marked := (mark_iff k A x p).2 ⟨r,orig,rfl⟩
  let out := (Retry.search test n b).1
  have eq : retry k A p r padding n b = (out.filter (fun v => decide (sample padding v ≠ rates p x))).map world := by
    simp only [retry,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,dite_eq_left ok,replayMarked,marked,ite_true]
    rfl
  change unexplained k A p r _ ≤ (out.map score).getD 0
  rw [eq]
  apply filtered_le out _ world _ score nn rfl
  intro c selected
  exact hit_le k A p (world c) r orig padding n b (eq.trans selected)

noncomputable def failure (p : Equiv.Perm Block) (padding n : ℕ) : ℝ :=
  match (raw k A).run p with
  | none => 0
  | some r => if usable k A p r then
      𝔼 b, match retry k A p r padding n b with
        | none => (1 : ℝ)
        | some q => unexplained k A p r (some q)
    else 0

private theorem failure_le (p : Equiv.Perm Block) (padding n : ℕ) :
    failure k A p padding n ≤ miss k A p padding n + n*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) := by
  unfold failure miss
  cases ret : (raw k A).run p with
  | none => simp only [zero_add]; positivity
  | some r =>
    by_cases orig : usable k A p r
    swap
    · simp only [ite_eq_right orig,zero_add]; positivity
    simp only [ite_eq_left orig]
    apply le_trans _ (add_le_add_right (unexplained_bound k A p r orig padding n) _)
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro b _
    cases retry k A p r padding n b with
    | none => simp [unexplained]
    | some q => simp

open CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen in
theorem saved_failure (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ) (history : CheckpointCheckedSeeded.Coins limits tries)
    (padding n S : ℕ) (budget : MixedBound B S) :
    let P := CheckpointSavedSite.producer k B limits caps tries history
    let N := (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, failure k P p padding n) ≤ capacityLoss N +
      N*(CheckpointAdaptiveReturn.retryBound padding n + CheckpointInitialAverage.capLoss N) +
      n*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) := by
  intro P N room
  apply le_trans (Finset.expect_le_expect (s := Finset.univ) (fun p _ => failure_le k P p padding n))
  rw [expect_add_distrib,Fintype.expect_const]
  exact add_le_add_left (saved_miss k B limits caps tries history padding n S budget room) _

open CheckpointBlockChosen CheckpointAdaptiveReturn CheckpointInitialAverage
private theorem retry_tradeoff (q n : ℕ) (hq : 0 < q) :
    1 / (q:ℝ) ≤ 1 / ((n:ℝ)+1) + n*(27/(q:ℝ)^2) := by
  have pos : 0 < (q:ℝ) := by exact_mod_cast hq
  by_cases small : n+1 ≤ q
  · have h : (n:ℝ)+1 ≤ q := by exact_mod_cast small
    exact (one_div_le_one_div_of_le (by positivity) h).trans (le_add_of_nonneg_right (by positivity))
  · have h : q ≤ n := by omega
    have le : (q:ℝ) ≤ (n:ℝ) * 27 := by
      have hn : (q:ℝ) ≤ n := by exact_mod_cast h
      linarith
    have row : 1/(q:ℝ) ≤ (n:ℝ)*(27/(q:ℝ)^2) := by
      field_simp
      nlinarith
    exact row.trans (le_add_of_nonneg_left (by positivity))

theorem saved_failure_bound_floor (N padding n : ℕ) (positive : 0 < N) :
    1/(Params.v1Modulus:ℝ) ≤ capacityLoss N +
      N*(retryBound padding n + capLoss N) + n*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) := by
  have cap : 0 ≤ capacityLoss N := by unfold capacityLoss; positivity
  have fresh : 0 ≤ capLoss N := by unfold capLoss; positivity
  have retries : 1/((n:ℝ)+1) ≤ retryBound padding n := by unfold retryBound; exact (le_add_of_nonneg_right (by positivity)).trans (le_add_of_nonneg_right (by positivity))
  have scale : (1:ℝ) ≤ N := by exact_mod_cast positive
  have term : 1/((n:ℝ)+1) ≤ N*(retryBound padding n + capLoss N) :=
    (retries.trans (le_add_of_nonneg_right fresh)).trans (le_mul_of_one_le_left (by unfold retryBound; positivity) scale)
  apply (retry_tradeoff Params.v1Modulus n (by decide)).trans
  have extra : 0 ≤ (n:ℝ)*(1/2^padding) := by positivity
  linarith only [cap,term,extra]
theorem selected_nonneg (p : Equiv.Perm Block) (padding n : ℕ) :
    0 ≤ selectedScore k A (atSite k A padding n) p := by
  unfold selectedScore
  split
  · exact le_rfl
  · dsimp only
    split <;> try norm_num
    split
    · exact (site_interval k A padding n _ _).1
    · norm_num

open CheckpointBlockMatch in
private theorem returned_score (p : Equiv.Perm Block) (r : Row) (orig : usable k A p r) (padding n : ℕ) :
    (𝔼 b, unexplained k A p r (retry k A p r padding n b)) ≤ selectedScore k A (atSite k A padding n) p := by
  let x := rawInput k.app seed r.1 p
  obtain ⟨s,found,old,_,_,_,stable⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (absorbedOps k.app seed) (tail k.app seed) (file_ops k.app seed) (query k.app seed) p A r
    ((raw_value k A p).symm.trans orig.1) orig.2.2.1
  change (inspect x (forward (guarded k A)) []).run (answer p) = .found s at found
  have marked := (mark_iff k A x p).2 ⟨r,orig,rfl⟩
  simp only [selectedScore,orig.1,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,atSite]
  by_cases ok : FreshProfile s.before x (profile p x)
  swap
  · simp only [retry,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,dite_eq_right ok,unexplained,Fintype.expect_const,le_refl]
  simp only [dite_eq_left ok,profileScore,show rawInput k.app seed r.1 p = x from rfl,marked,ite_true]
  apply expect_le_expect
  intro b _
  let world := fun c => (withRates ok ⟨p,old,rfl⟩ (sample padding c)).val
  let out := (Retry.search (fun c => mark k A x (world c)) n b).1
  have eq : retry k A p r padding n b = (out.filter (fun v => decide (sample padding v ≠ rates p x))).map world := by
    simp only [retry,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,dite_eq_left ok,replayMarked,marked,ite_true]
    rfl
  rw [eq]
  apply filtered_le out _ world _ (fun c => maskingScore k A x p (world c)) (fun c => (masking_interval k A x p _).1) rfl
  intro c selected
  have ag := (realized ok ⟨p,old,rfl⟩ (sample padding c)).1
  have addr : rawInput k.app seed r.1 (world c) = x := (stable _ ag).1
  obtain ⟨α,β,γ⟩ := file_challenges k.app seed r.1 (world c)
  rw [addr] at α β γ
  exact (hit_le k A p (world c) r orig padding n b (eq.trans selected)).trans_eq (by
    simp only [maskingScore,orig.1,projected,passes,α,β,γ])

private theorem failure_selected (p : Equiv.Perm Block) (padding n : ℕ) :
    failure k A p padding n ≤ miss k A p padding n + selectedScore k A (atSite k A padding n) p := by
  unfold failure miss
  have pos := selected_nonneg k A p padding n
  cases ret : (raw k A).run p with
  | none => simpa only [zero_add] using pos
  | some r =>
    by_cases orig : usable k A p r
    swap
    · simpa only [ite_eq_right orig,zero_add] using pos
    simp only [ite_eq_left orig]
    apply le_trans _ (add_le_add_right (returned_score k A p r orig padding n) _)
    rw [← expect_add_distrib]
    apply expect_le_expect
    intro b _
    cases retry k A p r padding n b with
    | none => simp [unexplained]
    | some q => simp

open CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen in
theorem original_stopped (padding n S : ℕ) (budget : MixedBound A S) :
    let N := S + 2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, failure k A p padding n) ≤ (capacityLoss N +
      N*(CheckpointAdaptiveReturn.retryBound padding n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) + 1/2^padding)) := by
  intro N room
  apply le_trans (Finset.expect_le_expect (s := Finset.univ) (fun p _ => failure_selected k A p padding n))
  rw [expect_add_distrib]
  exact add_le_add (original_miss k A padding n S budget room)
    (selected_masking k A padding n S budget room)

open CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen in
theorem saved_stopped (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ) (history : CheckpointCheckedSeeded.Coins limits tries)
    (padding n S : ℕ) (budget : MixedBound B S) :
    let P := CheckpointSavedSite.producer k B limits caps tries history
    let N := (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, failure k P p padding n) ≤ (capacityLoss N +
      N*(CheckpointAdaptiveReturn.retryBound padding n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^padding) + 1/2^padding)) :=
  original_stopped k _ padding n _ (CheckpointSavedSite.calls k B limits caps tries history S budget)

end ProtogaLattice.Exec.IVC.CheckpointZeroRetry
