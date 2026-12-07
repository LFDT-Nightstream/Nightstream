import ProtogaLattice.Proofs.History.Checkpoint.Recovery.KernelCheck

/-! # First verified seeded-kernel evidence in independent path replays -/

namespace ProtogaLattice.Exec.IVC.CheckpointKernelRetry

open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile HistoryByteSubmission HistoryAddressResume
  HistoryJointOracle InteractiveGame CheckpointKernelCheck CheckpointPathProbe Finset Fintype OracleComp
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths HistoryRawRetry.plan thirdAnswer difference kernel
set_option maxRecDepth 4000

variable (a : Application) (seed : List UInt8) (A : Submitter a seed)
  (b : HistoryRawPath.Blocks) (f : File a seed) (l v : Leaf)

abbrev Vector := Fin (2^19) → RqC Params.v1Modulus 64

noncomputable def trial (y : ↥paths) : Option Vector := do
  let H := HistoryRawRetry.replyOracle a seed f b y.val
  let row ← evalWithAnswerFn (answer H) A
  let d := difference l v (y.val.2.2.2,fun i => RqC.toRq (row.2 i))
  if kernel a seed d then some d else none

theorem validates (y : ↥paths) (d : Vector) (got : trial a seed A b f l v y = some d) :
    (a.relation seed).breaks d := by
  let H := HistoryRawRetry.replyOracle a seed f b y.val
  change ((evalWithAnswerFn (answer H) A).bind _) = some d at got
  cases raw : evalWithAnswerFn (answer H) A with
  | none => rw [raw] at got; cases got
  | some row =>
    rw [raw,Option.bind_some] at got
    change (if kernel a seed _ then some _ else none) = some d at got
    split at got
    · cases Option.some.inj got
      exact (kernel_iff a seed _).1 ‹_ = true›
    · cases got

noncomputable def hit (slack : ℕ) (x : Retry.Bits slack) :=
  (trial a seed A b f l v (Retry.draw slack x)).isSome

noncomputable def search (slack m : ℕ) (xs : Retry.Tape (Retry.Bits slack) m) : Option (Result a seed) × ℕ :=
  let found := firstValue (trial a seed A b f l v ∘ Retry.draw slack) m xs
  (found.1.map (fun d => .inl (.inr d)),found.2)

theorem returns {S V : Type} (probe : S → Option V) (n : ℕ) (xs : Retry.Tape S n) (v : V)
    (ok : (firstValue probe n xs).1 = some v) : ∃ x, probe x = some v := by
  induction n with
  | zero => cases ok
  | succ n ih =>
    obtain ⟨x,xs⟩ := xs
    cases h : probe x with
    | none => exact ih xs (by simpa only [firstValue,h] using ok)
    | some w => exact ⟨x,h.trans (by simpa only [firstValue,h] using ok)⟩

theorem valid (slack m : ℕ) (xs : Retry.Tape (Retry.Bits slack) m) (r : Result a seed)
    (ok : (search a seed A b f l v slack m xs).1 = some r) : ValidFor a seed f (some r) := by
  obtain ⟨d,found,rfl⟩ := Option.map_eq_some_iff.mp ok
  obtain ⟨coin,got⟩ := returns _ m xs d found
  exact validates a seed A b f l v _ d got

open Classical in
theorem exact_loss (slack m : ℕ) :
    let ρ := Retry.rejects (hit a seed A b f l v slack)
    let out := search a seed A b f l v slack m
    (𝔼 bits, if ValidFor a seed f (out bits).1 then (0:ℝ) else 1) = ρ^m ∧
    (𝔼 bits, ((out bits).2 : ℝ)) = Retry.calls ρ m := by
  intro ρ out
  let P := trial a seed A b f l v ∘ Retry.draw slack
  let test := hit a seed A b f l v slack
  let value (x : Retry.Bits slack) := (P x).getD 0
  have eq (xs : Retry.Tape (Retry.Bits slack) m) :
      firstValue P m xs = ((Retry.search test m xs).1.map value,(Retry.search test m xs).2) :=
    firstValue_eq P value (fun x d h => by simp [value,h]) m xs
  have calls (xs) : (out xs).2 = (Retry.search test m xs).2 := congrArg Prod.snd (eq xs)
  have fail (xs) : (if ValidFor a seed f (out xs).1 then (0:ℝ) else 1) =
      if (Retry.search test m xs).1.isNone then 1 else 0 := by
    have empty : (out xs).1.isNone = (Retry.search test m xs).1.isNone := by
      change ((firstValue P m xs).1.map _).isNone = _
      simp [eq xs]
    cases got : (out xs).1 with
    | none => simp [← empty,got,ValidFor]
    | some z => simp [← empty,got,valid a seed A b f l v slack m xs z got]
  simp_rw [fail,calls]
  exact ⟨HistoryRawRetry.search_empty test m,Retry.cost test m⟩

theorem from_checked (y : ↥paths) (z : Leaf) (found : CheckpointPathProbe.probe a seed A b f y = some z)
    (badPair : ¬ f.Extracted (a.relation seed) (asOpening (interpolate l.1 v.1 l.2 v.2)))
    (good : f.Extracted (a.relation seed) (thirdAnswer l v z)) :
    (trial a seed A b f l v y).isSome := by
  classical
  let H := HistoryRawRetry.replyOracle a seed f b y.val
  cases raw : evalWithAnswerFn (answer H) A with
  | none =>
    change ((evalWithAnswerFn (answer H) A).bind _) = some z at found
    rw [raw] at found; cases found
  | some row =>
    change ((evalWithAnswerFn (answer H) A).bind _) = some z at found
    rw [raw,Option.bind_some] at found
    split at found
    · cases Option.some.inj found
      simp only [thirdAnswer] at good
      split at good
      · exact False.elim (badPair good)
      · let d := difference l v (y.val.2.2.2,fun i => RqC.toRq (row.2 i))
        have ok : kernel a seed d = true := by
          apply (kernel_iff a seed d).2
          unfold d difference
          exact good
        change ((evalWithAnswerFn (answer H) A).bind _).isSome = true
        rw [raw,Option.bind_some]
        change (if kernel a seed d then some d else none).isSome = true
        rw [ok]
        rfl
    · cases found

theorem rate (left : Bounded a seed f l) (right : Bounded a seed f v) (diff : l.1 ≠ v.1) (cap : f.folds < 64)
    (badPair : ¬ f.Extracted (a.relation seed) (asOpening (interpolate l.1 v.1 l.2 v.2))) (slack : ℕ) :
    Retry.rejects (hit a seed A b f l v slack) ≤
      Retry.rejects (fun x => (CheckpointPathProbe.probe a seed A b f (Retry.draw slack x)).isSome) +
        (3/5^64 + 236/(Params.v1Modulus:ℝ)^2 + 1/2^slack) := by
  classical
  let pr := HistoryRawRetry.plan a seed b A f
  let yes := Retry.acceptsPath a seed f pr ∘ Retry.draw slack
  let bad := Retry.badPath a seed f l v pr ∘ Retry.draw slack
  have per (coin : Retry.Bits slack) :
      (if hit a seed A b f l v slack coin then (0:ℝ) else 1) ≤
        (if (CheckpointPathProbe.probe a seed A b f (Retry.draw slack coin)).isSome then 0 else 1) +
        (if yes coin then Retry.miss bad (some coin) else 0) := by
    cases raw : CheckpointPathProbe.probe a seed A b f (Retry.draw slack coin) with
    | none => simp [Retry.miss]; split <;> split <;> norm_num <;> split <;> norm_num
    | some z =>
      obtain ⟨accepted,aligned⟩ := CheckpointPathProbe.checked a seed A b f _ z raw
      have hy : yes coin = true := accepted
      rw [hy]
      by_cases miss : bad coin = true
      · simp [Retry.miss,miss]; split <;> norm_num
      · have good : f.Extracted (a.relation seed) (thirdAnswer l v z) := by
          simpa only [aligned,bad,Function.comp_apply,Retry.badPath,decide_eq_true_eq,not_not] using miss
        have win : hit a seed A b f l v slack coin = true := from_checked a seed A b f l v _ z raw badPair good
        simp [win,Retry.miss,miss]
  have avg := expect_le_expect (s := univ) fun coin _ => per coin
  rw [expect_add_distrib] at avg
  have small := (Rat.cast_le (K := ℝ)).mpr (third_loss a seed f l v left right diff cap pr)
  simp only [Rat.cast_add,Rat.cast_div,Rat.cast_pow,Rat.cast_natCast,Rat.cast_ofNat] at small
  exact avg.trans (add_le_add_right ((Retry.sampled_bad a seed f l v pr slack).trans (add_le_add_left small _)) _)

end ProtogaLattice.Exec.IVC.CheckpointKernelRetry
