import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Sum

/-! # Charging missing nested round forks and counting their retry attempts -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairLoss

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork OracleComp CheckpointNestedPair CheckpointPairSum Finset Fintype
open CheckpointGamma (E)
open CheckpointFinalEntry (Words)
open CheckpointRoundRoots (field)
open scoped BigOperators

variable (a : Application) (seed : List UInt8) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
  (m : ℕ) (base : Oracle)

noncomputable def original (H : Oracle) := evalWithAnswerFn (answer H) (reports a seed A n xs)
noncomputable def result (H : Oracle) (ys : Retry.Tape E m) (j : Fin 25) :=
  (evalWithAnswerFn (answer H) (forkPairs a seed A n xs j m ys)).1

def Exposed (H : Oracle) (ys : Retry.Tape E m) :=
  ∃ j p y r, result a seed A n xs m H ys j = some (p,y,r) ∧ Break a seed H (replace H (CheckpointRound.addr a seed p.1.1 j) y) p r

open Classical in
noncomputable def mass (e : Prop) : ℝ := if e then 1 else 0

theorem mass_bool (b : Bool) : mass (b = true) = (if b then 1 else 0) := by cases b <;> simp [mass]

section Fork

variable {S D : Type} [DecidableEq D] (st : CheckpointForkStage.Stage a seed S D)
  (ys : Retry.Tape S m)

theorem account_fork (H : Oracle) (bad : Pair a seed → Prop)
    (broken : Pair a seed → S → Pair a seed → Prop) (returned : Prop)
    (detect : ∀ p y r, (evalWithAnswerFn (answer H)
      (CheckpointForkStage.fork a seed Prod.fst (reports a seed A n xs) st m ys)).1 = some (p,y,r) →
      bad p → broken p y r ∨ returned) :
    let orig := original a seed A n xs H
    let out := (evalWithAnswerFn (answer H)
      (CheckpointForkStage.fork a seed Prod.fst (reports a seed A n xs) st m ys)).1
    mass (∃ p, orig = some p ∧ bad p) ≤ mass (∃ p y r, out = some (p,y,r) ∧ broken p y r) +
      mass returned + (mass orig.isSome - mass out.isSome) := by
  classical
  intro orig out
  cases hit : out with
  | none =>
    cases orig <;> simp [mass] <;> (repeat' split) <;> norm_num
  | some z =>
    obtain ⟨p,y,r⟩ := z
    have hp := ((validation a seed _ _ _ _).1 (CheckpointForkStage.retained a seed Prod.fst
      (reports a seed A n xs) st H m ys p r y hit).1).1
    change orig = some p at hp
    rw [hp]
    simp only [Option.isSome_some, sub_self, add_zero, Option.some.injEq, Prod.mk.injEq,
      exists_eq_left', exists_and_left, and_assoc]
    by_cases h : bad p
    · rcases detect p y r hit h with hb | hr <;> simp_all [mass] <;> split <;> norm_num
    · simp [mass,h]; split <;> split <;> norm_num

open CheckpointForkStage (fork)
open CheckpointTableRetry (oracle)

theorem charge_fork [Fintype S] [Nonempty S] (bucket selectionCost : ℝ) (b0 : 0 ≤ bucket)
    (atom : ∀ x : S, (𝔼 y, if st.val.decode y = st.val.decode x then (1:ℝ) else 0) ≤ bucket)
    (bad : CheckpointForkStage.Table a seed st → Prop) (broken returned : CheckpointForkStage.Table a seed st → Retry.Tape S m → Prop)
    (selected : ∀ ys, (𝔼 t, mass (returned t ys)) ≤ selectionCost) :
    let H := oracle _ base (CheckpointForkStage.entry a seed st)
    let out := fun t ys => evalWithAnswerFn (answer (H t)) (fork a seed Prod.fst (reports a seed A n xs) st m ys)
    let cost := CheckpointForkStage.readBound a seed Prod.fst (reports a seed A n xs) st base
    (∀ t ys, mass (bad t) ≤ mass (broken t ys) + mass (returned t ys) +
      (mass (original a seed A n xs (H t)).isSome - mass (out t ys).1.isSome)) →
    ((𝔼 t, mass (bad t)) ≤ (𝔼 t, 𝔼 ys, mass (broken t ys)) + selectionCost +
      cost * CheckpointForkStage.loss bucket m) ∧ (𝔼 t, 𝔼 ys, ((out t ys).2 : ℝ)) ≤ cost := by
  intro H out cost account
  have retry := CheckpointForkStage.bounded a seed Prod.fst (reports a seed A n xs) st base m bucket b0 atom
  refine ⟨?_,retry.2⟩
  have point := expect_le_expect (s := univ) fun t _ => expect_le_expect (s := univ) fun ys _ => account t ys
  simp only [Fintype.expect_const,expect_add_distrib,expect_sub_distrib] at point
  apply point.trans (add_le_add (add_le_add le_rfl ?_) ?_)
  · rw [expect_comm]
    exact (expect_le_expect (s := univ) fun ys _ => selected ys).trans_eq (Fintype.expect_const _)
  · have eq (t : CheckpointForkStage.Table a seed st) : evalWithAnswerFn (answer (H t))
        (validate a seed Prod.fst (reports a seed A n xs)) = original a seed A n xs (H t) :=
      CheckpointFinalFork.pair_valid a seed id A (H t) n xs
    have gap := retry.1
    change (𝔼 t, if (evalWithAnswerFn (answer (H t)) (validate a seed Prod.fst (reports a seed A n xs))).isSome then (1:ℝ) else 0) -
      cost * CheckpointForkStage.loss bucket m ≤ (𝔼 t, 𝔼 ys, if (out t ys).1.isSome then (1:ℝ) else 0) at gap
    simp_rw [eq] at gap
    simp only [mass_bool]
    linarith

end Fork

theorem reports_original (H : Oracle) (ys : Retry.Tape E m) (j : Fin 25) (p r : Pair a seed) (y : E)
    (h : result a seed A n xs m H ys j = some (p,y,r)) : original a seed A n xs H = some p :=
  ((validation a seed _ _ _ _).1 (CheckpointReportFork.retained a seed Prod.fst _ j H m ys p r y h).1).1

theorem account (H : Oracle) (ys : Retry.Tape E m) :
    let orig := original a seed A n xs H
    let out := result a seed A n xs m H ys
    mass (∃ p, orig = some p ∧ FalseClaim a seed H p) ≤
      mass (Exposed a seed A n xs m H ys) +
      mass (∃ p, Passed a seed A n xs m (fun _ => ys) H p ∧ FalseClaim a seed H p) +
      ∑ j, (mass orig.isSome - mass (out j).isSome) := by
  classical
  intro orig out
  have nonneg e : 0 ≤ mass e := by unfold mass; split <;> norm_num
  have costs j : 0 ≤ mass orig.isSome - mass (out j).isSome := by
    cases hj : out j with
    | none => simpa [mass] using nonneg (orig.isSome = true)
    | some v =>
      have hp := reports_original a seed A n xs m H ys j v.1 v.2.2 v.2.1 hj
      change orig = some v.1 at hp
      simp [hp]
  have total := Finset.sum_nonneg (s := univ) fun j _ => costs j
  by_cases err : ∃ p, orig = some p ∧ FalseClaim a seed H p
  · obtain ⟨p,origP,falseSum⟩ := err
    rw [show mass (∃ p, orig = some p ∧ FalseClaim a seed H p) = 1 by simp [mass,origP,falseSum]]
    by_cases ex : Exposed a seed A n xs m H ys
    · rw [show mass _ = 1 from ite_eq_left ex]
      linarith [nonneg (∃ p, Passed a seed A n xs m (fun _ => ys) H p ∧ FalseClaim a seed H p)]
    by_cases found : ∀ j, (out j).isSome = true
    · have pass : Passed a seed A n xs m (fun _ => ys) H p := by
        intro j
        obtain ⟨⟨p',y,r⟩,hit⟩ := Option.isSome_iff_exists.mp (found j)
        have eq := Option.some.inj (origP.symm.trans (reports_original a seed A n xs m H ys j p' r y hit))
        exact ⟨y,r,eq ▸ hit,fun bad => ex ⟨j,p,y,r,eq ▸ hit,bad⟩⟩
      have one : mass (∃ p, Passed a seed A n xs m (fun _ => ys) H p ∧ FalseClaim a seed H p) = 1 := ite_eq_left ⟨p,pass,falseSum⟩
      linarith [nonneg (Exposed a seed A n xs m H ys)]
    · push Not at found
      obtain ⟨j,no⟩ := found
      have low := Finset.single_le_sum (fun i _ => costs i) (Finset.mem_univ j)
      have one : mass orig.isSome - mass (out j).isSome = 1 := by simp [mass,origP,no]
      rw [one] at low
      linarith [nonneg (Exposed a seed A n xs m H ys),nonneg (∃ p, Passed a seed A n xs m (fun _ => ys) H p ∧ FalseClaim a seed H p)]
  · rw [show mass _ = 0 from ite_eq_right err]
    linarith [nonneg (Exposed a seed A n xs m H ys),nonneg (∃ p, Passed a seed A n xs m (fun _ => ys) H p ∧ FalseClaim a seed H p)]

noncomputable def readCost (P : Submitter a seed) := (𝔼 t : Table a seed, ((reads (field a seed base t) P).length : ℝ)) + 25

theorem costs :
    ∑ j : Fin 25, readBound a seed Prod.fst (reports a seed A n xs) j base ≤
      readCost a seed base (submit a seed Prod.fst (reports a seed A n xs)) := by
  let P := submit a seed Prod.fst (reports a seed A n xs)
  change (∑ j : Fin 25, ((𝔼 t : Table a seed, ((atDepth (stageDepth a seed (CheckpointRound.slot j)) (reads (field a seed base t) P)).length : ℝ))+1)) ≤ _
  rw [Finset.sum_add_distrib,← expect_sum_comm]
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_ofNat,mul_one]
  apply add_le_add_left
  apply expect_le_expect
  intro t _
  exact_mod_cast CheckpointRoundRoots.depth_reads a seed (reads (field a seed base t) P)

theorem charged :
    let H := field a seed base
    let orig := fun t => original a seed A n xs (H t)
    let P := submit a seed Prod.fst (reports a seed A n xs)
    (𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ FalseClaim a seed (H t) p)) ≤
      (𝔼 t : Table a seed, 𝔼 ys : Retry.Tape E m, mass (Exposed a seed A n xs m (H t) ys)) +
      readCost a seed base A * (8/(Params.v1Modulus:ℝ)^2) + readCost a seed base P * CheckpointReportFork.loss m := by
  classical
  intro H orig P
  let out := fun t ys => result a seed A n xs m (H t) ys
  let safe := fun t ys => mass (∃ p, Passed a seed A n xs m (fun _ => ys) (H t) p ∧ FalseClaim a seed (H t) p)
  let gap := fun t ys (j : Fin 25) => mass (orig t).isSome - mass (out t ys j).isSome
  have point := expect_le_expect (s := univ) fun (t : Table a seed) _ =>
    expect_le_expect (s := univ) fun (ys : Retry.Tape E m) _ => account a seed A n xs m (H t) ys
  simp only [Fintype.expect_const,expect_add_distrib] at point
  apply point.trans
  apply add_le_add (add_le_add le_rfl _) _
  · change (𝔼 t, 𝔼 ys, safe t ys) ≤ _
    rw [expect_comm]
    have b := expect_le_expect (s := univ) fun ys _ => CheckpointPairSum.bound a seed A n xs m (fun _ => ys) base
    exact b.trans_eq (Fintype.expect_const _)
  · change (𝔼 t, 𝔼 ys, ∑ j, gap t ys j) ≤ _
    simp_rw [expect_sum_comm]
    apply le_trans _ (mul_le_mul_of_nonneg_right (costs a seed A n xs base) (show 0 ≤ CheckpointReportFork.loss m by unfold CheckpointReportFork.loss; positivity))
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro j _
    have b := (CheckpointReportFork.bounded a seed Prod.fst (reports a seed A n xs) j base m).1
    have eq (t : Table a seed) : evalWithAnswerFn (answer (H t)) (validate a seed Prod.fst (reports a seed A n xs)) = orig t :=
      CheckpointFinalFork.pair_valid a seed id A (H t) n xs
    change (𝔼 t, if (evalWithAnswerFn (answer (H t)) (validate a seed Prod.fst (reports a seed A n xs))).isSome then (1:ℝ) else 0) -
      readBound a seed Prod.fst (reports a seed A n xs) j base * CheckpointReportFork.loss m ≤
      (𝔼 t, 𝔼 ys, if (out t ys j).isSome then (1:ℝ) else 0) at b
    simp_rw [eq] at b
    simp only [gap,expect_sub_distrib,Fintype.expect_const,mass_bool]
    exact sub_le_iff_le_add.mpr ((sub_le_iff_le_add.mp b).trans_eq (add_comm _ _))

theorem work :
    let H := field a seed base
    (𝔼 t : Table a seed, 𝔼 ys : Retry.Tape E m, ∑ j : Fin 25,
      ((evalWithAnswerFn (answer (H t)) (forkPairs a seed A n xs j m ys)).2 : ℝ)) ≤
      readCost a seed base (submit a seed Prod.fst (reports a seed A n xs)) := by
  intro H
  simp_rw [expect_sum_comm]
  apply le_trans _ (costs a seed A n xs base)
  exact Finset.sum_le_sum fun j _ => (CheckpointReportFork.bounded a seed Prod.fst (reports a seed A n xs) j base m).2

theorem charged_work :
    let H := field a seed base
    let orig := fun t => original a seed A n xs (H t)
    let P := submit a seed Prod.fst (reports a seed A n xs)
    ((𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ FalseClaim a seed (H t) p)) ≤
      (𝔼 t : Table a seed, 𝔼 ys : Retry.Tape E m, mass (Exposed a seed A n xs m (H t) ys)) +
      readCost a seed base A * (8/(Params.v1Modulus:ℝ)^2) + readCost a seed base P * CheckpointReportFork.loss m) ∧
    (𝔼 t : Table a seed, 𝔼 ys : Retry.Tape E m, ∑ j : Fin 25,
      ((evalWithAnswerFn (answer (H t)) (forkPairs a seed A n xs j m ys)).2 : ℝ)) ≤ readCost a seed base P :=
  ⟨charged a seed A n xs m base,work a seed A n xs m base⟩

end ProtogaLattice.Exec.IVC.CheckpointPairLoss
