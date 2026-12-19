import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Deferred
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LazyRun

/-! # Exact joint law of the returned value and ordered log under finite sampling -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] {M w : ℕ}
variable [Fintype S] (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ)

noncomputable def survival (w k : ℕ) : ℕ → Hist S → Hist S → ℝ
  | _,_,[] => 1
  | n,h,(x,y)::tail =>
    if x ∈ h.map Prod.fst then survival w k n h tail
    else if n = 0 then 0
    else (1 - reject h w ^ k) * survival w k (n-1) ((x,y)::h) tail

omit [DecidableEq S] [Fintype S] in
theorem score_map (x y : S) (pay : α × Hist S → ℝ) (r : Option (α × Hist S)) :
    score pay (r.map (prepend x y)) = score (pay ∘ prepend x y) r := by
  cases r <;> rfl

include fit

theorem fresh_step {h : Hist S} {x : S} (fresh : x ∉ h.map Prod.fst)
    (next : S → RoK.OracleComp S S α) (fuel : ℕ) (pay : α × Hist S → ℝ) :
    (𝔼 t : Tape w k (fuel+1), score pay (run codec k (.query x next) h (fuel+1) t)) =
    (1-reject h w ^ k) * 𝔼 y : Unused h, 𝔼 t : Tape w k fuel,
      score (pay ∘ prepend x y.val) (run codec k (next y.val) ((x,y.val)::h) fuel t) := by
  let g (y : Unused h) := 𝔼 t : Tape w k fuel,
    score (pay ∘ prepend x y.val) (run codec k (next y.val) ((x,y.val)::h) fuel t)
  rw [Retry.mean_step,← packet_mean codec h fit k g]
  apply expect_congr rfl
  intro bits _
  have read (t : Tape w k fuel) : run codec k (.query x next) h (fuel+1) (bits,t) =
      (sample codec h k bits).bind fun y =>
        (run codec k (next y.val) ((x,y.val)::h) fuel t).map (prepend x y.val) := by
    erw [run.eq_def]
    simp only [(lookup_miss x h).mpr fresh]
  simp_rw [read]
  cases sample codec h k bits with
  | none => simp [score]
  | some y => simp only [Option.bind_some,score_map]; rfl

theorem trace_law (P : RoK.OracleComp S S α) {h : Hist S} (base : Completion h)
    (fuel : ℕ) (pay : α × Hist S → ℝ) :
    (𝔼 t : Tape w k fuel, score pay (run codec k P h fuel t)) =
    𝔼 p : Completion h, (survival w k fuel h (P.trace p.val) * pay (record P p.val)) := by
  induction P generalizing h fuel pay with
  | pure v =>
    let : Nonempty (Completion h) := ⟨base⟩
    simp [run,record,score,RoK.OracleComp.run,RoK.OracleComp.trace,survival]
  | query x next ih =>
    by_cases seen : x ∈ h.map Prod.fst
    · have read (t : Tape w k fuel) : run codec k (.query x next) h fuel t =
          (run codec k (next (base.val x)) h fuel t).map (prepend x (base.val x)) := by
        rw [run.eq_def]
        dsimp only
        rw [lookup_hit x seen base]
      simp_rw [read,score_map]
      rw [ih _ base]
      apply expect_congr rfl
      intro p _
      have eq := Option.some.inj ((lookup_hit x seen p).symm.trans (lookup_hit x seen base))
      simp only [RoK.OracleComp.trace,survival,ite_eq_left seen,eq,record,RoK.OracleComp.run,
        Function.comp_apply,prepend]
    cases fuel with
    | zero =>
      have read (t : Tape w k 0) : run codec k (.query x next) h 0 t = none := by
        rw [run.eq_def]
        simp only [(lookup_miss x h).mpr seen]
      simp only [read,score,Option.map_none,Option.getD_none,RoK.OracleComp.trace,survival,
        ite_eq_right seen,ite_true,zero_mul,expect_const_zero]
    | succ n =>
      rw [fresh_step codec fit k seen]
      let g := fun y (p : Equiv.Perm S) =>
        survival w k n ((x,y)::h) ((next y).trace p) * pay (prepend x y (record (next y) p))
      have step (y : Unused h) :
          (𝔼 t : Tape w k n, score (pay ∘ prepend x y.val) (run codec k (next y.val) ((x,y.val)::h) n t)) =
          𝔼 p : Reference x y.val h, g y.val p.val :=
        ih _ ((CheckpointFullOutput.split seen y) base).1 n _
      simp_rw [step]
      rw [← deferred seen base g,Finset.mul_expect]
      apply expect_congr rfl
      intro p _
      simp only [g,RoK.OracleComp.trace,survival,ite_eq_right seen,Nat.succ_ne_zero,ite_false,
        Nat.add_sub_cancel,record,RoK.OracleComp.run,prepend,mul_assoc]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
