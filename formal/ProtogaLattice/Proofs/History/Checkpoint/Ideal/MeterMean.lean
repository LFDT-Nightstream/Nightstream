import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Meter
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ExposureCost

/-! # Spent prices on interrupted and completed runs under a consistent prefix -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] [Fintype S] {M w : ℕ}
variable (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ) (r : Prices)
include fit

theorem fresh_mean {h : Hist S} {x : S} (fresh : x ∉ h.map Prod.fst)
    (next : S → Plan S α) (n : ℕ) :
    (𝔼 t : Tape w k (n+1), ((execute codec k r (.ask x next) h (n+1) t).2:ℝ)) ≤
      ((r.query+r.packet:ℕ):ℝ) + 𝔼 y : Unused h, 𝔼 t : Tape w k n,
        ((execute codec k r (next y.val) ((x,y.val)::h) n t).2:ℝ) := by
  let g (y : Unused h) := 𝔼 t : Tape w k n, ((execute codec k r (next y.val) ((x,y.val)::h) n t).2:ℝ)
  have step (bits : Packet w k) :
      (𝔼 t : Tape w k n, ((execute codec k r (.ask x next) h (n+1) (bits,t)).2:ℝ)) =
      ((r.query+r.packet:ℕ):ℝ) + score g (sample codec h k bits) := by
    have eq (t : Tape w k n) :
        (execute codec k r (.ask x next) h (n+1) (bits,t)).2 =
          match sample codec h k bits with
          | none => r.query+r.packet
          | some y => r.query+r.packet+(execute codec k r (next y.val) ((x,y.val)::h) n t).2 := by
      erw [execute.eq_def]
      simp only [(lookup_miss x h).mpr fresh]
      cases sample codec h k bits <;> rfl
    simp_rw [eq]
    cases sample codec h k bits <;> simp [score,g,expect_add_distrib]
  rw [Retry.mean_step]
  simp_rw [step]
  rw [expect_add_distrib,Fintype.expect_const,packet_mean codec h fit k g]
  have fits : Fintype.card S ≤ 2^w :=
    ((Fintype.card_congr codec.symm).trans (Fintype.card_fin _)).le.trans fit
  have lo : 0 ≤ 𝔼 y, g y := expect_nonneg fun _ _ => expect_nonneg fun _ _ => Nat.cast_nonneg _
  exact add_le_add le_rfl (mul_le_of_le_one_left lo
    (sub_le_self _ (pow_nonneg (reject_range fits h).1 k)))

theorem spent_mean (P : Plan S α) {h : Hist S} (base : Completion h) (fuel : ℕ) :
    (𝔼 t : Tape w k fuel, ((P.execute codec k r h fuel t).2:ℝ)) ≤
      𝔼 p : Completion h, (P.ideal r p.val:ℝ) := by
  induction P generalizing h fuel with
  | pure a => simp [execute,ideal]
  | retry next ih =>
    let : Nonempty (Completion h) := ⟨base⟩
    simp only [execute,ideal,Nat.cast_add,expect_add_distrib,Fintype.expect_const]
    exact add_le_add le_rfl (ih () base fuel)
  | ask x next ih =>
    let : Nonempty (Completion h) := ⟨base⟩
    simp only [ideal,Nat.cast_add,expect_add_distrib,Fintype.expect_const]
    by_cases seen : x ∈ h.map Prod.fst
    · have step (t : Tape w k fuel) : (execute codec k r (.ask x next) h fuel t).2 =
          r.query + (execute codec k r (next (base.val x)) h fuel t).2 := by
        rw [execute.eq_def]
        dsimp only
        rw [lookup_hit x seen base]
        rfl
      simp_rw [step,Nat.cast_add]
      rw [expect_add_distrib,Fintype.expect_const]
      refine add_le_add (le_add_of_nonneg_right (Nat.cast_nonneg _)) ((ih _ base fuel).trans_eq ?_)
      apply expect_congr rfl
      intro p _
      rw [Option.some.inj ((lookup_hit x seen p).symm.trans (lookup_hit x seen base))]
    cases fuel with
    | zero =>
      have step (t : Tape w k 0) : (execute codec k r (.ask x next) h 0 t).2 = r.query := by
        rw [execute.eq_def]
        simp only [(lookup_miss x h).mpr seen]
      simp_rw [step,Fintype.expect_const]
      exact (le_add_of_nonneg_right (Nat.cast_nonneg _)).trans
        (le_add_of_nonneg_right (expect_nonneg fun _ _ => Nat.cast_nonneg _))
    | succ n =>
      have bound := fresh_mean codec fit k r seen next n
      rw [Nat.cast_add] at bound
      refine bound.trans (add_le_add le_rfl ?_)
      rw [deferred seen base (fun y p => ((next y).ideal r p:ℝ))]
      exact expect_le_expect fun y _ => ih y.val ((CheckpointFullOutput.split seen y) base).1 n

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
