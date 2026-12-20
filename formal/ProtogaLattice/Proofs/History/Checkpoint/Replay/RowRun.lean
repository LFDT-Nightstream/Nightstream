import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowSource

/-! # Replaying the checkpoint selected by the verifier's original verdict -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype RoK
  ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable {I K : Type} {seed : List UInt8} (stmt : I → Statement seed) (A : Program I K)
  (ok : Checked stmt A) (shared : Bound A) (m n : ℕ) (J : Grid I K) (i : I)

abbrev Tapes (K : Type) (m n : ℕ) := Tape Word m × Tape (Coins K m) n

noncomputable def attempt (t : Tapes K m n) : Option (Opening (2^19)) × ℕ :=
  let src := source A J i
  let h := ready stmt A J i ok shared
  ((Checkpoint.run (draw src m h) n (J i,t.1) t.2).1, extraRuns src m h n (J i,t.1) t.2)

noncomputable def extract (t : Tapes K m n) : Option (Opening (2^19)) × ℕ :=
  match row A J with
  | none => (none,1)
  | some r =>
    let result := attempt stmt A ok shared m n J r t
    (result.1,1 + result.2)

noncomputable def failure (t : Tapes K m n) : ℝ :=
  if (row A J).isSome && (extract stmt A ok shared m n J t).1.isNone then 1 else 0

variable [Fintype K]

noncomputable def rowLoss : ℝ :=
  𝔼 t : Tapes K m n, missed (source A J i) m (ready stmt A J i ok shared) n (J i,t.1) t.2

noncomputable def rowWork : ℝ :=
  𝔼 t : Tapes K m n, ((attempt stmt A ok shared m n J i t).2:ℝ)

include ok shared

omit [Fintype K] in
theorem evidence (t : Tapes K m n) (e : Opening (2^19))
    (out : (extract stmt A ok shared m n J t).1 = some e) :
    ∃ r k, (verdict A J).key = some (r,k) ∧ recovered seed (stmt r) (openingEncoding.encode e) := by
  cases h : row A J with
  | none => simp [extract,h] at out
  | some r =>
    obtain ⟨⟨j,k⟩,sel,rfl⟩ := Option.map_eq_some_iff.mp h
    simp only [extract,h,attempt] at out
    exact ⟨j,k,sel,FinalResponse.evidence _ _ (ready stmt A J j ok shared) n _ _ e out⟩

theorem idle (off : row A J ≠ some i) :
    rowLoss stmt A ok shared m n J i = 0 ∧ rowWork stmt A ok shared m n J i = 0 := by
  have no := pick_none A J i off
  have zero (t : Tapes K m n) := extra_off (source A J i) m n (ready stmt A J i ok shared)
    (J i,t.1) t.2 no
  constructor
  · simp [rowLoss,missed,no]
  · unfold rowWork
    rw [show (fun t => ((attempt stmt A ok shared m n J i t).2:ℝ)) = (fun _ => (0:ℝ)) by
      funext t
      simp only [attempt,zero t,Nat.cast_zero]]
    exact Fintype.expect_const _

theorem split_loss [Fintype I] :
    (𝔼 t, failure stmt A ok shared m n J t) = ∑ r, rowLoss stmt A ok shared m n J r := by
  cases h : row A J with
  | none =>
    rw [sum_eq_zero fun r _ => (idle stmt A ok shared m n J r (by simp [h])).1]
    simp [failure,h]
  | some r =>
    rw [sum_eq_single_of_mem r (mem_univ _) fun j _ ne =>
      (idle stmt A ok shared m n J j (by simp [h,Ne.symm ne])).1]
    obtain ⟨⟨j,k⟩,sel,rfl⟩ := Option.map_eq_some_iff.mp h
    have yes : (source A J j).pick (J j) = some k := by
      rw [pick_iff,Function.update_eq_self]
      exact sel
    simp only [failure,h,extract,attempt,rowLoss,missed,yes,Option.isSome_some]

theorem split_work [Fintype I] :
    (𝔼 t, ((extract stmt A ok shared m n J t).2:ℝ)) =
      1 + ∑ r, rowWork stmt A ok shared m n J r := by
  cases h : row A J with
  | none =>
    rw [sum_eq_zero fun r _ => (idle stmt A ok shared m n J r (by simp [h])).2]
    simp [extract,h]
  | some r =>
    rw [sum_eq_single_of_mem r (mem_univ _) fun j _ ne =>
      (idle stmt A ok shared m n J j (by simp [h,Ne.symm ne])).2]
    simp only [extract,h,Nat.cast_add,Nat.cast_one,expect_add_distrib,Fintype.expect_const,rowWork]

theorem loss_update :
    (𝔼 w, rowLoss stmt A ok shared m n (Function.update J i w) i) =
      𝔼 c, 𝔼 t : Tape (Coins K m) n,
        missed (source A J i) m (ready stmt A J i ok shared) n c t := by
  unfold rowLoss Coins Tapes
  conv_rhs => rw [← univ_product_univ,expect_product]
  refine expect_congr rfl fun w _ => ?_
  rw [← univ_product_univ,expect_product]
  simp only [Function.update_self,source_update]

theorem work_update :
    (𝔼 w, rowWork stmt A ok shared m n (Function.update J i w) i) =
      𝔼 c, 𝔼 t : Tape (Coins K m) n,
        (extraRuns (source A J i) m (ready stmt A J i ok shared) n c t:ℝ) := by
  unfold rowWork attempt Coins Tapes
  conv_rhs => rw [← univ_product_univ,expect_product]
  refine expect_congr rfl fun w _ => ?_
  rw [← univ_product_univ,expect_product]
  simp only [Function.update_self,source_update]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
