import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Fuel
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Yield
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.VerifierBudget

/-! # Limits of recursively applying the worst-case query and loss bounds

A useful lower bound on a probability requires a loss below one. The additive
loss in `CheckpointPhysicalYield.from_original` and the query cap in
`CheckpointPairFuel.limit` together constrain the schedules that can meet this
necessary condition. Stage indices start at zero. `loss_at_seven` rules out a
loss below one for eight consecutive stages whose query budgets each include
the preceding cutoff. `room_iff` gives the first index at which even the
minimal recurrence violates `N < q^5`. With the verifier cost used by
`CheckpointReachedBudget.checked`, `checked_loss_at_three` already rules out
four consecutive losses below one. -/

namespace ProtogaLattice.Exec.IVC.CheckpointBudgetFloor
open CheckpointPhysicalYield CheckpointPairFuel

theorem loss_terms (N n m k u z c slack : ℕ) :
    (N:ℝ)/((n:ℝ)+1) + N*(27/(Params.v1Modulus:ℝ)^2) ≤ totalLoss N n m k u z c slack := by
  unfold totalLoss CheckpointRoundYield.totalLoss CheckpointLambdaRate.totalLoss CheckpointEightRate.totalLoss
    CheckpointFourRate.retryLoss CheckpointRoundRate.stageLoss CheckpointLambdaRate.stageLoss
    CheckpointInitialRate.stageLoss CheckpointBlockVisit.loss CheckpointBlockChosen.capacityLoss
    CheckpointInitialAverage.capLoss CheckpointLambdaUniform.rootLoss CheckpointRoundUniform.rootLoss
  rw [← sub_nonneg]
  ring_nf
  positivity

attribute [local irreducible] totalLoss

theorem retry_floor {N n m k u z c slack : ℕ} (useful : totalLoss N n m k u z c slack < 1) : N ≤ n := by
  have le := (loss_terms N n m k u z c slack).trans_lt useful
  have nonneg : 0 ≤ (N:ℝ)*(27/(Params.v1Modulus:ℝ)^2) := by positivity
  have less : (N:ℝ)/((n:ℝ)+1) < 1 := by linarith
  have bound := (div_lt_one (by positivity : 0 < (n:ℝ)+1)).mp less
  exact Nat.le_of_lt_succ (by exact_mod_cast bound)

theorem next_floor {N n next m k u z c slack : ℕ} (useful : totalLoss N n m k u z c slack < 1)
    (charge : limit N n ≤ next) : 2*N^2 ≤ next := by
  have h := retry_floor useful
  unfold limit at charge
  nlinarith only [charge, Nat.mul_le_mul_left (2*N) h]

def minimum : ℕ → ℕ
  | 0 => 1
  | j+1 => limit (minimum j) (minimum j)

theorem growth_of_caps (N n : ℕ → ℕ) {d : ℕ} (initial : 1 ≤ N 0)
    (caps : ∀ j < d, N j ≤ n j) (charge : ∀ j < d, limit (N j) (n j) ≤ N (j+1)) : minimum d ≤ N d := by
  induction d with
  | zero => exact initial
  | succ d ih =>
    have old := ih (fun j hj => caps j (Nat.lt_succ_of_lt hj)) (fun j hj => charge j (Nat.lt_succ_of_lt hj))
    have cap := caps d (Nat.lt_succ_self _)
    apply le_trans _ (charge d (Nat.lt_succ_self _))
    change limit (minimum d) (minimum d) ≤ limit (N d) (n d)
    unfold limit
    gcongr
    exact old.trans cap

theorem growth (N n m k u z c slack : ℕ → ℕ) {d : ℕ} (initial : 1 ≤ N 0)
    (useful : ∀ j < d, totalLoss (N j) (n j) (m j) (k j) (u j) (z j) (c j) (slack j) < 1)
    (charge : ∀ j < d, limit (N j) (n j) ≤ N (j+1)) : minimum d ≤ N d :=
  growth_of_caps N n initial (fun j hj => retry_floor (useful j hj)) charge

theorem double_exponential (j : ℕ) : 2^(2^j-1) ≤ minimum j := by
  induction j with
  | zero => decide
  | succ j ih =>
    have pos : 0 < 2^j := Nat.pow_pos (by decide)
    have exponent : 2^(j+1)-1 = 1+(2^j-1)*2 := by rw [pow_succ]; omega
    rw [exponent,pow_add,pow_mul,pow_one]
    calc
      2*(2^(2^j-1))^2 ≤ 2*(minimum j)^2 := by gcongr
      _ ≤ minimum (j+1) := by
        change 2*(minimum j)^2 ≤ 3*minimum j+1+minimum j*(2*minimum j)
        nlinarith

theorem room_threshold : minimum 7 < Params.v1Modulus^5 ∧ Params.v1Modulus^5 ≤ minimum 8 := by
  decide +kernel

theorem minimum_mono : Monotone minimum := by
  apply monotone_nat_of_le_succ
  intro j
  change minimum j ≤ 3*minimum j+1+minimum j*(2*minimum j)
  omega

theorem room_iff (j : ℕ) : minimum j < Params.v1Modulus^5 ↔ j < 8 := by
  constructor
  · intro room
    by_contra! large
    exact (not_lt_of_ge (room_threshold.2.trans (minimum_mono large))) room
  · intro small
    exact lt_of_le_of_lt (minimum_mono (show j ≤ 7 by omega)) room_threshold.1

theorem loss_of_large (N n m k u z c slack : ℕ) (large : Params.v1Modulus^2 ≤ N) :
    1 ≤ totalLoss N n m k u z c slack := by
  have nonzero : 0 < (Params.v1Modulus:ℝ)^2 := by norm_num [Params.v1Modulus]
  have le : (Params.v1Modulus:ℝ)^2 ≤ (N:ℝ) := by exact_mod_cast large
  have one : 1 ≤ (N:ℝ)*(27/(Params.v1Modulus:ℝ)^2) := by
    rw [mul_div_assoc',le_div_iff₀ nonzero]
    linarith
  exact one.trans ((le_add_of_nonneg_left (by positivity)).trans (loss_terms _ _ _ _ _ _ _ _))

theorem loss_at_seven (N n m k u z c slack : ℕ → ℕ) (initial : 1 ≤ N 0)
    (useful : ∀ j < 7, totalLoss (N j) (n j) (m j) (k j) (u j) (z j) (c j) (slack j) < 1)
    (charge : ∀ j < 7, limit (N j) (n j) ≤ N (j+1)) :
    1 ≤ totalLoss (N 7) (n 7) (m 7) (k 7) (u 7) (z 7) (c 7) (slack 7) := by
  have floor := growth N n m k u z c slack initial useful charge
  have qle : Params.v1Modulus^2 ≤ minimum 7 := by decide +kernel
  exact loss_of_large _ _ _ _ _ _ _ _ (qle.trans floor)

theorem loss_at_three (N n m k u z c slack : ℕ → ℕ) (initial : 2^16 ≤ N 0)
    (useful : ∀ j < 3, totalLoss (N j) (n j) (m j) (k j) (u j) (z j) (c j) (slack j) < 1)
    (charge : ∀ j < 3, limit (N j) (n j) ≤ N (j+1)) :
    1 ≤ totalLoss (N 3) (n 3) (m 3) (k 3) (u 3) (z 3) (c 3) (slack 3) := by
  have step (j : ℕ) (jh : j < 3) (v : ℕ) (h : v ≤ N j) : 2*v^2 ≤ N (j+1) :=
    (Nat.mul_le_mul_left 2 (Nat.pow_le_pow_left h 2)).trans (next_floor (useful j jh) (charge j jh))
  have h₁ := step 0 (by decide) _ initial
  have h₂ := step 1 (by decide) _ h₁
  have h₃ := step 2 (by decide) _ h₂
  exact loss_of_large _ _ _ _ _ _ _ _ ((by decide +kernel : Params.v1Modulus^2 ≤
    2*(2*(2*(2^16)^2)^2)^2).trans h₃)

theorem checked_loss_at_three (a : AdaptiveFoldGame.Application) (seed : List UInt8)
    (N n m k u z c slack : ℕ → ℕ) (initial : 35 * CheckpointVerifierBudget.rowCost a seed ≤ N 0)
    (useful : ∀ j < 3, totalLoss (N j) (n j) (m j) (k j) (u j) (z j) (c j) (slack j) < 1)
    (charge : ∀ j < 3, limit (N j) (n j) ≤ N (j+1)) :
    1 ≤ totalLoss (N 3) (n 3) (m 3) (k 3) (u 3) (z 3) (c 3) (slack 3) := by
  apply loss_at_three N n m k u z c slack _ useful charge
  unfold CheckpointVerifierBudget.rowCost at initial
  omega

theorem no_nine_useful (N n m k u z c slack : ℕ → ℕ)
    (charge : ∀ j < 8, limit (N j) (n j) ≤ N (j+1)) :
    ¬∀ j < 9, totalLoss (N j) (n j) (m j) (k j) (u j) (z j) (c j) (slack j) < 1 := by
  intro useful
  have first := charge 0 (by decide)
  have nonzero : 1 ≤ N 1 := (show 1 ≤ limit (N 0) (n 0) by unfold limit; omega).trans first
  have contradiction := loss_at_seven (fun j => N (j+1)) (fun j => n (j+1)) (fun j => m (j+1))
    (fun j => k (j+1)) (fun j => u (j+1)) (fun j => z (j+1)) (fun j => c (j+1)) (fun j => slack (j+1))
    nonzero (fun j hj => useful (j+1) (by omega)) (fun j hj => charge (j+1) (by omega))
  exact (not_lt_of_ge contradiction) (useful 8 (by decide))

theorem no_room_at_eight (N n : ℕ → ℕ) (initial : 1 ≤ N 0)
    (caps : ∀ j < 8, N j ≤ n j) (charge : ∀ j < 8, limit (N j) (n j) ≤ N (j+1)) :
    Params.v1Modulus^5 ≤ N 8 :=
  room_threshold.2.trans (growth_of_caps N n initial caps charge)

end ProtogaLattice.Exec.IVC.CheckpointBudgetFloor
