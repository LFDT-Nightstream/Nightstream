import ProtogaLattice.Proofs.History.Checkpoint.Replay.Checked.History

/-! # Charging exhausted retry batches against the submitted history length -/

namespace ProtogaLattice.Exec.IVC.CheckpointMissCount
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointCheckedHistory CheckpointReachedPair
  HistoryChainSoundness InitialHistoryRecord CheckpointPermutation OracleComp OracleSpec Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (key : KeyInput) (schedule : ℕ → CheckpointHistoryReplay.Limits) (cap attempts : ℕ → ℕ)
local notation "world" => CheckpointDeployedWorld.world

noncomputable def misses : (d : ℕ) → Stage key → Coins schedule attempts d → ℕ
  | 0,_,_ => 0
  | d+1,stage,(b,rest) => (if (CheckpointCheckedStage.output key stage (schedule d) (cap d) (attempts d) b).isNone then 1 else 0) + misses d (CheckpointCheckedStage.next key stage (schedule d) (cap d) (attempts d) b) rest

noncomputable def meanMisses : (d : ℕ) → Stage key → ℝ
  | 0,_ => 0
  | d+1,stage => CheckpointCheckedStage.loss key stage (schedule d) (cap d) (attempts d) +
    𝔼 b, meanMisses d (CheckpointCheckedStage.next key stage (schedule d) (cap d) (attempts d) b)

theorem mean (d : ℕ) (stage : Stage key) :
    (𝔼 t, (misses key schedule cap attempts d stage t : ℝ)) = meanMisses key schedule cap attempts d stage := by
  induction d generalizing stage with
  | zero => simp [misses,meanMisses]
  | succ d ih =>
    let stat := fun t => (misses key schedule cap attempts (d+1) stage t : ℝ)
    have split : (𝔼 t, stat t) = 𝔼 b, 𝔼 rest, stat (b,rest) :=
      (congrArg (fun S => S.expect stat) univ_product_univ.symm).trans (expect_product _ _ stat)
    change (𝔼 t, stat t) = _
    rw [split,meanMisses,←CheckpointCheckedStage.exhaustion,←expect_add_distrib]
    apply expect_congr rfl
    intro b _
    simp only [stat,misses,Nat.cast_add,expect_add_distrib,Fintype.expect_const,ih]
    split <;> rfl

theorem remaining (d k : ℕ) (stage : Stage key) (t : Coins schedule attempts d)
    (inv : Invariant k (stateAt key stage world)) :
    Invariant (k - (d - misses key schedule cap attempts d stage t))
      (stateAt key (finish key schedule cap attempts d stage t) world) := by
  induction d generalizing stage k with
  | zero => simpa [misses,finish] using inv
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    let next := CheckpointCheckedStage.next key stage (schedule d) (cap d) (attempts d) b
    let m := misses key schedule cap attempts d next rest
    cases hit : CheckpointCheckedStage.output key stage (schedule d) (cap d) (attempts d) b with
    | none =>
      have safe := CheckpointCheckedStage.safe_step key stage (schedule d) (cap d) k (attempts d) b inv
      have arithmetic : k - (d + 1 - (1+m)) = k - (d-m) := by omega
      simpa only [misses,hit,Option.isNone_none,ite_true,finish,arithmetic,next,m] using ih k next rest safe
    | some o =>
      have h : Invariant (k-1) (stateAt key next world) := by
        cases k with
        | zero => exact CheckpointCheckedStage.safe_step key stage (schedule d) (cap d) 0 (attempts d) b inv
        | succ k => exact CheckpointCheckedStage.preserves key stage (schedule d) (cap d) k (attempts d) b inv (by rw [hit]; rfl)
      have bounded : m ≤ d := by
        suffices bound : ∀ j (s : Stage key) (u : Coins schedule attempts j), misses key schedule cap attempts j s u ≤ j from bound d next rest
        intro j
        induction j with
        | zero => intros; exact le_rfl
        | succ j hj =>
          intro s ⟨x,xs⟩
          have := hj (CheckpointCheckedStage.next key s (schedule j) (cap j) (attempts j) x) xs
          simp only [misses]; split <;> omega
      have arithmetic : k - (d+1-m) = k-1-(d-m) := by omega
      simp only [misses,hit,Option.isNone_some,Bool.false_eq_true,ite_false,zero_add,finish]
      change Invariant (k-(d+1-m)) _
      rw [arithmetic]
      exact ih (k-1) next rest h

variable (A : CheckpointClearHistory.Producer key)
local notation "claim" => CheckpointClearHistory.original key A world
local notation "first" => CheckpointClearHistory.start key A
local notation "out" => fun t => evalWithAnswerFn (answers world) (simulateQ (lower key.app (List.ofFn key.seed))
  (CheckpointCheckedHistory.run key schedule cap attempts A t))

attribute [local irreducible] finish in
theorem stalled_from (inv : Invariant (claim).steps (record ⟨key,claim⟩)) (t : Coins schedule attempts 64)
    (empty : out t = none) : 65 - (claim).steps ≤ misses key schedule cap attempts 64 first t := by
  rw [←CheckpointClearHistory.start_value] at inv
  have good := (remaining key schedule cap attempts 64 (claim).steps first t inv).2
  have hit := (run_value key schedule cap attempts A t).symm.trans empty
  let pending := (stateAt key (finish key schedule cap attempts 64 first t) world).2.2
  change pending.Good _ _ _ _ at good
  change result pending = none at hit
  cases hp : pending with
  | done => rw [hp] at hit; cases hit
  | fold i z0 zi ws f =>
    rw [hp] at good
    have lo := good.1
    have hi := good.2.1
    omega

theorem stalled (accepted : clearAccepts key.app (List.ofFn key.seed) claim) (t : Coins schedule attempts 64)
    (empty : out t = none) : 65 - (claim).steps ≤ misses key schedule cap attempts 64 first t :=
  stalled_from key schedule cap attempts A (HistoryChainSoundness.initial _ (le_refl _) accepted) t empty

theorem loss (accepted : clearAccepts key.app (List.ofFn key.seed) claim) :
    (𝔼 t : Coins schedule attempts 64, if (out t).isNone then (1:ℝ) else 0) ≤
      meanMisses key schedule cap attempts 64 first / (65 - (claim).steps : ℕ) := by
  have bound := ClearVerifierDepth.accepted_steps key.app (List.ofFn key.seed) claim accepted
  have positive : 0 < 65 - (claim).steps := by omega
  apply (le_div_iff₀ (by exact_mod_cast positive)).2
  rw [expect_mul,←mean]
  apply expect_le_expect
  intro t _
  cases h : out t with
  | none =>
    simp only [Option.isNone_none,ite_true,one_mul]
    exact_mod_cast stalled key schedule cap attempts A accepted t h
  | some =>
    simp only [Option.isNone_some,Bool.false_eq_true,ite_false,zero_mul]
    exact Nat.cast_nonneg _

end ProtogaLattice.Exec.IVC.CheckpointMissCount
