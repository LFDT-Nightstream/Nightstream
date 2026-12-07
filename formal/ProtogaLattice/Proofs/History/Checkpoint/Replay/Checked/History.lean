import ProtogaLattice.Proofs.History.Checkpoint.Replay.Checked.Stage

/-! # Independent checked opening attempts through the original 64-stage replay -/

namespace ProtogaLattice.Exec.IVC.CheckpointCheckedHistory
open AdaptiveFoldGame Protocols.IVC HistoryAdaptiveFork.ChosenFile CheckpointReachedPair CheckpointHistoryReplay
  CheckpointBlockWork LaneCost HistoryChainSoundness InitialHistoryRecord Finset Fintype
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (key : KeyInput) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "world" => CheckpointDeployedWorld.world
local notation "seed" => List.ofFn key.seed

def Coins : ℕ → Type
  | 0 => Unit
  | d+1 => Retry.Tape (schedule d).Tape (attempts d) × Coins d

instance finite : (d : ℕ) → Fintype (Coins schedule attempts d)
  | 0 => inferInstanceAs (Fintype Unit)
  | d+1 => let _ := finite d; inferInstanceAs (Fintype (_ × Coins schedule attempts d))

instance inhabitedCoins : (d : ℕ) → Nonempty (Coins schedule attempts d)
  | 0 => inferInstanceAs (Nonempty Unit)
  | d+1 => let _ := inhabitedCoins d; inferInstanceAs (Nonempty (_ × Coins schedule attempts d))

local notation "step" => fun d stage => CheckpointCheckedStage.next key stage (schedule d) (cap d) (attempts d)
local notation "opened" => fun d stage => CheckpointCheckedStage.output key stage (schedule d) (cap d) (attempts d)

noncomputable def finish : (d : ℕ) → Stage key → Coins schedule attempts d → Stage key
  | 0,stage,_ => stage
  | d+1,stage,(t,rest) => finish d (step d stage t) rest

def complete : (d : ℕ) → Stage key → Coins schedule attempts d → Prop
  | 0,_,_ => True
  | d+1,stage,(t,rest) => (opened d stage t).isSome = true ∧ complete d (step d stage t) rest

theorem calls (d : ℕ) (stage : Stage key) (S : ℕ) (budget : MixedBound stage S) (t : Coins schedule attempts d) :
    MixedBound (finish key schedule cap attempts d stage t) (S + ∑ j ∈ range d, attempts j * cap j) := by
  induction d generalizing stage S with
  | zero => simpa [finish] using budget
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    have h := ih (step d stage b) _ (CheckpointCheckedStage.calls key stage (schedule d) (cap d) S budget (attempts d) b) rest
    simpa only [finish,sum_range_succ,add_assoc,add_left_comm,add_comm] using h

theorem preserved (d : ℕ) (stage : Stage key) (t : Coins schedule attempts d)
    (inv : Invariant d (stateAt key stage world)) (ok : complete key schedule cap attempts d stage t) :
    let final := stateAt key (finish key schedule cap attempts d stage t) world
    Invariant 0 final ∧ final.2.1 = (stateAt key stage world).2.1 := by
  induction d generalizing stage with
  | zero => exact ⟨inv,rfl⟩
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    have h := ih (step d stage b) rest (CheckpointCheckedStage.preserves key stage (schedule d) (cap d)
      d (attempts d) b inv ok.1) ok.2
    exact ⟨h.1,h.2.trans (CheckpointCheckedStage.same_claim ..)⟩

noncomputable def mass : (d : ℕ) → Stage key → ℝ
  | 0,_ => 0
  | d+1,stage => CheckpointCheckedStage.loss key stage (schedule d) (cap d) (attempts d) +
      𝔼 b, if (opened d stage b).isSome then mass d (step d stage b) else 0

open scoped Classical in
theorem mass_exact (d : ℕ) (stage : Stage key) :
    (𝔼 t : Coins schedule attempts d, if complete key schedule cap attempts d stage t then (0:ℝ) else 1) =
      mass key schedule cap attempts d stage := by
  induction d generalizing stage with
  | zero => simp [complete,mass]
  | succ d ih =>
    let stat := fun t : Coins schedule attempts (d+1) => if complete key schedule cap attempts (d+1) stage t then (0:ℝ) else 1
    have split : (𝔼 t, stat t) = 𝔼 b, 𝔼 rest, stat (b,rest) :=
      (congrArg (fun S => S.expect stat) univ_product_univ.symm).trans (expect_product _ _ stat)
    change (𝔼 t, stat t) = _
    rw [split,mass,←CheckpointCheckedStage.exhaustion,←expect_add_distrib]
    apply expect_congr rfl
    intro b _
    cases hit : opened d stage b with
    | none => simp [stat,complete,hit]
    | some o => simpa [stat,complete,hit] using ih (step d stage b)

def ValidTerminal (A : CheckpointClearHistory.Producer key) (t : Coins schedule attempts 64) : Prop :=
  let claim := CheckpointClearHistory.original key A world
  let final := stateAt key (finish key schedule cap attempts 64 (CheckpointClearHistory.start key A) t) world
  ∃ result, final.2.2 = .done result ∧ Reached key.app seed claim (.done result) ∧
    result.Valid key.lane.scheme (key.app.relation seed) claim

attribute [local irreducible] finish complete in
theorem terminal_from (A : CheckpointClearHistory.Producer key) (t : Coins schedule attempts 64)
    (initial : Invariant 64 (InitialHistoryRecord.record ⟨key,CheckpointClearHistory.original key A world⟩))
    (ok : complete key schedule cap attempts 64 (CheckpointClearHistory.start key A) t) :
    ValidTerminal key schedule cap attempts A t := by
  let claim := CheckpointClearHistory.original key A world
  let first := CheckpointClearHistory.start key A
  let final := stateAt key (finish key schedule cap attempts 64 first t) world
  have origin := CheckpointClearHistory.start_value key A world
  have inv := initial
  rw [←origin] at inv
  obtain ⟨⟨reached,good⟩,same⟩ := preserved key schedule cap attempts 64 first t inv ok
  have root := same.trans (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj origin).2))
  change final.2.1 = claim at root
  change final.2.2.Good key.lane.scheme (key.app.relation seed) 0 final.2.1 at good
  change Reached key.app seed final.2.1 final.2.2 at reached
  rw [root] at reached good
  cases h : final.2.2 with
  | fold i z0 zi ws f =>
    rw [h] at good
    exact False.elim (Nat.not_succ_le_zero 0 (good.1.trans good.2.1))
  | done e =>
    rw [h] at reached good
    exact ⟨e,h,reached,good⟩

attribute [local irreducible] finish complete in
theorem terminal (A : CheckpointClearHistory.Producer key) (t : Coins schedule attempts 64)
    (accepted : clearAccepts key.app seed (CheckpointClearHistory.original key A world))
    (ok : complete key schedule cap attempts 64 (CheckpointClearHistory.start key A) t) :
    ValidTerminal key schedule cap attempts A t :=
  terminal_from key schedule cap attempts A t
    (HistoryChainSoundness.initial ⟨key,_⟩ (ClearVerifierDepth.accepted_steps key.app seed _ accepted) accepted) ok

open scoped Classical in
theorem failure (A : CheckpointClearHistory.Producer key)
    (accepted : clearAccepts key.app seed (CheckpointClearHistory.original key A world)) :
    (𝔼 t, if ValidTerminal key schedule cap attempts A t then (0:ℝ) else 1) ≤
      mass key schedule cap attempts 64 (CheckpointClearHistory.start key A) := by
  rw [←mass_exact]
  apply expect_le_expect
  intro t _
  split
  · split <;> norm_num
  · next bad => rw [ite_eq_right (fun ok => bad (terminal key schedule cap attempts A t accepted ok))]

open CheckpointPermutation CheckpointVerifierBudget OracleComp OracleSpec
variable (A : CheckpointClearHistory.Producer key)
local notation "claim" => CheckpointClearHistory.original key A world
local notation "first" => CheckpointClearHistory.start key A
local notation "last" => finish key schedule cap attempts 64 first

def result {T : Types} : Pending T → Option (Extraction T)
  | .done e => some e
  | .fold .. => none

noncomputable def run (t : Coins schedule attempts 64) := (fun r => result r.2) <$> (last t)

theorem run_value (t : Coins schedule attempts 64) :
    evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) (run key schedule cap attempts A t)) =
      result (stateAt key (last t) world).2.2 := by
  rw [run,simulateQ_map,evalWithAnswerFn_map]; rfl

attribute [local irreducible] finish in
theorem run_calls (S : ℕ) (budget : MixedBound A S) (t : Coins schedule attempts 64) :
    MixedBound (run key schedule cap attempts A t) (S + ∑ j ∈ range 64, attempts j * cap j) :=
  (mapBudget ..).2 (calls key schedule cap attempts 64 first S (CheckpointClearHistory.start_budget key A S budget) t)

theorem safe (d k : ℕ) (stage : Stage key) (t : Coins schedule attempts d)
    (inv : Invariant k (stateAt key stage world)) :
    let final := stateAt key (finish key schedule cap attempts d stage t) world
    Invariant k final ∧ final.2.1 = (stateAt key stage world).2.1 := by
  induction d generalizing stage with
  | zero => exact ⟨inv,rfl⟩
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    have h := ih (step d stage b) rest (CheckpointCheckedStage.safe_step key stage (schedule d) (cap d) k (attempts d) b inv)
    exact ⟨h.1,h.2.trans (CheckpointCheckedStage.same_claim ..)⟩

local notation "out" => fun t => evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) (run key schedule cap attempts A t))

attribute [local irreducible] finish in
theorem returned_from (initial : Invariant 64 (InitialHistoryRecord.record ⟨key,claim⟩)) (t : Coins schedule attempts 64)
    (e : Extraction key.lane.types) (hit : out t = some e) :
    e.Valid key.lane.scheme (key.app.relation seed) claim ∧ Reached key.app seed claim (.done e) := by
  let final := stateAt key (last t) world
  have init := initial
  have origin := CheckpointClearHistory.start_value key A world
  rw [←origin] at init
  obtain ⟨inv,same⟩ := safe key schedule cap attempts 64 64 first t init
  have root := same.trans (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj origin).2))
  change final.2.1 = claim at root
  have good := inv.2
  change final.2.2.Good key.lane.scheme (key.app.relation seed) 64 final.2.1 at good
  have reached := inv.1
  change Reached key.app seed final.2.1 final.2.2 at reached
  rw [root] at reached good
  have read := (run_value key schedule cap attempts A t).symm.trans hit
  change result final.2.2 = some e at read
  cases pending : final.2.2 with
  | fold => rw [pending] at read; cases read
  | done v =>
    rw [pending] at read good reached
    cases Option.some.inj read
    exact ⟨good,reached⟩

attribute [local irreducible] finish in
theorem returned_reached (accepted : clearAccepts key.app seed claim) (t : Coins schedule attempts 64)
    (e : Extraction key.lane.types) (hit : out t = some e) :
    e.Valid key.lane.scheme (key.app.relation seed) claim ∧ Reached key.app seed claim (.done e) :=
  returned_from key schedule cap attempts A
    (HistoryChainSoundness.initial ⟨key,claim⟩ (ClearVerifierDepth.accepted_steps key.app seed claim accepted) accepted) t e hit

theorem returned (accepted : clearAccepts key.app seed claim) (t : Coins schedule attempts 64)
    (e : Extraction key.lane.types) (hit : out t = some e) :
    e.Valid key.lane.scheme (key.app.relation seed) claim ∧ counterSafe (.done e) := by
  obtain ⟨good,reached⟩ := returned_reached key schedule cap attempts A accepted t e hit
  exact ⟨good,reachedCounterSafe key.app seed _ (lt_of_le_of_lt (ClearVerifierDepth.accepted_steps key.app seed claim accepted) (by decide)) reached⟩


open scoped Classical in
theorem no_output (accepted : clearAccepts key.app seed claim) :
    (𝔼 t : Coins schedule attempts 64, if (out t).isNone then (1:ℝ) else 0) ≤
      mass key schedule cap attempts 64 first := by
  refine le_trans (expect_le_expect (s := univ) (fun t _ => ?_)) (failure key schedule cap attempts A accepted)
  by_cases valid : ValidTerminal key schedule cap attempts A t
  · rw [ite_eq_left valid]
    obtain ⟨e,done,_,_⟩ := valid
    simp only [run_value key schedule cap attempts A t,done,result]
    exact le_rfl
  · rw [ite_eq_right valid]; split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointCheckedHistory
