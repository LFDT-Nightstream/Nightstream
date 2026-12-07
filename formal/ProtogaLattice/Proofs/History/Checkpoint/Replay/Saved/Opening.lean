import ProtogaLattice.Proofs.History.Checkpoint.Replay.CollisionPrefix

/-! # Keeping the checked opening from the fold that produced a history collision -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedOpening
open Protocols.IVC AdaptiveFoldGame CheckpointPermutation CheckpointHistoryReplay CheckpointReachedPair
  CheckpointBlockWork CheckpointVerifierBudget CheckpointReachedPath CheckpointCheckedHistory
  HistoryChainSoundness LaneCost OracleComp OracleSpec Finset
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (key : KeyInput)
local notation "pinned" => CheckpointDeployedWorld.world
local notation "seed" => List.ofFn key.seed
local notation "M" => mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag key.app seed)) pinned

abbrev Saved := FoldClaim key.lane.types × key.lane.types.RunningWitness × key.lane.types.FreshWitness
abbrev Frame := State key × Option (Saved key)

noncomputable def update (r : Frame key) (out : Option (Opening (2^19))) : Frame key :=
  (CheckpointCheckedStage.applyOpening key r.1 out,
    match r.1.2,out with
    | .fold _ _ _ _ f,some (.inl pair) => some (f,pair)
    | _,_ => r.2)

variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
noncomputable def drive : (d : ℕ) → Stage key → Coins schedule attempts d → Frame key → OracleComp Mixed (Frame key)
  | 0,_,_,r => pure r
  | d+1,stage,(b,rest),r => do
    let out ← embed (CheckpointCheckedStage.selected key stage (schedule d) (cap d) (attempts d) b r.1)
    drive d (CheckpointCheckedStage.next key stage (schedule d) (cap d) (attempts d) b) rest (update key r out)

theorem drive_calls (d : ℕ) (stage : Stage key) (t : Coins schedule attempts d) (r : Frame key) :
    MixedBound (drive key schedule cap attempts d stage t r) (∑ j ∈ range d, attempts j * cap j) := by
  induction d generalizing stage r with
  | zero => exact isQueryBound_pure ..
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    rw [sum_range_succ,add_comm _ (attempts d * cap d)]
    simp only [drive]
    apply appendBudget
    · apply CheckpointPairFuel.embed_bound
      unfold CheckpointCheckedStage.selected
      split
      · exact .pure _ _
      · exact CheckpointCheckedStage.scan_bound ..
    · intro _; exact ih ..

def remembers (r : Frame key) : Prop :=
  match r.1.2 with
  | .done (.collision x y) => ∃ f W w, r.2 = some (f,W,w) ∧
      CheckpointReachedAccumulator.fromOpening key r.1.1 x y f W w
  | _ => True

theorem updated (r : Frame key) (out : Option (Opening (2^19))) (saved : remembers key r)
    (good : r.1.2.Good key.lane.scheme (key.app.relation seed) 64 r.1.1)
    (opens : ∀ o, out = some o → Opens ⟨key,r.1⟩ o) : remembers key (update key r out) := by
  rcases r with ⟨⟨root,p⟩,prev⟩
  cases out with
  | none => cases p <;> exact saved
  | some o =>
    cases p with
    | done => exact saved
    | fold i z0 zi ws f =>
      cases o with
      | inr => trivial
      | inl pair =>
        obtain ⟨W,w⟩ := pair
        change (match (Pending.fold i z0 zi ws f).advance key.lane.scheme (key.app.relation seed) (.inl (W,w)) with
          | .done (.collision x y) => ∃ g U v, some (f,W,w) = some (g,U,v) ∧
              CheckpointReachedAccumulator.fromOpening key root x y g U v
          | _ => True)
        simp only [Pending.advance]
        split_ifs <;> try trivial
        refine ⟨f,W,w,rfl,good.1,?_,rfl,good.2.2.1,rfl,good.2.2.2.1,good.2.2.2.2.1,
            opens _ rfl _ _ _ _ _ rfl,rfl,ws,good.2.2.2.2.2.2⟩
        have h : ws.length + i = root.steps := good.2.2.2.2.2.2.1
        exact h ▸ Nat.le_add_left _ _

theorem drive_value (d : ℕ) (stage : Stage key) (t : Coins schedule attempts d) (r : Frame key)
    (state : r.1 = (stateAt key stage pinned).2) (inv : Invariant 64 (stateAt key stage pinned))
    (saved : remembers key r) :
    let v := evalWithAnswerFn M (drive key schedule cap attempts d stage t r)
    v.1 = (stateAt key (finish key schedule cap attempts d stage t) pinned).2 ∧ remembers key v := by
  induction d generalizing stage r with
  | zero => exact ⟨state,saved⟩
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    simp only [drive,CheckpointCheckedHistory.finish,evalWithAnswerFn_bind]
    rw [embed_run]
    let next := CheckpointCheckedStage.next key stage (schedule d) (cap d) (attempts d) b
    let out := CheckpointCheckedStage.output key stage (schedule d) (cap d) (attempts d) b
    rw [state]
    apply ih next rest (update key r out)
    · change CheckpointCheckedStage.applyOpening key r.1 out = _
      rw [state]
      exact (eq_of_heq (Sigma.mk.inj (CheckpointCheckedStage.value ..)).2).symm
    · exact CheckpointCheckedStage.safe_step key stage (schedule d) (cap d) 64 (attempts d) b inv
    · apply updated key r out saved
      · rw [state]; exact inv.2
      · intro o h
        rw [state]
        exact CheckpointCheckedStage.opens key stage (schedule d) (cap d) (attempts d) b o h

variable (A : CheckpointClearHistory.Producer key)
local notation "first" => CheckpointClearHistory.start key A
local notation "root" => CheckpointClearHistory.original key A pinned
local notation "coins" => Coins schedule attempts 64

noncomputable def run (bits : coins) :=
  first >>= fun state => drive key schedule cap attempts 64 first bits (state,none)

theorem calls (bits : coins) (S : ℕ) (budget : MixedBound A S) :
    MixedBound (run key schedule cap attempts A bits) (S + ∑ j ∈ range 64, attempts j * cap j) :=
  appendBudget (CheckpointClearHistory.start_budget key A S budget) fun _ => drive_calls ..

theorem result (inv : Invariant 64 (InitialHistoryRecord.record ⟨key,root⟩)) (bits : coins) :
    let v := evalWithAnswerFn M (run key schedule cap attempts A bits)
    v.1 = (stateAt key (finish key schedule cap attempts 64 first bits) pinned).2 ∧ remembers key v := by
  simp only [run,evalWithAnswerFn_bind]
  have init := CheckpointClearHistory.start_value key A pinned
  rw [←init] at inv
  have state : evalWithAnswerFn M first = (stateAt key first pinned).2 := ((mixed key.app seed pinned first).1).symm
  apply drive_value key schedule cap attempts 64 first bits _ state inv
  have initial := eq_of_heq (Sigma.mk.inj init).2
  change remembers key (evalWithAnswerFn M first,none)
  rw [state]
  change remembers key (evalWithAnswerFn (answers pinned) (simulateQ (lower key.app seed) first),none)
  rw [initial]
  unfold remembers Pending.start
  cases h : (root).proof with
  | none => trivial
  | some p =>
    dsimp only
    cases key.lane.scheme.verify key.lane.scheme.key ((root).steps-1) p.running p.fresh p.proof <;> trivial

variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
local notation "P" => CheckpointClearFileProducer.producer key B
local notation "claim" => CheckpointClearHistory.original key P pinned
local notation "doneAt" => fun bits => evalWithAnswerFn (answers pinned) (simulateQ (lower key.app seed)
  (CheckpointCheckedHistory.run key schedule cap attempts P bits))

theorem captured_at (inv : Invariant 64 (InitialHistoryRecord.record ⟨key,claim⟩)) (bits : coins) (x y : HashInput key.lane.types)
    (hit : doneAt bits = some (.collision x y)) :
    let v := evalWithAnswerFn M (run key schedule cap attempts P bits)
    v.1.2 = .done (.collision x y) ∧ ∃ f W w, v.2 = some (f,W,w) ∧ CheckpointReachedAccumulator.fromOpening key claim x y f W w := by
  let v := evalWithAnswerFn M (run key schedule cap attempts P bits)
  obtain ⟨state,saved⟩ := result key schedule cap attempts P inv bits
  have last := (CheckpointCheckedHistory.run_value key schedule cap attempts P bits).symm.trans hit
  have ended : v.1.2 = .done (.collision x y) := by
    rw [show v.1 = _ from state]
    cases h : (stateAt key (finish key schedule cap attempts 64 (CheckpointClearHistory.start key P) bits) pinned).2.2 with
    | fold => rw [h] at last; cases last
    | done => rw [h] at last; exact congrArg Pending.done (Option.some.inj last)
  have init := CheckpointClearHistory.start_value key P pinned
  rw [←init] at inv
  have same := (CheckpointCheckedHistory.safe key schedule cap attempts 64 64 _ bits inv).2
  have original : v.1.1 = claim := (congrArg Prod.fst state).trans (same.trans (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj init).2)))
  change remembers key v at saved
  unfold remembers at saved
  rw [ended,original] at saved
  exact ⟨ended,saved⟩

theorem captured (inv : Invariant 64 (InitialHistoryRecord.record ⟨key,claim⟩)) (bits : coins) (x y : HashInput key.lane.types)
    (hit : doneAt bits = some (.collision x y)) :
    let v := evalWithAnswerFn M (run key schedule cap attempts P bits)
    ∃ f W w, v.2 = some (f,W,w) ∧ CheckpointReachedAccumulator.fromOpening key claim x y f W w :=
  (captured_at key schedule cap attempts B inv bits x y hit).2

end ProtogaLattice.Exec.IVC.CheckpointSavedOpening
