import ProtogaLattice.Proofs.History.Recovery.Base.Suffix

/-! # Closing the earliest step of a replayed clear history at the deployed permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseCompletion
open AdaptiveFoldGame CheckpointReachedPair CheckpointHistoryReplay CheckpointBlockWork CheckpointPermutation
  CheckpointVerifierBudget CheckpointBlockChosen CheckpointBlockLeaf HistoryChainSoundness
  InitialHistoryRecord AdaptiveChildStage LaneCost Protocols.IVC OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1

variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed
local notation "pinned" => CheckpointDeployedWorld.world

def complete (p : Pending setup.lane.types) : Option (Extraction setup.lane.types) :=
  match p with
  | .done e => some e
  | .fold 1 z0 zi ws f => CheckpointBaseSuffix.finish setup.app seed z0 zi ws f
  | .fold _ _ _ _ _ => none

theorem complete_valid (r : State setup) (inv : Invariant 1 ⟨setup,r⟩)
    (range : r.1.steps < Params.v1Modulus) (e : Extraction setup.lane.types) (hit : complete setup r.2 = some e) :
    e.Valid setup.lane.scheme (setup.app.relation seed) r.1 ∧ counterSafe (.done e) := by
  obtain ⟨cl,pend⟩ := r
  obtain ⟨reach,good⟩ := inv
  cases pend with
  | done v =>
    cases Option.some.inj hit
    exact ⟨good,reachedCounterSafe setup.app seed _ range reach⟩
  | fold i z0 zi ws f =>
    have one : i = 1 := Nat.le_antisymm good.2.1 good.1
    subst i
    exact CheckpointBaseSuffix.valid _ _ _ _ _ _ _ _ good e hit

theorem complete_miss (r : State setup) (inv : Invariant 1 ⟨setup,r⟩) (miss : complete setup r.2 = none) :
    ∃ z0 zi ws f, r.2 = .fold 1 z0 zi ws f ∧ f.folds = 0 ∧
      setup.lane.dk.cs.satC (pubZC setup.lane.lay setup.lane.dk.cs f.fresh.2
        (CheckpointBaseOpening.recover setup.app seed f)) = false := by
  obtain ⟨cl,p⟩ := r
  cases p with
  | done e => cases miss
  | fold i z0 zi ws f =>
    have good := inv.2
    have one : i = 1 := Nat.le_antisymm good.2.1 good.1
    subst i
    have base : f.folds = 0 := Nat.add_right_cancel (show f.folds + 1 = 0 + 1 from good.2.2.2.1)
    refine ⟨z0,zi,ws,f,rfl,base,?_⟩
    let p : FinalProof setup.lane.types setup.lane.types.RunningWitness := ⟨f.running,f.fresh,f.proof,f.witness⟩
    have same : CheckpointBaseOpening.fromProof setup.app seed p = CheckpointBaseOpening.recover setup.app seed f :=
      CheckpointBaseOpening.fromProof_eq _ _ f base
    apply Bool.eq_false_iff.mpr
    intro sat
    have check : CheckpointBaseCircuit.satisfies setup.app seed p = true := by
      unfold CheckpointBaseCircuit.satisfies
      rw [same]; exact sat
    let original := CheckpointBaseSuffix.claim setup.app seed z0 zi f
    have reads := (CheckpointBaseCircuit.returned setup.app seed original rfl).2 ⟨p,rfl,check⟩
    obtain ⟨e,hit⟩ := Option.isSome_iff_exists.mp reads
    change (CheckpointBaseCircuit.read setup.app seed original).map (CheckpointBaseSuffix.append (T := setup.lane.types) ws) = none at miss
    rw [hit,Option.map_some] at miss
    cases miss

variable (schedule : ℕ → Limits) (cutoff : ℕ → ℕ)

theorem preserved (d : ℕ) (stage : Stage setup) (coins : Tapes schedule d)
    (start : Invariant (d+1) (stateAt setup stage pinned))
    (opened : ¬CheckpointCappedHistory.occurs setup schedule cutoff (CheckpointCappedHistory.missed setup)
      d stage coins pinned) :
    Invariant 1 (stateAt setup (CheckpointCappedHistory.finish setup schedule cutoff d stage coins) pinned) := by
  induction d generalizing stage with
  | zero => exact start
  | succ d ih =>
    obtain ⟨b,rest⟩ := coins
    have fresh := CheckpointCappedStage.step_opens setup (schedule d) stage (cutoff d) b pinned (d+2) start
      (by rintro ⟨f,_,ok,failed⟩; exact failed (CheckpointDeployedWorld.checked _ _ f ok)) (fun bad => opened (.inl bad))
    apply ih _ rest _ (fun bad => opened (.inr bad))
    rw [CheckpointCappedStage.next_value]
    exact HistoryChainSoundness.next start fresh

theorem deployed (d : ℕ) (A : CheckpointClearHistory.Producer setup) (coins : Tapes schedule d) :
    let claim := CheckpointClearHistory.original setup A pinned
    let start := CheckpointClearHistory.start setup A
    let final := stateAt setup (CheckpointCappedHistory.finish setup schedule cutoff d start coins) pinned
    claim.steps ≤ d+1 → clearAccepts setup.app seed claim →
    (¬CheckpointCappedHistory.occurs setup schedule cutoff (CheckpointCappedHistory.missed setup) d start coins pinned) →
    ∀ e, complete setup final.2.2 = some e → e.Valid setup.lane.scheme (setup.app.relation seed) claim ∧ counterSafe (.done e) := by
  intro claim start final within ok opened e hit
  have init := HistoryChainSoundness.initial ⟨setup,claim⟩ within ok
  have first := CheckpointClearHistory.start_value setup A pinned
  rw [← first] at init
  have inv := preserved setup schedule cutoff d start coins init opened
  have same := CheckpointCappedHistory.same_claim setup schedule cutoff d start coins pinned
  have origin := congrArg Prod.fst (eq_of_heq (Sigma.mk.inj first).2)
  have heq := same.trans origin
  change final.2.1 = claim at heq
  have cap := ClearVerifierDepth.accepted_steps setup.app seed claim ok
  have range : final.2.1.steps < Params.v1Modulus := by rw [heq]; exact lt_of_le_of_lt cap (by decide)
  have valid := complete_valid setup final.2 inv range e hit
  exact ⟨heq ▸ valid.1,valid.2⟩

attribute [local irreducible] complete CheckpointCappedHistory.finish CheckpointBaseOpening.recover

theorem classify (d : ℕ) (A : CheckpointClearHistory.Producer setup) (coins : Tapes schedule d) :
    let claim := CheckpointClearHistory.original setup A pinned
    let start := CheckpointClearHistory.start setup A
    let final := stateAt setup (CheckpointCappedHistory.finish setup schedule cutoff d start coins) pinned
    claim.steps ≤ d+1 → clearAccepts setup.app seed claim →
    (∃ e, complete setup final.2.2 = some e ∧ e.Valid setup.lane.scheme (setup.app.relation seed) claim ∧ counterSafe (.done e)) ∨
    CheckpointCappedHistory.occurs setup schedule cutoff (CheckpointCappedHistory.missed setup) d start coins pinned ∨
    (∃ z0 zi ws f, final.2.2 = .fold 1 z0 zi ws f ∧ f.folds = 0 ∧
      setup.lane.dk.cs.satC (pubZC setup.lane.lay setup.lane.dk.cs f.fresh.2
        (CheckpointBaseOpening.recover setup.app seed f)) = false) := by
  intro claim start final within ok
  by_cases missed : CheckpointCappedHistory.occurs setup schedule cutoff (CheckpointCappedHistory.missed setup) d start coins pinned
  · exact Or.inr (Or.inl missed)
  cases hit : complete setup final.2.2 with
  | some e => exact Or.inl ⟨e,rfl,deployed setup schedule cutoff d A coins within ok missed e hit⟩
  | none =>
    have init := HistoryChainSoundness.initial ⟨setup,claim⟩ within ok
    rw [← CheckpointClearHistory.start_value setup A pinned] at init
    exact Or.inr (Or.inr (complete_miss setup final.2 (preserved setup schedule cutoff d start coins init missed) hit))

end ProtogaLattice.Exec.IVC.CheckpointBaseCompletion
