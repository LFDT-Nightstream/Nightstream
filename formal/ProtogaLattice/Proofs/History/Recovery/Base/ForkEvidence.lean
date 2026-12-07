import ProtogaLattice.Proofs.History.Recovery.Base.Comparison
import ProtogaLattice.Proofs.History.Recovery.Base.Circuit

/-! # Primitive evidence from replay on a failed one-step circuit assignment -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseForkEvidence
open Protocols.IVC AdaptiveFoldGame CheckpointBaseOpening
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
variable (z0 zn : (a.lane seed).types.State)

def expected : HashInput (a.lane seed).types := ⟨(a.lane seed).ppElems,1,z0,zn,f.running⟩

def output (o : Opening (2^19)) : SpongePair ⊕ (a.lane seed).types.Break :=
  match o with
  | .inr b => .inr b
  | .inl (_,w) =>
    let io := (a.relation seed).read w
    let x := expected a seed f z0 zn
    let y := io.1.next io.2
    letI : Decidable (y = x) := PhysicalPendingUpdate.hashInputEquality a seed y x
    if y = x then .inr (CheckpointBaseComparison.difference a seed f w)
    else .inl (spongePair (a.lane seed) x y)

def Wins : SpongePair ⊕ (a.lane seed).types.Break → Prop
  | .inl pair => pair.Wins
  | .inr b => (a.relation seed).breaks b

theorem canonical {T : Types} (S : Scheme T) (inp : Input T) (out : Output T) (first last : T.State)
    (U : T.Running) (tr : S.Transition inp out) (same : inp.next out = ⟨S.key,1,first,last,U⟩) : U = S.default := by
  simp only [Input.next,HashInput.mk.injEq] at same
  obtain ⟨_,it,_,_,hU⟩ := same
  rcases tr.2.2.2 with ⟨_,_,base⟩ | ⟨pos,_,_⟩
  · exact hU.symm.trans base
  · omega

theorem branches {α : Type} (P : α → Prop) (b : Prop) [Decidable b] (x y : α)
    (left : b → P x) (right : ¬b → P y) : P (if b then x else y) := by split <;> apply_assumption <;> assumption

attribute [local irreducible] Wins PhysicalPendingUpdate.hashInputEquality
set_option maxRecDepth 5000 in
theorem verified (o : Opening (2^19)) (opened : f.Extracted (a.relation seed) o)
    (accepted : f.Accepted (a.scheme seed) (a.relation seed))
    (digest : (a.scheme seed).out f.fresh = (a.scheme seed).hash (expected a seed f z0 zn))
    (nz : RqC.toRq ((a.lane seed).foldChallenge f) ≠ 0)
    (miss : (a.lane seed).dk.cs.satC (pubZC (a.lane seed).lay (a.lane seed).dk.cs
      f.fresh.2 (recover a seed f)) = false) :
    Wins a seed (output a seed f z0 zn o) := by
  cases o with
  | inr b => unfold Wins; exact opened
  | inl pair =>
    obtain ⟨W,w⟩ := pair
    have fresh : (a.relation seed).fresh f.fresh w := opened.2
    have circuit := ReachableTerminal.circuit a seed f.fresh w fresh
    unfold output
    dsimp only
    let y := ((a.relation seed).read w).1.next ((a.relation seed).read w).2
    let x := expected a seed f z0 zn
    apply @branches _ (Wins a seed) (y = x) (PhysicalPendingUpdate.hashInputEquality a seed y x) (.inr (CheckpointBaseComparison.difference a seed f w)) (.inl (spongePair (a.lane seed) x y))
    · intro same
      unfold Wins
      have init := canonical (a.scheme seed) _ _ z0 zn f.running circuit.1 same
      have ne : recover a seed f ≠ w := by
        intro eq
        rw [eq] at miss
        exact Bool.noConfusion (miss.symm.trans fresh.2.2)
      exact CheckpointBaseComparison.mismatch a seed f w accepted (by rw [init]; rfl)
        fresh.1 fresh.2.1 nz ne
    · intro same
      unfold Wins
      exact spongePair_wins (a.lane seed) rfl rfl rfl rfl _ _ (by change 1 < Params.v1Modulus; decide)
        (freshCounter a seed (u := f.fresh) (w := w) fresh) (Ne.symm same) (digest.symm.trans (circuit.2.trans circuit.1.2.2.1))

open CheckpointReachedPair LaneCost CheckpointHistoryReplay Fintype Finset
local notation "pinned" => CheckpointDeployedWorld.world

open scoped BigOperators Classical in
theorem replay (setup : KeyInput) (stage : Stage setup) (c : Limits) (L : ℕ)
    (file : FoldClaim setup.lane.types) (start finish : setup.lane.types.State)
    (row : (StageProjection.split (stateAt setup stage pinned).2).2 = some file)
    (accept : file.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))
    (hash : setup.lane.scheme.out file.fresh =
      setup.lane.scheme.hash (expected setup.app (List.ofFn setup.seed) file start finish))
    (nz : RqC.toRq (setup.lane.foldChallenge file) ≠ 0)
    (bad : setup.lane.dk.cs.satC (pubZC setup.lane.lay setup.lane.dk.cs file.fresh.2
      (recover setup.app (List.ofFn setup.seed) file)) = false) :
    let report := fun bits => output setup.app (List.ofFn setup.seed) file start finish
      (CheckpointCappedStage.answer setup c stage L bits pinned)
    1 ≤ CheckpointDeployedMass.stageMass setup c stage L +
      𝔼 bits : c.Tape, (if Wins setup.app (List.ofFn setup.seed) (report bits) then (1:ℝ) else 0) := by
  classical
  intro report
  rw [← CheckpointDeployedMass.stage_exact, ← expect_add_distrib]
  rw [← Fintype.expect_const (ι := c.Tape) (1:ℝ)]
  apply expect_le_expect
  intro bits _
  by_cases missed : CheckpointCappedStage.Miss setup c stage L bits pinned
  · rw [ite_eq_left missed]
    split <;> norm_num
  · have opened : file.Extracted (setup.app.relation (List.ofFn setup.seed))
        (CheckpointCappedStage.answer setup c stage L bits pinned) := by
      by_contra fail
      exact missed ⟨file,row,CheckpointDeployedWorld.checked _ _ file accept,fail⟩
    have win := verified setup.app (List.ofFn setup.seed) file start finish _ opened accept hash nz bad
    rw [ite_eq_right missed,ite_eq_left (show Wins _ _ (report bits) from win)]
    norm_num

open InitialHistoryRecord AdaptiveChildStage
open scoped BigOperators Classical in
theorem original (setup : KeyInput) (A : CheckpointClearHistory.Producer setup)
    (c : Limits) (L : ℕ) :
    let seed := List.ofFn setup.seed
    let claim := CheckpointClearHistory.original setup A pinned
    let stage := CheckpointClearHistory.start setup A
    claim.steps = 1 → clearAccepts setup.app seed claim → CheckpointBaseCircuit.read setup.app seed claim = none →
    ∃ f, (StageProjection.split (stateAt setup stage pinned).2).2 = some f ∧
      (RqC.toRq (setup.lane.foldChallenge f) = 0 ∨
        1 ≤ CheckpointDeployedMass.stageMass setup c stage L +
          𝔼 bits : c.Tape, if Wins setup.app seed (output setup.app seed f claim.z0 claim.zn
            (CheckpointCappedStage.answer setup c stage L bits pinned)) then (1:ℝ) else 0) := by
  intro seed claim stage one ok failure
  have accepted := (setup.lane.verifyAccepts claim.steps claim.z0 claim.zn claim.proof).mp ok
  cases hp : claim.proof with
  | none => simp [Scheme.Accepts,hp,one] at accepted
  | some p =>
    simp only [Scheme.Accepts,hp,one] at accepted
    obtain ⟨_,hash,U,verified,dec⟩ := accepted
    let f : FoldClaim setup.lane.types := ⟨0,p.running,p.fresh,p.proof,U,p.decider⟩
    have pending : Pending.start setup.lane.scheme (fun _ _ w => w) claim =
        .fold 1 claim.z0 claim.zn [] f := by
      simp only [Pending.start,hp,one,verified]
      rfl
    have start := eq_of_heq (Sigma.mk.inj (CheckpointClearHistory.start_value setup A pinned)).2
    change (stateAt setup stage pinned).2 = (claim,Pending.start setup.lane.scheme (fun _ _ w => w) claim) at start
    have row : (StageProjection.split (stateAt setup stage pinned).2).2 = some f := by rw [start,pending]; rfl
    refine ⟨f,row,?_⟩
    by_cases zero : RqC.toRq (setup.lane.foldChallenge f) = 0
    · exact Or.inl zero
    · apply Or.inr
      have folded : f.Accepted setup.lane.scheme (setup.app.relation seed) := ⟨verified,
        setup.lane.finalCheck_relaxes v1LaneGamma
          (v1LaneGamma_ge setup.app.room seed setup.app.block setup.app.spans) dec⟩
      apply replay setup stage c L f claim.z0 claim.zn row folded hash zero
      have bad : CheckpointBaseCircuit.satisfies setup.app seed p = false := by
        apply Bool.eq_false_iff.mpr
        intro sat
        have returned := (CheckpointBaseCircuit.returned setup.app seed claim one).2 ⟨p,hp,sat⟩
        rw [failure] at returned
        cases returned
      have same := fromProof_eq setup.app seed f rfl
      change fromProof setup.app seed p = recover setup.app seed f at same
      unfold CheckpointBaseCircuit.satisfies at bad
      rw [same] at bad
      exact bad

end ProtogaLattice.Exec.IVC.CheckpointBaseForkEvidence
