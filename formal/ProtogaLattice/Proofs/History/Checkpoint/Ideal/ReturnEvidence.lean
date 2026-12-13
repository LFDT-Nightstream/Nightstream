import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairVisit

/-! # Evidence from two checked forks at a common initial visit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open RoK
attribute [local irreducible] candidate Good certificate
variable {a : Application} {seed : List UInt8} {A : Producer a seed}

abbrev ReturnProof (a : Application) (seed : List UInt8) :=
  Opening (2^19) ⊕ (File a seed × File a seed)

def Proves (s : Statement seed) (e : ReturnProof a seed) : Prop :=
  match e with
  | .inl o => recovered seed s (openingEncoding.encode o)
  | .inr (f,g) => statement a seed f = s ∧ CheckpointTerminalRows.DigestCollision a seed f g

variable (x y : Fork a seed A)

def Compatible := input x = input y ∨ CheckpointTerminalRows.DigestCollision a seed x.val.first.1 y.val.first.1

noncomputable def invalidLabel : Option (Statement seed × Openings) :=
  if c : ¬DigestCollision x then
    let w := candidate (certificate x c)
    if Good seed (input x) w then none else some (input x,w)
  else none

noncomputable def joinForks : Option (ReturnProof a seed) :=
  if c : ¬DigestCollision x then
    let u := certificate x c
    if Good seed (input x) (candidate u) then some (.inl (witness (candidate u)))
    else if h : input y = input x then
      if d : ¬DigestCollision y then
        let v : Certificate seed (input x) := h ▸ certificate y d
        if candidate u = candidate v then none
        else some (.inl (breakEvidence (collision u v)))
      else some (.inr (y.val.first.1,y.val.second.1))
    else some (.inr (x.val.first.1,y.val.first.1))
  else some (.inr (x.val.first.1,x.val.second.1))

theorem join_sound (same : Compatible x y) (e : ReturnProof a seed)
    (out : joinForks x y = some e) : Proves (input x) e := by
  unfold joinForks at out
  split at out
  next c =>
    dsimp only at out
    split at out
    next good =>
      cases Option.some.inj out
      exact recovered_candidate (certificate x c) (left_checked x).1 good
    next =>
      split at out
      next eq =>
        split at out
        next d =>
          split at out
          · contradiction
          next different =>
            cases Option.some.inj out
            exact break_recovered seed _ _ (Checkpoint.binding _ _ different)
        next bad =>
          cases Option.some.inj out
          exact ⟨eq,not_not.mp bad⟩
      next ne =>
        cases Option.some.inj out
        exact ⟨rfl,Or.resolve_left same (Ne.symm ne)⟩
  next bad =>
    cases Option.some.inj out
    exact ⟨rfl,not_not.mp bad⟩

theorem transported_label {s t : Statement seed} (eq : t = s) (u : Certificate seed s)
    (v : Certificate seed t) (bad : ¬Good seed s (candidate u))
    (same : candidate u = candidate (eq ▸ v : Certificate seed s)) :
    ¬Good seed t (candidate v) ∧ (t,candidate v) = (s,candidate u) := by
  subst t
  exact ⟨same ▸ bad,congrArg (Prod.mk s) same.symm⟩

theorem join_miss (miss : joinForks x y = none) :
    (invalidLabel x).isSome = true ∧ invalidLabel y = invalidLabel x := by
  unfold joinForks at miss
  split at miss
  next c =>
    dsimp only at miss
    split at miss
    · contradiction
    next bad =>
      split at miss
      next eq =>
        split at miss
        next d =>
          split at miss
          next same =>
            obtain ⟨other,pair⟩ := transported_label eq (certificate x c) (certificate y d) bad same
            simp only [invalidLabel,dite_eq_left c,dite_eq_left d,ite_eq_right bad,ite_eq_right other,
              Option.isSome_some,pair,and_self]
          · contradiction
        · contradiction
      · contradiction
  · contradiction

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
