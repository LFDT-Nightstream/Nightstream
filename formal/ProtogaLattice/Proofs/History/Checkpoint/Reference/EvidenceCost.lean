import ProtogaLattice.Proofs.History.Checkpoint.Reference.Checked

/-! # Permutation calls for checking seed-binding evidence -/

namespace ProtogaLattice.Exec.IVC.CheckpointEvidenceCost
open AdaptiveFoldGame Kind14History CheckpointChosenApplication

local notation "F" => Fin Params.v1Modulus
abbrev Program := RoK.OracleComp CheckpointPermutation.Block CheckpointPermutation.Block

def compare (tag : F × F) (x y : List F) : Program Bool :=
  if x = y then pure false else
    (RoK.Duplex.hash (Duplex.rootOf tag) x 4).bind fun left =>
      (fun right => decide (left = right)) <$> RoK.Duplex.hash (Duplex.rootOf tag) y 4

def calls (x y : List F) : ℕ :=
  if x = y then 0 else RoK.Duplex.hashCalls 12 x.length 4 + RoK.Duplex.hashCalls 12 y.length 4

theorem compare_calls (tag : F × F) (x y : List F) : (compare tag x y).QueryBound (calls x y) := by
  unfold compare calls
  split
  · exact .pure _ _
  · apply (RoK.Duplex.queryBound_hash _ _ _).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    exact fun _ _ => (RoK.Duplex.queryBound_hash _ _ _).map

theorem value (tag : F × F) (x y : List F) :
    (compare tag x y).run Duplex.v1.permute = true ↔
      x ≠ y ∧ Duplex.hash Duplex.v1 tag x 4 = Duplex.hash Duplex.v1 tag y 4 := by
  by_cases h : x = y
  · rw [compare,ite_eq_left h]
    simp [h]
    rfl
  · simp [compare,h,Duplex.hash,RoK.OracleComp.run_bind]

def check (s : Submission) (z : Seed) : CheckpointSeedBinding.Evidence → Program Bool
  | .inl (x,y) =>
    if CheckpointSeedBinding.prefixDiff 8 x y then compare (CheckpointSeedBinding.tag s z) x y else pure false
  | .inr pair =>
    if pair.left.length = pair.domain.words ∧ pair.right.length = pair.domain.words then
      compare pair.domain.tag pair.left pair.right else pure false

def evidenceCalls : CheckpointSeedBinding.Evidence → ℕ
  | .inl (x,y) => calls x y
  | .inr pair => calls pair.left pair.right

theorem checked (s : Submission) (z : Seed) (e : CheckpointSeedBinding.Evidence) :
    (check s z e).run Duplex.v1.permute = CheckpointCheckedReference.check s z e := by
  apply Bool.eq_iff_iff.mpr
  rw [CheckpointCheckedReference.check_iff]
  cases e with
  | inl pair =>
    obtain ⟨x,y⟩ := pair
    by_cases h : CheckpointSeedBinding.prefixDiff 8 x y
    · have ne : x ≠ y := fun eqn => (of_decide_eq_true h).2.2 (congrArg (List.take 8) eqn)
      simp only [check,h,ite_true,value,CheckpointSeedBinding.wins,true_and]
      exact and_iff_right ne
    · simp [check,h,CheckpointSeedBinding.wins]; rfl
  | inr pair =>
    rw [check]
    split
    next h =>
      rw [value]
      exact (and_iff_right (show pair.AtDomainWidth from h)).symm
    next h =>
      simp [CheckpointSeedBinding.wins,SpongePair.AtDomainWidth,h]; rfl

theorem budget (s : Submission) (z : Seed) (e : CheckpointSeedBinding.Evidence) :
    (check s z e).QueryBound (evidenceCalls e) := by
  cases e with
  | inl pair =>
    obtain ⟨x,y⟩ := pair
    rw [check]
    split
    · exact compare_calls _ x y
    · exact .pure _ _
  | inr pair =>
    rw [check]
    split
    · exact compare_calls _ pair.left pair.right
    · exact .pure _ _

def candidate (z w : Seed) (bytes refBytes : List Bool) := do
  let s ← Kind14Arguments.decode bytes
  let t ← Kind14Arguments.decode refBytes
  let e ← CheckpointCrossApplication.report s t z w
  return (s,e)

def collision (z w : Seed) (bytes refBytes : List Bool) : Program (Option CheckpointReferenceReporter.Result) :=
  match candidate z w bytes refBytes with
  | none => pure none
  | some (s,e) => (fun ok => if ok then some (.inl (s,z,e)) else none) <$> check s z e

theorem collision_value (z w : Seed) (bytes refBytes : List Bool) :
    (collision z w bytes refBytes).run Duplex.v1.permute = CheckpointCheckedReference.collision z w bytes refBytes := by
  unfold collision candidate CheckpointCheckedReference.collision
  cases hs : Kind14Arguments.decode bytes with
  | none => rfl
  | some s =>
    cases ht : Kind14Arguments.decode refBytes with
    | none => rfl
    | some t =>
      cases he : CheckpointCrossApplication.report s t z w with
      | none => simp [he]; rfl
      | some e => simp [he, checked]

theorem collision_calls (z w : Seed) (bytes refBytes : List Bool) :
    (collision z w bytes refBytes).QueryBound
      (((candidate z w bytes refBytes).map (fun p => evidenceCalls p.2)).getD 0) := by
  unfold collision
  cases candidate z w bytes refBytes with
  | none => exact .pure _ _
  | some p => exact (budget p.1 z p.2).map

end ProtogaLattice.Exec.IVC.CheckpointEvidenceCost
