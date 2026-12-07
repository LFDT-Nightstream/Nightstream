import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Binding
import ProtogaLattice.Proofs.Transcript.Encoding.Law
import ProtogaLattice.Proofs.Security.Oracle.CyclicCollision

/-!
# Rewinding the v1 final challenge in cyclic base-five order
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Cycle

open Finset Fintype RoK Math

set_option maxRecDepth 3000

local notation "C" => Params.nega64ChallengeSet.C
local notation "Q" => Params.v1Modulus

theorem count : (Finset.card C) = 5^64 := Params.card_nega64Challenges

local instance : NeZero (Finset.card C) := ⟨by rw [count]; positivity⟩

noncomputable def challenge (x : Fin (Finset.card C)) : ↥C :=
  ⟨challengeOfDigits (finFunctionFinEquiv.symm (Fin.cast count x)),challengeOfDigits_mem _⟩

theorem injective : Function.Injective challenge := by
  intro x y h
  have eq := challengeOfDigits_injective (q := Q) (N := 64) (by decide) (congrArg Subtype.val h)
  exact (Fin.cast_injective count) (finFunctionFinEquiv.symm.injective eq)

noncomputable def enumeration : Fin (Finset.card C) ≃ ↥C := Equiv.ofBijective challenge
  ((Fintype.bijective_iff_injective_and_card challenge).mpr ⟨injective,by rw [Fintype.card_fin,Fintype.card_coe]⟩)

noncomputable def rewind (p : Prefix) (first : Fin (Finset.card C)) : RewindTape :=
  (p,(challenge first).val,fun offset => (challenge (first+offset)).val)

open Classical in
noncomputable def queries (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix) (x : Fin (Finset.card C)) :=
  gameCost (acceptLast seed s pr) (rewind p x)

def wins (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix) (x : Fin (Finset.card C)) :=
  GameWins (acceptLast seed s pr) (rewind p x)

open Classical in
noncomputable def missed (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix) :=
  univ.filter fun x : Fin (Finset.card C) => acceptLast seed s pr p (challenge x).val ∧ ¬ wins seed s pr p x

theorem row_bounds (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix) :
    (∑ x : Fin (Finset.card C), queries seed s pr p x) ≤ 2*(Finset.card C) ∧ (missed seed s pr p).card ≤ 1 := by
  classical
  exact ⟨CyclicCollision.sum_cost C enumeration (acceptLast seed s pr) p,
    CyclicCollision.accepted_misses C enumeration (acceptLast seed s pr) p⟩

open Classical in
theorem second (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (x : Fin (Finset.card C)) (h : wins seed s pr p x) :
    let c := secondChallenge seed s pr (rewind p x)
    c ∈ C ∧ c ≠ (challenge x).val ∧ acceptLast seed s pr p c := by
  exact CyclicCollision.second C enumeration (acceptLast seed s pr) p x h

end ProtogaLattice.Exec.IVC.InteractiveGame.Cycle
