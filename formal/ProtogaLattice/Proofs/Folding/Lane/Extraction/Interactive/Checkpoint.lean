import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.CriticalPair

/-! # Binding two independently produced checkpoint certificates

Akita, ePrint 2026/1983, Definition 10.16(vi). -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C

structure Certificate (seed : List UInt8) (s : Statement seed) where
  prover : Strategy
  pre : Prefix
  c : ↥C
  d : ↥C
  distinct : c.val ≠ d.val
  first : acceptLast seed s prover pre c.val
  second : acceptLast seed s prover pre d.val

variable {seed : List UInt8} {s : Statement seed} (x y : Certificate seed s)

def response (r : Fin 1 → R) :=
  ((x.prover.fold fun _ => x.pre.1).out x.pre.2.1 x.pre.2.2 r).w

noncomputable def candidate :=
  bindExtract x.prover x.pre.1 x.pre.2.1 x.pre.2.2 x.c.val x.d.val

noncomputable def discrepancy (r : ↥C) :=
  Candidate.fromThree x.c.val x.d.val r.val (response x (fun _ => x.c.val))
    (response x (fun _ => x.d.val)) (response y (fun _ => r.val))

noncomputable def collision :=
  if discrepancy x y y.c = 0 then discrepancy x y y.d else discrepancy x y y.c

set_option maxRecDepth 3000 in
theorem unit : IsUnit (x.c.val - x.d.val) :=
  Params.nega64ChallengeSet.isUnit_sub _ x.c.property _ x.d.property x.distinct

theorem cleared (r : ↥C) :
    rewindCollision (response x) (fun _ => x.c.val) (fun _ => x.d.val) (fun _ => r.val)
      (response y (fun _ => r.val)) = discrepancy x y r :=
  Candidate.cleared _ _ _ _ _ (unit x)

theorem agree (a : discrepancy x y y.c = 0) (b : discrepancy x y y.d = 0) :
    candidate x = candidate y := by
  rw [←cleared] at a b
  exact (rewindExtract_one_of_collision (w := response x) (w₂ := response y)
    (c := fun _ => x.c.val) (c' := fun _ => x.d.val)
    (c₂ := fun _ => y.c.val) (c₂' := fun _ => y.d.val) (unit x) (unit y) a b).symm

set_option maxRecDepth 3000 in
theorem short (r : ↥C) (ok : acceptLast seed s y.prover y.pre r.val)
    (nonzero : discrepancy x y r ≠ 0) : concreteBreak seed s (discrepancy x y r) := by
  rw [←cleared] at nonzero ⊢
  have sol := (rewindCollision_one_spec (w := response x)
    (c := fun _ => x.c.val) (c' := fun _ => x.d.val) (c'' := fun _ => r.val)
    (w'' := response y (fun _ => r.val)) Params.nega64ChallengeSet
    x.c.property x.d.property r.property x.distinct
    x.first.isAffOpening x.second.isAffOpening ok.isAffOpening).resolve_left nonzero
  exact ⟨sol.1,sol.2.1,sol.2.2.trans (by
    change 6 * 128 * (8192 + (64 - (s.2.folds+1))*128) ≤ 16777216
    omega)⟩

theorem binding (different : candidate x ≠ candidate y) :
    concreteBreak seed s (collision x y) := by
  unfold collision
  split
  next a => exact short x y y.d y.second fun b => different (agree x y a b)
  next a => exact short x y y.c y.first a

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
