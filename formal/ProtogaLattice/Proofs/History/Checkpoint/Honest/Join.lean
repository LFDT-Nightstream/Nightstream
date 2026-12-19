import ProtogaLattice.Proofs.History.Checkpoint.Honest.Line

/-! # Honest endpoint interpolation excludes both collision branches -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open CheckpointBlockChosen (World)
open Math
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
open RoK
attribute [local irreducible] fitLine critical Good witness
variable (x y : Fork a seed (producer a seed ps))

theorem consistent : ¬ DigestCollision x := by
  intro bad
  exact bad.1 ((same_running a seed ps _ _ x.property.accepted).trans
    (same_running a seed ps _ _ x.property.repeated).symm)

theorem through_pair {S : Type} [CommRing S] {n : ℕ}
    (c d : S) (r w : Fin n → S) (u : IsUnit (c-d)) :
    interpolate c d (r + c • w) (r + d • w) = (r,w) := by
  unfold interpolate
  dsimp only
  rw [add_sub_add_left_eq_sub,← sub_smul,smul_smul (Ring.inverse (c-d)) (c-d) w,Ring.inverse_mul_cancel _ u,
    one_smul,add_sub_cancel_right]

noncomputable def inputs : Openings := Fin.cons (lift ps.run.w) (fun _ : Fin 1 => lift ps.w)

theorem recovers : fitLine (critical x) = inputs a seed ps := by
  let k := HistoryAdaptiveFork.checkpoint a seed x.val.first.1
  have u : IsUnit (finalValue x.val.original k - finalValue x.val.replay k) :=
    by
      have h := Params.nega64ChallengeSet.isUnit_sub _
        (value a seed x.val.original x.val.first.1).property _
        (value a seed x.val.replay x.val.first.1).property
        (fun eq => distinct x (Subtype.ext eq))
      rw [terminal,terminal] at h
      exact h
  have second := affine a seed ps _ _ x.property.repeated
  rw [← x.property.shared] at second
  have line : interpolate (finalValue x.val.original k) (finalValue x.val.replay k)
      (lift x.val.first.2) (lift x.val.second.2) = (lift ps.run.w,lift ps.w) := by
    rw [affine a seed ps _ _ x.property.accepted,second]
    exact through_pair _ _ _ _ u
  unfold fitLine critical
  dsimp only
  unfold lift at line
  rw [line]
  rfl

theorem exact_pair : witness (inputs a seed ps) = .inl (ps.run.w,ps.w) := by
  have eq (w : Vector) : (fun j => RqC.ofRq (lift w j)) = w := funext fun _ => RqC.ofRq_toRq _
  unfold witness inputs
  change Sum.inl (fun j => RqC.ofRq (lift ps.run.w j),fun j => RqC.ofRq (lift ps.w j)) = _
  rw [eq,eq]

theorem join_value (e : ReturnProof a seed) (out : joinForks x y = some e) :
    e = .inl (.inl (ps.run.w,ps.w)) := by
  have same := same_statement a seed ps _ _ _ _ y.property.accepted x.property.accepted
  rw [← join_saved,joinSaved] at out
  have clean (z : Fork a seed A) : ¬ inconsistent (saveFork z) := consistent a seed ps z
  simp only [clean] at out
  simp only [saveFork,recovers,same,exact_pair,ite_true] at out
  split at out <;> try contradiction
  split at out
  · exact (Option.some.inj out).symm
  · contradiction

end ProtogaLattice.Exec.IVC.HistoryHonest
