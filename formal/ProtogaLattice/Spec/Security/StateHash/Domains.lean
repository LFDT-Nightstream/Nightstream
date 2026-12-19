import ProtogaLattice.Spec.Security.StateHash.FramedStateHash

/-!
# Message lengths at the two DR-008 domains used by state-hash binding
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Circuit Protocols.IVC

theorem acc_words (a : FramedStateHash.Running) : (laneAccElems 2 a).length = 1978 := by
  have bytes : (laneAccBytes a).length = 15824 := by rw [LaneCost.accumulator_size]
  rw [laneAccBytes_eq,length_bytesOfElems] at bytes
  omega

theorem state_words (seed : List UInt8) (a : Application) (x : HashInput (a.lane seed).types) :
    ((a.lane seed).stateElems x).length = 17 := by
  simp only [LaneIVC.stateElems,laneXof_digest (a.lane seed) rfl,laneAccDigest,length_hash,List.length_append,
    List.length_singleton,List.length_ofFn]
  rfl

theorem spongePair_width (seed : List UInt8) (a : Application)
    (x y : HashInput (a.lane seed).types) : (spongePair (a.lane seed) x y).AtDomainWidth := by
  unfold spongePair
  split
  · exact ⟨acc_words x.running,acc_words y.running⟩
  · exact ⟨state_words seed a x,state_words seed a y⟩

def domainCollision := spongeWins

theorem stateCollisionChance {bits : ℕ → ℕ} (wire : Wire) (enc : Encoding SpongePair)
    (A : Run bits) :
    evidenceChance 32 A (collisionWins wire) ≤
      evidenceChance 32 (projectEvidence (spongeOutput wire enc) A) (spongeWins enc) := by
  apply projectedChance
  rintro seed out ⟨a, x, y, read, hx, hy, ne, hash⟩
  refine ⟨spongePair (a.lane seed) x y, ?_, spongePair_width seed a x y,
    spongePair_wins (a.lane seed) rfl rfl rfl rfl x y hx hy ne hash⟩
  simp only [spongeOutput, read]
  exact (enc.canonical _ _).mpr rfl

theorem stateHash_of_sponge (wire : Wire) (enc : Encoding SpongePair)
    (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (spongeOutput wire enc) attack primitive)
    (hard : BoundedSuccess (spongeWins enc) primitive δ) :
    BoundedSuccess (collisionWins wire) attack δ :=
  fun bits A adm => (stateCollisionChance wire enc A).trans (hard bits _ (cost bits A adm))

theorem stateHash_of_domainCollision (wire : Wire) (enc : Encoding SpongePair)
    (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (spongeOutput wire enc) attack primitive)
    (hard : BoundedSuccess (domainCollision enc) primitive δ) :
    BoundedSuccess (collisionWins wire) attack δ :=
  stateHash_of_sponge wire enc attack primitive δ cost hard

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
