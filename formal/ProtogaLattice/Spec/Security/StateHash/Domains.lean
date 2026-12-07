import ProtogaLattice.Spec.Security.StateHash.FramedStateHash

/-!
# Message lengths at the two DR-008 domains used by state-hash binding
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Circuit Protocols.IVC

def HashDomain.words : HashDomain → ℕ
  | .state => 17
  | .accumulator => 1978

def SpongePair.AtDomainWidth (p : SpongePair) : Prop :=
  p.left.length = p.domain.words ∧ p.right.length = p.domain.words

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

def domainCollision (enc : Encoding SpongePair) (_ : List UInt8) (out : List Bool) : Prop :=
  ∃ p, enc.decode out = some p ∧ p.AtDomainWidth ∧ p.Wins

theorem stateHash_of_domainCollision (wire : Wire) (enc : Encoding SpongePair)
    (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (spongeOutput wire enc) attack primitive)
    (hard : BoundedSuccess (domainCollision enc) primitive δ) :
    BoundedSuccess (collisionWins wire) attack δ := by
  intro bits A admitted
  apply le_trans (projectedChance 32 A (spongeOutput wire enc) _ (domainCollision enc) ?_)
  · exact hard bits _ (cost bits A admitted)
  · rintro seed out ⟨a,x,y,read,hx,hy,ne,hash⟩
    refine ⟨spongePair (a.lane seed) x y,?_,spongePair_width seed a x y,?_⟩
    · simp only [spongeOutput,read]
      exact (enc.canonical _ _).mpr rfl
    · exact spongePair_wins (a.lane seed) rfl rfl rfl rfl x y hx hy ne hash

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
