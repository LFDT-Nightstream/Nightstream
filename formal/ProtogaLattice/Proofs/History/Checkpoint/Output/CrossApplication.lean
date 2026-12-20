import ProtogaLattice.Proofs.History.Checkpoint.Output.Binding

/-! # Shared final digests across applications with the same public-parameter domain tag -/

namespace ProtogaLattice.Exec.IVC.CheckpointCrossApplication
open AdaptiveFoldGame Kind14History LaneCost Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

abbrev Label := (Fin Q × Fin Q) × (Fin 4 → Fin Q)

def label (s : Submission) (z : Seed) :=
  (CheckpointOutputBinding.digest s z).map (fun d => (CheckpointSeedBinding.tag s z,d))

def stateWords (s : Submission) (z : Seed) : Option (List (Fin Q)) := do
  let c ← s.read z
  let p ← c.proof
  return (s.key z).lane.stateElems (CheckpointSeedBinding.expected s z c p)

def report (s t : Submission) (z w : Seed) : Option CheckpointSeedBinding.Evidence :=
  if (s.key z).lane.ppElems = (t.key w).lane.ppElems then
    some (.inl (CheckpointSeedBinding.input s z,CheckpointSeedBinding.input t w))
  else do
    let x ← stateWords s z
    let y ← stateWords t w
    return .inr ⟨.state,x,y⟩

def reported (s t : Submission) (z w : Seed) :=
  ∃ e, report s t z w = some e ∧ CheckpointSeedBinding.wins s z e

theorem restore {n : ℕ} (words : List (Fin Q)) (size : words.length = n) :
    words = List.ofFn (fun j : Fin n => words.getD j.val 0) := by
  apply List.ext_getElem (by rw [List.length_ofFn,size])
  intro i hi hj
  simp only [List.getElem_ofFn,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,Option.getD_some]

theorem lane_hash {n : ℕ} (X : V1Lane n) (x : HashInput X.types) :
    Duplex.hash X.sponge X.stateTag (X.stateElems x) X.dk.cs.w = List.ofFn (X.stateHash x) :=
  restore _ (length_hash X.sponge X.stateTag (X.stateElems x) X.dk.cs.w)

attribute [local irreducible] Duplex.hash in
theorem state_hash (s : Submission) (z : Seed) (x : HashInput (s.key z).lane.types) :
    Duplex.hash Duplex.v1 HashDomain.state.tag ((s.key z).lane.stateElems x) 4 = List.ofFn ((s.key z).lane.scheme.hash x) := by
  let X := (s.key z).lane
  have same := lane_hash X x
  have sponge : X.sponge = Duplex.v1 := rfl
  have tag : X.stateTag = HashDomain.state.tag := rfl
  have n : X.dk.cs.w = 4 := rfl
  have h := congrArg₂ (fun tag n => Duplex.hash Duplex.v1 tag (X.stateElems x) n) tag n
  have perm := congrArg (fun p => Duplex.hash p X.stateTag (X.stateElems x) X.dk.cs.w) sponge
  exact h.symm.trans (perm.symm.trans same)

attribute [local irreducible] Duplex.hash LaneIVC.stateElems CheckpointSeedBinding.input CheckpointSeedBinding.tag LaneIVC.ppElems
theorem reports (s t : Submission) (z w : Seed) (different : z ≠ w) (v : Label)
    (lx : label s z = some v) (ly : label t w = some v)
    (left : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (right : Kind14Verifier.verifyV1 (t.key w) t.steps t.start t.finish t.file = some ()) :
    reported s t z w := by
  obtain ⟨d,h,eqn⟩ := Option.map_eq_some_iff.mp lx
  obtain ⟨e,g,eqn'⟩ := Option.map_eq_some_iff.mp ly
  have pair := eqn.trans eqn'.symm
  have tags := congrArg Prod.fst pair
  have same := congrArg Prod.snd pair
  by_cases key : (s.key z).lane.ppElems = (t.key w).lane.ppElems
  · refine ⟨.inl _,ite_eq_left key,CheckpointSeedBinding.seed_prefix s z w t different,?_⟩
    exact (CheckpointSeedBinding.pp_hash s z w t key).trans (congrArg (fun tag => Duplex.hash Duplex.v1 tag (CheckpointSeedBinding.input t w) 4) tags.symm)
  obtain ⟨c,hc,p,hp,hd⟩ := CheckpointOutputBinding.digest_read s z d h
  obtain ⟨b,hb,q,hq,he⟩ := CheckpointOutputBinding.digest_read t w e g
  let x := CheckpointSeedBinding.expected s z c p
  let y := CheckpointSeedBinding.expected t w b q
  let a := (s.key z).lane.stateElems x
  let u := (t.key w).lane.stateElems y
  have unequal : a ≠ u := by
    intro equal
    unfold a u LaneIVC.stateElems at equal
    change ((List.ofFn x.key ++ _) ++ _ ++ _ ++ _) = ((List.ofFn y.key ++ _) ++ _ ++ _ ++ _) at equal
    simp only [List.append_assoc] at equal
    exact key (List.ofFn_injective (List.append_inj equal (by simp)).1)
  have hx := (CheckpointSeedBinding.accepted_hash s z c p hc hp left).1
  have hy := (CheckpointSeedBinding.accepted_hash t w b q hb hq right).1
  have hashes := hx.symm.trans (hd.trans (same.trans (he.symm.trans hy)))
  have middle : List.ofFn ((s.key z).lane.scheme.hash x) = List.ofFn ((t.key w).lane.scheme.hash y) :=
    congrArg (fun d : Fin 4 → Fin Q => List.ofFn d) hashes
  have words : Duplex.hash Duplex.v1 HashDomain.state.tag a 4 = Duplex.hash Duplex.v1 HashDomain.state.tag u 4 :=
    (state_hash s z x).trans (middle.trans (state_hash t w y).symm)
  have won : CheckpointSeedBinding.wins s z (.inr ⟨.state,a,u⟩) :=
    ⟨⟨state_words (List.ofFn z) s.app x,state_words (List.ofFn w) t.app y⟩,unequal,words⟩
  refine ⟨.inr ⟨.state,a,u⟩,?_,won⟩
  simp only [report,ite_eq_right key,stateWords,hc,hb,Option.bind_eq_bind,Option.bind_some,hp,hq,Option.pure_def,a,u,x,y]

end ProtogaLattice.Exec.IVC.CheckpointCrossApplication
