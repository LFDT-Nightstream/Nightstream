import ProtogaLattice.Implementation.Compression.Akita.Terminal.Pool.Patch
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Grinding

/-!
# A bijection on full permutation completions for any two admissible terminal tuples
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalWorldMap

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolFields AkitaTerminalPoolUniform
  AkitaTerminalPoolGrinding AkitaTerminalPoolPatch

abbrev Target (t : Tuple) (m : Raw) := decodeRing m = some (t.map ring)
abbrev Fiber (h : History) (x : State) (t : Tuple) := {q : World // Accepts h x workPasses (Target t) q}
abbrev Sides (h : History) (x : State) := Slice h x workPasses
abbrev Parts (h : History) (x : State) (t : Tuple) :=
  Σ s : Sides h x, Σ m : RingFiber (t.map ring), Completion h x s.val.1 s.val.2.1 s.val.2.2 m.val

def parts (h : History) (x : State) (t : Tuple) (q : Fiber h x t) : Parts h x t :=
  ⟨⟨side q.val x,q.property.2.1,q.property.2.2.1⟩,⟨message (tape q.val x),q.property.2.2.2⟩,
    ⟨q.val,q.property.1,observed q.val x⟩⟩

set_option maxRecDepth 8192 in
def restore (h : History) (x : State) (t : Tuple) (a : Parts h x t) : Fiber h x t :=
  ⟨a.2.2.val,by
    obtain ⟨ag,caps,w,msg,_⟩ := (realized_iff ..).mp a.2.2.property
    refine ⟨ag,?_,?_,?_⟩
    · rw [caps]; exact a.1.property.1
    · rw [w]; exact a.1.property.2
    · rw [msg]; exact a.2.1.property⟩

theorem restore_injective (h : History) (x : State) (t : Tuple) : Function.Injective (restore h x t) := by
  rintro ⟨a,ma,qa⟩ ⟨b,mb,qb⟩ eqn
  have qeq : qa.val=qb.val := congrArg (fun q : Fiber h x t => q.val) eqn
  have sa (s : Sides h x) (m : RingFiber (t.map ring)) (q : Completion h x s.val.1 s.val.2.1 s.val.2.2 m.val) :
      side q.val x=s.val ∧ message (tape q.val x)=m.val := by
    obtain ⟨_,caps,w,msg,u⟩ := (realized_iff ..).mp q.property
    exact ⟨Prod.ext caps (Prod.ext w u),msg⟩
  obtain ⟨s1,m1⟩ := sa a ma qa
  obtain ⟨s2,m2⟩ := sa b mb qb
  have sameSide : a=b := Subtype.ext (s1.symm.trans (qeq ▸ s2))
  subst b
  have sameRaw : ma=mb := Subtype.ext (m1.symm.trans (qeq ▸ m2))
  subst mb
  exact congrArg (Sigma.mk a) (congrArg (Sigma.mk ma) (Subtype.ext qeq))

theorem restore_parts (h : History) (x : State) (t : Tuple) (q : Fiber h x t) :
    restore h x t (parts h x t q) = q := rfl

set_option maxRecDepth 8192 in
def split (h : History) (x : State) (t : Tuple) : Fiber h x t ≃ Parts h x t where
  toFun := parts h x t
  invFun := restore h x t
  left_inv := restore_parts h x t
  right_inv a := by
    apply restore_injective h x t
    exact restore_parts h x t _

def bytesBetween (a b : Tuple) : RingFiber (a.map ring) ≃ RingFiber (b.map ring) :=
  (ringFiberEquiv a).symm.trans ((AkitaSharedPool.reprogram group AkitaTerminalPool.count a b).trans (ringFiberEquiv b))

def retarget (h : History) (x : State) (a b : Tuple) : Fiber h x a ≃ Fiber h x b :=
  (split h x a).trans ((Equiv.sigmaCongrRight fun s : Sides h x =>
    Equiv.sigmaCongr (bytesBetween a b) (fun m =>
      between h x s.val.1 s.property.1 s.val.2.1 s.val.2.2 m.val ((bytesBetween a b) m).val)).trans (split h x b).symm)

theorem continuation_law (h : History) (x : State) (a b : Tuple) (event : Fiber h x b → Prop) :
    Nat.card {q : Fiber h x a // event (retarget h x a b q)} = Nat.card {q : Fiber h x b // event q} :=
  Nat.card_congr ((retarget h x a b).subtypeEquiv (fun _ => Iff.rfl))

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalWorldMap
