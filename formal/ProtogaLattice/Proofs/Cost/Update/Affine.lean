import ProtogaLattice.Implementation.IVC.Scheme.Update.Cost.Select
import ProtogaLattice.Proofs.IVC.Verifier.Key.Columns.FormCoefficient

/-!
# Composition of affine-time update machines
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Turing Protocols.IVC BytePipeline ByteTime CompilerModel

def Affine {α : Type} (src dst : α → List UInt8) : Prop :=
  ∃ c a b : ℕ, Timed c (fun x => a*(src x).length+b) src dst

namespace Affine

variable {α β : Type} {src mid dst : α → List UInt8}

theorem on (h : Affine src dst) (f : β → α) : Affine (fun x => src (f x)) (fun x => dst (f x)) := by
  obtain ⟨c,a,b,r,control,run⟩ := h
  exact ⟨c,a,b,r,control,fun x => run (f x)⟩

theorem fixed {c t : ℕ} (h : Feasible c t src dst) : Affine src dst := by
  exact ⟨c,0,t,by simpa only [Nat.zero_mul,Nat.zero_add] using constant h⟩

theorem length {a b c : ℕ} (h : Timed c (fun x => a*(src x).length+b) src dst) (x : α) :
    (dst x).length ≤ (src x).length + (a*(src x).length+b)*c := by
  obtain ⟨r,hc,run⟩ := h
  obtain ⟨step⟩ := run x
  exact (outputs_length_le r.machine step).trans (Nat.add_le_add_left (Nat.mul_le_mul_left _ hc) _)

theorem follow (h : Affine src mid) (k : Affine mid dst) : Affine src dst := by
  obtain ⟨c,a,b,h⟩ := h
  obtain ⟨c',a',b',k⟩ := k
  refine ⟨_, a+a'*(1+a*c), b+a'*b*c+b'+2, (h.thenRun k).enlarge fun x => ?_⟩
  calc a*(src x).length+b+(a'*(mid x).length+b')+2
    _ ≤ a*(src x).length+b+(a'*((src x).length+(a*(src x).length+b)*c)+b')+2 := by gcongr; exact length h x
    _ = _ := by ring

theorem append (h : Affine src mid) (k : Affine src dst) : Affine src (fun x => mid x++dst x) := by
  obtain ⟨c,a,b,h⟩ := h
  obtain ⟨c',a',b',r',_,run'⟩ := k
  have bound := length h
  obtain ⟨r,_,run⟩ := h
  let := r.kDec; let := r.kFin; let := r.lFin; let := r.vFin
  let := r'.kDec; let := r'.kFin; let := r'.lFin; let := r'.vFin
  refine ⟨_,a+a'+4+2*a*c,b+b'+2*b*c+5,⟨ByteAppend.program r.program r'.program⟩,le_rfl,fun x => ?_⟩
  obtain ⟨step⟩ := ByteAppend.run r.program r'.program _ _ _ _ _ (run x) (run' x)
  refine ⟨{step with steps_le_m:=step.steps_le_m.trans ?_}⟩
  calc a*(src x).length+b+(a'*(src x).length+b')+2*(src x).length+2*(mid x).length+5
    _ ≤ a*(src x).length+b+(a'*(src x).length+b')+2*(src x).length+2*((src x).length+(a*(src x).length+b)*c)+5 := by
      gcongr; exact bound x
    _ = _ := by ring

end Affine

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
