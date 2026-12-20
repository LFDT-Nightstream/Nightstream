import K30ChangeReadLayout
import K30ChangeOpeningReplays

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Extract (settle advance sample)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

open NightstreamFPrime.Spec.Compression.Lib (coeffPoly)

def ext (v : Replay.Ext) : E := ⟨v.c0.toZq,v.c1.toZq⟩

def values (v : Array Replay.Ext) (i : ℕ) : E := (v[i]?.map ext).getD 0

def send (claim : E) (tag : String) (v : Array Replay.Ext) : Option Send :=
  if tag ∈ ["fused.round","stage3.round","norm.sumcheck.round","tensor.sumcheck.round"] then
    if h : v.size + 1 ≤ 8 then
      some (.vector (Replay.coefficients v.size (Replay.plainPoly claim (v.toList.map ext))) h)
    else none
  else if tag = "tensor.partials" then some (.pair (values v 0) (values v 1))
  else if v.size = 1 then some (.scalar (values v 0))
  else if h : v.size ≤ 8 then some (.vector (fun i : Fin v.size => ext v[i]) h)
  else none

def Frame.slot (f : Frame) (claim : E) : Slot :=
  match f.energy, f.exts with
  | some e, _ => if h : e ≤ 3050574770 then single (.energy e h) else blank
  | none, [("norm.virtual_evaluations", v), ("range.image", w)] =>
    single (.pair (values v 0) (values w 0))
  | none, xs => fun j => xs[j.val]?.bind fun entry => send claim entry.1 entry.2

def Frame.pack (f : Frame) (claim : E) : Page := Opening.pack (f.slot claim) f.response

variable {α : Type}

def ready : Game α → Prop
  | @Game.draw _ _ _ _ _ _ => True
  | _ => False

def solving (test : E → Prop) : E := by
  classical
  exact if h : ∃ z, test z then h.choose else 0

theorem solving_eq {test : E → Prop} (claim : E) (ok : ∀ v, test v ↔ v = claim) :
    solving test = claim := by
  have pass : ∃ v, test v := ⟨claim, (ok claim).mpr rfl⟩
  unfold solving
  rw [dite_eq_left pass]
  exact (ok _).mp pass.choose_spec

def decodePage (f : Frame) (g : Game α) : Page :=
  f.pack (solving fun v => ready (settle reader (f.pack v) g 0))

theorem page_nonce (f : Frame) (g : Game α) :
    reader.nonce (decodePage f g) = f.response.val := rfl

theorem decodePage_eq (f : Frame) (g : Game α) (claim : E)
    (passes : ∀ v, ready (settle reader (f.pack v) g 0) ↔ v = claim) :
    decodePage f g = f.pack claim := by
  rw [decodePage, solving_eq claim passes]

theorem decodePage_fixed (f : Frame) (g : Game α) (fixed : ∀ v, f.slot v = f.slot 0) :
    decodePage f g = f.pack 0 := by
  unfold decodePage Frame.pack
  rw [fixed]

theorem solve_round {n : ℕ} (f : Frame) (g : Game α) (claim : E) (m : List E)
    (width : m.length = n+1)
    (round : ∀ v, ready (settle reader (f.pack v) g 0) ↔
      let poly := coeffPoly (Replay.coefficients (n+1) (Replay.plainPoly v m))
      poly.eval 0 + poly.eval 1 = claim) :
    decodePage f g = f.pack claim := by
  apply decodePage_eq
  intro v
  rw [round]
  exact iff_of_eq (congrArg (· = claim) (Replay.coefficients_plainPoly_check v width))

end
end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.solving_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.page_nonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.decodePage_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.decodePage_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.solve_round
