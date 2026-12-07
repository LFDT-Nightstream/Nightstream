import ProtogaLattice.Implementation.Machines.Bytecode.ByteTime
import ProtogaLattice.Implementation.Machines.Bytecode.ByteAppend

/-!
# Composing polynomial-time byte encoders with explicit finite control
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.BytePolynomial

open Turing Protocols.IVC BytePipeline ByteTime

def Computes {α : Type} (src dst : α → List UInt8) : Prop :=
  ∃ r : Routine, ∃ p : Polynomial ℕ, ∀ x,
    Nonempty (TM2OutputsInTime r.machine (src x) (some (dst x)) (p.eval (src x).length))

variable {α β : Type} {src mid dst : α → List UInt8}

theorem fromTime {c : ℕ} {t : α → ℕ} (h : Timed c t src dst) (p : Polynomial ℕ)
    (bound : ∀ x, t x ≤ p.eval (src x).length) : Computes src dst := by
  obtain ⟨r,_,run⟩ := h.enlarge bound
  exact ⟨r,p,run⟩

theorem fromFixed {c t : ℕ} (h : Feasible c t src dst) : Computes src dst :=
  fromTime (constant h) (Polynomial.C t) fun _ => (Polynomial.eval_C ..).ge

theorem Computes.on (h : Computes src dst) (f : β → α) :
    Computes (fun x => src (f x)) (fun x => dst (f x)) := by
  obtain ⟨r,p,run⟩ := h
  exact ⟨r,p,fun x => run (f x)⟩

theorem Computes.follow (first : Computes src mid) (last : Computes mid dst) : Computes src dst := by
  obtain ⟨a,h⟩ := first
  obtain ⟨b,j⟩ := last
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  let := b.kDec
  let := b.kFin
  let := b.lFin
  let := b.vFin
  exact ⟨⟨thenRun a.program b.program⟩,Program.Computes.thenRun a.program b.program h j⟩

theorem Computes.append (left : Computes src mid) (right : Computes src dst) :
    Computes src (fun x => mid x ++ dst x) := by
  obtain ⟨a,h⟩ := left
  obtain ⟨b,j⟩ := right
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  let := b.kDec
  let := b.kFin
  let := b.lFin
  let := b.vFin
  exact ⟨⟨ByteAppend.program a.program b.program⟩,ByteAppend.computes a.program b.program h j⟩

theorem Computes.realizes (h : Computes src dst) :
    ∃ (c : ℕ) (p : Polynomial ℕ), computesWithin c src dst (fun x => p.eval (src x).length) := by
  obtain ⟨r,p,run⟩ := h
  exact ⟨controlSize r.machine,p,Timed.realizes ⟨r,le_rfl,run⟩⟩

end ProtogaLattice.Exec.IVC.LaneCost.BytePolynomial
