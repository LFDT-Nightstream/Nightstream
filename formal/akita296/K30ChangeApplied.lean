import K30ChangeCircuit
import K30ChangeLedger
import K30ChangeExperiment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open Exec.Memory Protocols.Memory Protocols.Memory.Unified
open Exec.IVC.Lane.Change (Root Invocation Ends Lanes advance laneEnd laneFrames)
open AdaptiveFoldGame (Application)
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

def Programs.app (r : Programs) (c : Fin 4) : Application :=
  ⟨r.cols, r.room, r.block c, r.spans c, r.fits c⟩

structure Registration (r : Programs) where
  ledger : Ledger.Registration
  role : ∀ c, HistoryBlock.Registration (r.app c)
  words : ∀ c, (role c).p.FitsWord Params.v1Modulus
  layouts : ∀ c, (role c).layout = ledger.g c

abbrev Witness (a : Application) := Fin (4 + a.block.k) → Memory.F

def atStep {a : Application} (ws : List (Witness a)) (j : Fin 3) := ws.getD j.val 0

def prior (a : Application) (ws : List (Witness a)) (j : Fin 3) : Root :=
  (ws.take j.val).foldl a.block.step 0

structure Trace (a : Application) (seed : List UInt8) (ws : List (Witness a)) (last : Root) : Prop where
  size : ws.length = 3
  valid : (a.scheme seed).ValidRun 0 ws
  final : ws.foldl (a.scheme seed).step 0 = last

def Applied {a : Application} (r : HistoryBlock.Registration a)
    (z : Root) (w : Witness a) (x : Invocation) : Prop :=
  let t := r.jointStep z w
  r.read z w = x ∧
  r.prog.step r.p t.input t.ports t.output ∧
  x.initial.app = List.ofFn t.input ∧ x.terminal.app = List.ofFn t.output ∧
  List.ofFn (image r.p t.before) = r.layout.rom ++ x.initial.ram.map UInt32.toNat ∧
  ∃ next, accessAll r.p t.before (t.ports.filterMap id) = some next ∧
    List.ofFn (image r.p next) = r.layout.rom ++ x.terminal.ram.map UInt32.toNat

namespace Trace

variable {a : Application} {seed : List UInt8} {ws : List (Witness a)} {last : Root}
  (h : Trace a seed ws last) (reg : HistoryBlock.Registration a)

include h

theorem three :
    ws = [atStep (a := a) ws 0, atStep (a := a) ws 1, atStep (a := a) ws 2] := by
  have len := h.size
  match ws with
  | [_, _, _] => rfl
  | [] | [_] | [_, _] | _ :: _ :: _ :: _ :: _ => simp at len

theorem local_valid (j : Fin 3) :
    (a.scheme seed).valid (prior a ws j) (atStep (a := a) ws j) := by
  have valid := h.valid
  rw [h.three] at valid
  unfold prior
  rw [h.three]
  fin_cases j
  · exact valid.1
  · exact valid.2.1
  · exact valid.2.2.1

theorem applied (fits : reg.p.FitsWord Params.v1Modulus) (j : Fin 3) :
    Applied reg (prior a ws j) (atStep (a := a) ws j)
      (reg.read (prior a ws j) (atStep (a := a) ws j)) :=
  ⟨rfl, reg.transition seed _ _ (h.local_valid j) fits⟩

theorem root :
    laneEnd reg.layout (fun j => reg.read (prior a ws j) (atStep (a := a) ws j)) = last := by
  let S := a.scheme seed
  let w := fun j => atStep (a := a) ws j
  let f := fun j => (reg.read (prior a ws j) (w j)).frame reg.layout
  have update (j : Fin 3) : S.step (prior a ws j) (w j) = advance (prior a ws j) (f j) :=
    reg.step seed _ _ (h.local_valid j)
  have one : advance 0 (f 0) = prior a ws 1 := by
    unfold prior
    rw [h.three]
    exact (update 0).symm
  have two : advance (prior a ws 1) (f 1) = prior a ws 2 := by
    rw [← update]
    unfold prior
    rw [h.three]
    rfl
  change advance (advance (advance 0 (f 0)) (f 1)) (f 2) = last
  rw [one, two, ← update]
  have eq := h.final
  rw [h.three] at eq
  unfold prior
  rw [h.three]
  exact eq

end Trace

end
end ProtogaLattice.Akita.K30.Change

#audit_axioms ProtogaLattice.Akita.K30.Change.Programs.app
#audit_axioms ProtogaLattice.Akita.K30.Change.atStep
#audit_axioms ProtogaLattice.Akita.K30.Change.prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Trace
#audit_axioms ProtogaLattice.Akita.K30.Change.Applied
#audit_axioms ProtogaLattice.Akita.K30.Change.Trace.three
#audit_axioms ProtogaLattice.Akita.K30.Change.Trace.local_valid
#audit_axioms ProtogaLattice.Akita.K30.Change.Trace.applied
#audit_axioms ProtogaLattice.Akita.K30.Change.Trace.root
