import K30ChangeCircuitBlock

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Change.HistoryBlock

open Exec Exec.Memory Exec.Memory.Joint Exec.Circuit
open Protocols.Memory Protocols.Memory.Unified
open Exec.IVC.Lane.Change (Invocation Endpoint Root Id advance endpointRoot)
open Fin.CommRing
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

variable (p : Geometry) (prog : Program) (rom : Rom p)

def layout : Exec.IVC.Lane.Change.Layout :=
  ⟨p.bOps, prog.inputWidth, List.ofFn fun i => (rom i).val⟩

def inputs (v : Memory.Env) : Inputs p prog.toAppShape :=
  Layout.values p prog.toAppShape (Layout.expand prog.toAppShape rom v)

def endpoint (ramFits : p.ramSize < Q) (appFits : prog.width < Q)
    (state : Fin prog.width → F) (m : Machine) : Endpoint where
  ram := ((List.ofFn (image p m)).drop p.romSize).map UInt32.ofNat
  app := List.ofFn state
  ramFits := by
    have len : (List.ofFn (image p m)).length = p.romSize + p.ramSize := List.length_ofFn
    rw [List.length_map, List.length_drop, len, Nat.add_sub_cancel_left]
    exact ramFits
  appFits := by simp [appFits]

theorem rom_words (m : Machine) (same : Matches rom m) :
    (List.ofFn (image p m)).take p.romSize = List.ofFn fun i => (rom i).val := by
  have len : (List.ofFn (image p m)).length = p.romSize + p.ramSize := List.length_ofFn
  apply List.ext_getElem (by simp [len])
  intro i _ hi
  have lt : i < p.romSize := by simpa using hi
  simp only [List.getElem_take, List.getElem_ofFn, image, same ⟨i,lt⟩]

variable (ramFits : p.ramSize < Q) (appFits : prog.width < Q)

theorem ram_words (state : Fin prog.width → F) (m : Machine)
    (bound : ∀ i, image p m i < 2 ^ 32) :
    (endpoint p prog ramFits appFits state m).ram.map UInt32.toNat =
      (List.ofFn (image p m)).drop p.romSize := by
  simp only [endpoint, List.map_map]
  refine List.map_congr_left ?_ |>.trans (List.map_id ..)
  intro n member
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp (List.mem_of_mem_drop member)
  change (image p m i) % (2 ^ 32) = _
  exact Nat.mod_eq_of_lt (bound i)

theorem endpoint_eq (state : Fin prog.width → F) (m : Machine)
    (same : Matches rom m) (bound : ∀ i, image p m i < 2 ^ 32) :
    endpointRoot (layout p prog rom) (endpoint p prog ramFits appFits state m) =
      boundary p prog.inputWidth (state, image p m) := by
  unfold endpointRoot boundary
  rw [ram_words p prog ramFits appFits state m bound]
  dsimp only [layout,endpoint]
  rw [rom_words p rom m same]

def invocation (v : Memory.Env) : Invocation :=
  let x := inputs p prog rom v
  ⟨words v (txBase p prog) 8, endpoint p prog ramFits appFits x.app.appIn x.before,
    endpoint p prog ramFits appFits x.app.appOut x.after⟩

theorem roots (v : Memory.Env) :
    let x := inputs p prog rom v
    let f := (invocation p prog rom ramFits appFits v).frame (layout p prog rom)
    f.initial = boundary p prog.inputWidth (x.point false) ∧
    f.terminal = boundary p prog.inputWidth (x.point true) := by
  let x := inputs p prog rom v
  have start : Matches rom x.before := Layout.expand_matches prog.toAppShape rom v
  have finish : Matches rom x.after := by
    intro i
    have lt : i.val < p.cells := i.isLt.trans_le (Nat.le_add_right _ _)
    change image p x.after ⟨i,lt⟩ = _
    have eq := start i
    change image p x.before ⟨i,lt⟩ = _ at eq
    simp only [x.image_after, Inputs.finalValue, dite_eq_left i.isLt]
    rw [x.image_before] at eq
    exact eq
  constructor
  · exact endpoint_eq p prog rom ramFits appFits x.app.appIn x.before start
      (by rw [x.image_before]; exact fun i => bitsNat_lt _)
  · exact endpoint_eq p prog rom ramFits appFits x.app.appOut x.after finish
      (by rw [x.image_after]; exact fun i => bitsNat_lt _)

end ProtogaLattice.Akita.K30.Change.HistoryBlock

#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.layout
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.inputs
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.endpoint
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.rom_words
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.ram_words
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.endpoint_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.invocation
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.roots
