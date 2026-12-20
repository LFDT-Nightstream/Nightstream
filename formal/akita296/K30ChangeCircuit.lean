import K30ChangeCircuitOpening
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game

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

variable {z z' : Root} {v : Memory.Env}

theorem private_root (holds : (bundle p prog rom).Holds z z' v) (last : Bool) (i : Fin 4) :
    let h := Layout.boundaryCheck p prog rom last
    (digest h.domain (h.words.map (Expr.eval v))).getD i.val 0 =
      words v (rootBase p prog last) 4 i := by
  have mem : boundaryCheck p prog rom last ∈ (bundle p prog rom).hashes := by
    cases last <;> simp [bundle]
  have eq := holds.2 _ mem i
  have lt : rootBase p prog last + i.val < (bundle p prog rom).count := by
    simp only [bundle,rootBase,priorBase]
    split <;> omega
  simp only [boundaryCheck, MemoryApp.startEnv_word] at eq
  refine eq.trans ?_
  rw [List.getD_eq_getElem _ _ (by simpa using lt), List.getElem_ofFn]
  rfl

theorem joint (holds : (bundle p prog rom).Holds z z' v) :
    (Layout.bundle p prog rom).Holds (words v (rootBase p prog false) 4)
      (words v (rootBase p prog true) 4) v := by
  refine ⟨holds.1, ?_⟩
  intro h mem i
  simp only [Layout.bundle, List.mem_cons, List.not_mem_nil, or_false] at mem
  rcases mem with rfl | rfl
  · rw [private_root p prog rom holds false i]
    exact (MemoryApp.startEnv_state _ _ _ i).symm
  · rw [private_root p prog rom holds true i]
    exact (MemoryApp.startEnv_next _ _ _ i).symm

theorem fields_eval (env : Memory.Env) (base n : ℕ) :
    (fields base n).map (Expr.eval env) = List.ofFn (words env base n) := by
  rw [fields, List.map_ofFn]
  rfl

theorem history (holds : (bundle p prog rom).Holds z z' v)
    (prior : z = words v (priorBase p prog) 4) :
    z' = advance z ⟨words v (txBase p prog) 8, words v (rootBase p prog false) 4,
      words v (rootBase p prog true) 4⟩ := by
  funext i
  have eq := holds.2 (historyCheck p prog) (by simp [bundle]) i
  simp only [historyCheck, List.map_append, fields_eval, MemoryApp.startEnv_next] at eq
  rw [prior]
  exact eq.symm

theorem refine_step (bounds : GeometryBounds p) (ramFits : p.ramSize < Q) (appFits : prog.width < Q)
    (holds : (bundle p prog rom).Holds z z' v) (prior : z = words v (priorBase p prog) 4) :
    z' = advance z ((invocation p prog rom ramFits appFits v).frame (layout p prog rom)) ∧
    Covered (ZMod Q) p (prog.step p) (inputs p prog rom v).decode := by
  obtain ⟨eq, start, finish⟩ := (Layout.holds_iff bounds).mp (joint p prog rom holds)
  obtain ⟨valid, route⟩ := Layout.equations_sound p prog _ bounds eq
  refine ⟨?_, valid.covered bounds route⟩
  obtain ⟨first, last⟩ := roots p prog rom ramFits appFits v
  exact (history p prog rom holds prior).trans (congrArg (advance z)
    (by rw [start.trans first.symm, finish.trans last.symm]; rfl))

open Exec.IVC Exec.IVC.AdaptiveFoldGame

structure Registration (a : Application) where
  p : Geometry
  prog : Program
  rom : Rom p
  bounds : GeometryBounds p
  appFits : prog.width < Q
  decode : Root → (Fin (4 + a.block.k) → F) → Memory.Env
  correspondence : ColumnCorrespondence p prog rom a.block decode

def reference {n : ℕ} (room : 4 + 4 < 2 ^ n) (spans : List Span)
    (fits : V1LaneFits room (block p prog rom) spans)
    (bounds : GeometryBounds p) (appFits : prog.width < Q) :
    Registration ⟨n, room, block p prog rom, spans, fits⟩ :=
  ⟨p, prog, rom, bounds, appFits, (fun _ => (bundle p prog rom).values),
    reference_columns p prog rom⟩

namespace Registration

variable {a : Application} (r : Registration a)

theorem ramFits : r.p.ramSize < Q := by
  have le : r.p.ramSize ≤ 2 ^ r.p.addrWidth :=
    Nat.pow_le_pow_right (by decide : 0 < 2) (le_max_right r.p.r r.p.μ)
  exact (le.trans r.bounds.address).trans_lt (by decide)

def layout := HistoryBlock.layout r.p r.prog r.rom

def read (z : Root) (w : Fin (4 + a.block.k) → F) : Invocation :=
  invocation r.p r.prog r.rom r.ramFits r.appFits (r.decode z w)

def jointStep (z : Root) (w : Fin (4 + a.block.k) → F) :=
  (inputs r.p r.prog r.rom (r.decode z w)).decode

variable (seed : List UInt8) (z : Root) (w : (a.lane seed).types.Witness)
    (valid : (a.scheme seed).valid z w)

include valid

theorem step :
    (a.scheme seed).step z w = advance z ((r.read z w).frame r.layout) :=
  (refine_step r.p r.prog r.rom r.bounds r.ramFits r.appFits
    (r.correspondence z w valid).1 (r.correspondence z w valid).2).1

theorem covered : Covered (ZMod Q) r.p (r.prog.step r.p) (r.jointStep z w) :=
  (refine_step r.p r.prog r.rom r.bounds r.ramFits r.appFits
    (r.correspondence z w valid).1 (r.correspondence z w valid).2).2

theorem transition (fits : r.p.FitsWord Q) :
    let t := r.jointStep z w
    let x := r.read z w
    r.prog.step r.p t.input t.ports t.output ∧
    x.initial.app = List.ofFn t.input ∧ x.terminal.app = List.ofFn t.output ∧
    List.ofFn (image r.p t.before) = r.layout.rom ++ x.initial.ram.map UInt32.toNat ∧
    ∃ next, accessAll r.p t.before (t.ports.filterMap id) = some next ∧
      List.ofFn (image r.p next) = r.layout.rom ++ x.terminal.ram.map UInt32.toNat := by
  let t := r.jointStep z w
  have cov := r.covered seed z w valid
  have same : Matches r.rom t.before := Joint.Layout.expand_matches r.prog.toAppShape r.rom (r.decode z w)
  have last : Matches r.rom t.after := fun i => (cov.rom i i.isLt).trans (same i)
  obtain ⟨next, ran, eq⟩ := covered_step_sound fits cov (real := t.before) rfl
  refine ⟨cov.application, rfl, rfl, ?_, next, ran, ?_⟩
  · have bound : ∀ i, image r.p t.before i < 2^32 := by
      change ∀ i, image r.p (inputs r.p r.prog r.rom (r.decode z w)).before i < 2^32
      rw [Inputs.image_before]
      exact fun _ => bitsNat_lt _
    exact ((List.take_append_drop r.p.romSize (List.ofFn (image r.p t.before))).symm.trans
      (congrArg₂ List.append (rom_words _ _ _ same)
        (ram_words _ _ r.ramFits r.appFits t.input t.before bound).symm))
  · have bound : ∀ i, image r.p t.after i < 2^32 := by
      change ∀ i, image r.p (inputs r.p r.prog r.rom (r.decode z w)).after i < 2^32
      rw [Inputs.image_after]
      exact fun _ => bitsNat_lt _
    exact (congrArg List.ofFn eq).trans
      ((List.take_append_drop r.p.romSize (List.ofFn (image r.p t.after))).symm.trans
        (congrArg₂ List.append (rom_words _ _ _ last)
          (ram_words _ _ r.ramFits r.appFits t.output t.after bound).symm))

end Registration

end ProtogaLattice.Akita.K30.Change.HistoryBlock

#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.private_root
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.joint
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.fields_eval
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.history
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.refine_step
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.reference
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration.ramFits
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration.layout
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration.read
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration.jointStep
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration.step
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration.covered
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.Registration.transition
