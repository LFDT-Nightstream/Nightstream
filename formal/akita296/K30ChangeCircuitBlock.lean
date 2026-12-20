import tests.Meta.AxiomAudit
import ProtogaLattice.Proofs.Compression.History.Change
import ProtogaLattice.Proofs.Nebula.Circuit.JointLane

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

def txBase := Layout.compactCount p prog.toAppShape
def priorBase := txBase p prog + 8
def rootBase (last : Bool) := priorBase p prog + (if last then 8 else 4)

def boundaryCheck (last : Bool) : HashCheck :=
  { Layout.boundaryCheck p prog rom last with target := fun i => 9 + (rootBase p prog last + i.val) }

def fields (base n : ℕ) : List Expr := List.ofFn fun i : Fin n => Expr.var (base + i.val)

def historyCheck : HashCheck :=
  ⟨0x50474c52414d04, fields (priorBase p prog) 4 ++ fields (txBase p prog) 8 ++
    fields (rootBase p prog false) 4 ++ fields (rootBase p prog true) 4, fun i => 5 + i.val⟩

def bundle : Bundle :=
  ⟨txBase p prog + 20, Layout.compactRows p prog rom,
    [boundaryCheck p prog rom false, boundaryCheck p prog rom true, historyCheck p prog]⟩

theorem targets : ∀ h ∈ (bundle p prog rom).hashes,
    ∀ k, h.target k < 9 + (bundle p prog rom).count := by
  intro h mem k
  simp only [bundle,List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with rfl | rfl | rfl <;>
    simp only [boundaryCheck, historyCheck, rootBase, priorBase, bundle, Bool.false_eq_true,
      ite_false, ite_true] <;> omega

def copy (i : Fin 4) : Row Q :=
  Row.equal (.var (1 + i.val)) (.var (9 + (priorBase p prog + i.val)))

def block : Block Q 4 :=
  let b := (bundle p prog rom).block
  {b with rows := b.rows ++ List.ofFn (copy p prog)}

def words (v : Memory.Env) (base n : ℕ) : Fin n → F := fun i => v (base + i.val)

def ColumnCorrespondence (B : Block Q 4) (decode : Root → (Fin (4 + B.k) → F) → Memory.Env) : Prop :=
  ∀ z w, B.valid z w → (bundle p prog rom).Holds z (B.step z w) (decode z w) ∧
    z = words (decode z w) (priorBase p prog) 4

theorem reference_columns :
    ColumnCorrespondence p prog rom (block p prog rom) (fun _ => (bundle p prog rom).values) := by
  intro z w valid
  obtain ⟨rows, copies⟩ := (rowsHold_append _ _ _).mp valid
  let b := bundle p prog rom
  refine ⟨b.sound (targets p prog rom) (z := z) (ω := w) rows, ?_⟩
  funext i
  have h := copies (copy p prog i) (List.mem_ofFn.mpr ⟨i,rfl⟩)
  change (copy p prog i).Holds (b.block.env z w) at h
  erw [copy, Row.equal_holds, Lin.eval_var, Lin.eval_var, Block.env_state] at h
  have lt : priorBase p prog + i.val < b.count := by
    simp only [b,bundle,priorBase]
    omega
  have eq := b.initial_agree z w (9 + (priorBase p prog + i.val)) (by omega)
  rw [MemoryApp.startEnv_word, List.getD_eq_getElem _ _ (by simpa using lt),
    List.getElem_ofFn] at eq
  exact h.trans eq

end ProtogaLattice.Akita.K30.Change.HistoryBlock

#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.txBase
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.priorBase
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.rootBase
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.boundaryCheck
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.fields
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.historyCheck
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.bundle
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.targets
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.copy
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.block
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.words
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.ColumnCorrespondence
#audit_axioms ProtogaLattice.Akita.K30.Change.HistoryBlock.reference_columns
