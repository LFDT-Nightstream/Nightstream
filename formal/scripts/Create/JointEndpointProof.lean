import scripts.Create.JointTemplate
import ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
import tests.Meta.AxiomAudit

namespace CreateHistory.JointCircuit.Endpoint

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open JointProgram

variable {p : Geometry} (prog : Joint.Program) (rom : Joint.Rom p)

def layout (p : Geometry) (bits : ℕ) : Layout :=
  ⟨p.romSize,p.ramSize,p.bOps,prog.width,prog.inputWidth,bits⟩

def words (z : Memory.Env) (xs : Array Linear) : List F :=
  xs.toList.map fun f => f.eval z

theorem words_append (z : Memory.Env) (xs ys : Array Linear) :
    words z (xs ++ ys) = words z xs ++ words z ys := by
  simp [words]

theorem header (z : Memory.Env) (bits : ℕ) :
    let l := layout prog p bits
    let data : Vector ℕ l.rom := Vector.ofFn fun i => (rom i).val
    words z (concrete l data).header = Joint.Committed.header prog rom := by
  simp [words,concrete,layout,Joint.Committed.header,Joint.programDigest,
    Lin.eval_ofConst,Function.comp_def,Domain.tag]

theorem specialized_header (z : Memory.Env) (bits : ℕ) :
    let l := layout prog p bits
    let data : Vector ℕ l.rom := Vector.ofFn fun i => (rom i).val
    words z (specialize (prepare l) data).header = Joint.Committed.header prog rom := by
  intro l data
  rw [specialize_eq]
  exact header prog rom z bits

-- Adapted from SuperNeo at 4630ccf, NightstreamFPrime/Lifecycle/Nebula/HonestRows.lean
-- (Apache-2.0, see NOTICE).
private theorem ofFn_getD {α : Type} {n : ℕ} (l : List α) (d : α) (length : l.length = n) :
    List.ofFn (fun j : Fin n => l.getD j d) = l := by
  apply List.ext_getElem (by simp [length])
  intro k h₁ h₂
  simp only [List.getElem_ofFn, List.getD_eq_getElem _ _ h₂]

theorem digest_words (tag : ℕ) (xs : List F) :
    List.ofFn (Joint.Endpoints.hash tag xs) = Joint.digest tag xs :=
  ofFn_getD _ 0 (Joint.digest_length _ _)

def Hashes (z : Memory.Env) (domain : Domain) (xs out : Array Linear) : Prop :=
  words z out = Joint.digest domain.tag (words z xs)

theorem boundary_iff (z : Memory.Env) (bits : ℕ)
    (s : Fin prog.width → F) (m : Machine)
    (ram state payload out : Array Linear)
    (mem : words z ram = Joint.Committed.ramWords p (image p m))
    (app : words z state = List.ofFn s)
    (inner : Hashes z .ram ram payload) :
    let l := layout prog p bits
    let data : Vector ℕ l.rom := Vector.ofFn fun i => (rom i).val
    Hashes z .committed
      (boundaryWords (specialize (prepare l) data).header payload state) out ↔
    words z out = List.ofFn (Joint.Committed.commit prog rom (s,image p m)) := by
  intro l data
  rw [Hashes,boundaryWords,words_append,words_append,specialized_header prog rom z bits,app]
  rw [Hashes] at inner
  rw [inner,mem,Joint.Committed.commit,Joint.Committed.opening,digest_words,
    Joint.Committed.commitment,digest_words]
  rfl

def columns (start n : ℕ) : Array Linear :=
  (Array.range n).map fun i => Lin.var (start+i)

theorem words_columns (z : Memory.Env) (start n : ℕ) :
    words z (columns start n) = List.ofFn fun i : Fin n => z (start + i.val) := by
  apply List.ext_getElem (by simp [words,columns])
  intro i hi hj
  simp [words,columns,Lin.eval_var]

def outputRows (start : ℕ) (out : Array Linear) (width : out.size = 4) : List Gate :=
  List.ofFn fun i : Fin 4 =>
    Row.output (Lin.var (start + i.val)) (out[i.val]'(by rw [width]; exact i.isLt))

theorem output_iff (z : Memory.Env) (start : ℕ) (out : Array Linear) (width : out.size = 4)
    (expected : Joint.Endpoints.Root) (value : words z out = List.ofFn expected) :
    RowsHold z (outputRows start out width) ↔
      (fun i : Fin 4 => z (start+i.val)) = expected := by
  rw [RowsHold,outputRows,List.forall_mem_ofFn_iff,funext_iff]
  refine forall_congr' fun i => ?_
  have entry := congrArg (fun xs : List F => xs.getD i.val 0) value
  have lt : i.val < out.size := by rw [width]; exact i.isLt
  rw [List.getD_eq_getElem _ _ (by simp [words,lt]), List.getD_eq_getElem _ _ (by simp)] at entry
  simp only [words,List.getElem_map,Array.getElem_toList,List.getElem_ofFn] at entry
  rw [Row.output_holds,Lin.eval_var,entry]

theorem boundary_rows_iff (z : Memory.Env) (bits start : ℕ)
    (s : Fin prog.width → F) (m : Machine)
    (ram state payload out : Array Linear)
    (mem : words z ram = Joint.Committed.ramWords p (image p m))
    (app : words z state = List.ofFn s)
    (inner : Hashes z .ram ram payload)
    (width : out.size = 4)
    (outer : Hashes z .committed
      (boundaryWords (concrete (layout prog p bits)
        (Vector.ofFn fun i => (rom i).val)).header payload state) out) :
    RowsHold z (outputRows start out width) ↔
      (fun i : Fin 4 => z (start+i.val)) = Joint.Committed.commit prog rom (s,image p m) := by
  apply output_iff
  apply (boundary_iff prog rom z bits s m ram state payload out mem app inner).mp
  rw [specialize_eq]
  exact outer

end CreateHistory.JointCircuit.Endpoint

#audit_axioms CreateHistory.JointCircuit.Endpoint.words_append
#audit_axioms CreateHistory.JointCircuit.Endpoint.header
#audit_axioms CreateHistory.JointCircuit.Endpoint.specialized_header
#audit_axioms CreateHistory.JointCircuit.Endpoint.ofFn_getD private_in scripts.Create.JointEndpointProof
#audit_axioms CreateHistory.JointCircuit.Endpoint.digest_words
#audit_axioms CreateHistory.JointCircuit.Endpoint.boundary_iff
#audit_axioms CreateHistory.JointCircuit.Endpoint.words_columns
#audit_axioms CreateHistory.JointCircuit.Endpoint.output_iff
#audit_axioms CreateHistory.JointCircuit.Endpoint.boundary_rows_iff
