import W24CreateEnvelope
import W24CreateVerifier
import ProtogaLattice.Implementation.Compression.Files.LiveSchedule
import ProtogaLattice.Proofs.Nebula.Circuit.JointLane
import ProtogaLattice.Proofs.Nebula.Memory.JointStatement
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 16384

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Exec.IVC.Lane.Live Protocols.Memory
open Fresh24.Transaction (Create Root interleavingStart)

def contract (i : Fin 32) : UInt8 :=
  (#[45, 177, 225, 63, 69, 223, 29, 177, 107, 224, 31, 83, 198, 190, 32, 218,
    47, 225, 66, 203, 40, 69, 57, 150, 19, 240, 75, 96, 115, 97, 166, 156] : Array UInt8)[i.val]'i.isLt

def programID : Fin 4 → UInt64 :=
  ![10790900446047506127, 12355204981384624509, 15169313720526496775, 7498621538293050330]

def headers : Fin 2 → IVC.PieceWire.Header Memory.fieldModulus :=
  ![⟨2, programID, 30, 1⟩, ⟨1, programID, 23, 1⟩]

def tx : Create where
  script := ![232969942, 1867966912, 3115024662, 1688922761, 1618571645, 1709835087,
    3173660886, 4025008839]
  arguments _ := 0
  storage := ![9834599271461472555, 11864532622794892760, 6962507657913954120, 2623935863228592085]
  methods := [![1557739727, 2635951004, 1304438097, 4115506497, 1290741623, 374423547, 738067110,
    324800805], ![4281551606, 293716872, 2995166582, 4150825319, 2815077325, 3138175689,
    973777489, 394750544]]

def schedule : LiveSchedule where
  profiles := List.ofFn fun i => ((headers i).coroutine, (headers i).profile)
  automatic := some (![8, 6, 7, 3, 6, 4, 3, 0, 0, 0, 0], 204, 1)
  counts := [1, 1, 1]
  methods := createDictionary tx.script tx.methods

/-- The ledger's padded WASM program from the pinned Starstream verifier. -/
def wasmImage : Array UInt32 := by
  run_tac
    let capture ← IO.ofExcept (Lean.Json.parse (include_str "../../vectors/starstream/start.json"))
    let #[c, u, _] ← IO.ofExcept (capture.getObjValAs? (Array Lean.Json) "runs")
      | throwError "expected the coordinator, UTXO and interleaver"
    let xs ← IO.ofExcept (c.getObjValAs? (Array Nat) "rom")
    let ys ← IO.ofExcept (u.getObjValAs? (Array Nat) "rom")
    unless xs == ys && xs.size == 4096 && xs.all (· < 2^32) do
      throwError "expected one shared 4096-word WASM program"
    Lean.Elab.Tactic.closeMainGoalUsing `wasmImage fun _ _ =>
      pure (Lean.toExpr (xs.map UInt32.ofNat))

def methodImage : List UInt32 :=
  methodROM schedule.methods ++ List.replicate (256 - 8 * schedule.methods.length) 0

def image (c : Fin 3) : List UInt32 :=
  if c = 2 then methodImage else wasmImage.toList

def memory (c : Fin 3) : Machine :=
  ⟨fun i => ⟨((image c).getD i 0).toNat, 0⟩, 0⟩

theorem bounded (c : Fin 3) (p : Geometry) : Unified.Bounded p (memory c) :=
  fun i _ => UInt32.toNat_lt ((image c).getD i 0)

theorem method_count : schedule.methods.length = 3 := by
  change (createDictionary tx.script tx.methods).length = _
  rw [createDictionary, List.length_mergeSort]
  rfl

theorem method_width : methodImage.length = 256 := by
  rw [methodImage, List.length_append, methodROM_length, List.length_replicate, method_count]

theorem program_width : wasmImage.size = 4096 := by rfl

def start (c : Fin 3) : List Memory.F :=
  if c = 2 then interleavingStart
  else List.ofFn fun i : Fin 47 => match i.val with
    | 4 => if c = 0 then 125 else 12
    | 5 | 6 => if c = 0 then 0 else 4
    | 11 => 1
    | 12 => 65536
    | 20 | 21 => if c = 0 then 30 else 23
    | 26 => if c = 0 then 2 else 3
    | 27 => if c = 0 then 53 else 29
    | _ => 0

theorem entries (i : Fin 2) :
    (start i.castSucc)[20]? = some (Memory.natWord (headers i).entry.toNat) ∧
    (start i.castSucc)[21]? = some (Memory.natWord (headers i).entry.toNat) := by
  fin_cases i <;> decide

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.bounded
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.method_count
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.method_width
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.program_width
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.entries
