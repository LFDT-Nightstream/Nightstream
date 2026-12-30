import Batch
import EventCompression
import TraceRefinement.Circuit.IoRows

open ProtogaLattice ProtogaLattice.Exec Circuit StarstreamCircuit IoRows PGLApplication

namespace JointBridge

open private complete source_eq from Certificate
open private normalizeRow normalize_holds from Normalizer
open private Batch Batch.rows Batch.sat from Batch
open private eventCompress compressionRows compression_sound EventPermutation.eval from EventCompression

private def slotForms (s : Fin 3) : List (Lin Params.v1Modulus) :=
  List.ofFn (fun i : Fin 4 =>
    Lin.var (CircuitRow.column "COL_POSEIDON_INPUT_ROOT" (4 * s.val + i.val))) ++
  List.ofFn (fun i : Fin 8 =>
    Lin.var (CircuitRow.column "COL_EVENT_BLOCKS" (8 * s.val + i.val)))

private def target (s : Fin 3) (i : Fin 4) := CircuitRow.column "COL_EVENT_HASHES" (4 * s.val + i.val)
private def auxiliaryStart (s : Fin 3) := 336 + 712 * s.val
private def slotRows (s : Fin 3) := compressionRows (slotForms s) (auxiliaryStart s) (target s)
private def slotSlice (s : Fin 3) := (complete.drop (575 + 716 * s.val)).take 716

local instance : DecidableEq (Lin Params.v1Modulus) := by
  rintro ⟨_, _⟩ ⟨_, _⟩
  exact decidable_of_iff _ (iff_of_eq (Lin.mk.injEq ..)).symm

local instance : DecidableEq (Row Params.v1Modulus) := by
  rintro ⟨_, _, _, _⟩ ⟨_, _, _, _⟩
  exact decidable_of_iff _ (iff_of_eq (Row.mk.injEq ..)).symm

set_option maxHeartbeats 50000000 in
set_option maxRecDepth 16384 in
private theorem slot_checked (s : Fin 3) :
    (slotRows s).map normalizeRow = slotSlice s := by
  fin_cases s <;> decide +kernel

private theorem exportedCompression {w : circuit.Assignment} (sat : circuit.Sat w) :
    ImplementsCompression eventCompress w := by
  have one : circuit.env w 0 = 1 := sat.1
  have rows : RowsHold (circuit.env w) complete := by
    rw [← source_eq]
    intro r hr
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hr
    exact (normalize_holds _ one _).mpr (sat.2 _ (List.mem_map_of_mem ht))
  intro s
  have gates : RowsHold (circuit.env w) (slotRows s) := by
    intro r hr
    apply (normalize_holds _ one _).mp
    have mem : normalizeRow r ∈ slotSlice s := by
      rw [← slot_checked]
      exact List.mem_map_of_mem hr
    exact rows _ (List.mem_of_mem_drop (List.mem_of_mem_take mem))
  have input : EventPermutation.eval (circuit.env w) (slotForms s) =
      List.ofFn (slotInput w s) ++ List.ofFn (slotBlock w s) := by
    simp only [EventPermutation.eval, slotForms, List.map_append, List.map_ofFn,
      Function.comp_def, Lin.eval_var]
    rfl
  funext i
  exact compression_sound (n := auxiliaryStart s) (target := target s) input gates i

private theorem restoredCompression (b : Batch) :
    ∀ w ∈ Batch.rows b, ImplementsCompression eventCompress w := by
  intro w hw
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hw
  exact exportedCompression (Batch.sat b i)

#print axioms slot_checked
#print axioms exportedCompression
#print axioms restoredCompression

end JointBridge
