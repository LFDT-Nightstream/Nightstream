import W22AuthorizedOutput
import W22CompiledRegistry
import W22CompiledExtent
import W22LedgerDirect

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Circuit IVC.Lane.JointHistory IVC.Lane.Live
open Fresh24.Transaction (Endpoints)
attribute [local instance] Circuit.fact_nonSquare_v1

structure Source where
  shared : LocalData
  interleaving : LocalData

def Source.rows (x : Source) (c : Fin 3) : LocalData :=
  if c = 2 then x.interleaving else x.shared

def approved (c : Fin 3) (input : LocalData) : Bool :=
  Compiled.checkExtent input.native && accepts c input

def Source.check (x : Source) : Bool := approved 0 x.shared && approved 2 x.interleaving

structure Setup extends Source where
  checked : toSource.check = true

variable (d : Setup)

theorem checked (c : Fin 3) : approved c (d.rows c) = true := by
  obtain ⟨a, b⟩ := Bool.and_eq_true_iff.mp d.checked
  fin_cases c
  · exact a
  · exact a
  · exact b

def job (c : Fin 3) : Certificate c := ⟨d.rows c, (Bool.and_eq_true_iff.mp (checked d c)).2⟩

def run (c : Fin 3) : RunSpec 20 := (job d c).run

theorem shared_program :
    (run d 0).program = (run d 1).program ∧ (run d 0).block = (run d 1).block :=
  ⟨rfl, rfl⟩

theorem distinct_entries : start 0 ≠ start 1 := by
  intro h
  have eq := congrArg (fun l : List Memory.F => l[20]?) h
  revert eq
  decide

def width : Fin 3 → ℕ := ![1012436, 1012436, 682538]
def height : Fin 3 → ℕ := ![1226120, 1226120, 700610]

theorem compiled_columns : Compiled.columns (run d) = width := by
  funext c
  change v1LaneFirstColumn + (job d c).native.k = _
  rw [(job d c).columns_eq]
  fin_cases c <;> decide

theorem compiled_rows : Compiled.rows (run d) = height := by
  funext c
  change v1LaneFirstRow + (job d c).native.rows.length = _
  rw [(job d c).rows_eq]
  fin_cases c <;> decide

theorem dimensions : Compiled.Dimensions (Compiled.columns (run d)) (Compiled.rows (run d)) := by
  rw [compiled_columns, compiled_rows]
  exact ⟨by unfold Compiled.FitsTable; decide, by decide, by intro c; fin_cases c <;> decide,
    by intro c; fin_cases c <;> decide⟩

theorem first (c : Fin 3) : (run d c).spans[0]? = some .lane := by
  change (shape c).spans[0]? = _
  unfold Shape.spans
  rw [List.getElem?_append_left, List.getElem?_append_left, List.getElem?_append_left,
    List.getElem?_replicate]
  all_goals try simp only [List.length_append, List.length_replicate]
  all_goals unfold shape; split <;> decide

theorem rom_words (c : Fin 3) :
    List.ofFn (fun j => ((run d c).rom j).val) = (image c).map UInt32.toNat :=
  input_image c

theorem extent (c : Fin 3) : Compiled.checkExtent (run d c).block = true :=
  (Bool.and_eq_true_iff.mp (checked d c)).1

theorem size : Compiled.Size (run d) :=
  ⟨dimensions d, fun c => Compiled.checked_last (run d) c (extent d c),
    fun c => Compiled.checked_live (run d) c (extent d c) (first d c)⟩

noncomputable def registry := Compiled.registry (run d) (size d) tx

theorem schedule_registered : Ledger.Registered (registry d) schedule none := by
  refine ⟨rfl, fun c => batch c, rfl, ?_⟩
  change List.take _ (List.ofFn (fun j => ((run d 2).rom j).val)) = _
  rw [rom_words]
  change (methodImage.map UInt32.toNat).take _ = _
  rw [methodImage, List.map_append, List.take_left' (by rw [List.length_map, methodROM_length])]

theorem original_outputs (o : Outputs) :
    Ledger.endpoints (registry d) (fun c => asRun c (job d c) (o c)) = endpoints o :=
  congrArg₂ Endpoints.mk (funext initial_words) rfl

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.checked
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.shared_program
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.distinct_entries
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.compiled_columns
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.compiled_rows
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.dimensions
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.first
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.rom_words
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.extent
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.size
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.registry
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.schedule_registered
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.original_outputs
