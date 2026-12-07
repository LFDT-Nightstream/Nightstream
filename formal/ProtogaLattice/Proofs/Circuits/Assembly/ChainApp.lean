import ProtogaLattice.Implementation.Circuits.Assembly.Block
import ProtogaLattice.Proofs.Circuits.Gadgets.GadgetSize

/-!
# v1's reference application

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 9b, and
`paper/decisions/DR-027-stacked-claims.md`, the plan's unit B1. The application of the golden
vectors, and v1's non-square, which v1's `F'`, the stacked one in one slot
(`Circuit.StackFPrimeV1`), takes.

* `chainF`, `chainApp`: the reference application, a Poseidon2 hash chain: `z_{i+1}` is the first 4
  elements of DR-008's Poseidon2 on `z_i` followed by 12 zeros. As a block (`chainApp.block`) it
  has 150 columns of its own and 154 rows (`chainApp_block_sized`).
* `fact_nonSquare_v1`: `2` is not a square modulo v1's prime, as the step's `E` needs.
* `v1_h8`: `4 + 4 < 2^20`, so the decider key's state of 4 elements, in and out, has columns at
  every v1 size; moved here from `Circuit.FPrimeV1` with DR-027's unit A5.
-/

namespace ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

/-! ## The reference application -/

/-- The reference application: `z_{i+1}` is the first 4 elements of DR-008's Poseidon2 on `z_i`
followed by 12 zeros. -/
def chainF (z : Fin 4 → Fin Q) : Fin 4 → Fin Q :=
  fun j => (Poseidon2.permute Poseidon2.v1 (List.ofFn z ++ List.replicate 12 0)).getD j 0

/-- The permutation's input forms: the state's 4, then 12 zeros. -/
def chainForms (z : Fin 4 → Lin Q) : List (Lin Q) :=
  List.ofFn z ++ List.replicate 12 0

theorem length_chainForms (z : Fin 4 → Lin Q) : (chainForms z).length = 16 := by
  simp [chainForms]

/-- `chainF`'s circuit: `permCircuit` on `chainForms`, its first 4 results. -/
def chainCirc (z : Fin 4 → Lin Q) : FormalCircuit Q (Fin 4 → Lin Q) :=
  (permCircuit Poseidon2.v1 rfl (chainForms z) (by rw [length_chainForms]; norm_num)).mapOut
    fun out j => out.getD j 0

open FormalCircuit

/-- The reference circuit: one call of Poseidon2, 150 columns and rows. -/
theorem chainCirc_sized (z : Fin 4 → Lin Q) : (chainCirc z).Sized 150 150 := fun n => by
  have h4 : 4 ∣ (chainForms z).length := by rw [length_chainForms]; norm_num
  have hin : (permRun Poseidon2.v1 (chainForms z) n).inputs.length = 150 := by
    rw [permRun, (length_permAt Poseidon2.v1 n h4 _).2.1, length_chainForms]
    exact Poseidon2.sboxCount_v1
  show width ((perm Poseidon2.v1 (chainForms z)).ops n) = 150 ∧
    (rows ((perm Poseidon2.v1 (chainForms z)).ops n)).length = 150
  refine ⟨by rw [width_perm, hin], ?_⟩
  rw [rows_perm, permRows, List.length_map, List.length_range, hin]

/-- `chainF` as an application circuit, in 150 columns. -/
def chainApp : AppCircuit Q 4 chainF where
  circ := chainCirc
  k := 150
  width_eq z n := (chainCirc_sized z n).1
  sound z m env h j := by
    have h' : ((perm Poseidon2.v1 (chainForms z)).output m).map (·.eval env) =
        Poseidon2.permute Poseidon2.v1 ((chainForms z).map (·.eval env)) := h
    show (((perm Poseidon2.v1 (chainForms z)).output m).getD j 0).eval env = _
    rw [← Poseidon2.getD_map_zero (e := fun f : Lin Q => f.eval env) (Lin.eval_zero env), h']
    simp only [chainForms, List.map_append, List.map_ofFn, List.map_replicate, Lin.eval_zero]
    rfl
  noPre _ _ _ := trivial
  assumptions z m hz x hx := by
    simp only [chainForms, List.mem_append, List.mem_ofFn, List.mem_replicate] at hx
    rcases hx with ⟨i, rfl⟩ | ⟨-, rfl⟩
    · exact hz i
    · exact Lin.dependsBelow_zero m

/-- The reference block: 150 columns of its own, and 154 rows, the permutation's 150 and one per
coordinate of `z_{i+1}`. -/
theorem chainApp_block_sized : chainApp.block.k = 150 ∧ chainApp.block.rows.length = 154 := by
  refine ⟨rfl, ?_⟩
  show (rows chainApp.ops ++ (List.finRange 4).map chainApp.outRow).length = 154
  rw [List.length_append, List.length_map, List.length_finRange]
  exact congrArg (· + 4) (chainCirc_sized (fun j => Lin.var (1 + j.val)) (1 + 4 + 4)).2

/-! ## v1's non-square -/

/-- `2` is not a square modulo v1's prime, as the merged step's `E` needs. -/
theorem fact_nonSquare_v1 : Fact (NonSquare Q 2) := ⟨nonSquare_v1⟩

/-! ## The decider key's state at `2^20` -/

theorem v1_h8 : 4 + 4 < 2 ^ 20 := by decide

end ProtogaLattice.Exec.Circuit
