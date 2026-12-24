import ProtogaLattice.Implementation.Circuits.Rows.Cells
import ProtogaLattice.Proofs.Circuits.Assembly.Bridge
import ProtogaLattice.Proofs.Circuits.Assembly.ChainApp

/-!
# The counter and inverse applications

Rust's `circuit::apps::counter` and `circuit::apps::inverse`
(`crates/protogalattice/src/circuit/apps/`) as blocks of rows `a · b + s⁷ = c` in `StepBuilder`'s
column layout, beside the reference application of `Proofs.Circuits.Assembly.ChainApp`.
`scripts/reference_apps_vectors.lean` emits the three blocks' CCSs, steps and rejected assignments
into `vectors/reference_apps/apps.json`.

* `Block.assignment`, `Block.satC_compileCells_iff`: a block's local assignment `(1, z, ω)` on `M`
  columns satisfies the block's compiled CCS exactly when `ω` is a valid witness at `z`.
* `AppCircuit.transition_iff`: an application circuit's block has a valid witness with next state
  `out` exactly when `out = F z`.
* `counterF`, `counterApp`, `counterBlock`: `z_{i+1} = z_i + 1` on each of the 4 state elements.
  The block has no column of its own and 4 rows, one per coordinate of `z_{i+1}`
  (`counterBlock_rows`). Its rows hold exactly when `z_{i+1} = z_i + 1` (`counterApp_holds_iff`).
* `inverseF`, `inverseRows`, `inverseBlock`: private inputs `a` and `b` with `a · b = 1` and
  `z_{i+1} = (z_0 + a, z_1 · a, z_2 + z_3, z_3 + 1)`. The block has 4 columns of its own, local
  columns 9 to 12 holding `a`, `b`, `a · b` and `z_1 · a` (`inverseOwn`), and 7 rows. Its rows hold
  exactly when `a · b = 1`, the two product columns hold their products and `z_{i+1}` is
  `inverseF a z_i` (`inverseApp_holds_iff`).
* `inverseWitness`: the witness on given private inputs, valid exactly when `a · b = 1`
  (`inverseWitness_valid_iff`). `inverseApp_transition`: the block has a valid witness with next
  state `out` exactly when `out = inverseF a z` for some `a` with an inverse.
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

/-! ## A block as a CCS -/

section BlockCCS

variable {q zw : ℕ} [NeZero q]

/-- A block's local assignment `(1, z, ω)` on `M` columns: column `c` holds `Block.env z ω c`. -/
def Block.assignment (B : Block q zw) (M : ℕ) (z : Fin zw → Fin q) (ω : Fin (zw + B.k) → Fin q) :
    Fin M → Fin q :=
  fun c => B.env z ω c.val

/-- On at least the block's columns, the assignment read past its end is the local assignment. -/
theorem Block.zAt_assignment (B : Block q zw) {M : ℕ} (hM : B.width ≤ M) (z : Fin zw → Fin q)
    (ω : Fin (zw + B.k) → Fin q) : zAt (B.assignment M z ω) = B.env z ω := by
  funext c
  unfold zAt
  split_ifs with h
  · rfl
  · exact (B.env_past z ω (le_trans hM (Nat.not_lt.mp h))).symm

/-- On at least the block's rows and columns, the local assignment `(1, z, ω)` satisfies the
block's compiled CCS exactly when `ω` is a valid witness at `z`. -/
theorem Block.satC_compileCells_iff (B : Block q zw) {n M : ℕ} (hn : B.rows.length ≤ n)
    (hM : B.width ≤ M) (z : Fin zw → Fin q) (ω : Fin (zw + B.k) → Fin q) :
    (compileCells n M zw B.rows).satC (B.assignment M z ω) = true ↔ B.valid z ω := by
  have hz : zAt (B.assignment M z ω) 0 = 1 := by
    rw [B.zAt_assignment hM z ω, B.env_zero z ω]
  have h := satC_compile_iff (B.assignment M z ω) zw B.rows hz hn
  rw [B.zAt_assignment hM z ω, compile_eq] at h
  exact h

/-- An application circuit's block has a valid witness with next state `out` exactly when
`out = F z`. -/
theorem AppCircuit.transition_iff {F : (Fin zw → Fin q) → Fin zw → Fin q} (A : AppCircuit q zw F)
    (z out : Fin zw → Fin q) :
    (∃ ω, A.block.valid z ω ∧ A.block.step z ω = out) ↔ out = F z :=
  ⟨fun ⟨ω, hv, hs⟩ => hs.symm.trans (A.block_sound z ω hv),
    fun h => ⟨A.witness z, (A.block_complete z).1, (A.block_complete z).2.trans h.symm⟩⟩

end BlockCCS

/-! ## The counter -/

/-- The counter's step: `z_{i+1} = z_i + 1` on each of the state's 4 elements. -/
def counterF (z : Fin 4 → Fin Q) : Fin 4 → Fin Q :=
  fun j => z j + 1

/-- `counterF`'s circuit: no step of its own, and the forms `z_j + 1` as its result. -/
def counterCirc (z : Fin 4 → Lin Q) : FormalCircuit Q (Fin 4 → Lin Q) :=
  FormalCircuit.pureFC fun j => z j + Lin.ofConst (1 : Fin Q)

/-- `counterF` as an application circuit, with no column of its own. -/
def counterApp : AppCircuit Q 4 counterF where
  circ := counterCirc
  k := 0
  width_eq _ _ := rfl
  sound z _ env _ j := by
    show (z j + Lin.ofConst (1 : Fin Q)).eval env = (z j).eval env + 1
    rw [Lin.eval_add, Lin.eval_ofConst]
  noPre _ _ _ := trivial
  assumptions _ _ _ := trivial

/-- The counter's block: no column of its own, and one row per coordinate of `z_{i+1}`. -/
def counterBlock : Block Q 4 :=
  counterApp.block

/-- The counter's rows, as `StepBuilder`'s `finish` writes them: row `j` is
`0 · 0 = z_{i+1, j} − (z_{i, j} + 1)`, on local columns `5 + j` and `1 + j`. -/
theorem counterBlock_rows : counterBlock.rows = (List.finRange 4).map fun j : Fin 4 =>
    Row.output (Lin.var (1 + 4 + j.val)) (Lin.var (1 + j.val) + Lin.ofConst (1 : Fin Q)) :=
  rfl

/-- The counter's rows hold at a witness exactly when its next state is `z + 1`. -/
theorem counterApp_holds_iff (z : Fin 4 → Fin Q) (ω : Fin (4 + counterBlock.k) → Fin Q) :
    counterBlock.valid z ω ↔ counterBlock.step z ω = counterF z := by
  refine ⟨counterApp.block_sound z ω, fun h => ?_⟩
  have hrows : counterBlock.valid z ω ↔ RowsHold (counterBlock.env z ω) counterBlock.rows :=
    Iff.rfl
  rw [hrows, counterBlock_rows]
  intro r hr
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hr
  have hw : counterBlock.env z ω (1 + 4 + j.val) = ω (Fin.castAdd counterBlock.k j) :=
    counterBlock.env_witness z ω (Fin.castAdd counterBlock.k j)
  simp only [Row.output_holds, Lin.eval_var, Lin.eval_add, Lin.eval_ofConst]
  exact (hw.trans (congrFun h j)).trans
    (congrArg (fun x : Fin Q => x + 1) (counterBlock.env_state z ω j).symm)

/-! ## The inverse application -/

/-- The inverse application's step on the private input `a`:
`z_{i+1} = (z_0 + a, z_1 · a, z_2 + z_3, z_3 + 1)`. -/
def inverseF (a : Fin Q) (z : Fin 4 → Fin Q) : Fin 4 → Fin Q :=
  ![z 0 + a, z 1 * a, z 2 + z 3, z 3 + 1]

/-- The inverse application's rows in `StepBuilder`'s order, on local columns 1 to 4 for `z_i`,
5 to 8 for `z_{i+1}`, 9 and 10 for the private inputs `a` and `b`, and 11 and 12 for the gates'
`a · b` and `z_1 · a`: the product `a · b`, its assertion equal to 1, the product `z_1 · a`, then
one row per coordinate of `z_{i+1}`. -/
def inverseRows : List (Row Q) :=
  [Row.product (Lin.var 9) (Lin.var 10) (Lin.var 11),
    Row.output (Lin.var 11) (Lin.ofConst (1 : Fin Q)),
    Row.product (Lin.var 2) (Lin.var 9) (Lin.var 12),
    Row.output (Lin.var 5) (Lin.var 1 + Lin.var 9),
    Row.output (Lin.var 6) (Lin.var 12),
    Row.output (Lin.var 7) (Lin.var 3 + Lin.var 4),
    Row.output (Lin.var 8) (Lin.var 4 + Lin.ofConst (1 : Fin Q))]

/-- The inverse application's rows hold at an assignment exactly when its columns hold the two
products, `a · b` is 1 and the columns of `z_{i+1}` hold the step's results. -/
theorem rowsHold_inverseRows (env : Env Q) : RowsHold env inverseRows ↔
    env 9 * env 10 = env 11 ∧ env 11 = 1 ∧ env 2 * env 9 = env 12 ∧ env 5 = env 1 + env 9 ∧
      env 6 = env 12 ∧ env 7 = env 3 + env 4 ∧ env 8 = env 4 + 1 := by
  simp only [inverseRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Row.output_holds, Lin.eval_var, Lin.eval_add, Lin.eval_ofConst]

/-- The inverse application's block: 4 columns of its own and 7 rows. -/
def inverseBlock : Block Q 4 :=
  ⟨4, inverseRows⟩

/-- The inverse block's own columns of a witness: `a`, `b`, `a · b` and `z_1 · a`. -/
def inverseOwn (ω : Fin (4 + inverseBlock.k) → Fin Q) (i : Fin 4) : Fin Q :=
  ω (Fin.natAdd 4 i)

/-- The inverse application's rows hold at a witness exactly when its private inputs multiply to
1, its gates' columns hold `a · b` and `z_1 · a`, and its next state is `inverseF a z`. -/
theorem inverseApp_holds_iff (z : Fin 4 → Fin Q) (ω : Fin (4 + inverseBlock.k) → Fin Q) :
    inverseBlock.valid z ω ↔
      inverseOwn ω 0 * inverseOwn ω 1 = 1 ∧ inverseOwn ω 2 = 1 ∧
        inverseOwn ω 3 = z 1 * inverseOwn ω 0 ∧
        inverseBlock.step z ω = inverseF (inverseOwn ω 0) z := by
  have e1 : inverseBlock.env z ω 1 = z 0 := inverseBlock.env_state z ω (0 : Fin 4)
  have e2 : inverseBlock.env z ω 2 = z 1 := inverseBlock.env_state z ω (1 : Fin 4)
  have e3 : inverseBlock.env z ω 3 = z 2 := inverseBlock.env_state z ω (2 : Fin 4)
  have e4 : inverseBlock.env z ω 4 = z 3 := inverseBlock.env_state z ω (3 : Fin 4)
  have e5 : inverseBlock.env z ω 5 = inverseBlock.step z ω 0 :=
    inverseBlock.env_witness z ω (Fin.castAdd inverseBlock.k (0 : Fin 4))
  have e6 : inverseBlock.env z ω 6 = inverseBlock.step z ω 1 :=
    inverseBlock.env_witness z ω (Fin.castAdd inverseBlock.k (1 : Fin 4))
  have e7 : inverseBlock.env z ω 7 = inverseBlock.step z ω 2 :=
    inverseBlock.env_witness z ω (Fin.castAdd inverseBlock.k (2 : Fin 4))
  have e8 : inverseBlock.env z ω 8 = inverseBlock.step z ω 3 :=
    inverseBlock.env_witness z ω (Fin.castAdd inverseBlock.k (3 : Fin 4))
  have e9 : inverseBlock.env z ω 9 = inverseOwn ω 0 :=
    inverseBlock.env_witness z ω (Fin.natAdd 4 (0 : Fin 4))
  have e10 : inverseBlock.env z ω 10 = inverseOwn ω 1 :=
    inverseBlock.env_witness z ω (Fin.natAdd 4 (1 : Fin 4))
  have e11 : inverseBlock.env z ω 11 = inverseOwn ω 2 :=
    inverseBlock.env_witness z ω (Fin.natAdd 4 (2 : Fin 4))
  have e12 : inverseBlock.env z ω 12 = inverseOwn ω 3 :=
    inverseBlock.env_witness z ω (Fin.natAdd 4 (3 : Fin 4))
  have hrows : inverseBlock.valid z ω ↔ RowsHold (inverseBlock.env z ω) inverseRows := Iff.rfl
  rw [hrows, rowsHold_inverseRows, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12]
  constructor
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7⟩
    refine ⟨h1.trans h2, h2, h3.symm, funext fun j => ?_⟩
    fin_cases j
    · exact h4
    · exact h5.trans h3.symm
    · exact h6
    · exact h7
  · rintro ⟨h1, h2, h3, h4⟩
    exact ⟨h1.trans h2.symm, h2, h3.symm, congrFun h4 0, (congrFun h4 1).trans h3.symm,
      congrFun h4 2, congrFun h4 3⟩

/-- The inverse block's own columns on the private inputs `a` and `b`: `a`, `b`, `a · b` and
`z_1 · a`. -/
def inverseColumns (a b : Fin Q) (z : Fin 4 → Fin Q) : Fin 4 → Fin Q :=
  ![a, b, a * b, z 1 * a]

/-- The inverse block's witness on the private inputs `a` and `b`: `z_{i+1} = inverseF a z`, then
its own columns. -/
def inverseWitness (a b : Fin Q) (z : Fin 4 → Fin Q) : Fin (4 + inverseBlock.k) → Fin Q :=
  Fin.append (inverseF a z) (inverseColumns a b z)

theorem inverseWitness_step (a b : Fin Q) (z : Fin 4 → Fin Q) :
    inverseBlock.step z (inverseWitness a b z) = inverseF a z :=
  funext fun j => Fin.append_left (inverseF a z) (inverseColumns a b z) j

theorem inverseWitness_own (a b : Fin Q) (z : Fin 4 → Fin Q) (i : Fin 4) :
    inverseOwn (inverseWitness a b z) i = inverseColumns a b z i :=
  Fin.append_right (inverseF a z) (inverseColumns a b z) i

/-- The witness on the private inputs `a` and `b` is valid exactly when `a · b = 1`. -/
theorem inverseWitness_valid_iff (a b : Fin Q) (z : Fin 4 → Fin Q) :
    inverseBlock.valid z (inverseWitness a b z) ↔ a * b = 1 := by
  have h0 : inverseOwn (inverseWitness a b z) 0 = a := inverseWitness_own a b z 0
  have h1 : inverseOwn (inverseWitness a b z) 1 = b := inverseWitness_own a b z 1
  have h2 : inverseOwn (inverseWitness a b z) 2 = a * b := inverseWitness_own a b z 2
  have h3 : inverseOwn (inverseWitness a b z) 3 = z 1 * a := inverseWitness_own a b z 3
  rw [inverseApp_holds_iff z (inverseWitness a b z), h0, h1, h2, h3, inverseWitness_step a b z]
  exact ⟨fun h => h.1, fun h => ⟨h, h, rfl, rfl⟩⟩

/-- The inverse block has a valid witness with next state `out` exactly when `out` is
`inverseF a z` for some `a` with an inverse `b`. -/
theorem inverseApp_transition (z out : Fin 4 → Fin Q) :
    (∃ ω, inverseBlock.valid z ω ∧ inverseBlock.step z ω = out) ↔
      ∃ a b : Fin Q, a * b = 1 ∧ out = inverseF a z := by
  constructor
  · rintro ⟨ω, hv, rfl⟩
    have h := (inverseApp_holds_iff z ω).mp hv
    exact ⟨inverseOwn ω 0, inverseOwn ω 1, h.1, h.2.2.2⟩
  · rintro ⟨a, b, hab, rfl⟩
    exact ⟨inverseWitness a b z, (inverseWitness_valid_iff a b z).mpr hab,
      inverseWitness_step a b z⟩

end ProtogaLattice.Exec.Circuit
