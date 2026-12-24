import ProtogaLattice.Proofs.Circuits.Assembly.ReferenceApps
import tests.Meta.AxiomAudit

/-!
# The built-in applications as blocks: the counter, the inverse application and the Poseidon2 chain

Rust ships three applications on the IVC's state of 4 elements, built with `StepBuilder`
(`crates/protogalattice/src/circuit/apps/`): `counter`, `inverse` and `chain`. Lean's blocks for
them are `counterBlock`, `inverseBlock` (`Proofs.Circuits.Assembly.ReferenceApps`) and
`chainApp.block` (`Proofs.Circuits.Assembly.ChainApp`). Each `def … : Prop` states one claim and
the `theorem` after it proves it from the library.

* `BlockCCS`: a block's local assignment `(1, z, ω)` satisfies the block's compiled CCS exactly
  when `ω` is a valid witness at `z`.
* `ReferenceAppsTransition`: what the three blocks' rows mean. The counter's hold exactly when
  `z_{i+1} = z_i + 1`. The inverse application's hold exactly when `a · b = 1`, its two product
  columns hold their products and `z_{i+1} = (z_0 + a, z_1 · a, z_2 + z_3, z_3 + 1)`. The chain's
  imply `z_{i+1} = chainF z_i`, and its circuit's own witness is valid. Each block has a valid
  witness with next state `out` exactly when `out` is its step's result.

`#guard` runs the counter's and the inverse application's compiled CCSs over v1's field on
accepted and rejected assignments, and the three steps on states. The chain's 154 rows run compiled,
in `scripts/reference_apps_vectors.lean`, which emits `vectors/reference_apps/apps.json`. The
guards are tests, not proofs.
-/

namespace ProtogaLattice.Tests.ExecReferenceApps

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

/-- For every block of rows, on at least its rows and columns, the local assignment `(1, z, ω)`
satisfies the block's compiled CCS exactly when `ω` is a valid witness at `z`. -/
def BlockCCS : Prop :=
  ∀ (q zw : ℕ) [NeZero q] (B : Circuit.Block q zw) (n M : ℕ), B.rows.length ≤ n → B.width ≤ M →
    ∀ (z : Fin zw → Fin q) (ω : Fin (zw + B.k) → Fin q),
      (compileCells n M zw B.rows).satC (B.assignment M z ω) = true ↔ B.valid z ω

theorem blockCCS : BlockCCS :=
  fun _ _ _ B _ _ hn hM z ω => B.satC_compileCells_iff hn hM z ω

/-- The counter's rows hold exactly when `z_{i+1} = z_i + 1`; the inverse application's hold
exactly when `a · b = 1`, its product columns hold `a · b` and `z_1 · a`, and
`z_{i+1} = (z_0 + a, z_1 · a, z_2 + z_3, z_3 + 1)`, and its witness on given private inputs is valid
exactly when `a · b = 1`; the chain's rows imply `z_{i+1} = chainF z_i` and its circuit's own
witness is valid; and each of the three blocks has a valid witness with next state `out` exactly
when `out` is its step's result, for the inverse application on some `a` with an inverse. -/
def ReferenceAppsTransition : Prop :=
  (∀ (z : Fin 4 → Fin Q) (ω : Fin (4 + counterBlock.k) → Fin Q),
    counterBlock.valid z ω ↔ counterBlock.step z ω = counterF z) ∧
  (∀ z out : Fin 4 → Fin Q,
    (∃ ω, counterBlock.valid z ω ∧ counterBlock.step z ω = out) ↔ out = counterF z) ∧
  (∀ (z : Fin 4 → Fin Q) (ω : Fin (4 + inverseBlock.k) → Fin Q),
    inverseBlock.valid z ω ↔
      inverseOwn ω 0 * inverseOwn ω 1 = 1 ∧ inverseOwn ω 2 = 1 ∧
        inverseOwn ω 3 = z 1 * inverseOwn ω 0 ∧
        inverseBlock.step z ω = inverseF (inverseOwn ω 0) z) ∧
  (∀ (a b : Fin Q) (z : Fin 4 → Fin Q),
    inverseBlock.valid z (inverseWitness a b z) ↔ a * b = 1) ∧
  (∀ z out : Fin 4 → Fin Q,
    (∃ ω, inverseBlock.valid z ω ∧ inverseBlock.step z ω = out) ↔
      ∃ a b : Fin Q, a * b = 1 ∧ out = inverseF a z) ∧
  (∀ (z : Fin 4 → Fin Q) (ω : Fin (4 + chainApp.block.k) → Fin Q),
    chainApp.block.valid z ω → chainApp.block.step z ω = chainF z) ∧
  (∀ z : Fin 4 → Fin Q, chainApp.block.valid z (chainApp.witness z) ∧
    chainApp.block.step z (chainApp.witness z) = chainF z) ∧
  ∀ z out : Fin 4 → Fin Q,
    (∃ ω, chainApp.block.valid z ω ∧ chainApp.block.step z ω = out) ↔ out = chainF z

theorem referenceAppsTransition : ReferenceAppsTransition :=
  ⟨counterApp_holds_iff, counterApp.transition_iff, inverseApp_holds_iff, inverseWitness_valid_iff,
    inverseApp_transition, chainApp.block_sound, chainApp.block_complete, chainApp.transition_iff⟩

/-! ## Runs over v1's field -/

/-- The counter's CCS at `StepBuilder`'s padded size. -/
def counterCCS : FqCCS Q 16 16 4 :=
  compileCells 16 16 4 counterBlock.rows

/-- The inverse application's CCS at `StepBuilder`'s padded size. -/
def inverseCCS : FqCCS Q 16 16 4 :=
  compileCells 16 16 4 inverseBlock.rows

/-- A state whose third element wraps to `0`. -/
def counterStart : Fin 4 → Fin Q :=
  ![0, 1, -1, 9223372036854775808]

def inverseStart : Fin 4 → Fin Q :=
  ![3, 5, 7, 11]

def chainStart : Fin 4 → Fin Q :=
  ![1, 2, 3, 4]

/-- `chainF chainStart`, from `paper/checks/poseidon2_params.py`'s permutation. -/
def chainSecond : Fin 4 → Fin Q :=
  ![12299433988574923373, 11512404033252519319, 12138696488806327796, 14447681182081508898]

/-- The counter's assignment at `counterStart`, from its circuit's own witness. -/
def counterZ : Fin 16 → Fin Q :=
  counterBlock.assignment 16 counterStart (counterApp.witness counterStart)

/-- The inverse application's assignment at `inverseStart` on the private inputs `a` and `b`. -/
def inverseZ (a b : Fin Q) : Fin 16 → Fin Q :=
  inverseBlock.assignment 16 inverseStart (inverseWitness a b inverseStart)

#guard List.ofFn (counterF counterStart) == [1, 2, 0, 9223372036854775809]
#guard counterCCS.satC counterZ
#guard !counterCCS.satC (Function.update counterZ 5 (counterZ 5 + 1))

#guard List.ofFn (inverseF 2 inverseStart) == [5, 10, 18, 12]
#guard inverseCCS.satC (inverseZ 2 9223372036854775779)
#guard inverseCCS.satC (inverseZ (-1) (-1))
#guard !inverseCCS.satC (inverseZ 0 0)
#guard !inverseCCS.satC (inverseZ 2 3)
#guard !inverseCCS.satC (Function.update (inverseZ 1 1) 6 0)

#guard List.ofFn (chainF chainStart) == List.ofFn chainSecond
#guard List.ofFn (chainF chainSecond) ==
  [15736906433914078022, 3135896260225363145, 17636486772559745671, 15047406190768598574]
#guard List.ofFn (chainF chainStart) != List.ofFn (Function.update chainSecond 0 0)

/-! ## Axiom audit: targets and the library theorems of `Proofs.Circuits.Assembly.ReferenceApps` -/

#audit_axioms ProtogaLattice.Tests.ExecReferenceApps.blockCCS
#audit_axioms ProtogaLattice.Tests.ExecReferenceApps.referenceAppsTransition

#audit_axioms ProtogaLattice.Exec.Circuit.Block.zAt_assignment
#audit_axioms ProtogaLattice.Exec.Circuit.Block.satC_compileCells_iff
#audit_axioms ProtogaLattice.Exec.Circuit.AppCircuit.transition_iff
#audit_axioms ProtogaLattice.Exec.Circuit.counterBlock_rows
#audit_axioms ProtogaLattice.Exec.Circuit.counterApp_holds_iff
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_inverseRows
#audit_axioms ProtogaLattice.Exec.Circuit.inverseApp_holds_iff
#audit_axioms ProtogaLattice.Exec.Circuit.inverseWitness_step
#audit_axioms ProtogaLattice.Exec.Circuit.inverseWitness_own
#audit_axioms ProtogaLattice.Exec.Circuit.inverseWitness_valid_iff
#audit_axioms ProtogaLattice.Exec.Circuit.inverseApp_transition

end ProtogaLattice.Tests.ExecReferenceApps
