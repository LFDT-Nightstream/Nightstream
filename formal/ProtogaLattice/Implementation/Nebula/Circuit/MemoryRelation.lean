import ProtogaLattice.Implementation.Nebula.Circuit.RowList
import ProtogaLattice.Implementation.Nebula.Circuit.FactorWords

/-!
# The step relation of a memory application

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at `4630ccf`,
`formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/MemoryCircuit.lean`, its section on
semantics (Apache-2.0; see `NOTICE`). Only the names and the imports differ, except that the carry
has DR-033's 42 words. SuperNeo's circuit rows come with the circuit, so the relation stands
alone here.

Owns the step relation that the memory circuit proves: the decoding of a witness value list into a
step witness, the step function, which is the state digest of the output application words and the
output carry words (SuperNeo's SPEC.md section 7.5), and the validity predicate, which is the
memory rows on the input state, the application's rows and the honest auxiliary words. It does not
own the rows or the proofs. -/

namespace ProtogaLattice.Exec.Memory.MemoryApp

open ProtogaLattice.Protocols.Memory

variable (p : Geometry) (app : PortApp p)

/-- Witness word `k` of a witness value list. -/
def wordOf (witness : List F) (k : ℕ) : F := witness.getD k 0

/-- The decoded step witness of a witness value list. -/
def decode (witness : List F) : StepWitness p app.toAppShape :=
  StepWitness.ofWords p app.toAppShape (wordOf witness)

/-- The step function: the state digest of the output application words and the output carry
words (SuperNeo's SPEC.md section 7.5). -/
def step (_input witness : List F) : List F :=
  stateWords (List.ofFn fun k : Fin app.width => wordOf witness (Words.appOut p app.toAppShape k))
    (List.ofFn fun k : Fin 42 => wordOf witness (Words.carryOut k))

/-- The validity predicate: the memory rows on the input state, the application's rows, and the
honest auxiliary words (`AuxHonest`). -/
def valid (input witness : List F) : Prop :=
  (decode p app witness).RowsHold input ∧ ConstraintsHold (decode p app witness).view.env app.rows ∧
    AuxHonest p app.toAppShape (wordOf witness)

end ProtogaLattice.Exec.Memory.MemoryApp
