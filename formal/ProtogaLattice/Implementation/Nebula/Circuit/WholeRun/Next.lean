import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Block
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Close

/-!
# The next state's forms of the whole-run blocks

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The second check of
each whole-run block absorbs the words of `z_{i+1}` into a Poseidon2 state, whose four lanes it
asserts equal to `z_{i+1}`. A prover reads `z_{i+1}` from those lanes once the batches have run.

* `RunBlock.nextForms`, `RunBlock.nextForms_eval`: the step block's, the run state digest of the
  last step's output words.
* `CloseBlock.nextForms`, `CloseBlock.nextForms_eval`: the close block's, the claim digest.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

namespace RunBlock

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- Where the second check, `z_{i+1}`'s digest, starts: after the first, `z_i`'s. -/
def nextStart : ℕ :=
  (digestCheck (wire p app n 0) (stateBlocks p app (RunWords.appIn p) RunWords.carryIn)
    fun i => .var (1 + i)).main.next (checksStart p app n)

/-- The four forms of `z_{i+1}` on the block's local columns: the lanes of the state that the
second check absorbs the last step's output words into. -/
def nextForms (k : Fin 4) : Lin Q :=
  (digestState (wire p app n (n - 1))
    (stateBlocks p app (RunWords.appOut p app.toAppShape) RunWords.carryOut)
    (nextStart p app n)).1 (lane k)

/-- On a witness whose rows hold, the forms give `z_{i+1}`. -/
theorem nextForms_eval (z : Fin 4 → F) (ω : Fin (4 + (block p app n).k) → F)
    (hv : (block p app n).valid z ω) (k : Fin 4) :
    (nextForms p app n k).eval ((block p app n).env z ω) = (block p app n).step z ω k := by
  have spec := (program p app n).sound (checksStart p app n) ((block p app n).env z ω)
    (program_assumptions p app n) hv
  rw [program, checks] at spec
  rw [nextForms, nextStart, digestCheck_lanes _ _ _ (MemoryApp.listFC_second _ _ _ spec) k,
    Lin.eval_var, show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app n).k k).val from by simp,
    (block p app n).env_witness z ω]
  rfl

end RunBlock

namespace CloseBlock

variable (p : Geometry) (app : PortApp p)

/-- Where the second check, the claim digest's, starts: after the first, `z_i`'s. -/
def nextStart : ℕ :=
  (digestCheck (wire p app) (stateBlocks p app) fun i => .var (1 + i)).main.next
    (checksStart p app)

/-- The four forms of `z_{i+1}` on the block's local columns: the lanes of the state that the
second check absorbs the claim's words into. -/
def nextForms (k : Fin 4) : Lin Q :=
  (digestState (wire p app) (claimBlocks p app) (nextStart p app)).1 (lane k)

/-- On a witness whose rows hold, the forms give `z_{i+1}`. -/
theorem nextForms_eval (z : Fin 4 → F) (ω : Fin (4 + (block p app).k) → F)
    (hv : (block p app).valid z ω) (k : Fin 4) :
    (nextForms p app k).eval ((block p app).env z ω) = (block p app).step z ω k := by
  have spec := (program p app).sound (checksStart p app) ((block p app).env z ω)
    (program_assumptions p app) hv
  rw [program, checks] at spec
  rw [nextForms, nextStart, digestCheck_lanes _ _ _ (MemoryApp.listFC_second _ _ _ spec) k,
    Lin.eval_var, show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app).k k).val from by simp,
    (block p app).env_witness z ω]
  rfl

end CloseBlock

end ProtogaLattice.Exec.Memory.WholeRun
