import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Files.VerifiedFile

/-! # Executable checks of a registered kind-15 file and its joint opening -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay

open CompressedArgument CompressedVerifiedFile CompressedTranscript
attribute [local instance] Circuit.fact_nonSquare_v1

variable {k : ℕ} {st : Fin k → CompressedPrefix.Statement}

def requests (key : Key) (f : File st) : Fin 3 → OpeningRequest :=
  let span := tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))
  f.arg.openings key.commitment.2.val (Compression.Algebra.rowPoint 5 f.draws.omega)
    (List.ofFn f.draws.rho) (List.ofFn f.draws.zeta) f.draws.column span (f.row.2 - span - 2)

def cell (f : File st) (i : Fin (claimCount (CompressedPrefix.Statement.steps ∘ st))) (e x : ℕ) : E :=
  let j := claimAt (CompressedPrefix.Statement.steps ∘ st) i
  let cm := if j.2 then (f.parts j.1).running.cm else (f.parts j.1).commitment
  if hx : x < 64 then
    if he : e < 17 then ⟨(cm ⟨e,he⟩).coeff ⟨x,hx⟩,0⟩
    else if ha : e - 17 < 5 then f.arg.named i ⟨e-17,ha⟩ ⟨x,hx⟩ else 0
  else 0

def target (f : File st) : E :=
  (∑ i : Fin (claimCount (CompressedPrefix.Statement.steps ∘ st)),
     f.draws.mu ^ (i : ℕ) * Compression.Algebra.claimTarget 64 22 0 (cell f i) (fun _ => 0) f.draws.omega f.draws.delta 0) +
    (∑ i, f.draws.psi i) * ∑ c, if (claimAt (CompressedPrefix.Statement.steps ∘ st) c).2 then f.draws.xi c else 0

def rounds (f : File st) : Bool :=
  (decide (∀ c, checkRounds (f.arg.fresh c) (f.draws.fresh c).rho 0 =
    some (lastRound (f.arg.fresh c) (f.draws.fresh c).rho))) &&
  checkRounds f.arg.rounds.2 f.draws.rho (target f) ==
    some (lastRound f.arg.rounds.2 f.draws.rho) &&
  checkRounds f.arg.keyRounds.2 f.draws.zeta f.arg.keyPart == some (lastRound f.arg.keyRounds.2 f.draws.zeta)

def opening (key : Key) (budget : ℕ) (f : File st) : Bool :=
  AkitaRegisteredCubic.verify false (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1))
    0 budget key f.row f.draws.sessionBytes (requests key f) f.arg.opening.2.val

/-- Supply the registered parameter digests for the fixed statements. Success still requires
the setup, named values and aggregate checks in `RegisteredReplay.Remaining` for full acceptance. -/
def read (st : Fin k → CompressedPrefix.Statement) (pp : Fin k → CompressedPrefix.State)
    (key : Key) (budget : ℕ) (bs : Bytes) : Option (File st) :=
  if key.bytes = key30Bytes then
    (CompressedVerifiedFile.read st key pp bs).filter fun f => rounds f && opening key budget f
  else none

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
