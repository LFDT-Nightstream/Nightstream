import ProtogaLattice.Implementation.Compression.Akita.Registered.Replay
import ProtogaLattice.Proofs.Compression.Akita.Setup.Placement

/-! # Registered lookup and row denominators and the terminal key equality -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
open CompressedArgument CompressedVerifiedFile CompressedTranscript Compression.Verifier
attribute [local instance] Circuit.fact_nonSquare_v1
variable {k : ℕ} {st : Fin k → CompressedPrefix.Statement}

def offTable (bound : ℕ) (tau : Fin 4 → Word) : Bool :=
  decide (∀ i, ∀ v : Fin (2 * bound + 1), ((tau i).val : Base) ≠ tableValue bound v.val)

def rowUnits (x : E) : Bool :=
  decide (∀ i : Fin 5, 1 + x ^ 2 ^ i.val ≠ 0)

def denominators (f : File st) : Bool :=
  let steps := CompressedPrefix.Statement.steps ∘ st
  rowUnits f.draws.omega && decide (∀ i : Fin (claimCount steps),
    (claimAt steps i).2 = true →
      offTable ((steps (claimAt steps i).1 - 1) * 128) f.draws.tau = true)

open Compression.Algebra Compression.Lib

def keyWeight (f : File st) : E :=
  let steps := CompressedPrefix.Statement.steps ∘ st
  let ρ := List.ofFn f.draws.rho
  let claims := fun i : Fin (claimCount steps) =>
    Use.mk (f.draws.mu ^ i.val * ((RegisteredLayout.layout steps).witness i).selector ρ)
      ((ρ.take 25).drop 6) (2^19)
  weightAt 64 6 (lanes 64 f.draws.delta (eqAt (ρ.take 6))) claims (List.ofFn f.draws.zeta)

def keyChecks (f : File st) : Bool :=
  denominators f && decide (lastRound f.arg.keyRounds.2 f.draws.zeta =
    rowScale 5 f.draws.omega * f.arg.keyValue * keyWeight f)

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
