import ProtogaLattice.Implementation.Compression.Akita.Registered.Columns
import ProtogaLattice.Implementation.Compression.Akita.Registered.Running

/-! # Registered kind-15 named checks for the running and fresh claims -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay

open CompressedArgument CompressedVerifiedFile
attribute [local instance] Circuit.fact_nonSquare_v1

structure LaneData (e : ℕ) where
  cs : LaneCCS e
  width : cs.w = 4
  spans : List Span
  pp : CompressedPrefix.State

variable {e k : ℕ} {st : Fin k → CompressedPrefix.Statement}

def publicValues (D : LaneData e) (s : CompressedPrefix.Statement) (p : CompressedPrefix.Part) :
    Fin (D.cs.w + D.cs.w) → CompressedPrefix.Field :=
  let digest := LaneCost.UpdateInput.Fresh.hash D.pp s.steps s.z0 s.zn p.running
  Fin.append p.input digest ∘ Fin.cast (congrArg (fun w => w + w) D.width)

def checkClaim (D : LaneData e) (s : CompressedPrefix.Statement) (p : CompressedPrefix.Part)
    (named : Fin 5 → Chunk 64) (d : FreshDraws) (last : E) (running : Bool) : Bool :=
  if running then
    withTab (constantColumn D.cs p.running.r) fun constants =>
      runningCheck (Protocols.binBits (by decide)) p.running named constants
  else
    withTab (publicValues D s p) fun state => freshCheck D.cs state d named last

def namedChecks (data : Fin k → LaneData e) (f : File st) : Bool :=
  let ns := CompressedPrefix.Statement.steps ∘ st
  decide (∀ i : Fin (claimCount ns),
    let j := claimAt ns i
    let d := f.draws.fresh j.1
    checkClaim (data j.1) (st j.1) (f.parts j.1) (f.arg.named i) d
      (lastRound (f.arg.fresh j.1) d.rho) j.2 = true)

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
