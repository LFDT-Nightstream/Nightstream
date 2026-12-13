import W24CreatePlayback
import W24MediumRecord
import W24MediumExperiment
import W24MediumMatrixRows

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
open Starstream.Work.Bytes (play)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

def fixedDigest (x : ByteArray) : Short.DigestValue := Short.tag (Keccak.sha3_256 x)

namespace Native

variable {l : Ledger} {Seed : Type} (r : Registration l) (a : Producer l Seed) (s : SetupVector)

def failedExecution (raw : ByteArray) : Prop :=
  verifyWith r.schedule l (fun e d => evaluateRows (matrixRows (r.statement e) d) e) raw = true ∧
    ∃ p : Raw.Packet (Entry l), checked l raw = some p ∧
      ¬ ExecutesCreate l.tx (endpoints l ⟨p.entry.claims, p.bytes⟩) (SmallRuns (r.statement p.entry).registered)

theorem fixed_event (seed : Seed) :
    let reg := bindSession r
    let fs := fixedOracle r
    Transaction.Small.BadCreate (fun _ => l.tx) reg.protocol
        ((play Short.encoding a (verify reg) s seed).eval fs fixedDigest) ↔
      failedExecution r ((a.run s seed).eval fs fixedDigest) := by
  intro reg fs
  rw [Wire.event_iff, failedExecution, verify_matrices_iff]
  exact (falseCreate_iff r _).symm

theorem fixed_queries (seed : Seed) :
    let fs := fixedOracle r
    let raw := (a.run s seed).eval fs fixedDigest
    ((play Short.encoding a (verify (bindSession r)) s seed).trace fs fixedDigest).length =
      ((a.run s seed).trace fs fixedDigest).length + if (checked l raw).isSome then 570 else 0 :=
  Wire.queries (bindSession r) a s seed (fixedOracle r) fixedDigest

variable [Fintype Seed]

def fixedSuccess : ℝ :=
  𝔼 seed : Seed,
    if failedExecution r ((a.run s seed).eval (fixedOracle r) fixedDigest) then 1 else 0

theorem fixedSuccess_eq :
    let reg := bindSession r
    fixedSuccess r a s = 𝔼 seed : Seed,
      if Transaction.Small.BadCreate (fun _ => l.tx) reg.protocol
        ((play Short.encoding a (verify reg) s seed).eval (fixedOracle r) fixedDigest)
      then (1 : ℝ) else 0 := by
  intro reg
  refine Finset.expect_congr rfl fun seed _ => ?_
  exact if_congr (fixed_event r a s seed).symm rfl rfl

end Native

namespace Medium.Native

variable {l : Ledger} {Seed : Type} (r : Registration l) (a : Producer l Seed) (s : SetupVector)

def failedExecution (raw : ByteArray) : Prop :=
  verifyWith r.schedule l (fun e d => evaluateRows (matrixRows (r.statement e) d) e) raw = true ∧
    ∃ p : Raw.Packet (Entry l), checked l raw = some p ∧
      ¬ ExecutesCreate l.tx (endpoints l ⟨p.entry.claims, p.bytes⟩) (LinkedRuns (r.statement p.entry))

theorem fixed_event (seed : Seed) :
    let reg := bindSession r
    let fs := fixedOracle r
    Transaction.Linked.BadCreate (fun _ => l.tx) reg.protocol
        ((play Short.encoding a (verify reg) s seed).eval fs fixedDigest) ↔
      failedExecution r ((a.run s seed).eval fs fixedDigest) := by
  intro reg fs
  rw [Medium.event_iff, failedExecution, verify_matrices_iff]
  exact (falseCreate_iff r _).symm

theorem fixed_queries (seed : Seed) :
    let fs := fixedOracle r
    let raw := (a.run s seed).eval fs fixedDigest
    ((play Short.encoding a (verify (bindSession r)) s seed).trace fs fixedDigest).length =
      ((a.run s seed).trace fs fixedDigest).length + if (checked l raw).isSome then 570 else 0 :=
  Medium.queries (bindSession r) a s seed (fixedOracle r) fixedDigest

variable [Fintype Seed]

def fixedSuccess : ℝ :=
  𝔼 seed : Seed,
    if failedExecution r ((a.run s seed).eval (fixedOracle r) fixedDigest) then 1 else 0

theorem fixedSuccess_eq :
    let reg := bindSession r
    fixedSuccess r a s = 𝔼 seed : Seed,
      if Transaction.Linked.BadCreate (fun _ => l.tx) reg.protocol
        ((play Short.encoding a (verify reg) s seed).eval (fixedOracle r) fixedDigest)
      then (1 : ℝ) else 0 := by
  intro reg
  refine Finset.expect_congr rfl fun seed _ => ?_
  exact if_congr (fixed_event r a s seed).symm rfl rfl

end Medium.Native

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.fixed_event
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.fixed_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.fixedSuccess_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.fixed_event
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.fixed_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.fixedSuccess_eq
