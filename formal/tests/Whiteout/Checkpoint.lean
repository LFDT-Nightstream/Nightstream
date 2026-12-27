import tests.Whiteout.Verification
import tests.Whiteout.InteractiveSoundness

/-! # Restoring a registered attempt from a verified opening certificate -/

namespace Whiteout.Execution

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game
open ProtogaLattice.Compression ProtogaLattice.Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Native)

def restoreAttempt (c : Packet.Claim) (W : ℕ → ZMod Q) (pads : Slots E) : Interactive.Attempt :=
  ⟨W, pads, draws c.trace, decode (c.body.wire - pads), decodeAux (c.body.wire - pads)⟩

theorem restore_wire (c : Packet.Claim) (W : ℕ → ZMod Q) (pads : Slots E) :
    (restoreAttempt c W pads).wire = c.body.wire := by
  simp only [Interactive.Attempt.wire, restoreAttempt, pack_decode, sub_add_cancel]

variable {V T : Type} [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T]

structure Certificate (V T : Type) [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T] where
  raw : Bytes
  claim : Packet.Claim
  record : Chunk 241
  view : LinearOpening.View E V T
  labels : ℕ → E
  bounds : Sigma.Bounds E V
  W : ℕ → ZMod Q
  checked : Accepted r shape native raw claim record
  evidence : Evidence r shape claim record view labels bounds
  noCancel : ¬Residual.cancelled claim.rows (view.pads (recover checked evidence)) labels
  base : view.table (recover checked evidence) = RegisteredLanes.embedTable W

variable {r shape native}

def Certificate.attempt (z : Certificate r shape native V T) :=
  restoreAttempt z.claim z.W (z.view.pads (recover z.checked z.evidence))

theorem Certificate.valid (z : Certificate r shape native V T) :
    Interactive.accepts r shape z.attempt := by
  obtain ⟨_, rows, last⟩ := same_opening z.checked z.evidence z.noCancel
  rw [z.base] at last
  unfold Interactive.accepts Certificate.attempt
  rw [restore_wire]
  exact (application r shape z.checked.prepared _ _).mp ⟨rows,last⟩

theorem packet_bound {queries : ℕ} {Break : Type} (lanes : PrivateLanes r)
    (c : CheckpointOpening (Interactive.game r shape) queries (Certificate r shape native V T) Break)
    (bytes : c.Tape → Bytes)
    (run : ∀ ω, (c.actual ω).isSome ↔ verify r shape native (bytes ω) = true)
    (same : ∀ ω z, c.outcome ω = some (.inl z) → z.raw = bytes ω ∧ c.actual ω = some z.attempt) :
    @chance _ c.finite (fun ω => verify r shape native (bytes ω) = true ∧ r.FalseClaim) ≤
      queries * Interactive.error 23 +
      (@chance _ c.finite c.Miss + @chance _ c.finite c.Collision) +
      @chance _ c.finite (fun ω => ∃ a, c.actual ω = some a ∧ r.Collision a.W) := by
  have eqn : (fun ω => verify r shape native (bytes ω) = true ∧ r.FalseClaim) =
      (fun ω => (c.actual ω).isSome ∧ r.FalseClaim) := by
    funext ω
    exact propext (and_congr (run ω).symm Iff.rfl)
  rw [eqn]
  apply Interactive.checkpoint r shape lanes c
  intro ω a cert ha found
  have eq := Option.some.inj (ha.symm.trans (same ω cert found).2)
  exact eq.symm ▸ cert.valid

end
end Whiteout.Execution
