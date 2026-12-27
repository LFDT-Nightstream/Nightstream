import tests.Whiteout.Verification

/-! # Honest packet verification across three attempts -/

namespace Whiteout.Execution

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh Whiteout.Adapter
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

structure Produced {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Native) (W : ℕ → ZMod Q) (bs : Bytes) where
  body : Packet.Body
  trace : Trace
  pads : Slots E
  v : Chunk 241
  issued : prove r shape body.commitment body.payload.padCommitment W pads = some (body.wire,trace)
  encoded : Packet.read (registration r shape) bs = some body
  opened : native (registration r shape) (honestClaim r shape body trace) = some v
  consistent : Completion.Consistent body.payload v
  product : v 5 = body.payload.completion.product.terminal 0 *
    body.payload.completion.product.terminal 1
  fused : let c := Completion.capture v
          v 240 = Completion.fusedCombination c.gamma c.zeta (Completion.fusedPoint body.payload c)

variable {n : ℕ} {r : Joint.Registered n} {shape : CreateProfile r.batches r.profile.wVars}
    {native : Native} {W : ℕ → ZMod Q}

theorem packet_complete {bs : Bytes} (lanes : PrivateLanes r)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars)
    (p : Produced r shape native W bs) :
    verify r shape native bs = true ∧ (honestClaim r shape p.body p.trace).rows.check p.pads = true ∧
    p.body.payload.evaluation - p.pads 358 =
      ProtogaLattice.Compression.Lib.mle (List.ofFn p.trace.rho) (RegisteredLanes.embedTable W) := by
  obtain ⟨prepared, rows⟩ := complete r shape lanes W p.pads clear p.issued p.encoded
  refine ⟨(verify_iff ..).mpr ⟨_, _, prepared, p.opened, p.consistent, ?_⟩, rows⟩
  exact decide_eq_true ⟨p.consistent.1.trans p.product, p.consistent.2.2.2.2.2.trans p.fused⟩

theorem three_attempts {Ω : Type} [Fintype Ω] {μ : Retry.Law Ω} {δ ε : ℝ}
    (a : Ω → Retry.Attempts Bytes)
    (lanes : PrivateLanes r)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars)
    (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (bounds : Retry.Bounds μ a δ ε)
    (emitted : ∀ ω, (a ω).Checked (fun bs => Nonempty (Produced r shape native W bs))) :
    μ.prob (fun ω => ¬ ∃ bs, (a ω).run = some bs ∧ verify r shape native bs = true) ≤
      δ * (1 + ε + ε^2) + ε^3 := by
  apply Retry.honest_failure_le hδ hε bounds
  intro ω
  have ok : ∀ bs, Nonempty (Produced r shape native W bs) → verify r shape native bs = true :=
    fun _ h => h.elim fun p => (packet_complete lanes clear p).1
  obtain ⟨one, two, three⟩ := emitted ω
  exact ⟨fun bs h => ok bs (one bs h), fun hr bs h => ok bs (two hr bs h),
    fun hr bs h => ok bs (three hr bs h)⟩

end
end Whiteout.Execution
