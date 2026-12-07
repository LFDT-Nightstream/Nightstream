import ProtogaLattice.Proofs.Nebula.Memory.Completeness
import ProtogaLattice.Proofs.Nebula.Memory.Soundness

/-! # Soundness and completeness of memory checking -/

namespace ProtogaLattice.Claims.Nebula

open ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

/-- For a valid plan, an accepted memory run realizes the statement's execution, final timestamp
and memory root, or two of its hash inputs collide, or an unbalanced segment passes the product test. -/
theorem sound {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : Statement σ Digest} {run : List (Invocation σ Digest)}
    (valid : ctx.plan.Valid) (accepted : Accepts ctx app stmt run) :
    Attests ctx app stmt run ∨ RunCollision ctx run stmt.segments ∨
      ∃ k < stmt.segments, BadChallenge ctx (segmentView ctx run k) :=
  soundness valid accepted

/-- On a valid plan, a reference execution with the prescribed port width and length and between
one and sMax segments admits an accepted run with the same ports for any hash and challenge function. -/
theorem complete {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {s₀ s : σ} {final : Machine} {steps : List (List (Option PortAccess))} {segments : ℕ}
    (valid : ctx.plan.Valid) (width : ∀ ports ∈ steps, ports.length = ctx.plan.bOps)
    (count : steps.length = segments * ctx.plan.n)
    (range : 1 ≤ segments ∧ segments ≤ ctx.plan.sMax)
    (exec : Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) steps s final) :
    ∃ run : List (Invocation σ Digest),
      Accepts ctx app (honestStatement ctx s₀ s final segments) run ∧
        run.map Invocation.ports = steps :=
  completeness valid width count range exec

end ProtogaLattice.Claims.Nebula
