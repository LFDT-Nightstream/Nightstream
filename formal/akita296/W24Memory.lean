import ProtogaLattice.Proofs.Compression.Heterogeneous.Create
import ProtogaLattice.Proofs.Nebula.Memory.Round
import tests.Meta.AxiomAudit

/-! DR-034. Each recovered lane returns a transition and a memory execution, or
reports concrete inputs to an application hash or a closing Nebula round. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Application

open ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory
open ProtogaLattice.Exec.IVC.HeterogeneousFresh

variable {K Digest σ W : Type} [CommRing K] {T : IVC.Types}

inductive Report (T : IVC.Types) (Digest σ W : Type)
  | lane (left right : IVC.HashInput T)
  | memory (first last : (σ × W) × (σ × W))
      (chain : List (Memory.HashInput Digest)) (targets : List (SegmentView Digest))

variable (d : PieceMemoryData (Fin 3 → K) Digest σ W T)

def report : OneStepEvidence T → Report T Digest σ W
  | .inr (a, b) => .lane a b
  | .inl w =>
    let run := runOf d.read [w]
    .memory ((d.read w).input, (d.claim.initial, d.startWords))
      ((d.read w).output, (d.claim.final, d.claim.finalWords))
      (runInputs d.ctx run d.claim.segments)
      ((List.range d.claim.segments).map (segmentView d.ctx run))

def LaneHit : Report T Digest σ W → Prop
  | .lane a b => a ≠ b ∧ d.scheme.hash a = d.scheme.hash b
  | _ => False

def StateHit : Report T Digest σ W → Prop
  | .memory first last _ _ =>
    d.binding.Collision first.1 first.2 ∨ d.binding.Collision last.1 last.2
  | _ => False

def ChainHit : Report T Digest σ W → Prop
  | .memory _ _ chain _ =>
    (∀ x ∈ chain, x.Canonical d.ctx.plan.laneLength d.ctx.plan.n) ∧
      CollisionIn d.ctx.hash chain chain
  | _ => False

def RoundHit : Report T Digest σ W → Prop
  | .memory _ _ _ targets => ∃ v ∈ targets, RoundBad d.ctx v (v.eta d.ctx)
  | _ => False

def Hit (r : Report T Digest σ W) : Prop :=
  LaneHit d r ∨ StateHit d r ∨ ChainHit d r ∨ RoundHit d r

def Executes (e : OneStepEvidence T) : Prop :=
  ∃ w, e = .inl w ∧ d.scheme.valid d.initial w ∧ d.scheme.step d.initial w = d.final ∧
    Attests d.ctx d.app (d.claim.statement d.n) (runOf d.read [w])

theorem executes_or_hit
    (checks : ClaimChecks d.ctx d.binding d.startWords d.n 1 d.initial d.final d.claim)
    (e : OneStepEvidence T) (valid : evidenceValid d.scheme d.initial d.final e) :
    Executes d e ∨ Hit d (report d e) := by
  rcases e with w | ⟨a,b⟩
  · rcases accepts_or_collision d.scheme d.refines d.startDecode (ws := [w])
      (m := d.claim) (z0 := d.initial) (zn := d.final)
      ⟨valid.1, trivial⟩ valid.2 checks with accepted | state
    · rcases soundness d.planValid accepted with ran | chain | ⟨k, hk, bad⟩
      · exact .inl ⟨w, rfl, valid.1, valid.2, by simpa only [List.length_singleton, one_mul] using ran⟩
      · exact .inr (.inr (.inr (.inl ⟨runInputs_canonical d.planValid accepted, chain⟩)))
      · have count := accepted.steps.trans accepted.stepCount
        obtain ⟨c, final, _⟩ := accepted.terminal
        have closes := ((finalCarry_isSome_iff d.planValid count).mp ⟨c, final⟩).2
        refine .inr (.inr (.inr (.inr ?_)))
        exact ⟨_, List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩, closes k hk, bad.1⟩
    · refine .inr (.inr (.inl ?_))
      rcases state with (first | impossible) | last
      · exact Or.inl first
      · exact False.elim impossible
      · exact Or.inr last
  · exact .inr (.inl valid)

#audit_axioms ProtogaLattice.Akita.Fresh24.Application.executes_or_hit

end ProtogaLattice.Akita.Fresh24.Application
