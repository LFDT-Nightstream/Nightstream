import W24Memory

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Pieces

open ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory

variable {K Digest σ W : Type} [CommRing K] {T : IVC.Types}

structure Report (Digest σ W : Type) where
  states : List ((σ × W) × (σ × W))
  chain : List (Memory.HashInput Digest)
  targets : List (SegmentView Digest)

variable (d : PieceMemoryData (Fin 3 → K) Digest σ W T)

def statePairs : σ × W → List T.Witness → List ((σ × W) × (σ × W))
  | x, [] => [(x, (d.claim.final, d.claim.finalWords))]
  | x, a :: ws => ((d.read a).input, x) :: statePairs (d.read a).output ws

def report (ws : List T.Witness) : Report Digest σ W :=
  let run := runOf d.read ws
  ⟨statePairs d (d.claim.initial, d.startWords) ws, runInputs d.ctx run d.claim.segments,
    (List.range d.claim.segments).map (segmentView d.ctx run)⟩

def StateHit (pkt : Report Digest σ W) : Prop :=
  ∃ pr ∈ pkt.states, d.binding.Collision pr.1 pr.2

def ChainHit (pkt : Report Digest σ W) : Prop :=
  (∀ x ∈ pkt.chain, x.Canonical d.ctx.plan.laneLength d.ctx.plan.n) ∧
    CollisionIn d.ctx.hash pkt.chain pkt.chain

def RoundHit (pkt : Report Digest σ W) : Prop :=
  ∃ v ∈ pkt.targets, RoundBad d.ctx v (v.eta d.ctx)

def MemoryHit (pkt : Report Digest σ W) : Prop :=
  StateHit d pkt ∨ ChainHit d pkt ∨ RoundHit d pkt

def Aligned : σ × W → List T.Witness → Prop
  | x, [] => x = (d.claim.final, d.claim.finalWords)
  | x, a :: ws => (d.read a).input = x ∧ Aligned (d.read a).output ws

def Execution (ws : List T.Witness) : Prop :=
  d.scheme.ValidRun d.initial ws ∧ ws.foldl d.scheme.step d.initial = d.final ∧
  Aligned d (d.claim.initial, d.startWords) ws ∧
  (runOf d.read ws).length = ws.length * d.n ∧
  Attests d.ctx d.app (d.claim.statement (ws.length * d.n)) (runOf d.read ws)

private theorem alignOrHit (ws : List T.Witness) (z : T.State) (x : σ × W)
    (run : d.scheme.ValidRun z ws) (start : z = d.binding.digest x.1 x.2)
    (reach : d.Reach (d.binding.decode x.2))
    (last : ws.foldl d.scheme.step z = d.binding.digest d.claim.final d.claim.finalWords) :
    Aligned d x ws ∨ ∃ pr ∈ statePairs d x ws, d.binding.Collision pr.1 pr.2 := by
  induction ws generalizing z x with
  | nil =>
    rcases d.binding.eq_or_collision (x := x) (y := (d.claim.final, d.claim.finalWords))
      (start.symm.trans last) with same | hit
    · exact .inl same
    · exact .inr ⟨_, List.mem_cons_self, hit⟩
  | cons a ws ih =>
    obtain ⟨ha, tail⟩ := run
    rcases d.binding.eq_or_collision (x := (d.read a).input) (y := x)
        ((d.refines.opens z a ha).symm.trans start) with same | hit
    · have carry : (d.read a).carryIn = x.2 := congrArg Prod.snd same
      obtain ⟨holds, next⟩ := d.refines.holds z a ha (carry ▸ reach)
      rcases ih _ (d.read a).output tail holds.stateOut next last with aligned | ⟨pr, mem, bad⟩
      · exact .inl ⟨same, aligned⟩
      · exact .inr ⟨pr, List.mem_cons_of_mem _ mem, bad⟩
    · exact .inr ⟨_, List.mem_cons_self, hit⟩

private theorem noStateCollision (ws : List T.Witness) (x : σ × W) (aligned : Aligned d x ws) :
    ¬ RunStateCollision d.read d.binding x ws (d.claim.final, d.claim.finalWords) := by
  induction ws generalizing x with
  | nil =>
    rintro (impossible | diff)
    · exact impossible
    · exact diff.1 aligned
  | cons a ws ih =>
    rintro ((first | more) | last)
    · exact first.1 aligned.1
    · exact ih _ aligned.2 (.inl more)
    · exact ih _ aligned.2 (.inr last)

theorem execution_or_hit (ws : List T.Witness)
    (checks : ClaimChecks d.ctx d.binding d.startWords d.n ws.length d.initial d.final d.claim)
    (run : d.scheme.ValidRun d.initial ws) (last : ws.foldl d.scheme.step d.initial = d.final) :
    Execution d ws ∨ MemoryHit d (report d ws) := by
  rcases alignOrHit d ws _ (d.claim.initial, d.startWords) run checks.start
      (by rw [show (d.claim.initial, d.startWords).2 = d.startWords from rfl, d.startDecode]
          exact d.refines.start) (last.trans checks.final) with aligned | bad
  · rcases accepts_or_collision d.scheme d.refines d.startDecode run last checks with accepted | bad
    · rcases soundness d.planValid accepted with ran | chain | ⟨k, hk, bad⟩
      · exact .inl ⟨run, last, aligned, accepted.steps, ran⟩
      · exact .inr (.inr (.inl ⟨runInputs_canonical d.planValid accepted, chain⟩))
      · have count := accepted.steps.trans accepted.stepCount
        obtain ⟨c, final, _⟩ := accepted.terminal
        have closes := ((finalCarry_isSome_iff d.planValid count).mp ⟨c, final⟩).2
        exact .inr (.inr (.inr ⟨_, List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩,
          closes k hk, bad.1⟩))
    · exact (noStateCollision d ws _ aligned bad).elim
  · exact .inr (.inl bad)

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.execution_or_hit

end ProtogaLattice.Akita.Fresh24.Pieces
