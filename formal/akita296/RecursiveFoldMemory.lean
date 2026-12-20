import RecursiveFoldV1
import W24PieceHistoryBase

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold

open Protocols.IVC AdaptiveFoldGame HeterogeneousCreate Akita.Fresh24
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1

structure Registration (e k : ℕ) where
  seed : List UInt8
  run : Fin k → HeterogeneousCreate.Run e
  prior : Fin k → ℕ
  checked : ∀ c, (run c).Checked (prior c + 1)

namespace Registration

variable {e k : ℕ} (r : Registration e k)

abbrev app (c : Fin k) : AdaptiveFoldGame.Application :=
  ⟨e, (r.run c).colFits, (r.run c).block, (r.run c).spans, (r.run c).laneFits⟩

abbrev lane (c : Fin k) := (r.run c).lane r.seed

abbrev Proof (c : Fin k) := RunProof (ℓ₀ := 6) (r.lane c)

structure Submission where
  terminal : ∀ c, r.Proof c
  slots : ∀ c, Fin (r.prior c) → r.Proof c

abbrev Witnesses := (c : Fin k) → Fin (r.prior c + 1) → (r.lane c).types.FreshWitness

variable (s : r.Submission) (w : r.Witnesses)

def Public : Prop :=
  ∀ c, (s.terminal c).z0 = (r.checked c).start ∧ (s.terminal c).zn = (r.checked c).final ∧
    Checked (s.terminal c) (s.slots c)

def Fresh : Prop := ∀ c, Opened (s.terminal c) (s.slots c) (w c)

def history (c : Fin k) := (read (w c) (layout (r.app c) r.seed)).witnesses

def laneReport (c : Fin k) := report (s.terminal c) (w c) (layout (r.app c) r.seed)

noncomputable abbrev data (c : Fin k) := (r.run c).memoryData r.seed (r.checked c)

noncomputable def memoryReport (c : Fin k) := Pieces.report (r.data c) (r.history w c)

def Executed : Prop :=
  ∀ c, (r.history w c).length = r.prior c + 1 ∧ Pieces.Execution (r.data c) (r.history w c)

def LaneHit (packet : Fin k → Option SpongePair) : Prop :=
  ∃ c pair, packet c = some pair ∧ pair.AtDomainWidth ∧ pair.Wins

def MemoryHit : Prop :=
  ∃ c, Pieces.MemoryHit (r.data c) (r.memoryReport w c)

theorem execution_or_hit (ok : r.Public s) (opened : r.Fresh s w) :
    r.Executed w ∨ LaneHit (r.laneReport s w) ∨ r.MemoryHit w := by
  by_cases lane : LaneHit (r.laneReport s w)
  · exact .inr (.inl lane)
  by_cases memory : r.MemoryHit w
  · exact .inr (.inr memory)
  left
  intro c
  obtain ⟨start, last, checks⟩ := ok c
  have historyOrHit := (v1_history (r.app c) r.seed (s.terminal c) (s.slots c) (w c) ()
    checks (opened c)).2
  rcases historyOrHit with valid | hit
  · have length : (r.history w c).length = r.prior c + 1 := List.length_ofFn
    have run : (r.lane c).scheme.ValidRun (s.terminal c).z0 (r.history w c) := valid.2.1
    have endState : (r.history w c).foldl (r.lane c).scheme.step (s.terminal c).z0 =
        (s.terminal c).zn := valid.2.2
    rw [start] at run endState
    rw [last] at endState
    exact ⟨length, (Pieces.execution_or_hit (r.data c) (r.history w c)
      (by rw [length]; exact (r.checked c).checks) run endState).resolve_right fun bad =>
        memory ⟨c, bad⟩⟩
  · exact (lane ⟨c, hit⟩).elim

end Registration
end ProtogaLattice.Exec.IVC.Lane.RecursiveFold

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.execution_or_hit
