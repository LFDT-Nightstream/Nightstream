import W24HistoryRows

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec ProtogaLattice.Exec.Memory
open ProtogaLattice.Protocols.IVC
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC

noncomputable section

theorem validRun_of_steps {T : Types} (S : Scheme T) {n : ℕ} (z : Fin (n + 1) → T.State)
    (a : Fin n → T.Witness)
    (steps : ∀ i, S.valid (z i.castSucc) (a i) ∧ S.step (z i.castSucc) (a i) = z i.succ) :
    S.ValidRun (z 0) (List.ofFn a) ∧ (List.ofFn a).foldl S.step (z 0) = z (Fin.last n) := by
  induction n with
  | zero => exact ⟨trivial, rfl⟩
  | succ n ih =>
    have tail := ih (fun i => z i.succ) (fun i => a i.succ) (fun i => steps i.succ)
    rw [List.ofFn_succ, Scheme.ValidRun, List.foldl_cons]
    have first : S.valid (z 0) (a 0) ∧ S.step (z 0) (a 0) = z (Fin.succ 0) := steps 0
    rw [first.2]
    exact ⟨⟨first.1, tail.1⟩, tail.2⟩

private theorem adjacent {K D σ W : Type} [CommRing K] {T : Types}
    (d : Protocols.Memory.PieceMemoryData (Fin 3 → K) D σ W T)
    {n : ℕ} (a : Fin (n + 1) → T.Witness) (x : σ × W)
    (ok : Pieces.Aligned d x (List.ofFn a)) (i : Fin n) :
    (d.read (a i.castSucc)).output = (d.read (a i.succ)).input := by
  induction n generalizing x with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [List.ofFn_succ, Pieces.Aligned] at ok
    cases i using Fin.cases with
    | zero =>
      have tail := ok.2
      rw [List.ofFn_succ, Pieces.Aligned] at tail
      exact tail.1.symm
    | succ i => exact ih (fun j => a j.succ) _ ok.2 i

namespace Registered

variable {n : ℕ} (r : Registered n) (ws : Fin n → Table)

abbrev data (c : Fin 3) := (r.run c).memoryData r.seed (r.checked c)

def stepWitness (c : Fin 3) (i : Fin n) : Fin (4 + (r.run c).block.k) → F :=
  ((Slice.evidence (r, i) (ws i) c).getLeft?).getD (fun _ => 0)

def witnesses (c : Fin 3) := List.ofFn (r.stepWitness ws c)

abbrev Report := (c : Fin 3) → Pieces.RunReport (r.run c)

def report : r.Report := fun c => Pieces.report (r.data c) (r.witnesses ws c)

def StateWin (pkt : r.Report) : Prop := ∃ c, Pieces.StateHit (r.data c) (pkt c)
def ChainWin (pkt : r.Report) : Prop := ∃ c, Pieces.ChainHit (r.data c) (pkt c)
def RoundWin (pkt : r.Report) : Prop := ∃ c, Pieces.RoundHit (r.data c) (pkt c)

def Executed : Prop :=
  (∀ i, Starstream.Execution.runs (r, i) (ws i)) ∧
  ∀ c, Pieces.Execution (r.data c) (r.witnesses ws c)

theorem steps (all : ∀ i, Starstream.Execution.runs (r, i) (ws i)) (c : Fin 3) (i : Fin n) :
    Slice.evidence (r, i) (ws i) c = .inl (r.stepWitness ws c i) ∧
    (r.run c).block.valid (r.z i.castSucc c) (r.stepWitness ws c i) ∧
    (r.run c).block.step (r.z i.castSucc c) (r.stepWitness ws c i) = r.z i.succ c := by
  obtain ⟨a, eq, ok⟩ := (show Slice.Runs (r, i) (ws i) from all i) c
  unfold stepWitness
  rw [eq]
  exact ⟨rfl, ok⟩

theorem validRun (all : ∀ i, Starstream.Execution.runs (r, i) (ws i)) (c : Fin 3) :
    (r.data c).scheme.ValidRun (r.checked c).start (r.witnesses ws c) ∧
    (r.witnesses ws c).foldl (r.data c).scheme.step (r.checked c).start = (r.checked c).final := by
  rw [← r.start c, ← r.final c]
  exact validRun_of_steps (r.data c).scheme (n := n) (fun i => r.z i c)
    (r.stepWitness ws c) (fun i => (r.steps ws all c i).2)

theorem execution_or_hit (all : ∀ i, Starstream.Execution.runs (r, i) (ws i)) :
    r.Executed ws ∨ r.StateWin (r.report ws) ∨ r.ChainWin (r.report ws) ∨ r.RoundWin (r.report ws) := by
  by_cases bad : ∃ c, Pieces.MemoryHit (r.data c) (r.report ws c)
  · obtain ⟨c, hit⟩ := bad
    rcases hit with state | chain | eta
    · exact .inr (.inl ⟨c, state⟩)
    · exact .inr (.inr (.inl ⟨c, chain⟩))
    · exact .inr (.inr (.inr ⟨c, eta⟩))
  refine .inl ⟨all, fun c => ?_⟩
  obtain ⟨run, last⟩ := r.validRun ws all c
  refine (Pieces.execution_or_hit (r.data c) (r.witnesses ws c) ?_ run last).resolve_right
    fun hit => bad ⟨c, hit⟩
  erw [witnesses, List.length_ofFn]
  exact (r.checked c).checks

theorem carry (r : Registered (n + 1)) (ws : Fin (n + 1) → Table) (ok : r.Executed ws) (c : Fin 3) (i : Fin n) :
    ((r.run c).read (r.stepWitness ws c i.castSucc)).output =
      ((r.run c).read (r.stepWitness ws c i.succ)).input :=
  adjacent (r.data c) (r.stepWitness ws c) _ (ok.2 c).2.2.1 i

theorem attests (ok : r.Executed ws) (c : Fin 3) :
    let d := r.data c
    let run := Protocols.Memory.runOf d.read (r.witnesses ws c)
    run.length = n * (r.run c).n ∧
    Protocols.Memory.Attests d.ctx d.app (d.claim.statement (n * (r.run c).n)) run := by
  have att := (ok.2 c).2.2.2
  have size : List.length (α := ((r.run c).lane r.seed).types.Witness) (r.witnesses ws c) = n :=
    List.length_ofFn
  rw [size] at att
  exact att

end Registered
#audit_axioms ProtogaLattice.Akita.Fresh24.History.validRun_of_steps
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Registered.steps
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Registered.validRun
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Registered.execution_or_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Registered.carry
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Registered.attests
end
end ProtogaLattice.Akita.Fresh24.History
