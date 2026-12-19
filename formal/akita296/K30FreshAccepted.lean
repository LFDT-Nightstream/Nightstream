import K30FreshSingleRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Application.lane

namespace Lane
open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)

abbrev FoldProgram (s : Seed) :=
  Domain.Prover (PCS.Tag Root Link) (Proof × Proof) K m (Option (Fold D b c s))

variable (s : Seed) (t : FoldProgram D b c s)

def packet : Local.Algorithm D :=
  Tree.observe (fun _ o => .done (o.map (Local.present D b c s))) t []

theorem packet_bound {q : ℕ} (bound : t.Bounded q) : (packet D b c s t).Bounded q :=
  t.observe_bound _ bound (n := 0) (fun _ _ => .done _ _) []

theorem packet_run (h : H Root Proof Link) (M : Randomness K m) :
    Local.output D (packet D b c s t) h M =
      (t.run h (D.oracle M h)).map (Local.present D b c s) ∧
    Local.packetLog D (packet D b c s t) h M = t.queries h (D.oracle M h) := by
  simp only [Local.output, Local.packetLog, packet, Tree.observe_run, Tree.observe_log,
    Tree.run, Tree.queries, List.append_nil, and_self]

variable [DecidableEq K] {Ω : Type} (p : ∀ s, Ω → FoldProgram D b c s)

def foldMiss : Event Root Proof Link K m Ω := fun w h M =>
  let u := p w.1 w.2
  let V := D.oracle M h
  ∃ f, u.run h V = some f ∧ f.Accepted (verifier D b c w.1) (relationsAt D b c w.1 h M) ∧
    ¬ validOpening D b c w.1 f (read D b c w.1 (u.queries h V) f)

theorem packet_miss (w : Seed × Ω) (h : H Root Proof Link) (M : Randomness K m)
    (bad : foldMiss D b c p w h M) :
    let P := b.pcs w.1 c
    let A := key (app r w.1 c) (List.ofFn w.1)
    Local.miss D P (w.1, c) A (packet D b c w.1 (p w.1 w.2)) h M
      (Local.recover D P (w.1, c) A) := by
  obtain ⟨f, out, valid, miss⟩ := bad
  obtain ⟨result, log⟩ := packet_run D b c w.1 (p w.1 w.2) h M
  refine ⟨Local.present D b c w.1 f, ?_, Local.accepted D b c w.1 f h M valid, ?_⟩
  · rw [result, out]
    rfl
  · rw [log]
    exact miss

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Ω]

def foldRate (q : ℕ) : ℝ :=
  Local.rate D (fun s => b.pcs s c) (fun s => key (app r s c) (List.ofFn s)) c
    (fun s ω => packet D b c s (p s ω)) q

variable [Nonempty Ω]

theorem fold_reduction {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) :
    probability (foldMiss D b c p) ≤ foldRate D b c p q + 1 / 2 ^ 26 := by
  refine le_trans ?_ (Local.single_run D (fun s => b.pcs s c)
    (fun s => key (app r s c) (List.ofFn s)) c (fun s ω => packet D b c s (p s ω))
    (fun s ω => packet_bound D b c s _ (count s ω)) budget)
  exact probability_mono (packet_miss D b c p)

theorem fold_bound {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) (cap : foldRate D b c p q ≤ 5 / 2 ^ 23) :
    probability (foldMiss D b c p) ≤ 41 / 2 ^ 26 ∧
    probability (foldMiss D b c p) < 1 / 2 ^ 20 := by
  have h := (fold_reduction D b c p count budget).trans (add_le_add cap le_rfl)
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.FoldProgram
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.packet
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.packet_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.packet_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.foldMiss
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.packet_miss
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.foldRate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.fold_reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.fold_bound
