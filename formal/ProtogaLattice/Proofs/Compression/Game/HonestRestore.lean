import ProtogaLattice.Proofs.Compression.Game.OracleExperiment
import ProtogaLattice.Proofs.Compression.Game.Completeness

/-!
# A prover that can ensure an end gives a run with legal positions

`Interaction.Restores` asks that each position an experiment names is legal at the queries
asked before it. This file shows that the relation has members: a prover that can ensure an
end of the game (`CanEnsure`) gives an experiment that asks a list of queries first, then
restores the game along the ensured paths, and ends in that end with probability one.

* `Interaction.ask`, `queryBound_ask`, `restores_ask`, `prob_ask`: an experiment after a list
  of queries.
* `Interaction.Restores.pad`: a run with spare restorations.
* `Interaction.exists_restores_of_canEnsure`: the run below a node of the game.
* `Interaction.exists_honest_run`: **the run of a game whose first move is the prover's.**
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset ProtogaLattice.RoK

namespace Interaction

variable {T F α β : Type}

/-- The experiment that asks the queries `ts` in order, reads no answer, and continues
as `I`. -/
def ask : List T → Interaction T F α → Interaction T F α
  | [], I => I
  | t :: ts, I => .query t fun _ => ask ts I

theorem queryBound_ask (ts : List T) {I : Interaction T F α} {n : ℕ} (bound : I.QueryBound n) :
    (ask ts I).QueryBound (n + ts.length) := by
  induction ts with
  | nil => exact bound
  | cons t ts ih => exact .query fun _ => ih

theorem restores_ask {O : T → F} {res : α → Option β} {g : Game β}
    {Legal : List (T × F) → Pos g → Prop} {n : ℕ} {log : Log β} {I : Interaction T F α}
    (ts : List T) {pre : List (T × F)}
    (run : Restores O res g Legal (pre ++ ts.map fun t => (t, O t)) n log I) :
    Restores O res g Legal pre n log (ask ts I) := by
  induction ts generalizing pre with
  | nil => simpa [ask] using run
  | cons t ts ih => exact .query (ih (by simpa using run))

theorem prob_ask (O : T → F) (ts : List T) (I : Interaction T F α) (E : α → Prop) :
    prob O (ask ts I) (fun _ a => E a) = prob O I fun _ a => E a := by
  induction ts with
  | nil => rfl
  | cons t ts ih => exact ih

/-- **A run with spare restorations.** A legal position whose node is not a draw absorbs any
number of restorations. -/
theorem Restores.pad {O : T → F} {res : α → Option β} {g : Game β}
    {Legal : List (T × F) → Pos g → Prop} {pre : List (T × F)} {n : ℕ} {log : Log β}
    {I : Interaction T F α} (run : Restores O res g Legal pre n log I) (spare : Pos g)
    (legal : Legal pre spare)
    (still : ∀ (k : Log β → Game (Option β)) (log : Log β),
      answer k log (Pos.node g spare) = k log) (extra : ℕ) :
    Restores O res g Legal pre (n + extra) log I := by
  induction extra with
  | zero => exact run
  | succ extra ih => exact .idle spare legal (fun k => still k log) ih

/-- **The run below a node of the game.** Let `sub` be the game below a node of `g`, with
`embed` taking its positions to those of `g`: the nodes agree, and a path counts in `g` as in
`sub` once the log holds `log`. If every embedded position is legal at the queries `pre` and
the prover can ensure `P` in `sub`, then some experiment that asks no query continues a run of
`g` from the log `log` and ends in `P` with probability one. `spare` is a legal position
whose node is not a draw, for the restorations that a shorter path does not use. -/
theorem exists_restores_of_canEnsure (O : T → F) (g : Game β)
    (Legal : List (T × F) → Pos g → Prop) (pre : List (T × F)) (spare : Pos g)
    (spareLegal : Legal pre spare)
    (still : ∀ (k : Log β → Game (Option β)) (log : Log β),
      answer k log (Pos.node g spare) = k log) (P : β → Prop) :
    ∀ (sub : Game β) (embed : Pos sub → Pos g) (log : Log β),
      (∀ p, Pos.node g (embed p) = Pos.node sub p) →
      (∀ log', (∀ e ∈ log, e ∈ log') → ∀ p, walk log' g (embed p) = walk log' sub p) →
      (∀ p, Legal pre (embed p)) → CanEnsure sub P →
      ∃ (n : ℕ) (I : Interaction T F (Option β)), Restores O id g Legal pre n log I ∧
        I.QueryBound 0 ∧ prob O I (fun _ a => ∃ b, a = some b ∧ P b) = 1 := by
  classical
  intro sub
  induction sub with
  | pure b =>
      intro embed log node walks legal ensure
      refine ⟨0, .done (some b), .name (embed ()) (legal ()) ?_, .done _ 0, ?_⟩
      · exact (walks log (fun _ member => member) ()).symm
      · simp only [prob]
        exact ite_eq_left ⟨b, rfl, ensure⟩
  | draw C bad next ih =>
      intro embed log node walks legal ensure
      have each (c : C) := ih c (fun p => embed (some ⟨c, p⟩))
        ((Game.draw C bad next, next c) :: log) (fun p => node (some ⟨c, p⟩))
        (fun log' holds p => by
          rw [walks log' (fun e member => holds e (List.mem_cons_of_mem _ member)) (some ⟨c, p⟩)]
          simp only [walk]
          exact ite_eq_left (holds _ List.mem_cons_self))
        (fun p => legal _) (ensure c)
      choose n I run bound sure using each
      have full (c : C) : n c + (univ.sup n - n c) = univ.sup n :=
        Nat.add_sub_of_le (Finset.le_sup (mem_univ c))
      refine ⟨univ.sup n + 1, .draw C I, .draw (embed none) (legal none) (node none) fun c => ?_,
        .draw bound, ?_⟩
      · exact full c ▸ (run c).pad spare spareLegal still (univ.sup n - n c)
      · simp only [prob, sure]
        exact Finset.expect_const Finset.univ_nonempty (1 : ℝ)
  | recv M next ih =>
      intro embed log node walks legal ensure
      obtain ⟨m, ensured⟩ := ensure
      exact ih m (fun p => embed (some ⟨m, p⟩)) log (fun p => node (some ⟨m, p⟩))
        (fun log' holds p => walks log' holds (some ⟨m, p⟩)) (fun p => legal _) ensured

/-- **The run of a game whose first move is the prover's.** For the game `recv M next`, a
first message `m` after which the prover can ensure `P`, and queries `ts`: if every position
below `m`, and the root, is legal at the queries `ts` with their answers on `O`, then some
experiment of `ts.length` queries is a run with legal positions of the state-restoration
experiment, with some number of restorations, and ends in `P` with probability one.

The experiment is built for the oracle `O`: its first message may hold the answers. -/
theorem exists_honest_run (O : T → F) {M : Type} [Nonempty M] (next : M → Game β)
    (Legal : List (T × F) → Pos (Game.recv M next) → Prop) (ts : List T) (m : M)
    (P : β → Prop) (rootLegal : Legal (ts.map fun t => (t, O t)) none)
    (legal : ∀ p : Pos (next m), Legal (ts.map fun t => (t, O t)) (some ⟨m, p⟩))
    (ensure : CanEnsure (next m) P) :
    ∃ (n : ℕ) (I : Interaction T F (Option β)),
      Restores O id (Game.recv M next) Legal [] n [] I ∧ I.QueryBound ts.length ∧
        prob O I (fun _ a => ∃ b, a = some b ∧ P b) = 1 := by
  obtain ⟨n, I, run, bound, sure⟩ := exists_restores_of_canEnsure O (Game.recv M next) Legal
    (ts.map fun t => (t, O t)) none rootLegal (fun _ _ => rfl) P (next m)
    (fun p => some ⟨m, p⟩) [] (fun _ => rfl) (fun _ _ _ => rfl) legal ensure
  exact ⟨n, ask ts I, restores_ask ts (by simpa using run),
    by simpa using queryBound_ask ts bound, (prob_ask O ts I _).trans sure⟩

end Interaction
end ProtogaLattice.Compression.Game
