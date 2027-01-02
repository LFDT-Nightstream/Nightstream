import ProtogaLattice.Proofs.Compression.Game.HonestRestore
import ProtogaLattice.Proofs.Compression.Game.NamedRestoration

/-!
# The honest run with a stated number of restorations

`Interaction.exists_honest_run` gives a run with legal positions for a prover that can ensure
an end of the game, with some number of restorations. Here the number is stated: a game in
which every path has at most `d` draws (`Game.DrawsLe`) has such a run with exactly `d`
restorations, one for each draw and spare ones on shorter paths.

* `Game.DrawsLe`, `DrawsLe.mono`, `DrawsLe.bind`: every path has at most `d` draws.
* `Interaction.exists_restores_within`: the run below a node of the game.
* `Interaction.exists_honest_run_within`: **the run of a game whose first move is the
  prover's, with `d` restorations.**
* `Restorer.exists_honest_below`, `Restorer.exists_honest`: **a prover with its positions as
  data** that asks no query, restores `d` times, and on every oracle outputs the game's
  result on its final path, which is in the ensured end.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset ProtogaLattice.RoK

/-- **Every path of the game has at most `d` draws.** -/
def DrawsLe {α : Type} : Game α → ℕ → Prop
  | pure _ => fun _ => True
  | draw _ _ next => fun d => 0 < d ∧ ∀ c, DrawsLe (next c) (d - 1)
  | recv _ next => fun d => ∀ m, DrawsLe (next m) d

theorem DrawsLe.mono {α : Type} {g : Game α} {d d' : ℕ} (within : g.DrawsLe d) (le : d ≤ d') :
    g.DrawsLe d' := by
  induction g generalizing d d' with
  | pure a => trivial
  | draw C bad next ih =>
      exact ⟨lt_of_lt_of_le within.1 le, fun c => ih c (within.2 c) (Nat.sub_le_sub_right le 1)⟩
  | recv M next ih => exact fun m => ih m (within m) le

/-- A game followed by another has at most the draws of both. -/
theorem DrawsLe.bind {α β : Type} {g : Game α} {k : α → Game β} {a b : ℕ}
    (first : g.DrawsLe a) (then' : ∀ x, (k x).DrawsLe b) : (g.bind k).DrawsLe (a + b) := by
  induction g generalizing a with
  | pure x => exact (then' x).mono (Nat.le_add_left _ _)
  | draw C bad next ih =>
      refine ⟨lt_of_lt_of_le first.1 (Nat.le_add_right _ _), fun c => ?_⟩
      have step := ih c (first.2 c)
      have same : a - 1 + b = a + b - 1 := by
        have := first.1
        omega
      exact same ▸ step
  | recv M next ih => exact fun m => ih m (first m)

namespace Interaction

variable {T F α β : Type}

/-- **The run below a node of the game, with `d` restorations.** As
`exists_restores_of_canEnsure`, for a game below the node in which every path has at most `d`
draws: the run has exactly `d` restorations. -/
theorem exists_restores_within (O : T → F) (g : Game β)
    (Legal : List (T × F) → Pos g → Prop) (pre : List (T × F)) (spare : Pos g)
    (spareLegal : Legal pre spare)
    (still : ∀ (k : Log β → Game (Option β)) (log : Log β),
      answer k log (Pos.node g spare) = k log) (P : β → Prop) :
    ∀ (sub : Game β) (d : ℕ) (embed : Pos sub → Pos g) (log : Log β), sub.DrawsLe d →
      (∀ p, Pos.node g (embed p) = Pos.node sub p) →
      (∀ log', (∀ e ∈ log, e ∈ log') → ∀ p, walk log' g (embed p) = walk log' sub p) →
      (∀ p, Legal pre (embed p)) → CanEnsure sub P →
      ∃ I : Interaction T F (Option β), Restores O id g Legal pre d log I ∧
        I.QueryBound 0 ∧ prob O I (fun _ a => ∃ b, a = some b ∧ P b) = 1 := by
  classical
  intro sub
  induction sub with
  | pure b =>
      intro d embed log within node walks legal ensure
      have run : Restores O id g Legal pre 0 log (.done (some b)) :=
        .name (embed ()) (legal ()) (walks log (fun _ member => member) ()).symm
      refine ⟨.done (some b), ?_, .done _ 0, ?_⟩
      · simpa using run.pad spare spareLegal still d
      · simp only [prob]
        exact ite_eq_left ⟨b, rfl, ensure⟩
  | draw C bad next ih =>
      intro d embed log within node walks legal ensure
      have each (c : C) := ih c (d - 1) (fun p => embed (some ⟨c, p⟩))
        ((Game.draw C bad next, next c) :: log) (within.2 c) (fun p => node (some ⟨c, p⟩))
        (fun log' holds p => by
          rw [walks log' (fun e member => holds e (List.mem_cons_of_mem _ member)) (some ⟨c, p⟩)]
          simp only [walk]
          exact ite_eq_left (holds _ List.mem_cons_self))
        (fun p => legal _) (ensure c)
      choose I run bound sure using each
      have count : d - 1 + 1 = d := Nat.sub_add_cancel within.1
      refine ⟨.draw C I, count ▸ .draw (embed none) (legal none) (node none) run,
        .draw bound, ?_⟩
      simp only [prob, sure]
      exact Finset.expect_const Finset.univ_nonempty (1 : ℝ)
  | recv M next ih =>
      intro d embed log within node walks legal ensure
      obtain ⟨m, ensured⟩ := ensure
      exact ih m d (fun p => embed (some ⟨m, p⟩)) log (within m) (fun p => node (some ⟨m, p⟩))
        (fun log' holds p => walks log' holds (some ⟨m, p⟩)) (fun p => legal _) ensured

/-- **The run of a game whose first move is the prover's, with `d` restorations.** As
`exists_honest_run`, for a first message `m` below which every path of the game has at most
`d` draws: some experiment of `ts.length` queries is a run with legal positions of the
state-restoration experiment with `d` restorations, and ends in `P` with probability one.

The experiment is built for the oracle `O`: its first message may hold the answers. -/
theorem exists_honest_run_within (O : T → F) {M : Type} [Nonempty M] (next : M → Game β)
    (Legal : List (T × F) → Pos (Game.recv M next) → Prop) (ts : List T) (m : M)
    (P : β → Prop) (rootLegal : Legal (ts.map fun t => (t, O t)) none)
    (legal : ∀ p : Pos (next m), Legal (ts.map fun t => (t, O t)) (some ⟨m, p⟩))
    (ensure : CanEnsure (next m) P) {d : ℕ} (within : (next m).DrawsLe d) :
    ∃ I : Interaction T F (Option β),
      Restores O id (Game.recv M next) Legal [] d [] I ∧ I.QueryBound ts.length ∧
        prob O I (fun _ a => ∃ b, a = some b ∧ P b) = 1 := by
  obtain ⟨I, run, bound, sure⟩ := exists_restores_within O (Game.recv M next) Legal
    (ts.map fun t => (t, O t)) none rootLegal (fun _ _ => rfl) P (next m) d
    (fun p => some ⟨m, p⟩) [] within (fun _ => rfl) (fun _ _ _ => rfl) legal ensure
  exact ⟨ask ts I, restores_ask ts (by simpa using run),
    by simpa using queryBound_ask ts bound, (prob_ask O ts I _).trans sure⟩

end Interaction

namespace Restorer

variable {T F β : Type}

/-- **The prover with positions below a node of the game, with `d` restorations.** As
`Interaction.exists_restores_within`, with the prover as data and no condition on its
positions: it asks no query, has `d` restorations on every path, and on every oracle its
output is the game's result on the path it names, which is in `P`. -/
theorem exists_honest_below (g : Game β) (P : β → Prop) :
    ∀ (sub : Game β) (d : ℕ) (embed : Pos sub → Pos g) (log : Log β), sub.DrawsLe d →
      (∀ p, Pos.node g (embed p) = Pos.node sub p) →
      (∀ log', (∀ e ∈ log, e ∈ log') → ∀ p, walk log' g (embed p) = walk log' sub p) →
      CanEnsure sub P →
      ∃ X : Restorer T F g β, X.Rounds d ∧ X.Asks 0 ∧
        ∀ O : T → F,
          Interaction.prob O (X.erase log) (fun _ y => y.2 = some y.1 ∧ P y.1) = 1 := by
  classical
  intro sub
  induction sub with
  | pure b =>
      intro d embed log within node walks ensure
      have padded := rounds_idles (T := T) (F := F) (.name (embed ()) b) d
      rw [Nat.zero_add] at padded
      refine ⟨idles (.name (embed ()) b) d, padded, asks_idles (.name (embed ()) b 0) d,
        fun O => ?_⟩
      rw [erase_idles]
      simp only [erase, Interaction.prob]
      exact ite_eq_left ⟨walks log (fun _ member => member) (), ensure⟩
  | draw C bad next ih =>
      intro d embed log within node walks ensure
      have each (c : C) := ih c (d - 1) (fun p => embed (some ⟨c, p⟩))
        ((Game.draw C bad next, next c) :: log) (within.2 c) (fun p => node (some ⟨c, p⟩))
        (fun log' holds p => by
          rw [walks log' (fun e member => holds e (List.mem_cons_of_mem _ member)) (some ⟨c, p⟩)]
          simp only [walk]
          exact ite_eq_left (holds _ List.mem_cons_self))
        (ensure c)
      choose X rounds asks sure using each
      let after : (Game.draw C bad next).Drawn → Restorer T F g β := X
      have count : d - 1 + 1 = d := Nat.sub_add_cancel within.1
      let root : Pos (Game.draw C bad next) := none
      have rooted : Pos.node g (embed root) = Game.draw C bad next := node root
      refine ⟨restoreAs (embed root) (Game.draw C bad next) rooted after,
        count ▸ rounds_restoreAs (embed root) _ rooted rounds,
        asks_restoreAs (embed root) _ rooted asks, fun O => ?_⟩
      rw [erase_restoreAs]
      exact (Finset.expect_congr rfl fun c _ => sure c O).trans
        (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
  | recv M next ih =>
      intro d embed log within node walks ensure
      obtain ⟨m, ensured⟩ := ensure
      exact ih m d (fun p => embed (some ⟨m, p⟩)) log (within m) (fun p => node (some ⟨m, p⟩))
        (fun log' holds p => walks log' holds (some ⟨m, p⟩)) ensured

/-- **An honest prover with its positions as data, with `d` restorations.** For a game in
which every path has at most `d` draws and the prover can ensure the end `P`: some prover
with positions asks no query, restores `d` times on every path, and on every oracle its
output is the game's result on its final path, which is in `P`, with probability one. -/
theorem exists_honest {g : Game β} {P : β → Prop} {d : ℕ} (within : g.DrawsLe d)
    (ensure : CanEnsure g P) :
    ∃ X : Restorer T F g β, X.Rounds d ∧ X.Asks 0 ∧
      ∀ O : T → F,
        Interaction.prob O (X.erase []) (fun _ y => y.2 = some y.1 ∧ P y.1) = 1 :=
  exists_honest_below g P g d id [] within (fun _ => rfl) (fun _ _ _ => rfl) ensure

end Restorer
end ProtogaLattice.Compression.Game
