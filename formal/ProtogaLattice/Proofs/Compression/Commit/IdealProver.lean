import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# A state-restoration prover in a game with its results relabelled

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

The ideal game of a `CommitProtocol` has the verifier's view in its result, and a game stated
before it, such as the game of the direct close with drawn positions, is the ideal game with
the view dropped (`Game.map`). A bound for every prover of the second game bounds a prover of
the ideal game through the prover with the same moves in the relabelled game.

* `Restorer.mapGame`, `Restorer.atMost_mapGame`, `Restorer.asks_mapGame`: the prover of the
  relabelled game with the same moves, restorations and queries.
* `Restorer.prob_erase_le_mapGame`: **it has an event of the relabelled result at least as
  often.** The two probabilities are not equal: relabelling may identify two nodes, and a
  draw answered at one then counts at the other.
* `Restorer.mapTo`, `Restorer.atMost_mapTo`, `Restorer.asks_mapTo`,
  `Restorer.prob_erase_le_mapTo`: the same along an equation of games.
-/

namespace ProtogaLattice.Compression.Game

variable {T F α β γ : Type}

theorem free_false (g : Game β) : g.Free fun _ => False := by
  induction g with
  | pure a => trivial
  | draw C bad next ih => exact ⟨id, ih⟩
  | recv M next ih => exact ih

namespace Restorer

variable {g : Game β}

/-- The prover of the relabelled game with the same moves. -/
def mapGame (h : β → γ) : Restorer T F g α → Restorer T F (g.map h) α
  | .query t k => .query t fun u => (k u).mapGame h
  | .restore p next => .restore (Pos.map h g p) fun c => (next (Drawn.unmap h g p c)).mapGame h
  | .name p a => .name (Pos.map h g p) a

theorem atMost_mapGame (h : β → γ) {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    (X.mapGame h).AtMost n := by
  induction atMost with
  | query _ ih => exact .query ih
  | restore _ ih => exact .restore fun c => ih _
  | name p a n => exact .name _ a n

theorem asks_mapGame (h : β → γ) {X : Restorer T F g α} {n : ℕ} (asks : X.Asks n) :
    (X.mapGame h).Asks n := by
  induction asks with
  | query _ ih => exact .query ih
  | restore _ ih => exact .restore fun c => ih _
  | name p a n => exact .name _ a n

/-- **The prover of the relabelled game has an event of the relabelled result at least as
often.** Let every end of the game have `P`, let each draw answered in `log` have its
relabelling answered in `log'`, and let `E` at a result with `P` give `E'` at the relabelled
result. Then the probability that the prover's final path counts and has `E` is at most the
probability that the relabelled prover's final path counts and has `E'`. -/
theorem prob_erase_le_mapGame (O : T → F) (h : β → γ) {P : β → Prop} (ends : g.Ends P) :
    ∀ (X : Restorer T F g α) (log : Log β) (log' : Log γ),
      (∀ e ∈ log, (e.1.map h, e.2.map h) ∈ log') →
      ∀ (E : List (T × F) → α → β → Prop) (E' : List (T × F) → α → γ → Prop),
      (∀ tr a b, P b → E tr a b → E' tr a (h b)) →
      Interaction.prob O (X.erase log) (fun tr y => ∃ b, y.2 = some b ∧ E tr y.1 b) ≤
        Interaction.prob O ((X.mapGame h).erase log')
          fun tr y => ∃ c, y.2 = some c ∧ E' tr y.1 c
  | .query t k, log, log', keep, E, E', imp =>
      prob_erase_le_mapGame O h ends (k (O t)) log log' keep _ _ fun _ a b => imp _ a b
  | .restore p next, log, log', keep, E, E', imp => by
      show Interaction.prob O (Drawn.into (Pos.node g p) fun c =>
          (next c).erase (Drawn.log (Pos.node g p) c log)) _ ≤
        Interaction.prob O (Drawn.into (Pos.node (g.map h) (Pos.map h g p)) fun c =>
          ((next (Drawn.unmap h g p c)).mapGame h).erase
            (Drawn.log (Pos.node (g.map h) (Pos.map h g p)) c log')) _
      refine Drawn.prob_into_unmap O h g p _ _ fun c => ?_
      refine prob_erase_le_mapGame O h ends (next (Drawn.unmap h g p c)) _ _ ?_ E E' imp
      rcases Drawn.log_unmap h log log' g p c with ⟨same, same'⟩ | ⟨child, eq, eq', -⟩
      · rw [same, same']
        exact keep
      · rw [eq, eq']
        intro e mem
        rcases List.mem_cons.mp mem with rfl | mem
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ (keep e mem)
  | .name p a, log, log', keep, E, E', imp =>
      prob_done_le O fun ⟨b, eq, holds⟩ => ⟨h b,
        walk_map (h := h) (Special := fun _ => False) (Target := fun _ => True)
          (fun e mem => .inr ⟨fun _ => True, h, Game.Ends.of_forall (fun _ => trivial) _,
            fun _ _ _ => rfl, keep e mem⟩) g (free_false g) p b trivial eq,
        imp [] a b (walk_ends g p b ends eq) holds⟩

variable {g' : Game γ} {h : β → γ}

/-- The prover with the same moves in a game that is the first with its results relabelled. -/
def mapTo (e : g' = g.map h) (X : Restorer T F g α) : Restorer T F g' α :=
  e ▸ X.mapGame h

theorem atMost_mapTo (e : g' = g.map h) {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    (X.mapTo e).AtMost n := by
  subst e
  exact atMost_mapGame h atMost

theorem asks_mapTo (e : g' = g.map h) {X : Restorer T F g α} {n : ℕ} (asks : X.Asks n) :
    (X.mapTo e).Asks n := by
  subst e
  exact asks_mapGame h asks

/-- **Along an equation of games**: `prob_erase_le_mapGame` from no answered draw. -/
theorem prob_erase_le_mapTo (O : T → F) (e : g' = g.map h) {P : β → Prop} (ends : g.Ends P)
    (X : Restorer T F g α) (E : List (T × F) → α → β → Prop)
    (E' : List (T × F) → α → γ → Prop) (imp : ∀ tr a b, P b → E tr a b → E' tr a (h b)) :
    Interaction.prob O (X.erase []) (fun tr y => ∃ b, y.2 = some b ∧ E tr y.1 b) ≤
      Interaction.prob O ((X.mapTo e).erase []) fun tr y => ∃ c, y.2 = some c ∧ E' tr y.1 c := by
  subst e
  exact prob_erase_le_mapGame O h ends X [] [] (fun _ mem => absurd mem List.not_mem_nil) E E'
    imp

end Restorer

end ProtogaLattice.Compression.Game
