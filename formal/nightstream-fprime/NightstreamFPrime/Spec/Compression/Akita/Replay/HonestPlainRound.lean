import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestSends
import NightstreamFPrime.Spec.Compression.Akita.FoldSumCheck

/-! The reading of a plain sum-check round of a game on two paths (ePrint 2026/1983, revision of
2026-11-23, Theorem 3.3 and Section 10.3; `Game.sumcheck` of `Game/SumCheck.lean`).

- `guarded_follows`, `guarded_runs`: a round of a sum-check whose continuation after a failed
  check ends (`after none` is `pure`): a game that follows a path through the draw of the round,
  or runs on it, takes a message with `p(0) + p(1)` of the claim of the round, and goes on with the
  rest of the path.
- `guarded_summed`: two messages of the same round, one on a path that the game follows through
  the draw of the round and one on a path on which it runs, have `Summed`. With `plainCells`
  (`plainCells_eq`) this gives the round message of the code from the round message of a path on
  which the game runs. `sumcheck_summed`, `sumcheckWith_summed`: the forms for `Game.sumcheck`
  and `sumcheckWith`.
- `twinPath`, `plainPath_twin`: when `Game.sumcheck` with the claim of the code runs on a path
  with given round messages and the challenges of the code, and each message agrees with the
  message of the code except at the coefficient 1, the segment is the path `plainPath` of the
  code. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open Polynomial

section Round

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {γ β : Type} {d : ℕ}

/-- The game of one round of a sum-check with the claim `claim`, the bad sets `bad` and the rest
`next`, and then the continuation `after`. -/
noncomputable abbrev guarded (claim : K) (bad : (Fin (d + 1) → K) → Finset K)
    (next : (Fin (d + 1) → K) → K → Game (Option γ)) (after : Option γ → Game β) : Game β :=
  (Game.recv (Fin (d + 1) → K) fun message =>
    if (coeffPoly message).eval 0 + (coeffPoly message).eval 1 = claim then
      Game.draw K (bad message) (next message) else .pure none).bind after

/-- A game of `guarded` that follows a path through the draw of its round takes a message with
`p(0) + p(1)` of the claim, and goes on with the rest of the path. -/
theorem guarded_follows {claim : K} {bad : (Fin (d + 1) → K) → Finset K}
    {next : (Fin (d + 1) → K) → K → Game (Option γ)} {after : Option γ → Game β}
    (killed : ∃ x, after none = .pure x) {m : Fin (d + 1) → K} {C : Type} {c : C}
    {rest : List Move} {n : ℕ}
    (follows : Extract.Follows (guarded claim bad next after) (Move.recv m :: Move.draw c :: rest)
      (n + 1)) :
    m 0 + ∑ i, m i = claim ∧ ∃ same : C = K, Extract.Follows ((next m (cast same c)).bind after)
      rest n := by
  obtain ⟨x, kill⟩ := killed
  obtain ⟨same, follows⟩ := follows
  rw [cast_eq] at follows
  beta_reduce at follows
  by_cases checked : (coeffPoly m).eval 0 + (coeffPoly m).eval 1 = claim
  · rw [ite_eq_left checked] at follows
    exact ⟨(coeffPoly_check m).symm.trans checked, follows⟩
  · rw [ite_eq_right checked] at follows
    have ended : Extract.Follows (after none) (Move.draw c :: rest) (n + 1) := follows
    rw [kill] at ended
    exact absurd ended (Nat.succ_ne_zero n)

/-- A game of `guarded` that runs on a path takes a message with `p(0) + p(1)` of the claim, when
the path goes on with a draw. -/
theorem guarded_runs {claim : K} {bad : (Fin (d + 1) → K) → Finset K}
    {next : (Fin (d + 1) → K) → K → Game (Option γ)} {after : Option γ → Game β}
    (killed : ∃ x, after none = .pure x) {p : Fin (d + 1) → K} {C : Type} {c : C}
    {rest : List Move} {result : β}
    (runs : (guarded claim bad next after).Runs (Move.recv p :: Move.draw c :: rest) result) :
    p 0 + ∑ i, p i = claim ∧ ∃ same : C = K, ((next p (cast same c)).bind after).Runs rest result := by
  obtain ⟨x, kill⟩ := killed
  obtain ⟨same, runs⟩ := runs
  rw [cast_eq] at runs
  beta_reduce at runs
  by_cases checked : (coeffPoly p).eval 0 + (coeffPoly p).eval 1 = claim
  · rw [ite_eq_left checked] at runs
    exact ⟨(coeffPoly_check p).symm.trans checked, runs⟩
  · rw [ite_eq_right checked] at runs
    have ended : (after none).Runs (Move.draw c :: rest) result := runs
    rw [kill] at ended
    exact ended.elim

/-- Two messages of a round of `guarded`: one on a path that the game follows through the draw of
the round, one on a path on which it runs. They have the same `p(0) + p(1)`, the claim of the
round. -/
theorem guarded_summed {claim : K} {bad : (Fin (d + 1) → K) → Finset K}
    {next : (Fin (d + 1) → K) → K → Game (Option γ)} {after : Option γ → Game β}
    (killed : ∃ x, after none = .pure x) {m p : Fin (d + 1) → K} {C C' : Type} {c : C} {c' : C'}
    {rest rest' : List Move} {n : ℕ} {result : β}
    (follows : Extract.Follows (guarded claim bad next after) (Move.recv m :: Move.draw c :: rest)
      (n + 1))
    (runs : (guarded claim bad next after).Runs (Move.recv p :: Move.draw c' :: rest') result) :
    Summed p m :=
  (guarded_runs killed runs).1.trans (guarded_follows killed follows).1.symm

/-- `guarded_summed` for a round of `Game.sumcheck`. -/
theorem sumcheck_summed {round : List K → K[X]} {after : Option (List K × K) → Game β}
    (killed : ∃ x, after none = .pure x) {R : ℕ} {point : List K} {claim : K}
    {m p : Fin (d + 1) → K} {C C' : Type} {c : C} {c' : C'} {rest rest' : List Move} {n : ℕ}
    {result : β}
    (follows : Extract.Follows ((Game.sumcheck d round (R + 1) point claim).bind after)
      (Move.recv m :: Move.draw c :: rest) (n + 1))
    (runs : ((Game.sumcheck d round (R + 1) point claim).bind after).Runs
      (Move.recv p :: Move.draw c' :: rest') result) :
    Summed p m :=
  guarded_summed (claim := claim) (bad := fun message => Lib.zeros (coeffPoly message - round point))
    (next := fun message c => Game.sumcheck d round R (point ++ [c]) ((coeffPoly message).eval c))
    killed follows runs

/-- `guarded_summed` for a round of `sumcheckWith`. -/
theorem sumcheckWith_summed {round : List K → K[X]} {extra : List K → Finset K}
    {after : Option (List K × K) → Game β} (killed : ∃ x, after none = .pure x) {R : ℕ}
    {point : List K} {claim : K} {m p : Fin (d + 1) → K} {C C' : Type} {c : C} {c' : C'}
    {rest rest' : List Move} {n : ℕ} {result : β}
    (follows : Extract.Follows ((sumcheckWith d round extra (R + 1) point claim).bind after)
      (Move.recv m :: Move.draw c :: rest) (n + 1))
    (runs : ((sumcheckWith d round extra (R + 1) point claim).bind after).Runs
      (Move.recv p :: Move.draw c' :: rest') result) :
    Summed p m :=
  guarded_summed (claim := claim)
    (bad := fun message => Lib.zeros (coeffPoly message - round point) ∪ extra point)
    (next := fun message c =>
      sumcheckWith d round extra R (point ++ [c]) ((coeffPoly message).eval c))
    killed follows runs

end Round

section Twin

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {β : Type} {φ : Ext → K}

/-- The path of the rounds of a plain sum-check with the round messages `ps` and the challenges
`cs`. -/
def twinPath {d : ℕ} : List (Fin (d + 2) → K) → List K → List Move
  | p :: ps, c :: cs => Move.recv p :: Move.draw c :: twinPath ps cs
  | _, _ => []

/-- The plain-round reading of a segment of a plain sum-check: when `Game.sumcheck` with the claim
of the code, bound with a continuation that ends after `none`, runs on a path with the round
messages `ps` and the challenges of the code, and each message agrees with the message of the code
except at the coefficient 1 (`plainCells`), the segment is the path `plainPath` of the code. -/
theorem plainPath_twin (hom : ExtHom φ) (d : ℕ) (round : List K → K[X])
    {after : Option (List K × K) → Game β} (killed : ∃ x, after none = .pure x) :
    ∀ (rounds : List (List Ext × Ext)) (point : List K) (claim : Ext)
      (ps : List (Fin (d + 2) → K)) (rest : List Move) (result : β),
      (∀ x ∈ rounds, x.1.length = d + 1) → ps.length = rounds.length →
      (∀ (t : ℕ) (p : Fin (d + 2) → K) (x : List Ext × Ext), ps[t]? = some p →
        rounds[t]? = some x → plainCells (x.1.map φ) p) →
      ((Game.sumcheck (d + 1) round rounds.length point (φ claim)).bind after).Runs
        (twinPath ps (rounds.map fun x => φ x.2) ++ rest) result →
      twinPath ps (rounds.map fun x => φ x.2) = plainPath φ d claim rounds
  | [], _, _, ps, _, _, _, counted, _, _ => by
      cases ps with
      | nil => rfl
      | cons _ _ => simp at counted
  | (message, r) :: rounds, point, claim, ps, rest, result, lengths, counted, cells, runs => by
      cases ps with
      | nil => simp at counted
      | cons p ps =>
          have degree : (plainPoly (φ claim) (message.map φ)).natDegree ≤ d + 1 :=
            plainPoly_natDegree _ (by simpa using lengths _ List.mem_cons_self)
          have runs₀ : ((Game.sumcheck (d + 1) round (rounds.length + 1) point (φ claim)).bind
              after).Runs (Move.recv p :: Move.draw (φ r) ::
                (twinPath ps (rounds.map fun x => φ x.2) ++ rest)) result := runs
          obtain ⟨checked, same, runs'⟩ := guarded_runs (claim := φ claim)
            (bad := fun message => Lib.zeros (coeffPoly message - round point))
            (next := fun message c =>
              Game.sumcheck (d + 1) round rounds.length (point ++ [c]) ((coeffPoly message).eval c))
            killed runs₀
          rw [cast_eq] at runs'
          have summed : Summed p (coefficients (d + 1) (plainPoly (φ claim) (message.map φ))) := by
            unfold Summed
            rw [checked, ← coeffPoly_check, coeffPoly_coefficients degree, plainPoly_check]
          have equal := plainCells_eq (φ claim) (cells 0 p (message, r) rfl rfl) summed
          subst equal
          rw [coeffPoly_coefficients degree, ← map_plainStep hom] at runs'
          have later := plainPath_twin hom d round killed rounds (point ++ [φ r])
            (plainStep claim message r) ps rest result
            (fun x listed => lengths x (List.mem_cons_of_mem _ listed))
            (by simpa using counted)
            (fun t p x atP atX => cells (t + 1) p x (by rw [List.getElem?_cons_succ]; exact atP)
              (by rw [List.getElem?_cons_succ]; exact atX))
            runs'
          show Move.recv _ :: Move.draw (φ r) :: twinPath ps (rounds.map fun x => φ x.2) = _
          rw [plainPath_cons, later]

end Twin

end NightstreamFPrime.Spec.Compression.Akita.Replay
