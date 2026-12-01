import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwinFold
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseRange

/-! `Guards` of the checks of one fold, with a continuation, on the path of the code (Akita, ePrint
2026/1983, revision of 2026-11-23, Figure 6 and Section 7.4; `foldCheck` and `fusedCheck` of
`FoldCheck.lean`, `foldPath` of `Replay/LevelFold.lean`).

- `game_bind_assoc`, `game_bind_pure`, `Reaches.bind`: the bind of a bind, the bind with `pure`,
  and a game after a part of a path in a bind.
- `guards_pure`: a game that ended has `Guards` on each path. `sends_of_le`: a path whose messages
  are at the stages up to `bound` has `Sends` for a condition that holds at these stages.
- `sumcheck_runs_check`: a run of a round of `Game.sumcheck` with a continuation that ends after
  `none`, to each result, takes a round polynomial with `p(0) + p(1)` of the claim.
- `fusedCheck_guards`: the fused sum-check from the claim of the code with a continuation `f`, on
  the rounds of the code, the message `v_W` and a path `more`, has `Guards`.
- `tensorCheck_guards`: the tensor reduction of a claim on the path of the code has `Guards`.
- `foldCheck_guards`: when the range proof of the code passes and the checks of the fold run on the
  path of the code, the checks of the fold with a continuation have `Guards` on this path: the part
  before the fused sum-check has no plain round, and the first round of the code gives the claim
  of the fused sum-check. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Polynomial

section Bind

variable {α β : Type}

/-- The bind of a bind. -/
theorem game_bind_assoc {γ : Type} (g : Game α) (f : α → Game β) (h : β → Game γ) :
    (g.bind f).bind h = g.bind fun a => (f a).bind h := by
  induction g with
  | pure a => rfl
  | draw C bad next induction => simp only [Game.bind, induction]
  | recv M next induction => simp only [Game.bind, induction]

/-- The bind with `pure`. -/
theorem game_bind_pure (g : Game α) : g.bind Game.pure = g := by
  induction g with
  | pure a => rfl
  | draw C bad next induction => simp only [Game.bind, induction]
  | recv M next induction => simp only [Game.bind, induction]

/-- A game that becomes `rest` after a part of a path becomes `rest.bind f` in a bind. -/
theorem Reaches.bind (f : α → Game β) : ∀ {path : List Move} {game rest : Game α},
    Reaches game path rest → Reaches (game.bind f) path (rest.bind f)
  | [], game, rest, reach => by
      have equal : game = rest := (reaches_nil _ _).mp reach
      subst equal
      exact (reaches_nil _ _).mpr rfl
  | Move.draw c :: path, game, rest, reach => by
      cases game with
      | pure a => exact reach.elim
      | recv M next => exact reach.elim
      | draw C bad next =>
          obtain ⟨same, reach⟩ := reach
          exact ⟨same, Reaches.bind f reach⟩
  | Move.recv m :: path, game, rest, reach => by
      cases game with
      | pure a => exact reach.elim
      | draw C bad next => exact reach.elim
      | recv M next =>
          obtain ⟨same, reach⟩ := reach
          exact ⟨same, Reaches.bind f reach⟩

end Bind

section Guards

variable {β : Type} {E : Type} [Field E] {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ}

/-- A game that ended has `Guards` on each path. -/
theorem guards_pure (x : Option β) : ∀ (path : List Move) (k index : ℕ),
    Guards E plain K (Game.pure x) path k index
  | [], _, _ => trivial
  | Move.recv _ :: _, _, _ =>
      ⟨fun _ _ m' _ => ⟨m' 0 + ∑ i, m' i, fun _ _ _ runs => runs.elim, rfl⟩,
        fun _ reach => reach.elim⟩
  | Move.draw _ :: _, _, _ => fun _ _ reach => reach.elim

/-- A path whose messages are at the stages from `k` up to `bound` has `Sends` for a condition
that holds at these stages. -/
theorem sends_of_le {ok : ℕ → ℕ → Move → Prop} {bound : ℕ} :
    ∀ (P : List Move) (k index : ℕ), k + Extract.countDraws P ≤ bound →
      (∀ k' i mv, k ≤ k' → k' ≤ bound → ok k' i mv) → Sends ok K P k index
  | [], _, _, _, _ => trivial
  | Move.recv _ :: P, k, index, le, each =>
      ⟨each k index _ le_rfl (by
          have : k + Extract.countDraws P ≤ bound := le
          omega),
        sends_of_le P k (index + 1) le each⟩
  | Move.draw _ :: P, k, _, le, each => fun _ =>
      sends_of_le P (k + 1) 0 (by
          have : k + (Extract.countDraws P + 1) ≤ bound := le
          omega)
        fun k' i mv low high => each k' i mv (by omega) high

end Guards

section Fused

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ} {β : Type}

omit [Algebra Zq E] [Degree2 E] in
/-- A run of a round of `Game.sumcheck`, bound with a continuation that ends after `none`, to each
result takes a round polynomial with `p(0) + p(1)` of the claim. -/
theorem sumcheck_runs_check {α : Type} {d : ℕ} {round : List E → E[X]}
    {after : Option (List E × E) → Game α} {R : ℕ} {point : List E} {claim : E}
    {x : Fin (d + 1) → E} {C : Type} {c : C} {rest : List Move} {result : α}
    (runs : ((Game.sumcheck d round (R + 1) point claim).bind after).Runs
      (Move.recv x :: Move.draw c :: rest) result) (killed : ∃ x, after none = .pure x) :
    x 0 + ∑ i, x i = claim :=
  (guarded_runs (claim := claim) (bad := fun message => Lib.zeros (coeffPoly message - round point))
    (next := fun message c => Game.sumcheck d round R (point ++ [c]) ((coeffPoly message).eval c))
    killed runs).1

/-- A run of the fused sum-check on the rounds of the code from the claim `claim` and the message
`v_W`, to each result, has the claim `target + γ·s_claim` of the code: its first round takes the
round polynomial of the code, whose `p(0) + p(1)` is the claim of the code. -/
theorem fusedCheck_runs_claim (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (weight : ℕ → E) (target : E) (r : List E) (sClaim ζ γ : E) (claim : Ext) {μ : ℕ}
    (rounds : List (List Ext × Ext)) (counted : rounds.length = μ) (nonempty : rounds ≠ [])
    (lengths : ∀ x ∈ rounds, x.1.length = 3) (v : E) {result : Option (List E × E)}
    (runs : (fusedCheck μ support w weight target r sClaim ζ γ).Runs
      (plainPath (Ext.into (E := E)) 2 claim rounds ++ [Move.recv v]) result) :
    (claim.into : E) = target + γ * sClaim := by
  subst counted
  obtain ⟨⟨message, r0⟩, rest, rfl⟩ : ∃ x rest, rounds = x :: rest := by
    cases rounds with
    | nil => exact absurd rfl nonempty
    | cons x rest => exact ⟨x, rest, rfl⟩
  rw [plainPath_cons, List.cons_append, List.cons_append, List.length_cons] at runs
  unfold fusedCheck at runs
  have degree : (plainPoly (Ext.into claim) (message.map (Ext.into (E := E)))).natDegree ≤
      2 + 1 :=
    plainPoly_natDegree _ (by simpa using lengths _ List.mem_cons_self)
  have summed : coefficients (2 + 1) (plainPoly (Ext.into claim)
      (message.map (Ext.into (E := E)))) 0 + ∑ i, coefficients (2 + 1)
        (plainPoly (Ext.into claim) (message.map (Ext.into (E := E)))) i = Ext.into claim := by
    rw [← coeffPoly_check, coeffPoly_coefficients degree, plainPoly_check]
  exact summed.symm.trans (sumcheck_runs_check runs ⟨none, rfl⟩)

/-- The fused sum-check from the claim of the code, bound with a continuation `f` that ends after
`none`, on the rounds of the code, the message `v_W` and the path `more`, has `Guards`: each plain
round at the stages of the rounds has 4 coefficients, the stage of `v_W` has no plain round at the
index 0, and each result of `f` has `Guards` on `more`. -/
theorem fusedCheck_guards (f : Option (List E × E) → Game (Option β))
    (killed : f none = .pure none) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (weight : ℕ → E) (target : E) (r : List E) (sClaim ζ γ : E) (claim : Ext) {μ : ℕ}
    (rounds : List (List Ext × Ext)) (counted : rounds.length = μ) (v : E) (more : List Move)
    (k : ℕ) (nonempty : rounds ≠ []) (lengths : ∀ x ∈ rounds, x.1.length = 3)
    (claimed : (claim.into : E) = target + γ * sClaim)
    (degreed : ∀ k' i n, plain k' i n → k ≤ k' → k' < k + rounds.length → n = 3)
    (free : ∀ n, ¬ plain (k + rounds.length) 0 n)
    (later : ∀ x, Guards E plain K (f x) more (k + rounds.length) 1) :
    Guards E plain K ((fusedCheck μ support w weight target r sClaim ζ γ).bind f)
      (plainPath (Ext.into (E := E)) 2 claim rounds ++ Move.recv v :: more) k 0 := by
  subst counted
  unfold fusedCheck
  rw [game_bind_assoc, ← claimed]
  refine guards_plainPath (degree2_extHom (E := E)) 2 _ ?_ rounds [] claim (Move.recv v :: more) k
    0 nonempty lengths degreed fun _ result => ?_
  · exact killed
  · rcases result with _ | ⟨r2, value⟩
    · show Guards E plain K (f none) _ _ _
      rw [killed]
      exact guards_pure none _ _ _
    · refine ⟨fun n marked => absurd marked (free n), fun next reach => ?_⟩
      obtain ⟨same, reach⟩ := reach
      have equal := (reaches_nil _ _).mp reach
      subst equal
      beta_reduce
      split
      · exact later _
      · exact later _

/-- The tensor reduction of a final claim on the path of the code (the column partials, `η`, the
rounds of degree 2 and the final claim) has `Guards`, for each point and value of the claim: the
column partials (index 1 of the stage `k`) and the final claim are not at a plain round, and each
plain round at the stages of the rounds has 3 coefficients. The claim of the sum-check is the claim
of the code (`into_tensorInput`). The rounds need their lengths only when the draw of `η` is below
the stage `K`. -/
theorem tensorCheck_guards (ν : ℕ) (w : Table) (point : List E) (v : E) (p0 p1 η : Ext)
    (rounds : List (List Ext × Ext)) (final : Ext) (k : ℕ) (count : rounds.length = ν)
    (nonempty : rounds ≠ []) (lengths : k < K → ∀ x ∈ rounds, x.1.length = 2)
    (pairFree : ∀ n, ¬ plain k 1 n)
    (degreed : ∀ k' i n, plain k' i n → k + 1 ≤ k' → k' < k + 1 + rounds.length → n = 2)
    (finalFree : ∀ n, ¬ plain (k + 1 + rounds.length) 0 n) :
    Guards E plain K (tensorCheck ν w point v) (tensorFull E p0 p1 η rounds final) k 1 := by
  subst count
  cases point with
  | nil => exact guards_pure none _ _ _
  | cons head tail =>
      by_cases long : tail.length = rounds.length
      · simp only [tensorCheck, long, ↓reduceIte, tensorFull]
        refine ⟨fun n marked => absurd marked (pairFree n), fun next reach => ?_⟩
        obtain ⟨same, reach⟩ := reach
        have equal := (reaches_nil _ _).mp reach
        subst equal
        rw [cast_eq]
        beta_reduce
        split
        · intro lt next' reach'
          obtain ⟨same', reach'⟩ := reach'
          have equal' := (reaches_nil _ _).mp reach'
          subst equal'
          rw [cast_eq]
          beta_reduce
          rw [← into_tensorInput (E := E) p0 p1 η]
          refine guards_plainPath (degree2_extHom (E := E)) 1 _ ?_ rounds [] (tensorInput p0 p1 η)
            _ (k + 1) 0 nonempty (lengths lt) degreed fun _ result => ?_
          · rfl
          · rcases result with _ | ⟨ρ, value⟩
            · exact guards_pure none _ _ _
            · exact ⟨fun n marked => absurd marked (finalFree n), fun _ _ => trivial⟩
        · exact guards_pure none _ _ _
      · simp only [tensorCheck, long, ↓reduceIte]
        exact guards_pure none _ _ _

/-- The checks of a fold with a continuation `f` that ends after `none` have `Guards` on the path
of the code and a path `more` after it, when the range proof of the code passes, the checks of
the fold run on the path of the code, the fused sum-check has at least one round, the stages of
the part before the fused sum-check have no plain round, each plain round at the stages of the
fused sum-check has 4 coefficients, the stage of `v_W` has no plain round at the index 0, and each
result of `f` has `Guards` on `more`. The first round of the run gives the claim of the fused
sum-check: the claim of the code. -/
theorem foldCheck_guards (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (w : Table) {vars batch low : ℕ} (varsEq : R.vars = vars)
    (batchEq : R.batch = batch) (lowEq : R.low = low) (W : FoldWords)
    (leaf : List (List Ext × Ext)) (claim : Ext) (finish : List Ext → FusedEnd)
    (length : W.tau0.length = vars) (arities : W.stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ W.stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (count : leaf.length = vars) (lengths : ∀ x ∈ leaf, x.1.length = rangeLeaf b)
    (ranged : (rangeRun b W.stages leaf W.image (W.point low)).isSome = true)
    (fusedCount : W.rounds.length = vars) (fusedLengths : ∀ x ∈ W.rounds, x.1.length = 3)
    (positive : 0 < vars) {result : Option (List E × E)}
    (runs : (foldCheck R b support bin w).Runs
      (foldPath E vars batch low b bin W leaf claim finish) result)
    (f : Option (List E × E) → Game (Option β)) (killed : f none = .pure none)
    (more : List Move) {k index : ℕ}
    (prefixFree : ∀ k' i n, plain k' i n → k ≤ k' →
      k' + vars < k + Extract.countDraws (foldPath E vars batch low b bin W leaf claim finish) →
        False)
    (degreed : ∀ k' i n, plain k' i n →
      k + Extract.countDraws (foldPath E vars batch low b bin W leaf claim finish) ≤ k' + vars →
      k' < k + Extract.countDraws (foldPath E vars batch low b bin W leaf claim finish) → n = 3)
    (free : ∀ n,
      ¬ plain (k + Extract.countDraws (foldPath E vars batch low b bin W leaf claim finish)) 0 n)
    (later : ∀ x, Guards E plain K (f x) more
      (k + Extract.countDraws (foldPath E vars batch low b bin W leaf claim finish)) 1) :
    Guards E plain K ((foldCheck R b support bin w).bind f)
      (foldPath E vars batch low b bin W leaf claim finish ++ more) k index := by
  subst varsEq batchEq lowEq
  obtain ⟨out, found, reach⟩ := foldCheck_reaches R b support bin w W leaf length arities shaped
    count lengths ranged
  have nonempty : W.rounds ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at fusedCount
    omega
  have split : foldPath E R.vars R.batch R.low b bin W leaf claim finish =
      (Move.draw (W.alpha.into : E) ::
        Move.draw (listFn R.vars (W.tau0.map Ext.into) : Fin R.vars → E) ::
          Move.draw (listFn R.batch (W.tau1.map Ext.into) : Fin R.batch → E) ::
            (treePath (Ext.into (E := E))
                (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf W.image)
                W.stages 1 (fun _ => Ext.one) (W.point R.low) Ext.zero ++
              binPath bin (W.binary.into : E))) ++
        Move.draw (W.batch.into : E) ::
          (plainPath (Ext.into (E := E)) 2 claim W.rounds ++
            [Move.recv ((finish (W.rounds.map (·.2))).value.into : E)]) := by
    unfold foldPath fusedPath
    rw [found]
    simp only [List.cons_append, List.append_assoc]
  rw [show ∀ (T B : List Move) (g a b c : Move), a :: b :: c :: (T ++ (B ++ [g])) =
      (a :: b :: c :: (T ++ B)) ++ [g] from fun T B g a b c => by simp] at reach
  generalize (Move.draw (W.alpha.into : E) ::
      Move.draw (listFn R.vars (W.tau0.map Ext.into) : Fin R.vars → E) ::
        Move.draw (listFn R.batch (W.tau1.map Ext.into) : Fin R.batch → E) ::
          (treePath (Ext.into (E := E))
              (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf W.image)
              W.stages 1 (fun _ => Ext.one) (W.point R.low) Ext.zero ++
            binPath bin (W.binary.into : E))) = Q at split reach
  have drawsFold : Extract.countDraws (foldPath E R.vars R.batch R.low b bin W leaf claim finish) =
      Extract.countDraws Q + 1 + R.vars := by
    rw [split, Extract.countDraws_append]
    show Extract.countDraws Q + (Extract.countDraws (plainPath (Ext.into (E := E)) 2 claim
      W.rounds ++ [Move.recv ((finish (W.rounds.map (·.2))).value.into : E)]) + 1) = _
    rw [Extract.countDraws_append, countDraws_plainPath, fusedCount]
    have zero : Extract.countDraws
        [Move.recv ((finish (W.rounds.map (·.2))).value.into : E)] = 0 := rfl
    omega
  rw [drawsFold] at prefixFree degreed free later
  rw [split] at runs
  rw [split, List.append_assoc, List.cons_append]
  have runsAfter := Reaches.runs (more := plainPath (Ext.into (E := E)) 2 claim W.rounds ++
    [Move.recv ((finish (W.rounds.map (·.2))).value.into : E)]) reach
    (by rw [List.append_assoc, List.singleton_append]; exact runs)
  have claimed := fusedCheck_runs_claim support w _ _ _ _ _ _ claim W.rounds fusedCount nonempty
    fusedLengths _ runsAfter
  refine Guards.append Q (guards_of_sends Q _ k index (sends_of_le Q k index le_rfl
    fun k' i _ low high n marked => prefixFree k' i n marked low (by omega)))
    fun _ node reachQ => ?_
  intro _ next reachγ
  have reached := Reaches.unique (Reaches.append reachQ reachγ) (Reaches.bind f reach)
  subst reached
  rw [List.append_assoc, List.singleton_append]
  have fused := fusedCheck_guards f killed support w
    ((R.rows W.alpha.into).batchWeight (List.ofFn (listFn R.batch (W.tau1.map Ext.into))))
    ((R.rows W.alpha.into).batchTarget (List.ofFn (listFn R.batch (W.tau1.map Ext.into))))
    (out.1.map Ext.into) out.2.into (if bin then W.binary.into else 0) W.batch.into claim
    W.rounds fusedCount ((finish (W.rounds.map (·.2))).value.into : E) more
    (k + Extract.countDraws Q + 1) nonempty fusedLengths claimed
    (fun k' i n marked low high => degreed k' i n marked (by omega) (by omega))
    (fun n => by
      rw [show k + Extract.countDraws Q + 1 + W.rounds.length =
        k + (Extract.countDraws Q + 1 + R.vars) by omega]
      exact free n)
    (fun x => by
      rw [show k + Extract.countDraws Q + 1 + W.rounds.length =
        k + (Extract.countDraws Q + 1 + R.vars) by omega]
      exact later x)
  exact fused

end Fused

end NightstreamFPrime.Spec.Compression.Akita.Replay
