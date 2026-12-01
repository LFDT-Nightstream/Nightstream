import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwinGuards
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestRejectTree

/-! `Guards` of the checks of one fold on the Euclidean route on the path of the code, and the
moves of these checks through the range tree with the norm stage (Akita, ePrint 2026/1983, revision
of 2026-11-23, Figure 6, Section 6.3 with (90), Section 7.3 and Section 7.4; `rangeTree` of
`RangeTree.lean`, `normLeafStage` and `foldCheckSq` of `NormCheck.lean`, `treeFull` and
`normFull` of `Replay/CausalSegments.lean`).

- `sumcheckWith_runs_sum`, `guards_plainPathWith`: `sumcheck_runs_sum` and `guards_plainPath` for
  `sumcheckWith`, the sum-check of the norm stage.
- `Reaches.follows_lt`: a game that becomes a node after a part of a path follows the path before
  each draw of the part.
- `rangeTree_guards`: the product stages of the range tree on the path of the code with no
  condition (`treeFull`) have `Guards` when the last stage has them.
- `normLeafStage_guards`: the norm stage on the path of the code with `E_resp` at most the cap
  (`normFull`) has `Guards`; its sum-check starts from the claim of the code.
- `foldCheckSq_guards`: the checks `foldCheckSq` of a fold with a continuation have `Guards` on the
  path of the code. The fused sum-check needs the claim of the code only when the draw of `η_norm`
  is before the stage `K`.
- `foldCheckSq_reaches_tree`: the checks of a fold become one node after the draws and the range
  tree of the code with the norm stage, for each values of the code.
- `foldCheckSq_runs_claim`: a run of the checks of a fold on the path of the code, when the range
  tree of the code with the norm stage passes, gives the claim of the fused sum-check of the
  code. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Polynomial

section SumcheckWith

variable {β : Type} {E : Type} [Field E] [Fintype E] [DecidableEq E] {plain : ℕ → ℕ → ℕ → Prop}
  {K : ℕ}

/-- `sumcheck_runs_sum` for `sumcheckWith`. -/
theorem sumcheckWith_runs_sum {d : ℕ} {round : List E → E[X]} {extra : List E → Finset E}
    {after : Option (List E × E) → Game (Option β)} (killed : after none = .pure none) {R : ℕ}
    {point : List E} {claim : E} {x : Fin (d + 1) → E} {rest : List Move} {result : β}
    (runs : ((sumcheckWith d round extra (R + 1) point claim).bind after).Runs
      (Move.recv x :: rest) (some result)) : x 0 + ∑ i, x i = claim := by
  obtain ⟨same, runs⟩ := runs
  rw [cast_eq] at runs
  beta_reduce at runs
  by_cases checked : (coeffPoly x).eval 0 + (coeffPoly x).eval 1 = claim
  · exact (coeffPoly_check x).symm.trans checked
  · rw [ite_eq_right checked] at runs
    have ended : (after none).Runs rest (some result) := runs
    rw [killed] at ended
    cases rest with
    | nil => cases ended
    | cons move rest => cases move <;> exact ended.elim

/-- The first round of `sumcheckWith` bound with a continuation. -/
theorem sumcheckWith_bind_succ {d : ℕ} (round : List E → E[X]) (extra : List E → Finset E)
    (after : Option (List E × E) → Game (Option β)) (R : ℕ) (point : List E) (claim : E) :
    (sumcheckWith d round extra (R + 1) point claim).bind after =
      Game.recv (Fin (d + 1) → E) fun message =>
        (if (coeffPoly message).eval 0 + (coeffPoly message).eval 1 = claim then
          Game.draw E (Lib.zeros (coeffPoly message - round point) ∪ extra point) fun c =>
            sumcheckWith d round extra R (point ++ [c]) ((coeffPoly message).eval c)
        else .pure none).bind after :=
  rfl

/-- `guards_plainPath` for `sumcheckWith`: the rounds of `plainPath` of the code have `Guards`
for `sumcheckWith` with the claim of the code. -/
theorem guards_plainPathWith {φ : Ext → E} (hom : ExtHom φ) (d : ℕ) (round : List E → E[X])
    (extra : List E → Finset E) {after : Option (List E × E) → Game (Option β)}
    (killed : after none = .pure none) :
    ∀ (rounds : List (List Ext × Ext)) (point : List E) (claim : Ext) (rest : List Move)
      (k index : ℕ), rounds ≠ [] → (∀ x ∈ rounds, x.1.length = d + 1) →
      (∀ k' i n, plain k' i n → k ≤ k' → k' < k + rounds.length → n = d + 1) →
      (k + rounds.length ≤ K → ∀ result,
        Guards E plain K (after result) rest (k + rounds.length) 0) →
      Guards E plain K
        ((sumcheckWith (d + 1) round extra rounds.length point (φ claim)).bind after)
        (plainPath φ d claim rounds ++ rest) k index
  | [], _, _, _, _, _, nonempty, _, _, _ => absurd rfl nonempty
  | (message, r) :: more, point, claim, rest, k, index, _, lengths, degreed, later => by
      have degree : (plainPoly (φ claim) (message.map φ)).natDegree ≤ d + 1 :=
        plainPoly_natDegree _ (by simpa using lengths _ List.mem_cons_self)
      have summed : coefficients (d + 1) (plainPoly (φ claim) (message.map φ)) 0 +
          ∑ i, coefficients (d + 1) (plainPoly (φ claim) (message.map φ)) i = φ claim := by
        rw [← coeffPoly_check, coeffPoly_coefficients degree, plainPoly_check]
      have checked : (coeffPoly (coefficients (d + 1) (plainPoly (φ claim) (message.map φ)))).eval
          0 + (coeffPoly (coefficients (d + 1) (plainPoly (φ claim) (message.map φ)))).eval 1 =
            φ claim := (coeffPoly_check _).trans summed
      rw [plainPath_cons, List.cons_append, List.cons_append, List.length_cons,
        sumcheckWith_bind_succ]
      refine ⟨fun n marked m' equal => ?_, fun next reach => ?_⟩
      · obtain rfl := degreed k index n marked le_rfl (by simp)
        injection equal with _ values
        subst values
        exact ⟨φ claim, fun x rest' result runs => sumcheckWith_runs_sum killed
          (R := more.length) (by rw [sumcheckWith_bind_succ]; exact runs), summed⟩
      · obtain ⟨same, reach⟩ := reach
        have equal := (reaches_nil _ _).mp reach
        subst equal
        rw [cast_eq]
        beta_reduce
        rw [ite_eq_left checked]
        intro lt next' reach'
        obtain ⟨same', reach'⟩ := reach'
        have equal' := (reaches_nil _ _).mp reach'
        subst equal'
        rw [cast_eq, coeffPoly_coefficients degree]
        beta_reduce
        rw [← map_plainStep hom]
        cases more with
        | nil => exact later (by simp only [List.length_cons, List.length_nil]; omega) _
        | cons y ys =>
            refine guards_plainPathWith hom d round extra killed (y :: ys) (point ++ [φ r])
              (plainStep claim message r) rest (k + 1) 0 (List.cons_ne_nil _ _)
              (fun x listed => lengths x (List.mem_cons_of_mem _ listed))
              (fun k' i n marked low high => degreed k' i n marked (by omega)
                (by simp only [List.length_cons] at high ⊢; omega)) fun le result => ?_
            have reached := later (by simp only [List.length_cons] at le ⊢; omega) result
            rwa [show k + ((message, r) :: y :: ys).length = k + 1 + (y :: ys).length by
              simp only [List.length_cons]; omega] at reached

end SumcheckWith

section Follows

variable {α : Type}

/-- A game that becomes a node after a part of a path follows the joined path before each draw
of the part. -/
theorem Reaches.follows_lt : ∀ {path : List Move} {game node : Game α} {more : List Move}
    {n : ℕ}, Reaches game path node → n < Extract.countDraws path →
    Extract.Follows game (path ++ more) n
  | [], _, _, _, n, _, lt => absurd lt (Nat.not_lt_zero n)
  | Move.recv m :: path, game, node, more, n, reach, lt => by
      cases game with
      | pure a => exact reach.elim
      | draw C bad next => exact reach.elim
      | recv M next =>
          obtain ⟨same, reach⟩ := reach
          exact ⟨same, Reaches.follows_lt reach lt⟩
  | Move.draw c :: path, game, node, more, n, reach, lt => by
      cases game with
      | pure a => exact reach.elim
      | recv M next => exact reach.elim
      | draw C bad next =>
          obtain ⟨same, reach⟩ := reach
          cases n with
          | zero => trivial
          | succ n =>
              have lt' : n < Extract.countDraws path := by
                have counted : Extract.countDraws (Move.draw c :: path) =
                    Extract.countDraws path + 1 := rfl
                omega
              exact ⟨same, Reaches.follows_lt reach lt'⟩

end Follows

section Stage

variable {β : Type} {E : Type} [Field E] {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ}

/-- `Guards` at an equal stage. -/
theorem guards_stage {game : Game (Option β)} {path : List Move} {k k' index : ℕ} (equal : k = k')
    (guards : Guards E plain K game path k index) : Guards E plain K game path k' index := by
  subst equal
  exact guards

/-- A plain round at an equal stage. -/
theorem plain_stage {k k' i n : ℕ} (equal : k = k') (marked : plain k i n) : plain k' i n := by
  subst equal
  exact marked

end Stage

section Tree

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]
  {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ} {β γ : Type} {φ : Ext → E}

/-- The product stages of the range tree on the path of the code with no condition (`treeFull`)
have `Guards`, for the game point `pt` and the game claim `c` of the point and the claim of the
code, when the stages of their messages have no plain round and the last stage has `Guards` at the
stage `kL` after them. A stage whose end check fails ends the game. -/
theorem rangeTree_guards (hom : ExtHom φ) (leaf μ : ℕ) (w : Table)
    (lastGame : ℕ → (ℕ → E) → List E → E → Game (Option β))
    (cont : Option β → Game (Option γ)) (killed : cont none = .pure none)
    (last : Ext → List Move) {kL : ℕ}
    (lastGuards : ∀ nodes weights point claim index, Guards E plain K
      ((lastGame nodes weights point (φ claim)).bind cont) (last claim) kL index) :
    ∀ (stages : List Product) (nodes : ℕ) (weights : ℕ → E) (point : List Ext) (pt : List E)
      (claim : Ext) (c : E) (k index : ℕ), pt = point.map φ → c = φ claim →
      point.length = μ →
      (∀ S ∈ stages, S.rounds.length = μ ∧ ∀ x ∈ S.rounds, x.1.length = S.arity) →
      k + stages.length * (μ + 1) = kL →
      (∀ k' i n, plain k' i n → k ≤ k' → k' < kL → False) →
      Guards E plain K
        ((rangeTree leaf μ w lastGame (stages.map (·.arity)) nodes weights pt c).bind cont)
        (treeFull φ last stages nodes claim) k index
  | [], nodes, weights, point, pt, claim, c, k, index, pointed, claimed, _, _, reach, _ => by
      subst pointed claimed
      rw [List.length_nil, Nat.zero_mul, Nat.add_zero] at reach
      subst reach
      exact lastGuards nodes weights (point.map φ) claim index
  | S :: rest, nodes, weights, point, pt, claim, c, k, index, pointed, claimed, long, shaped,
      reach, free => by
      subst pointed claimed
      obtain ⟨count, lengths⟩ := shaped S List.mem_cons_self
      obtain ⟨ended, ran⟩ : ∃ ended, eqRun claim Ext.one point S.rounds = some ended :=
        Option.ne_none_iff_exists'.mp fun none =>
          (eqRun_none point S.rounds claim Ext.one).mp none (long.trans count.symm)
      have rounds_run := eqRun_eqSumcheck hom S.arity
        (combRound μ (stageTables ((rest.map (·.arity)).prod * leaf) (point.map φ) w)
          (stageComb E S.arity nodes weights))
        (fun _ => ∅) (point.map φ) point S.rounds [] claim Ext.one ended lengths ran rfl
      rw [count] at rounds_run
      have pointLong : ended.point.length = μ :=
        (eqRun_factor hom point S.rounds claim Ext.one ended ran).1.trans long
      have draws : Extract.countDraws (eqCodePath φ S.arity S.rounds) = μ := by
        rw [eqCodePath_draws, count]
      rw [List.length_cons, Nat.succ_mul] at reach
      simp only [List.map_cons, rangeTree, treeFull]
      rw [game_bind_assoc]
      refine Guards.append (eqCodePath φ S.arity S.rounds) (guards_of_sends _ _ k index
        (sends_of_le _ k index le_rfl fun k' i _ low high n marked =>
          free k' i n marked low (by rw [draws] at high; omega))) fun _ next reachE => ?_
      obtain rfl := Reaches.unique reachE (reaches_bind rounds_run)
      rw [draws]
      refine ⟨fun n marked => absurd marked fun marked => free _ _ n marked (by omega) (by omega),
        fun next reach => ?_⟩
      obtain ⟨same, reach⟩ := reach
      have equal := (reaches_nil _ _).mp reach
      subst equal
      rw [cast_eq]
      beta_reduce
      split
      · intro _ next reach
        obtain ⟨same, reach⟩ := reach
        have equal := (reaches_nil _ _).mp reach
        subst equal
        rw [cast_eq]
        beta_reduce
        rw [List.nil_append]
        exact rangeTree_guards hom leaf μ w lastGame cont killed last lastGuards rest
          (nodes * S.arity) (fun m => φ S.gamma ^ m) ended.point _
          (batched (nodes * S.arity) S.children S.gamma) _ (k + μ + 1) 0 rfl
          (map_batched hom _ _ _).symm pointLong
          (fun T member => shaped T (List.mem_cons_of_mem _ member)) (by omega)
          (fun k' i n marked low high => free k' i n marked (by omega) high)
      · show Guards E plain K (cont none) _ _ _
        rw [killed]
        exact guards_pure none _ _ _

/-- The norm stage on the path of the code with `E_resp` at most the cap (`normFull`) has
`Guards` at the stage `k` of `E_resp`: the message `E_resp` and the message
`(z̃(r_virt), s_claim)` are not at a plain round, each plain round at the stages of the rounds has
`leaf + 2` coefficients, and each result of the stage has `Guards` on the path `after`. When
`E_resp` is above the cap of the game, the game ends. The claim of the sum-check of the game is
`claim + ζ_norm·E_resp` for the claim and the challenge `ζ_norm` of the code. -/
theorem normLeafStage_guards (hom : ExtHom φ)
    (nat : ∀ n : ℕ, φ (Ext.ofBase (Fq.ofNat n)) = (n : E)) (leaf μ limit : ℕ)
    (kernel : ℕ → ℕ → Zq) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (cont : Option (List E × E × E) → Game (Option γ)) (killed : cont none = .pure none)
    (energy : ℕ) (merge : Ext) (rounds : List (List Ext × Ext)) (virtual image : Ext)
    (after : List Move) (positive : 1 ≤ leaf) (count : rounds.length = μ)
    (nonempty : rounds ≠ []) (lengths : ∀ x ∈ rounds, x.1.length = leaf + 1) {k : ℕ}
    (energyFree : ∀ i n, ¬ plain k i n)
    (degreed : ∀ k' i n, plain k' i n → k + 1 ≤ k' → k' < k + 1 + μ → n = leaf + 1)
    (virtFree : ∀ n, ¬ plain (k + 1 + μ) 0 n)
    (later : ∀ r, Guards E plain K (cont (some (r, φ image, φ virtual))) after (k + 1 + μ) 1)
    (nodes : ℕ) (weights : ℕ → E) (point : List E) (claim : Ext) (index : ℕ) :
    Guards E plain K
      ((normLeafStage leaf μ limit kernel support w nodes weights point (φ claim)).bind cont)
      (normFull φ leaf energy merge rounds virtual image after claim) k index := by
  subst count
  refine ⟨fun n marked => absurd marked (energyFree index n), fun next reach => ?_⟩
  obtain ⟨same, reach⟩ := reach
  have equal := (reaches_nil _ _).mp reach
  subst equal
  rw [cast_eq]
  beta_reduce
  split
  · intro _ next reach
    obtain ⟨same, reach⟩ := reach
    have equal := (reaches_nil _ _).mp reach
    subst equal
    rw [cast_eq]
    beta_reduce
    rw [game_bind_assoc, show max (leaf + 1) 2 = leaf + 1 by omega,
      show φ claim + φ merge * (energy : E) = φ (claim + merge * Ext.ofBase (Fq.ofNat energy)) by
        rw [hom.add, hom.mul, nat]]
    refine guards_plainPathWith hom leaf _ _ ?_ rounds [] _ _ (k + 1) 0 nonempty lengths
      degreed fun _ result => ?_
    · exact killed
    · rcases result with _ | ⟨r, value⟩
      · show Guards E plain K (cont none) _ _ _
        rw [killed]
        exact guards_pure none _ _ _
      · refine ⟨fun n marked => absurd marked (virtFree n), fun next reach => ?_⟩
        obtain ⟨same, reach⟩ := reach
        have equal := (reaches_nil _ _).mp reach
        subst equal
        rw [cast_eq]
        beta_reduce
        split
        · exact later r
        · show Guards E plain K (cont none) _ _ _
          rw [killed]
          exact guards_pure none _ _ _
  · show Guards E plain K (cont none) _ _ _
    rw [killed]
    exact guards_pure none _ _ _

end Tree

section Fold

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ} {β : Type}

omit [Fintype E] [DecidableEq E] in
theorem closingFull_false (binary batch claim : Ext) (rounds : List (List Ext × Ext))
    (value : Ext) (after : List Move) :
    closingFull E false binary batch claim rounds value after =
      Move.draw (batch.into : E) ::
        (plainPath (Ext.into (E := E)) 2 claim rounds ++ Move.recv (value.into : E) :: after) :=
  rfl

omit [Fintype E] [DecidableEq E] in
theorem closingFull_true (binary batch claim : Ext) (rounds : List (List Ext × Ext))
    (value : Ext) (after : List Move) :
    closingFull E true binary batch claim rounds value after =
      Move.draw (binary.into : E) :: Move.draw (batch.into : E) ::
        (plainPath (Ext.into (E := E)) 2 claim rounds ++ Move.recv (value.into : E) :: after) :=
  rfl

/-- The checks `foldCheckSq` of a fold with a continuation `f` that ends after `none` have
`Guards` on the path of the code from the stage `k` of `α`: the draws `α`, `τ_0`, `τ_1`, the
product stages and the norm stage with no condition, `η_norm`, `ζ_bin`, `γ`, the rounds of the
fused sum-check, `v_W` and the path `more`. The stages of `α` up to `E_resp` have no plain round,
the plain rounds of the norm stage have `leaf + 2` coefficients, and `(z̃(r_virt), s_claim)` is not
at a plain round. When the draw of `η_norm` is before the stage `K`, the fused sum-check has the
claim of the code (`fused`), its plain rounds have 4 coefficients, `v_W` is not at a plain round
and each result of `f` has `Guards` on `more`. -/
theorem foldCheckSq_guards (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (limit : ℕ) (kernel : ℕ → ℕ → Zq) (w : Table) {vars batch : ℕ}
    (varsEq : R.vars = vars) (batchEq : R.batch = batch) (alpha : Ext) (tau0 tau1 : List Ext)
    (stages : List Product) (energy : ℕ) (merge : Ext) (rounds : List (List Ext × Ext))
    (virtual image eta binary batchC claimF : Ext) (roundsF : List (List Ext × Ext))
    (value : Ext) (more : List Move) (length : tau0.length = vars)
    (arities : stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (positive : 1 ≤ rangeLeaf b) (count : rounds.length = vars) (nonempty : rounds ≠ [])
    (lengths : ∀ x ∈ rounds, x.1.length = rangeLeaf b + 1)
    (f : Option (List E × E) → Game (Option β)) (killed : f none = .pure none) {k kL kV kF : ℕ}
    (stagedL : k + 3 + stages.length * (vars + 1) = kL) (stagedV : kL + 1 + vars = kV)
    (stagedF : kV + 2 + binDraws bin = kF)
    (free : ∀ k' i n, plain k' i n → k ≤ k' → k' ≤ kL → False)
    (degreed : ∀ k' i n, plain k' i n → kL + 1 ≤ k' → k' < kV → n = rangeLeaf b + 1)
    (virtFree : ∀ n, ¬ plain kV 0 n)
    (fused : kV < K →
      roundsF.length = vars ∧ (∀ x ∈ roundsF, x.1.length = 3) ∧
      (claimF.into : E) = (R.rows alpha.into).batchTarget
          (List.ofFn (listFn R.batch (tau1.map Ext.into))) + eta.into * virtual.into +
        batchC.into * image.into ∧
      (∀ k' i n, plain k' i n → kF ≤ k' → k' < kF + vars → n = 3) ∧
      (∀ n, ¬ plain (kF + vars) 0 n) ∧ ∀ x, Guards E plain K (f x) more (kF + vars) 1) :
    Guards E plain K ((foldCheckSq R b support bin limit kernel w).bind f)
      (Move.draw (alpha.into : E) :: Move.draw (listFn vars (tau0.map Ext.into) : Fin vars → E) ::
        Move.draw (listFn batch (tau1.map Ext.into) : Fin batch → E) ::
          treeFull (Ext.into (E := E)) (fun claim => normFull (Ext.into (E := E)) (rangeLeaf b)
            energy merge rounds virtual image (Move.draw (eta.into : E) ::
              closingFull E bin binary batchC claimF roundsF value more) claim) stages 1 Ext.zero)
      k 0 := by
  subst varsEq batchEq
  have hom := degree2_extHom (E := E)
  have long : (tau0.rotate (tau0.length - R.low)).length = R.vars := by
    rw [List.length_rotate, length]
  have varsPos : 0 < R.vars := by
    rw [← count]
    exact List.length_pos_of_ne_nil nonempty
  unfold foldCheckSq
  intro _ next reach
  obtain ⟨same, reach⟩ := reach
  have equal := (reaches_nil _ _).mp reach
  subst equal
  rw [cast_eq]
  beta_reduce
  intro _ next reach
  obtain ⟨same, reach⟩ := reach
  have equal := (reaches_nil _ _).mp reach
  subst equal
  rw [cast_eq]
  beta_reduce
  intro _ next reach
  obtain ⟨same, reach⟩ := reach
  have equal := (reaches_nil _ _).mp reach
  subst equal
  rw [cast_eq]
  beta_reduce
  rw [rangePoint_listFn R.low Ext.into length, game_bind_assoc, ← arities]
  refine rangeTree_guards hom (rangeLeaf b) R.vars w _ _ ?_ _ ?_ stages 1 (fun _ => 1)
    (tau0.rotate (tau0.length - R.low)) _ Ext.zero _ (k + 1 + 1 + 1) 0 rfl hom.zero.symm long
    shaped rfl (fun k' i n marked low high => free k' i n marked (by omega) (by omega))
  · exact killed
  intro nodes weights point claim index
  refine normLeafStage_guards hom (ofNat_into (E := E)) (rangeLeaf b) R.vars limit kernel support w
    _ ?_ energy merge rounds virtual image _ positive count nonempty lengths
    (fun i n marked => free _ i n marked (by omega) (by omega))
    (fun k' i n marked low high => degreed k' i n marked (by omega) (by omega))
    (fun n marked => virtFree n (plain_stage (by omega) marked)) (fun r => ?_) nodes weights point
    claim index
  · exact killed
  intro lt next reach
  obtain ⟨same, reach⟩ := reach
  have equal := (reaches_nil _ _).mp reach
  subst equal
  rw [cast_eq]
  beta_reduce
  obtain ⟨fusedCount, fusedLengths, claimed, fusedDegreed, fusedFree, laterF⟩ := fused (by omega)
  have nonemptyF : roundsF ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at fusedCount
    omega
  cases bin with
  | false =>
      rw [closingFull_false]
      intro _ next reach
      obtain ⟨same, reach⟩ := reach
      have equal := (reaches_nil _ _).mp reach
      subst equal
      rw [cast_eq]
      beta_reduce
      have zero : binDraws false = 0 := rfl
      rw [zero] at stagedF
      exact fusedCheck_guards f killed support w _ _ _ _ _ _ claimF roundsF fusedCount _ more _
        nonemptyF fusedLengths claimed
        (fun k' i n marked low high => fusedDegreed k' i n marked (by omega) (by omega))
        (fun n marked => fusedFree n (plain_stage (by omega) marked))
        (fun x => guards_stage (by omega) (laterF x))
  | true =>
      rw [closingFull_true]
      intro _ next reach
      obtain ⟨same, reach⟩ := reach
      have equal := (reaches_nil _ _).mp reach
      subst equal
      rw [cast_eq]
      beta_reduce
      intro _ next reach
      obtain ⟨same, reach⟩ := reach
      have equal := (reaches_nil _ _).mp reach
      subst equal
      rw [cast_eq]
      beta_reduce
      have one : binDraws true = 1 := rfl
      rw [one] at stagedF
      exact fusedCheck_guards f killed support w _ _ _ _ _ _ claimF roundsF fusedCount _ more _
        nonemptyF fusedLengths claimed
        (fun k' i n marked low high => fusedDegreed k' i n marked (by omega) (by omega))
        (fun n marked => fusedFree n (plain_stage (by omega) marked))
        (fun x => guards_stage (by omega) (laterF x))

/-- The checks `foldCheckSq` of a fold become one node after the draws `α`, `τ_0`, `τ_1` and the
range tree with the norm stage of the code (`treePath` with `normPath`), for each values of the
code: the range tree runs on its path to the result of `treeRun` (`treeRun_runs`,
`normRun_runs`). -/
theorem foldCheckSq_reaches_tree (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (limit : ℕ) (kernel : ℕ → ℕ → Zq) (w : Table)
    {vars batch low : ℕ} (varsEq : R.vars = vars) (batchEq : R.batch = batch)
    (lowEq : R.low = low) (alpha : Ext) (tau0 tau1 : List Ext) (stages : List Product)
    (energy : ℕ) (merge : Ext) (rounds : List (List Ext × Ext)) (virtual image : Ext)
    (length : tau0.length = vars) (arities : stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (positive : 1 ≤ rangeLeaf b) (count : rounds.length = vars)
    (lengths : ∀ x ∈ rounds, x.1.length = rangeLeaf b + 1) (small : limit < fieldModulus) :
    ∃ node, Reaches (foldCheckSq R b support bin limit kernel w)
      (Move.draw (alpha.into : E) :: Move.draw (listFn vars (tau0.map Ext.into) : Fin vars → E) ::
        Move.draw (listFn batch (tau1.map Ext.into) : Fin batch → E) ::
          treePath (Ext.into (E := E)) (fun _ _ _ claim => normPath (Ext.into (E := E))
            (rangeLeaf b) limit energy merge rounds virtual image claim) stages 1
            (fun _ => Ext.one) (tau0.rotate (tau0.length - low)) Ext.zero) node := by
  subst varsEq batchEq lowEq
  have hom := degree2_extHom (E := E)
  have long : (tau0.rotate (tau0.length - R.low)).length = R.vars := by
    rw [List.length_rotate, length]
  have tree := treeRun_runs hom (fun a b => same_degree2 (E := E) a b) (rangeLeaf b) R.vars w
    (fun o : List Ext × Ext × Ext => (o.1.map Ext.into, (o.2.1.into : E), (o.2.2.into : E)))
    (fun nodes weights point claim =>
      normLeafStage (rangeLeaf b) R.vars limit kernel support w nodes weights point claim)
    (normRun (rangeLeaf b) limit energy merge rounds virtual image)
    (fun _ _ _ claim => normPath (Ext.into (E := E)) (rangeLeaf b) limit energy merge rounds
      virtual image claim)
    (fun nodes weights point claim long' => normRun_runs hom (fun a b => same_degree2 (E := E) a b)
      (ofNat_into (E := E)) (rangeLeaf b) R.vars limit kernel support w energy merge rounds
      virtual image nodes weights point claim positive count long' lengths small)
    stages 1 (fun _ => Ext.one) _ Ext.zero long shaped
  rw [arities] at tree
  simp only [hom.one, hom.zero] at tree
  unfold foldCheckSq
  exact ⟨_, reaches_draw_iff.mpr (reaches_draw_iff.mpr (reaches_draw_iff.mpr (by
    rw [rangePoint_listFn R.low Ext.into length]
    exact reaches_bind tree)))⟩

/-- The checks `foldCheckSq` of a fold with a continuation follow the path of the draws and the
range tree with the norm stage of the code, and a path after it, before each draw of this part
(`foldCheckSq_reaches_tree`, `Reaches.follows_lt`). -/
theorem foldCheckSq_follows {β' : Type} (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (limit : ℕ) (kernel : ℕ → ℕ → Zq) (w : Table)
    {vars batch low : ℕ} (varsEq : R.vars = vars) (batchEq : R.batch = batch)
    (lowEq : R.low = low) (alpha : Ext) (tau0 tau1 : List Ext) (stages : List Product)
    (energy : ℕ) (merge : Ext) (rounds : List (List Ext × Ext)) (virtual image : Ext)
    (length : tau0.length = vars) (arities : stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (positive : 1 ≤ rangeLeaf b) (count : rounds.length = vars)
    (lengths : ∀ x ∈ rounds, x.1.length = rangeLeaf b + 1) (small : limit < fieldModulus)
    (f : Option (List E × E) → Game β') (more : List Move) {n : ℕ}
    (lt : n < Extract.countDraws (Move.draw (alpha.into : E) ::
      Move.draw (listFn vars (tau0.map Ext.into) : Fin vars → E) ::
        Move.draw (listFn batch (tau1.map Ext.into) : Fin batch → E) ::
          treePath (Ext.into (E := E)) (fun _ _ _ claim => normPath (Ext.into (E := E))
            (rangeLeaf b) limit energy merge rounds virtual image claim) stages 1
            (fun _ => Ext.one) (tau0.rotate (tau0.length - low)) Ext.zero)) :
    Extract.Follows ((foldCheckSq R b support bin limit kernel w).bind f)
      ((Move.draw (alpha.into : E) :: Move.draw (listFn vars (tau0.map Ext.into) : Fin vars → E) ::
        Move.draw (listFn batch (tau1.map Ext.into) : Fin batch → E) ::
          treePath (Ext.into (E := E)) (fun _ _ _ claim => normPath (Ext.into (E := E))
            (rangeLeaf b) limit energy merge rounds virtual image claim) stages 1
            (fun _ => Ext.one) (tau0.rotate (tau0.length - low)) Ext.zero) ++ more) n := by
  obtain ⟨node, reach⟩ := foldCheckSq_reaches_tree R b support bin limit kernel w varsEq batchEq
    lowEq alpha tau0 tau1 stages energy merge rounds virtual image length arities shaped positive
    count lengths small
  exact Reaches.follows_lt (Reaches.bind f reach) lt

/-- A run of the checks `foldCheckSq` of a fold on the path `foldPathSq` of the code, when the
range tree with the norm stage of the code passes, gives the claim of the fused sum-check of the
code: `V + η_norm·z̃(r_virt) + γ·s_claim` of Akita (93) and (125) for the values of the code. -/
theorem foldCheckSq_runs_claim (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (limit : ℕ) (kernel : ℕ → ℕ → Zq) (w : Table)
    {vars batch low : ℕ} (varsEq : R.vars = vars) (batchEq : R.batch = batch)
    (lowEq : R.low = low) (W : FoldWords) (N : NormWords) (claim : Ext)
    (finish : List Ext → FusedEnd) (length : W.tau0.length = vars)
    (arities : W.stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ W.stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (positive : 1 ≤ rangeLeaf b) (count : N.rounds.length = vars)
    (lengths : ∀ x ∈ N.rounds, x.1.length = rangeLeaf b + 1) (small : limit < fieldModulus)
    (passes : (treeRun (normRun (rangeLeaf b) limit N.energy N.merge N.rounds N.virtual W.image)
      W.stages 1 (fun _ => Ext.one) (W.point low) Ext.zero).isSome = true)
    (fusedCount : W.rounds.length = vars) (nonempty : W.rounds ≠ [])
    (fusedLengths : ∀ x ∈ W.rounds, x.1.length = 3) {result : Option (List E × E)}
    (runs : (foldCheckSq R b support bin limit kernel w).Runs
      (foldPathSq E vars batch low (rangeLeaf b) limit bin W N claim finish) result) :
    (claim.into : E) = (R.rows W.alpha.into).batchTarget
        (List.ofFn (listFn R.batch (W.tau1.map Ext.into))) + N.eta.into * N.virtual.into +
      W.batch.into * W.image.into := by
  subst varsEq batchEq lowEq
  have hom := degree2_extHom (E := E)
  have long : (W.point R.low).length = R.vars := by
    rw [FoldWords.point, List.length_rotate, length]
  obtain ⟨⟨pt, img, vir⟩, found⟩ := Option.isSome_iff_exists.mp passes
  have ends : img = W.image ∧ vir = N.virtual := by
    obtain ⟨_, _, _, _, ran⟩ := treeRun_some _ _ _ _ _ found
    unfold normRun at ran
    split at ran
    · dsimp only at ran
      split at ran
      · simp only [Option.some.injEq, Prod.mk.injEq] at ran
        exact ⟨ran.2.1.symm, ran.2.2.symm⟩
      · cases ran
    · cases ran
  have tree := treeRun_runs hom (fun a b => same_degree2 (E := E) a b) (rangeLeaf b) R.vars w
    (fun o : List Ext × Ext × Ext => (o.1.map Ext.into, (o.2.1.into : E), (o.2.2.into : E)))
    (fun nodes weights point claim =>
      normLeafStage (rangeLeaf b) R.vars limit kernel support w nodes weights point claim)
    (normRun (rangeLeaf b) limit N.energy N.merge N.rounds N.virtual W.image)
    (fun _ _ _ claim => normPath (Ext.into (E := E)) (rangeLeaf b) limit N.energy N.merge N.rounds
      N.virtual W.image claim)
    (fun nodes weights point claim long' => normRun_runs hom (fun a b => same_degree2 (E := E) a b)
      (ofNat_into (E := E)) (rangeLeaf b) R.vars limit kernel support w N.energy N.merge N.rounds
      N.virtual W.image nodes weights point claim positive count long' lengths small)
    W.stages 1 (fun _ => Ext.one) (W.point R.low) Ext.zero long shaped
  rw [found, arities] at tree
  simp only [hom.one, hom.zero, Option.map_some] at tree
  unfold foldPathSq at runs
  rw [found] at runs
  unfold foldCheckSq at runs
  obtain ⟨_, runs⟩ := runs
  rw [cast_eq] at runs
  obtain ⟨_, runs⟩ := runs
  rw [cast_eq] at runs
  obtain ⟨_, runs⟩ := runs
  rw [cast_eq] at runs
  rw [show rangePoint R.low (listFn R.vars (W.tau0.map Ext.into)) = (W.point R.low).map Ext.into
    from rangePoint_listFn R.low Ext.into length] at runs
  have after := Reaches.runs (reaches_bind tree) runs
  obtain ⟨_, after⟩ := after
  rw [cast_eq] at after
  obtain ⟨imgEq, virEq⟩ := ends
  cases bin with
  | false =>
      obtain ⟨_, after⟩ := after
      rw [cast_eq] at after
      have claimed := fusedCheck_runs_claim support w _ _ _ _ _ _ claim W.rounds fusedCount
        nonempty fusedLengths _ after
      rw [imgEq, virEq] at claimed
      exact claimed
  | true =>
      obtain ⟨_, after⟩ := after
      rw [cast_eq] at after
      obtain ⟨_, after⟩ := after
      rw [cast_eq] at after
      have claimed := fusedCheck_runs_claim support w _ _ _ _ _ _ claim W.rounds fusedCount
        nonempty fusedLengths _ after
      rw [imgEq, virEq] at claimed
      exact claimed

end Fold

end NightstreamFPrime.Spec.Compression.Akita.Replay
