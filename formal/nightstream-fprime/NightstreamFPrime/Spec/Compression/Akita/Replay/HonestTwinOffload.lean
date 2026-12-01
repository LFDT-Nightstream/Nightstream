import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwinGuards
import NightstreamFPrime.Spec.Compression.Akita.Replay.LevelPack

/-! `Guards` of the checks of an offloaded fold on the path of the code (Akita, ePrint 2026/1983,
revision of 2026-11-23, Figure 4, steps 4 and 5, Section 9 with (132) to (135); `offloadCheck` of
`Extract/Offload.lean`, `offloadPath` of `Replay/LevelPack.lean`).

- `guards_of_eq`: `Guards` of a game equal to a game with `Guards`.
- `plainPath_runs_claim`: the first round of a run of a sum-check on the path `plainPath` of the
  code gives the claim of the sum-check: it is the claim of the code.
- `offloadFused`, `offloadCheck_reaches`: the checks of an offloaded fold become its fused
  sum-check, with `v_W`, `σ`, the end check and Stage 3 after it, after the draws, the range proof,
  `ζ_bin` and `γ` of the path of the code.
- `offloadPath_fold`: when the range proof of the code passes, the path of the offloaded fold of
  the code is the path of its fold and a rest.
- `guards_sumcheck`: `guards_plainPath` for a sum-check of `μ` rounds from the empty point.
- `offloadFused_guards`, `offloadCheck_guards`: the checks of an offloaded fold have `Guards` on
  the path of the fold of the code, a value `σ` and the path of Stage 3 from the claim `σ`. The
  claim of the fused sum-check is the claim of the code (`plainPath_runs_claim` on a run on the path
  of the code). The game checks the end of the fused sum-check before Stage 3: after a failed end
  check the game ends, and `Guards` asks nothing there. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Polynomial

section Equal

variable {E : Type} [Field E] {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ} {β : Type}

/-- `Guards` of a game equal to a game with `Guards`. -/
theorem guards_of_eq {g g' : Game (Option β)} (same : g = g') {path : List Move} {k index : ℕ}
    (guards : Guards E plain K g' path k index) : Guards E plain K g path k index :=
  same ▸ guards

end Equal

section Claim

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- The first round of a run of a sum-check from the claim `C`, bound with a continuation that
ends after `none`, on the path `plainPath` of the code from the claim `claim` and a rest: the claim
of the code is `C`. -/
theorem plainPath_runs_claim {φ : Ext → E} {d : ℕ} {round : List E → E[X]} {α : Type}
    {after : Option (List E × E) → Game α} {μ : ℕ} {point : List E} {C : E} (claim : Ext)
    (rounds : List (List Ext × Ext)) (counted : rounds.length = μ) (nonempty : rounds ≠ [])
    (lengths : ∀ x ∈ rounds, x.1.length = d + 1) {rest : List Move} {result : α}
    (runs : ((Game.sumcheck (d + 1) round μ point C).bind after).Runs
      (plainPath φ d claim rounds ++ rest) result)
    (killed : ∃ x, after none = .pure x) :
    φ claim = C := by
  subst counted
  obtain ⟨⟨message, r0⟩, more, rfl⟩ : ∃ x more, rounds = x :: more := by
    cases rounds with
    | nil => exact absurd rfl nonempty
    | cons x more => exact ⟨x, more, rfl⟩
  rw [plainPath_cons, List.cons_append, List.cons_append, List.length_cons] at runs
  have degree : (plainPoly (φ claim) (message.map φ)).natDegree ≤ d + 1 :=
    plainPoly_natDegree _ (by simpa using lengths _ List.mem_cons_self)
  have summed : coefficients (d + 1) (plainPoly (φ claim) (message.map φ)) 0 +
      ∑ i, coefficients (d + 1) (plainPoly (φ claim) (message.map φ)) i = φ claim := by
    rw [← coeffPoly_check, coeffPoly_coefficients degree, plainPoly_check]
  exact summed.symm.trans (sumcheck_runs_check runs killed)

end Claim

section Offload

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]

/-- The part of `offloadCheck` after the draw of `γ`: the fused sum-check from the claim
`target + γ·s_claim`, then `v_W`, `σ`, the end check of the fused sum-check with the value `σ`, and
Stage 3 `setupCheck` from the claim `σ`. -/
noncomputable def offloadFused (R : Reduction E) (support : ℕ → Prop) [DecidablePred support]
    (w : Table) (ν : ℕ) (flat : Table) (scan : SetupScan R ν flat) (α : E)
    (τ1 : Fin R.batch → E) (r : List E) (sClaim ζ γ : E) :
    Game (Option ((List E × E) × (List E × E))) :=
  (Game.sumcheck 3 (combRound R.vars (fusedTables w ((R.rows α).batchWeight (List.ofFn τ1))
    (virtWeight support r γ ζ)) (fusedComb E)) R.vars []
    ((R.rows α).batchTarget (List.ofFn τ1) + γ * sClaim)).bind fun
    | none => .pure none
    | some (r2, final) => .recv E fun v => .recv E fun σ =>
        if final = v * (scan.part α (List.ofFn τ1) r2 + scan.scale α (List.ofFn τ1) r2 * σ) +
            mle r2 (virtWeight support r γ ζ) * (v * (v + 1)) then
          (setupCheck ν flat (scan.weight α (List.ofFn τ1) r2) σ).bind fun
            | none => .pure none
            | some claim => .pure (some ((r2, v), claim))
        else .pure none

variable [Degree2 E]

/-- The checks of an offloaded fold become `offloadFused` after the draws, the range proof,
`ζ_bin` and `γ` of the path of the code, when the range proof of the code passes. -/
theorem offloadCheck_reaches (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (w : Table) (ν : ℕ) (flat : Table)
    (scan : SetupScan R ν flat) (W : FoldWords) (leaf : List (List Ext × Ext))
    (vars : W.tau0.length = R.vars) (arities : W.stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ W.stages, S.rounds.length = R.vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (count : leaf.length = R.vars) (lengths : ∀ x ∈ leaf, x.1.length = rangeLeaf b)
    (ranged : (rangeRun b W.stages leaf W.image (W.point R.low)).isSome = true) :
    ∃ out, rangeRun b W.stages leaf W.image (W.point R.low) = some out ∧
      Reaches (offloadCheck R b support bin w ν flat scan)
        (Move.draw (W.alpha.into : E) ::
          Move.draw (listFn R.vars (W.tau0.map Ext.into) : Fin R.vars → E) ::
            Move.draw (listFn R.batch (W.tau1.map Ext.into) : Fin R.batch → E) ::
              (treePath (Ext.into (E := E))
                  (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf b) leaf W.image)
                  W.stages 1 (fun _ => Ext.one) (W.point R.low) Ext.zero ++
                (binPath bin (W.binary.into : E) ++ [Move.draw (W.batch.into : E)])))
        (offloadFused R support w ν flat scan W.alpha.into (listFn R.batch (W.tau1.map Ext.into))
          (out.1.map Ext.into) out.2.into (if bin then W.binary.into else 0) W.batch.into) := by
  have long : (W.point R.low).length = R.vars := by
    rw [FoldWords.point, List.length_rotate, vars]
  have range := rangeRun_runs (degree2_extHom (E := E)) (fun a b => same_degree2 (E := E) a b) b
    R.vars support w W.stages leaf W.image (W.point R.low) arities long shaped count lengths
  obtain ⟨out, found⟩ := Option.isSome_iff_exists.mp ranged
  rw [found] at range
  refine ⟨out, found, ?_⟩
  cases bin with
  | false =>
      unfold offloadCheck
      refine reaches_draw_iff.mpr (reaches_draw_iff.mpr (reaches_draw_iff.mpr ?_))
      rw [rangePoint_listFn R.low Ext.into vars]
      refine Reaches.append (reaches_bind range) ?_
      exact reaches_draw_iff.mpr ((reaches_nil _ _).mpr rfl)
  | true =>
      unfold offloadCheck
      refine reaches_draw_iff.mpr (reaches_draw_iff.mpr (reaches_draw_iff.mpr ?_))
      rw [rangePoint_listFn R.low Ext.into vars]
      rw [show binPath true (W.binary.into : E) ++ [Move.draw (W.batch.into : E)] =
        [Move.draw (W.binary.into : E), Move.draw (W.batch.into : E)] from rfl]
      refine Reaches.append (reaches_bind range) ?_
      exact reaches_draw_iff.mpr (reaches_draw_iff.mpr ((reaches_nil _ _).mpr rfl))

omit [Fintype E] [DecidableEq E] in
/-- When the range proof of the code passes, the path of the offloaded fold of the code is the
path of its fold and a rest. -/
theorem offloadPath_fold (vars batch low b : ℕ) (bin : Bool) (W : FoldWords)
    (leaf : List (List Ext × Ext)) (claim : Ext) (finish : List Ext → FusedEnd) (σ : Ext)
    (setupRounds : List (List Ext × Ext)) (value : Ext)
    (ranged : (rangeRun b W.stages leaf W.image (W.point low)).isSome = true) :
    ∃ rest, offloadPath E vars batch low b bin W leaf claim finish σ setupRounds value =
      foldPath E vars batch low b bin W leaf claim finish ++ rest := by
  obtain ⟨out, found⟩ := Option.isSome_iff_exists.mp ranged
  cases fused : fusedRun claim W.rounds finish with
  | none =>
      refine ⟨[Move.recv (σ.into : E)], ?_⟩
      unfold offloadPath foldPath fusedPath
      rw [found, fused]
      simp only [List.cons_append, List.append_assoc, List.nil_append]
  | some c =>
      refine ⟨Move.recv (σ.into : E) :: stage3Path E σ setupRounds value, ?_⟩
      unfold offloadPath foldPath fusedPath
      rw [found, fused]
      simp only [List.cons_append, List.append_assoc, List.nil_append]

variable {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ} {β : Type}

/-- `guards_plainPath` with the claim of the code for a sum-check of `μ` rounds from the empty
point. -/
theorem guards_sumcheck (d : ℕ) (round : List E → E[X])
    {after : Option (List E × E) → Game (Option β)} (killed : after none = .pure none)
    (rounds : List (List Ext × Ext)) {μ : ℕ} (counted : rounds.length = μ) (claim : Ext)
    (rest : List Move) (k index : ℕ) (nonempty : rounds ≠ [])
    (lengths : ∀ x ∈ rounds, x.1.length = d + 1)
    (degreed : ∀ k' i n, plain k' i n → k ≤ k' → k' < k + μ → n = d + 1)
    (later : k + μ ≤ K → ∀ result, Guards E plain K (after result) rest (k + μ) 0) :
    Guards E plain K ((Game.sumcheck (d + 1) round μ [] (claim.into : E)).bind after)
      (plainPath (Ext.into (E := E)) d claim rounds ++ rest) k index := by
  subst counted
  exact guards_plainPath (degree2_extHom (E := E)) d round killed rounds [] claim rest k index
    nonempty lengths degreed later

/-- `offloadFused` from the claim of the code, on the rounds of the code, `v_W`, a value `σ` and the
path of Stage 3 from `σ`, has `Guards`: each plain round at the stages of the fused rounds has 4
coefficients, the stage of `v_W` has no plain round at the indices 0 and 1, each plain round at
the stages of Stage 3 has 3 coefficients, and the stage of the prefix evaluation has no plain
round at the index 0. After a failed end check of the fused sum-check the game ends. -/
theorem offloadFused_guards (R : Reduction E) (support : ℕ → Prop) [DecidablePred support]
    (w : Table) (ν : ℕ) (flat : Table) (scan : SetupScan R ν flat) (α : E)
    (τ1 : Fin R.batch → E) (r : List E) (sClaim ζ γ : E) (claim : Ext)
    (rounds : List (List Ext × Ext)) (counted : rounds.length = R.vars) (v : E) (σ : Ext)
    (setupRounds : List (List Ext × Ext)) (setupCount : setupRounds.length = ν) (value : Ext)
    (k : ℕ) (nonempty : rounds ≠ []) (lengths : ∀ x ∈ rounds, x.1.length = 3)
    (setupNonempty : setupRounds ≠ []) (setupLengths : ∀ x ∈ setupRounds, x.1.length = 2)
    (claimed : (claim.into : E) = (R.rows α).batchTarget (List.ofFn τ1) + γ * sClaim)
    (degreed : ∀ k' i n, plain k' i n → k ≤ k' → k' < k + R.vars → n = 3)
    (free : ∀ n, ¬ plain (k + R.vars) 0 n) (freeσ : ∀ n, ¬ plain (k + R.vars) 1 n)
    (setupDegreed : ∀ k' i n, plain k' i n → k + R.vars ≤ k' → k' < k + R.vars + ν → n = 2)
    (finalFree : ∀ n, ¬ plain (k + R.vars + ν) 0 n) :
    Guards E plain K (offloadFused R support w ν flat scan α τ1 r sClaim ζ γ)
      (plainPath (Ext.into (E := E)) 2 claim rounds ++
        Move.recv v :: Move.recv (σ.into : E) :: stage3Path E σ setupRounds value) k 0 := by
  unfold offloadFused
  rw [← claimed]
  refine guards_sumcheck 2 _ ?_ rounds counted claim _ k 0 nonempty lengths degreed
    fun _ result => ?_
  · rfl
  rcases result with _ | ⟨r2, final⟩
  · exact guards_pure none _ _ _
  · refine ⟨fun n marked => absurd marked (free n), fun next reach => ?_⟩
    obtain ⟨same, reach⟩ := reach
    have equal := (reaches_nil _ _).mp reach
    subst equal
    refine ⟨fun n marked => absurd marked (freeσ n), fun next reach => ?_⟩
    obtain ⟨same', reach'⟩ := reach
    have equal' := (reaches_nil _ _).mp reach'
    subst equal'
    rw [cast_eq, cast_eq]
    beta_reduce
    split
    · unfold setupCheck stage3Path
      rw [game_bind_assoc]
      refine guards_sumcheck 1 _ ?_ setupRounds setupCount σ _ (k + R.vars) _ setupNonempty
        setupLengths setupDegreed fun _ result => ?_
      · rfl
      rcases result with _ | ⟨ρ, final'⟩
      · exact guards_pure none _ _ _
      · exact ⟨fun n marked => absurd marked (finalFree n), fun _ _ => trivial⟩
    · exact guards_pure none _ _ _

/-- The checks of an offloaded fold have `Guards` on the path of the fold of the code, a value `σ`
and the path of Stage 3 from `σ`, when the range proof of the code passes, the checks run on the
path of the fold of the code and a rest, the fused sum-check and Stage 3 have at least one round,
the stages of the part before the fused sum-check have no plain round, each plain round at the
stages of the fused sum-check has 4 coefficients, the stage of `v_W` has no plain round at the
indices 0 and 1, each plain round at the stages of Stage 3 has 3 coefficients, and the stage of the
prefix evaluation has no plain round at the index 0. The first round of the run gives the claim
of the fused sum-check: the claim of the code. -/
theorem offloadCheck_guards (R : Reduction E) (b : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (w : Table) (ν : ℕ) (flat : Table)
    (scan : SetupScan R ν flat) {vars batch low : ℕ} (varsEq : R.vars = vars)
    (batchEq : R.batch = batch) (lowEq : R.low = low) (W : FoldWords)
    (leaf : List (List Ext × Ext)) (claim : Ext) (finish : List Ext → FusedEnd)
    (length : W.tau0.length = vars) (arities : W.stages.map (·.arity) = rangeArities b)
    (shaped : ∀ S ∈ W.stages, S.rounds.length = vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity)
    (count : leaf.length = vars) (lengths : ∀ x ∈ leaf, x.1.length = rangeLeaf b)
    (ranged : (rangeRun b W.stages leaf W.image (W.point low)).isSome = true)
    (fusedCount : W.rounds.length = vars) (fusedLengths : ∀ x ∈ W.rounds, x.1.length = 3)
    (positive : 0 < vars) {rest : List Move} {result : Option ((List E × E) × (List E × E))}
    (runs : (offloadCheck R b support bin w ν flat scan).Runs
      (foldPath E vars batch low b bin W leaf claim finish ++ rest) result)
    (σ : Ext) (setupRounds : List (List Ext × Ext)) (value : Ext)
    (setupCount : setupRounds.length = ν) (setupPositive : 0 < ν)
    (setupLengths : ∀ x ∈ setupRounds, x.1.length = 2) {k index D : ℕ}
    (drawn : Extract.countDraws (foldPath E vars batch low b bin W leaf claim finish) = D)
    (prefixFree : ∀ k' i n, plain k' i n → k ≤ k' → k' + vars < k + D → False)
    (degreed : ∀ k' i n, plain k' i n → k + D ≤ k' + vars → k' < k + D → n = 3)
    (free : ∀ n, ¬ plain (k + D) 0 n) (freeσ : ∀ n, ¬ plain (k + D) 1 n)
    (setupDegreed : ∀ k' i n, plain k' i n → k + D ≤ k' → k' < k + D + ν → n = 2)
    (finalFree : ∀ n, ¬ plain (k + D + ν) 0 n) :
    Guards E plain K (offloadCheck R b support bin w ν flat scan)
      (foldPath E vars batch low b bin W leaf claim finish ++
        Move.recv (σ.into : E) :: stage3Path E σ setupRounds value) k index := by
  subst varsEq batchEq lowEq
  obtain ⟨out, found, reach⟩ := offloadCheck_reaches R b support bin w ν flat scan W leaf length
    arities shaped count lengths ranged
  have nonempty : W.rounds ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at fusedCount
    omega
  have setupNonempty : setupRounds ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at setupCount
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
  rw [drawsFold] at drawn
  subst drawn
  rw [split] at runs
  rw [split, List.append_assoc, List.cons_append]
  have runsAfter := Reaches.runs (more := plainPath (Ext.into (E := E)) 2 claim W.rounds ++
    Move.recv ((finish (W.rounds.map (·.2))).value.into : E) :: rest) reach
    (by
      simp only [List.append_assoc, List.cons_append] at runs ⊢
      exact runs)
  unfold offloadFused at runsAfter
  have claimed := plainPath_runs_claim claim W.rounds fusedCount nonempty fusedLengths runsAfter
    ⟨none, rfl⟩
  refine Guards.append Q (guards_of_sends Q _ k index (sends_of_le Q k index le_rfl
    fun k' i _ low high n marked => prefixFree k' i n marked low (by omega)))
    fun _ node reachQ => ?_
  intro _ next reachγ
  have reached := Reaches.unique (Reaches.append reachQ reachγ) reach
  subst reached
  rw [List.append_assoc, List.singleton_append]
  exact offloadFused_guards R support w ν flat scan _ _ _ _ _ _ claim W.rounds fusedCount _ σ
    setupRounds setupCount value (k + Extract.countDraws Q + 1) nonempty fusedLengths
    setupNonempty setupLengths claimed
    (fun k' i n marked low high => degreed k' i n marked (by omega) (by omega))
    (fun n => by
      rw [show k + Extract.countDraws Q + 1 + R.vars =
        k + (Extract.countDraws Q + 1 + R.vars) by omega]
      exact free n)
    (fun n => by
      rw [show k + Extract.countDraws Q + 1 + R.vars =
        k + (Extract.countDraws Q + 1 + R.vars) by omega]
      exact freeσ n)
    (fun k' i n marked low high => setupDegreed k' i n marked (by omega) (by omega))
    (fun n => by
      rw [show k + Extract.countDraws Q + 1 + R.vars + ν =
        k + (Extract.countDraws Q + 1 + R.vars) + ν by omega]
      exact finalFree n)

end Offload

end NightstreamFPrime.Spec.Compression.Akita.Replay
