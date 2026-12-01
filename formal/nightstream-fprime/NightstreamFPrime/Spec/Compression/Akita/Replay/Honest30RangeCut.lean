import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestRejectTree
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Range0

/-! The path of the range proof of a level of a row of `key30.aks` up to a failed check of the code
(Akita revision `d50f700`, `verify_fold` of `fold/mod.rs` and `stages/stage1.rs`; ePrint
2026/1983, revision of 2026-11-23, Figure 6, Section 6.3 and Section 7.3).

- `rangeCut30` (coefficient route) and `normCut30` (Euclidean route): the draws `α`, `τ_0`, `τ_1`
  and the range tree of the code from the recorded values of a state. On the last state of the
  level they are prefixes of `pathAt30` (`rangeCut30_prefix`, `normCut30_prefix`).
- `rangeCut30_stage`, `rangeCut30_leaf`, `normCut30_stage0`, `normCut30_stage1`, `normCut30_norm`:
  the cut when the first product stage fails, when it holds, and so on, with the counts of its
  draws and the messages after its last draw.
- `rangeCut30_stage_runs`, `rangeCut30_runs`, `normCut30_stage0_runs`, `normCut30_stage1_runs`,
  `normCut30_runs`: then `foldCheck` and `foldCheckSq` of each reduction with the numbers of the
  level end in `none` on the cut. A stage that fails reads no later stage, so `dummyRounds` take
  the place of the rounds that the code did not read.
- `productsIn_one`, `productsIn_two`: the product stages of the code on a state, from the values of
  the last state. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- `τ_0` of the level `ℓ` turned by its `low`: the point of its range proof. -/
def cutPoint30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) : List Ext :=
  pointIn s (.turned ⟨ℓ, "tau0", none⟩ (fold30 r ℓ).low)

/-- The product stages of the range proof of the level `ℓ` from the recorded values of `s`. -/
def cutStages30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) : List Product :=
  ((productStages (fold30 r ℓ).logBasis).map (·.1)).zipIdx.map (productFrom s ℓ (fold30 r ℓ).vars)

/-- The product stages of the code with one arity, from the values of a later state. -/
theorem productsIn_one {s t : Replayer} {level n a : ℕ}
    (rounds : roundsIn s ⟨level, s!"range.{0}", none⟩ = roundsFrom t ⟨level, s!"range.{0}", none⟩ n)
    (children : recordedIn s ⟨level, s!"range.{0}.children", none⟩ =
      recordedIn t ⟨level, s!"range.{0}.children", none⟩)
    (batch : recordedIn s ⟨level, s!"range.{0}.batch", none⟩ =
      recordedIn t ⟨level, s!"range.{0}.batch", none⟩) :
    productsIn s level [a] = [productFrom t level n (a, 0)] := by
  show [Product.mk a (roundsIn s ⟨level, s!"range.{0}", none⟩)
    (recordedIn s ⟨level, s!"range.{0}.children", none⟩).toList
    (firstIn s ⟨level, s!"range.{0}.batch", none⟩)] = _
  rw [rounds, children]
  unfold firstIn
  rw [batch]
  rfl

/-- The product stages of the code with two arities, from the values of a later state. -/
theorem productsIn_two {s t : Replayer} {level n a a' : ℕ}
    (rounds : roundsIn s ⟨level, s!"range.{0}", none⟩ = roundsFrom t ⟨level, s!"range.{0}", none⟩ n)
    (children : recordedIn s ⟨level, s!"range.{0}.children", none⟩ =
      recordedIn t ⟨level, s!"range.{0}.children", none⟩)
    (batch : recordedIn s ⟨level, s!"range.{0}.batch", none⟩ =
      recordedIn t ⟨level, s!"range.{0}.batch", none⟩)
    (rounds' : roundsIn s ⟨level, s!"range.{1}", none⟩ =
      roundsFrom t ⟨level, s!"range.{1}", none⟩ n)
    (children' : recordedIn s ⟨level, s!"range.{1}.children", none⟩ =
      recordedIn t ⟨level, s!"range.{1}.children", none⟩)
    (batch' : recordedIn s ⟨level, s!"range.{1}.batch", none⟩ =
      recordedIn t ⟨level, s!"range.{1}.batch", none⟩) :
    productsIn s level [a, a'] = [productFrom t level n (a, 0), productFrom t level n (a', 1)] := by
  show [Product.mk a (roundsIn s ⟨level, s!"range.{0}", none⟩)
      (recordedIn s ⟨level, s!"range.{0}.children", none⟩).toList
      (firstIn s ⟨level, s!"range.{0}.batch", none⟩),
    Product.mk a' (roundsIn s ⟨level, s!"range.{1}", none⟩)
      (recordedIn s ⟨level, s!"range.{1}.children", none⟩).toList
      (firstIn s ⟨level, s!"range.{1}.batch", none⟩)] = _
  rw [rounds, children, rounds', children']
  unfold firstIn
  rw [batch, batch']
  rfl

section Cuts

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- The draws `α`, `τ_0`, `τ_1` of the level `ℓ` from the recorded values of `s`, then `rest`. -/
noncomputable def cutDraws30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) (rest : List Move) :
    List Move :=
  Move.draw ((firstIn s ⟨ℓ, "alpha", none⟩).into : E) ::
    Move.draw (listFn (fold30 r ℓ).vars ((recordedIn s ⟨ℓ, "tau0", none⟩).toList.map Ext.into) :
      Fin (fold30 r ℓ).vars → E) ::
    Move.draw (listFn (fold30 r ℓ).batch ((recordedIn s ⟨ℓ, "tau1", none⟩).toList.map Ext.into) :
      Fin (fold30 r ℓ).batch → E) :: rest

/-- The path of the code of the level `ℓ` on the coefficient route up to the end of its range
proof: the draws `α`, `τ_0`, `τ_1` and the range tree with the leaf stage. -/
noncomputable def rangeCut30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) : List Move :=
  cutDraws30 E s r ℓ (treePath (Ext.into (E := E)) (fun _ _ _ _ => leafPath (Ext.into (E := E))
      (rangeLeaf (2 ^ (fold30 r ℓ).logBasis))
      (roundsFrom s ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars)
      (firstIn s ⟨ℓ, "range.image", none⟩))
    (cutStages30 s r ℓ) 1 (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero)

/-- The path of the code of the level `ℓ` on the Euclidean route up to the end of its range
proof: the draws `α`, `τ_0`, `τ_1` and the range tree with the norm stage. -/
noncomputable def normCut30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) : List Move :=
  cutDraws30 E s r ℓ (treePath (Ext.into (E := E)) (fun _ _ _ claim => normPath (Ext.into (E := E))
      (rangeLeaf (2 ^ (fold30 r ℓ).logBasis)) (fold30 r ℓ).limit
      ((s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0)
      (firstIn s ⟨ℓ, "norm.merge", none⟩)
      (roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars)
      (firstIn s ⟨ℓ, "norm.virtual_evaluations", none⟩) (firstIn s ⟨ℓ, "range.image", none⟩)
      claim)
    (cutStages30 s r ℓ) 1 (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero)

theorem cutDraws30_append (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) (rest tail : List Move) :
    cutDraws30 E s r ℓ rest ++ tail = cutDraws30 E s r ℓ (rest ++ tail) := rfl

theorem countDraws_cutDraws30 (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) (rest : List Move) :
    Extract.countDraws (cutDraws30 E s r ℓ rest) = Extract.countDraws rest + 3 := rfl

/-- On the coefficient route, the cut of the range proof is a prefix of `pathAt30`. -/
theorem rangeCut30_prefix (pub : Public) (s : Replayer) (r : Key30.Row) (ℓ : Fin 7)
    (plain : (fold30 r ℓ).euclidean = false) :
    ∃ tail, rangeCut30 E s r ℓ ++ tail = pathAt30 E pub s r ℓ := by
  obtain ⟨tail, equal⟩ := treePath_prefix (Ext.into (E := E))
    (last' := fun _ => leafPath (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r ℓ).logBasis))
        (roundsFrom s ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars)
        (firstIn s ⟨ℓ, "range.image", none⟩) ++
      closingAt E pub s ℓ (fold30 r ℓ) (fold30 r ℓ).compressed (fold30 r ℓ).vars
        ((after30 r ℓ).path E s ℓ))
    (fun _ _ _ _ => ⟨_, rfl⟩) (cutStages30 s r ℓ) 1 (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero
  refine ⟨tail, ?_⟩
  have path : pathAt30 E pub s r ℓ = cutDraws30 E s r ℓ (treeFull (Ext.into (E := E))
      (fun _ => leafPath (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r ℓ).logBasis))
        (roundsFrom s ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars)
        (firstIn s ⟨ℓ, "range.image", none⟩) ++
      closingAt E pub s ℓ (fold30 r ℓ) (fold30 r ℓ).compressed (fold30 r ℓ).vars
        ((after30 r ℓ).path E s ℓ)) (cutStages30 s r ℓ) 1 Ext.zero) := by
    unfold pathAt30 pathAt
    rw [plain]
    rfl
  rw [path, rangeCut30, cutDraws30_append, equal]

/-- On the Euclidean route, the cut of the range proof is a prefix of `pathAt30`. -/
theorem normCut30_prefix (pub : Public) (s : Replayer) (r : Key30.Row) (ℓ : Fin 7)
    (euclidean : (fold30 r ℓ).euclidean = true)
    (leaf : leafDegree (fold30 r ℓ).logBasis = rangeLeaf (2 ^ (fold30 r ℓ).logBasis)) :
    ∃ tail, normCut30 E s r ℓ ++ tail = pathAt30 E pub s r ℓ := by
  have ends : ∀ (nodes : ℕ) (weights : ℕ → Ext) (point : List Ext) (claim : Ext), ∃ tail,
      normPath (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r ℓ).logBasis)) (fold30 r ℓ).limit
        ((s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0)
        (firstIn s ⟨ℓ, "norm.merge", none⟩)
        (roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars)
        (firstIn s ⟨ℓ, "norm.virtual_evaluations", none⟩) (firstIn s ⟨ℓ, "range.image", none⟩)
        claim ++ tail =
      normFull (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r ℓ).logBasis))
        ((s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0)
        (firstIn s ⟨ℓ, "norm.merge", none⟩)
        (roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars)
        (firstIn s ⟨ℓ, "norm.virtual_evaluations", none⟩) (firstIn s ⟨ℓ, "range.image", none⟩)
        (Move.draw ((firstIn s ⟨ℓ, "norm.virtual_batch", none⟩).into : E) ::
          closingAt E pub s ℓ (fold30 r ℓ) (fold30 r ℓ).compressed (fold30 r ℓ).vars
            ((after30 r ℓ).path E s ℓ)) claim := by
    intro _ _ _ claim
    unfold normPath normFull
    by_cases fits : (s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0 ≤ (fold30 r ℓ).limit
    · refine ⟨Move.draw ((firstIn s ⟨ℓ, "norm.virtual_batch", none⟩).into : E) ::
        closingAt E pub s ℓ (fold30 r ℓ) (fold30 r ℓ).compressed (fold30 r ℓ).vars
          ((after30 r ℓ).path E s ℓ), ?_⟩
      rw [ite_eq_left fits, List.cons_append, List.cons_append, List.append_assoc,
        List.singleton_append]
    · exact ⟨_, by rw [ite_eq_right fits]; rfl⟩
  obtain ⟨tail, equal⟩ := treePath_prefix (Ext.into (E := E)) ends (cutStages30 s r ℓ) 1
    (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero
  refine ⟨tail, ?_⟩
  have path : pathAt30 E pub s r ℓ = cutDraws30 E s r ℓ (treeFull (Ext.into (E := E))
      (fun claim => normFull (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r ℓ).logBasis))
        ((s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0)
        (firstIn s ⟨ℓ, "norm.merge", none⟩)
        (roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars)
        (firstIn s ⟨ℓ, "norm.virtual_evaluations", none⟩) (firstIn s ⟨ℓ, "range.image", none⟩)
        (Move.draw ((firstIn s ⟨ℓ, "norm.virtual_batch", none⟩).into : E) ::
          closingAt E pub s ℓ (fold30 r ℓ) (fold30 r ℓ).compressed (fold30 r ℓ).vars
            ((after30 r ℓ).path E s ℓ)) claim) (cutStages30 s r ℓ) 1 Ext.zero) := by
    unfold pathAt30 pathAt
    rw [euclidean]
    unfold lastAt
    rw [leaf]
    rfl
  rw [path, normCut30, cutDraws30_append, equal]

end Cuts

section Facts

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {s : Replayer} {r : Key30.Row}
  {ℓ : Fin 7}

/-- A cut that ends with the rounds of a product stage and the claims of its children: its draws
and the messages after its last draw. -/
theorem cutA_facts {M : Type} (m : M) {D : ℕ} {rounds : List (List Ext × Ext)}
    (count : rounds.length = (fold30 r ℓ).vars) :
    Extract.countDraws (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        [Move.recv m])) = (fold30 r ℓ).vars + 2 + 1 ∧
      Extract.segments (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        [Move.recv m])) ((fold30 r ℓ).vars + 2 + 1) = [Move.recv m] := by
  refine ⟨?_, ?_⟩
  · rw [countDraws_cutDraws30, Extract.countDraws_append, eqCodePath_draws, count]
    rfl
  · have cut := segments_stageCut (Ext.into (E := E)) ((firstIn s ⟨ℓ, "alpha", none⟩).into : E)
      (listFn (fold30 r ℓ).vars ((recordedIn s ⟨ℓ, "tau0", none⟩).toList.map Ext.into) :
        Fin (fold30 r ℓ).vars → E)
      (listFn (fold30 r ℓ).batch ((recordedIn s ⟨ℓ, "tau1", none⟩).toList.map Ext.into) :
        Fin (fold30 r ℓ).batch → E) D rounds m
    rw [count] at cut
    exact cut

/-- A cut that ends with a product stage that holds, the rounds of the next sum-check and one
message: its draws and the messages after its last draw. -/
theorem cutB_facts {G M M' : Type} (children : M) (γ : G) (m : M') {D D' : ℕ}
    {rounds rounds' : List (List Ext × Ext)} (count : rounds.length = (fold30 r ℓ).vars)
    (count' : rounds'.length = (fold30 r ℓ).vars) :
    Extract.countDraws (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
          [Move.recv m]))) = (fold30 r ℓ).vars + (fold30 r ℓ).vars + 3 + 1 ∧
      Extract.segments (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
          [Move.recv m]))) ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3 + 1) = [Move.recv m] := by
  refine ⟨?_, ?_⟩
  · rw [countDraws_cutDraws30, Extract.countDraws_append, eqCodePath_draws]
    show rounds.length + (Extract.countDraws (eqCodePath (Ext.into (E := E)) D' rounds' ++
      [Move.recv m]) + 1) + 3 = _
    rw [Extract.countDraws_append, eqCodePath_draws, count, count']
    rfl
  · have cut := segments_secondCut (Ext.into (E := E)) ((firstIn s ⟨ℓ, "alpha", none⟩).into : E)
      (listFn (fold30 r ℓ).vars ((recordedIn s ⟨ℓ, "tau0", none⟩).toList.map Ext.into) :
        Fin (fold30 r ℓ).vars → E)
      (listFn (fold30 r ℓ).batch ((recordedIn s ⟨ℓ, "tau1", none⟩).toList.map Ext.into) :
        Fin (fold30 r ℓ).batch → E) D D' rounds rounds' children γ [Move.recv m]
    rw [count, count'] at cut
    exact cut

/-- A cut that ends with two product stages that hold and one message: its draws and the
messages after its last draw. -/
theorem cutE_facts {G G' M M' M'' : Type} (children : M) (γ : G) (children' : M') (γ' : G')
    (m : M'') {D D' : ℕ} {rounds rounds' : List (List Ext × Ext)}
    (count : rounds.length = (fold30 r ℓ).vars) (count' : rounds'.length = (fold30 r ℓ).vars) :
    Extract.countDraws (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
          Move.recv children' :: Move.draw γ' :: [Move.recv m]))) =
        (fold30 r ℓ).vars + (fold30 r ℓ).vars + 4 + 1 ∧
      Extract.segments (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
          Move.recv children' :: Move.draw γ' :: [Move.recv m])))
        ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 4 + 1) = [Move.recv m] := by
  refine ⟨?_, ?_⟩
  · rw [countDraws_cutDraws30, Extract.countDraws_append, eqCodePath_draws]
    show rounds.length + (Extract.countDraws (eqCodePath (Ext.into (E := E)) D' rounds' ++
      Move.recv children' :: Move.draw γ' :: [Move.recv m]) + 1) + 3 = _
    rw [Extract.countDraws_append, eqCodePath_draws, count, count']
    rfl
  · unfold Extract.segments cutDraws30
    rw [show (fold30 r ℓ).vars + (fold30 r ℓ).vars + 4 + 1 =
      rounds.length + (rounds'.length + 1 + 1) + 3 by omega]
    show Extract.leading (Extract.afterDraws (eqCodePath (Ext.into (E := E)) D rounds ++
      Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
        Move.recv children' :: Move.draw γ' :: [Move.recv m]))
      (rounds.length + (rounds'.length + 1 + 1))) = _
    rw [afterDraws_eqCodePath_add]
    show Extract.leading (Extract.afterDraws (eqCodePath (Ext.into (E := E)) D' rounds' ++
      Move.recv children' :: Move.draw γ' :: [Move.recv m]) (rounds'.length + 1)) = _
    rw [afterDraws_eqCodePath_add]
    rfl

/-- A cut that ends with two product stages that hold, the claim `E_resp`, the challenge `ζ`, the
rounds of a plain sum-check and one message: its draws and the messages after its last draw. -/
theorem cutN_facts {G G' M M' M'' N Z : Type} (children : M) (γ : G) (children' : M') (γ' : G')
    (energy : N) (ζ : Z) (m : M'') {D D' d : ℕ} {rounds rounds' plain : List (List Ext × Ext)}
    (claim : Ext) (count : rounds.length = (fold30 r ℓ).vars)
    (count' : rounds'.length = (fold30 r ℓ).vars) (countN : plain.length = (fold30 r ℓ).vars) :
    Extract.countDraws (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
          Move.recv children' :: Move.draw γ' :: Move.recv energy :: Move.draw ζ ::
            (plainPath (Ext.into (E := E)) d claim plain ++ [Move.recv m])))) =
        (fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5 + 1 ∧
      Extract.segments (cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) D rounds ++
        Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
          Move.recv children' :: Move.draw γ' :: Move.recv energy :: Move.draw ζ ::
            (plainPath (Ext.into (E := E)) d claim plain ++ [Move.recv m]))))
        ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5 + 1) = [Move.recv m] := by
  refine ⟨?_, ?_⟩
  · rw [countDraws_cutDraws30, Extract.countDraws_append, eqCodePath_draws]
    show rounds.length + (Extract.countDraws (eqCodePath (Ext.into (E := E)) D' rounds' ++
      Move.recv children' :: Move.draw γ' :: Move.recv energy :: Move.draw ζ ::
        (plainPath (Ext.into (E := E)) d claim plain ++ [Move.recv m])) + 1) + 3 = _
    rw [Extract.countDraws_append, eqCodePath_draws]
    show rounds.length + (rounds'.length + (Extract.countDraws
      (plainPath (Ext.into (E := E)) d claim plain ++ [Move.recv m]) + 1 + 1) + 1) + 3 = _
    rw [Extract.countDraws_append, plainPath_draws, count, count', countN]
    have last : Extract.countDraws [Move.recv m] = 0 := rfl
    omega
  · unfold Extract.segments cutDraws30
    rw [show (fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5 + 1 =
      rounds.length + (rounds'.length + (plain.length + 1 + 1) + 1) + 3 by omega]
    show Extract.leading (Extract.afterDraws (eqCodePath (Ext.into (E := E)) D rounds ++
      Move.recv children :: Move.draw γ :: (eqCodePath (Ext.into (E := E)) D' rounds' ++
        Move.recv children' :: Move.draw γ' :: Move.recv energy :: Move.draw ζ ::
          (plainPath (Ext.into (E := E)) d claim plain ++ [Move.recv m])))
      (rounds.length + (rounds'.length + (plain.length + 1 + 1) + 1))) = _
    rw [afterDraws_eqCodePath_add]
    show Extract.leading (Extract.afterDraws (eqCodePath (Ext.into (E := E)) D' rounds' ++
      Move.recv children' :: Move.draw γ' :: Move.recv energy :: Move.draw ζ ::
        (plainPath (Ext.into (E := E)) d claim plain ++ [Move.recv m]))
      (rounds'.length + (plain.length + 1 + 1))) = _
    rw [afterDraws_eqCodePath_add]
    show Extract.leading (Extract.afterDraws
      (plainPath (Ext.into (E := E)) d claim plain ++ [Move.recv m]) (plain.length + 0)) = _
    rw [afterDraws_plainPath_add]
    rfl

end Facts

section Shapes

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {s : Replayer} {r : Key30.Row}
  {ℓ : Fin 7} {a a' : ℕ}

theorem cutPoint30_eq (s : Replayer) (r : Key30.Row) (ℓ : Fin 7) :
    cutPoint30 s r ℓ = (recordedIn s ⟨ℓ, "tau0", none⟩).toList.rotate
      ((recordedIn s ⟨ℓ, "tau0", none⟩).toList.length - (fold30 r ℓ).low) := by
  unfold cutPoint30 pointIn
  rw [Array.length_toList]

theorem cutStages30_one (stages1 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a]) :
    cutStages30 s r ℓ = [productFrom s ℓ (fold30 r ℓ).vars (a, 0)] := by
  unfold cutStages30
  rw [stages1]
  rfl

theorem cutStages30_two (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a, a']) :
    cutStages30 s r ℓ =
      [productFrom s ℓ (fold30 r ℓ).vars (a, 0), productFrom s ℓ (fold30 r ℓ).vars (a', 1)] := by
  unfold cutStages30
  rw [stages2]
  rfl

/-- When the first product stage fails, the cut on the coefficient route ends with the claims of
its children. -/
theorem rangeCut30_stage (stages1 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a])
    (fails : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1 (fun _ => Ext.one)
      (cutPoint30 s r ℓ) Ext.zero = none) :
    rangeCut30 E s r ℓ = cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) a
      (roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars) ++
      [Move.recv (listFn (1 * a) ((recordedIn s ⟨ℓ, s!"range.{0}.children", none⟩).toList.map
        (Ext.into (E := E))))]) := by
  unfold rangeCut30
  rw [cutStages30_one stages1, treePath_cons, fails]
  rfl

/-- When the first product stage holds, the cut on the coefficient route ends with the leaf
stage: its rounds and the value `s_claim`. -/
theorem rangeCut30_leaf (stages1 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a])
    {ended : Ended} (passes : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1
      (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero = some ended) :
    rangeCut30 E s r ℓ = cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) a
      (roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars) ++
      Move.recv (listFn (1 * a) ((recordedIn s ⟨ℓ, s!"range.{0}.children", none⟩).toList.map
        (Ext.into (E := E)))) ::
      Move.draw ((firstIn s ⟨ℓ, s!"range.{0}.batch", none⟩).into : E) ::
      (eqCodePath (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r ℓ).logBasis))
        (roundsFrom s ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars) ++
        [Move.recv ((firstIn s ⟨ℓ, "range.image", none⟩).into : E)])) := by
  unfold rangeCut30
  rw [cutStages30_one stages1, treePath_cons, passes]
  rfl

/-- When the first product stage fails, the cut on the Euclidean route ends with the claims of its
children. -/
theorem normCut30_stage0 (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a, a'])
    (fails : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1 (fun _ => Ext.one)
      (cutPoint30 s r ℓ) Ext.zero = none) :
    normCut30 E s r ℓ = cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) a
      (roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars) ++
      [Move.recv (listFn (1 * a) ((recordedIn s ⟨ℓ, s!"range.{0}.children", none⟩).toList.map
        (Ext.into (E := E))))]) := by
  unfold normCut30
  rw [cutStages30_two stages2, treePath_cons, fails]
  rfl

/-- When the first product stage holds and the second fails, the cut on the Euclidean route ends
with the claims of the children of the second stage. -/
theorem normCut30_stage1 (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a, a'])
    {ended : Ended} (passes : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1
      (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero = some ended)
    (fails : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a', 1))
      (1 * (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).arity)
      (powExt (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).gamma) ended.point
      (batched (1 * (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).arity)
        (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).children
        (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).gamma) = none) :
    normCut30 E s r ℓ = cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) a
      (roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars) ++
      Move.recv (listFn (1 * a) ((recordedIn s ⟨ℓ, s!"range.{0}.children", none⟩).toList.map
        (Ext.into (E := E)))) ::
      Move.draw ((firstIn s ⟨ℓ, s!"range.{0}.batch", none⟩).into : E) ::
      (eqCodePath (Ext.into (E := E)) a' (roundsFrom s ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars) ++
        [Move.recv (listFn (1 * a * a') ((recordedIn s ⟨ℓ, s!"range.{1}.children", none⟩).toList.map
          (Ext.into (E := E))))])) := by
  unfold normCut30
  simp only [cutStages30_two stages2, treePath_cons, passes, fails]
  rfl

/-- When both product stages hold, the cut on the Euclidean route ends with the norm stage. -/
theorem normCut30_norm (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a, a'])
    {ended ended' : Ended} (passes : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1
      (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero = some ended)
    (passes' : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a', 1))
      (1 * (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).arity)
      (powExt (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).gamma) ended.point
      (batched (1 * (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).arity)
        (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).children
        (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).gamma) = some ended') :
    normCut30 E s r ℓ = cutDraws30 E s r ℓ (eqCodePath (Ext.into (E := E)) a
      (roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars) ++
      Move.recv (listFn (1 * a) ((recordedIn s ⟨ℓ, s!"range.{0}.children", none⟩).toList.map
        (Ext.into (E := E)))) ::
      Move.draw ((firstIn s ⟨ℓ, s!"range.{0}.batch", none⟩).into : E) ::
      (eqCodePath (Ext.into (E := E)) a' (roundsFrom s ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars) ++
        Move.recv (listFn (1 * a * a') ((recordedIn s ⟨ℓ, s!"range.{1}.children", none⟩).toList.map
          (Ext.into (E := E)))) ::
        Move.draw ((firstIn s ⟨ℓ, s!"range.{1}.batch", none⟩).into : E) ::
        normPath (Ext.into (E := E)) (rangeLeaf (2 ^ (fold30 r ℓ).logBasis)) (fold30 r ℓ).limit
          ((s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0)
          (firstIn s ⟨ℓ, "norm.merge", none⟩)
          (roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars)
          (firstIn s ⟨ℓ, "norm.virtual_evaluations", none⟩) (firstIn s ⟨ℓ, "range.image", none⟩)
          (batched (1 * a * a') (recordedIn s ⟨ℓ, s!"range.{1}.children", none⟩).toList
            (firstIn s ⟨ℓ, s!"range.{1}.batch", none⟩)))) := by
  unfold normCut30
  simp only [cutStages30_two stages2, treePath_cons, passes, passes']
  rfl

end Shapes

section Runs

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {s : Replayer} {r : Key30.Row} {ℓ : Fin 7} {a a' b : ℕ}

/-- When the first product stage fails, `foldCheck` of each reduction with the numbers of the
level ends in `none` on the cut of the coefficient route. -/
theorem rangeCut30_stage_runs (stages1 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a])
    (arities : [a] = rangeArities b)
    (sized : (recordedIn s ⟨ℓ, "tau0", none⟩).size = (fold30 r ℓ).vars)
    (lengths : ∀ x ∈ roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars, x.1.length = a)
    (fails : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1 (fun _ => Ext.one)
      (cutPoint30 s r ℓ) Ext.zero = none)
    (R : Reduction E) (support : ℕ → Prop) [DecidablePred support] (bin : Bool) (w : Table)
    (varsEq : R.vars = (fold30 r ℓ).vars) (batchEq : R.batch = (fold30 r ℓ).batch)
    (lowEq : R.low = (fold30 r ℓ).low) :
    (foldCheck R b support bin w).Runs (rangeCut30 E s r ℓ) none := by
  have fails' := fails
  rw [cutPoint30_eq] at fails'
  have runs := foldCheck_range_none R b support bin w varsEq batchEq lowEq
    (firstIn s ⟨ℓ, "alpha", none⟩) (recordedIn s ⟨ℓ, "tau0", none⟩).toList
    (recordedIn s ⟨ℓ, "tau1", none⟩).toList [productFrom s ℓ (fold30 r ℓ).vars (a, 0)]
    (dummyRounds (fold30 r ℓ).vars (rangeLeaf b)) Ext.zero (by rw [Array.length_toList, sized])
    arities (fun S member => by
      rw [List.mem_singleton] at member
      subst member
      exact ⟨length_roundsFrom _ _ _, lengths⟩)
    (dummyRounds_length _ _) (dummyRounds_lengths _ _)
    (by simp only [rangeRun, treeRun_cons, fails'])
  rw [treePath_cons, fails'] at runs
  rw [rangeCut30_stage E stages1 fails]
  exact runs

/-- When the range proof of the code has no result, `foldCheck` of each reduction with the
numbers of the level ends in `none` on the cut of the coefficient route. -/
theorem rangeCut30_runs (stages1 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a])
    (based : 2 ^ (fold30 r ℓ).logBasis = b) (arities : [a] = rangeArities b)
    (sized : (recordedIn s ⟨ℓ, "tau0", none⟩).size = (fold30 r ℓ).vars)
    (lengths : ∀ x ∈ roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars, x.1.length = a)
    (lengthsL : ∀ x ∈ roundsFrom s ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars,
      x.1.length = rangeLeaf b)
    (ran : rangeRun b [productFrom s ℓ (fold30 r ℓ).vars (a, 0)]
      (roundsFrom s ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars)
      (firstIn s ⟨ℓ, "range.image", none⟩) (cutPoint30 s r ℓ) = none)
    (R : Reduction E) (support : ℕ → Prop) [DecidablePred support] (bin : Bool) (w : Table)
    (varsEq : R.vars = (fold30 r ℓ).vars) (batchEq : R.batch = (fold30 r ℓ).batch)
    (lowEq : R.low = (fold30 r ℓ).low) :
    (foldCheck R b support bin w).Runs (rangeCut30 E s r ℓ) none := by
  rw [cutPoint30_eq] at ran
  have runs := foldCheck_range_none R b support bin w varsEq batchEq lowEq
    (firstIn s ⟨ℓ, "alpha", none⟩) (recordedIn s ⟨ℓ, "tau0", none⟩).toList
    (recordedIn s ⟨ℓ, "tau1", none⟩).toList [productFrom s ℓ (fold30 r ℓ).vars (a, 0)]
    (roundsFrom s ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars) (firstIn s ⟨ℓ, "range.image", none⟩)
    (by rw [Array.length_toList, sized]) arities (fun S member => by
      rw [List.mem_singleton] at member
      subst member
      exact ⟨length_roundsFrom _ _ _, lengths⟩)
    (length_roundsFrom _ _ _) lengthsL ran
  unfold rangeCut30
  rw [cutStages30_one stages1, based, cutPoint30_eq]
  exact runs

/-- When the first product stage fails, `foldCheckSq` of each reduction with the numbers of the
level ends in `none` on the cut of the Euclidean route. -/
theorem normCut30_stage0_runs (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a, a'])
    (arities : [a, a'] = rangeArities b) (positive : 1 ≤ rangeLeaf b) {limit : ℕ}
    (small : limit < fieldModulus)
    (sized : (recordedIn s ⟨ℓ, "tau0", none⟩).size = (fold30 r ℓ).vars)
    (lengths : ∀ x ∈ roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars, x.1.length = a)
    (fails : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1 (fun _ => Ext.one)
      (cutPoint30 s r ℓ) Ext.zero = none)
    (R : Reduction E) (support : ℕ → Prop) [DecidablePred support] (bin : Bool)
    (kernel : ℕ → ℕ → Zq) (w : Table)
    (varsEq : R.vars = (fold30 r ℓ).vars) (batchEq : R.batch = (fold30 r ℓ).batch)
    (lowEq : R.low = (fold30 r ℓ).low) :
    (foldCheckSq R b support bin limit kernel w).Runs (normCut30 E s r ℓ) none := by
  have fails' := fails
  rw [cutPoint30_eq] at fails'
  have runs := foldCheckSq_norm_none R b support bin limit kernel w varsEq batchEq lowEq
    (firstIn s ⟨ℓ, "alpha", none⟩) (recordedIn s ⟨ℓ, "tau0", none⟩).toList
    (recordedIn s ⟨ℓ, "tau1", none⟩).toList
    [productFrom s ℓ (fold30 r ℓ).vars (a, 0), ⟨a', dummyRounds (fold30 r ℓ).vars a', [], Ext.zero⟩]
    0 Ext.zero (dummyRounds (fold30 r ℓ).vars (rangeLeaf b + 1)) Ext.zero Ext.zero
    (by rw [Array.length_toList, sized]) arities (fun S member => by
      rcases List.mem_cons.mp member with rfl | member
      · exact ⟨length_roundsFrom _ _ _, lengths⟩
      · rw [List.mem_singleton] at member
        subst member
        exact ⟨dummyRounds_length _ _, dummyRounds_lengths _ _⟩)
    positive (dummyRounds_length _ _) (dummyRounds_lengths _ _) small
    (by simp only [treeRun_cons, fails'])
  rw [treePath_cons, fails'] at runs
  rw [normCut30_stage0 E stages2 fails]
  exact runs

/-- When the first product stage holds and the second fails, `foldCheckSq` of each reduction with
the numbers of the level ends in `none` on the cut of the Euclidean route. -/
theorem normCut30_stage1_runs (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a, a'])
    (arities : [a, a'] = rangeArities b) (positive : 1 ≤ rangeLeaf b) {limit : ℕ}
    (small : limit < fieldModulus)
    (sized : (recordedIn s ⟨ℓ, "tau0", none⟩).size = (fold30 r ℓ).vars)
    (lengths : ∀ x ∈ roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars, x.1.length = a)
    (lengths' : ∀ x ∈ roundsFrom s ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars, x.1.length = a')
    {ended : Ended} (passes : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a, 0)) 1
      (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero = some ended)
    (fails : stageOut (productFrom s ℓ (fold30 r ℓ).vars (a', 1))
      (1 * (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).arity)
      (powExt (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).gamma) ended.point
      (batched (1 * (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).arity)
        (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).children
        (productFrom s ℓ (fold30 r ℓ).vars (a, 0)).gamma) = none)
    (R : Reduction E) (support : ℕ → Prop) [DecidablePred support] (bin : Bool)
    (kernel : ℕ → ℕ → Zq) (w : Table)
    (varsEq : R.vars = (fold30 r ℓ).vars) (batchEq : R.batch = (fold30 r ℓ).batch)
    (lowEq : R.low = (fold30 r ℓ).low) :
    (foldCheckSq R b support bin limit kernel w).Runs (normCut30 E s r ℓ) none := by
  have passes' := passes
  rw [cutPoint30_eq] at passes'
  have runs := foldCheckSq_norm_none R b support bin limit kernel w varsEq batchEq lowEq
    (firstIn s ⟨ℓ, "alpha", none⟩) (recordedIn s ⟨ℓ, "tau0", none⟩).toList
    (recordedIn s ⟨ℓ, "tau1", none⟩).toList
    [productFrom s ℓ (fold30 r ℓ).vars (a, 0), productFrom s ℓ (fold30 r ℓ).vars (a', 1)]
    0 Ext.zero (dummyRounds (fold30 r ℓ).vars (rangeLeaf b + 1)) Ext.zero Ext.zero
    (by rw [Array.length_toList, sized]) arities (fun S member => by
      rcases List.mem_cons.mp member with rfl | member
      · exact ⟨length_roundsFrom _ _ _, lengths⟩
      · rw [List.mem_singleton] at member
        subst member
        exact ⟨length_roundsFrom _ _ _, lengths'⟩)
    positive (dummyRounds_length _ _) (dummyRounds_lengths _ _) small
    (by simp only [treeRun_cons, passes', fails])
  simp only [treePath_cons, passes', fails] at runs
  rw [normCut30_stage1 E stages2 passes fails]
  exact runs

/-- When the range tree with the norm stage of the code has no result, `foldCheckSq` of each
reduction with the numbers of the level ends in `none` on the cut of the Euclidean route. -/
theorem normCut30_runs (stages2 : (productStages (fold30 r ℓ).logBasis).map (·.1) = [a, a'])
    (based : 2 ^ (fold30 r ℓ).logBasis = b) (arities : [a, a'] = rangeArities b)
    (positive : 1 ≤ rangeLeaf b) {limit : ℕ} (limitEq : (fold30 r ℓ).limit = limit)
    (small : limit < fieldModulus)
    (sized : (recordedIn s ⟨ℓ, "tau0", none⟩).size = (fold30 r ℓ).vars)
    (lengths : ∀ x ∈ roundsFrom s ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars, x.1.length = a)
    (lengths' : ∀ x ∈ roundsFrom s ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars, x.1.length = a')
    (lengthsN : ∀ x ∈ roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars,
      x.1.length = rangeLeaf b + 1)
    (ran : treeRun (normRun (rangeLeaf b) limit
      ((s.integers.get? ⟨ℓ, "norm.response_l2_sq", none⟩).getD 0)
      (firstIn s ⟨ℓ, "norm.merge", none⟩) (roundsFrom s ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars)
      (firstIn s ⟨ℓ, "norm.virtual_evaluations", none⟩) (firstIn s ⟨ℓ, "range.image", none⟩))
      [productFrom s ℓ (fold30 r ℓ).vars (a, 0), productFrom s ℓ (fold30 r ℓ).vars (a', 1)] 1
      (fun _ => Ext.one) (cutPoint30 s r ℓ) Ext.zero = none)
    (R : Reduction E) (support : ℕ → Prop) [DecidablePred support] (bin : Bool)
    (kernel : ℕ → ℕ → Zq) (w : Table)
    (varsEq : R.vars = (fold30 r ℓ).vars) (batchEq : R.batch = (fold30 r ℓ).batch)
    (lowEq : R.low = (fold30 r ℓ).low) :
    (foldCheckSq R b support bin limit kernel w).Runs (normCut30 E s r ℓ) none := by
  rw [cutPoint30_eq] at ran
  have runs := foldCheckSq_norm_none R b support bin limit kernel w varsEq batchEq lowEq
    (firstIn s ⟨ℓ, "alpha", none⟩) (recordedIn s ⟨ℓ, "tau0", none⟩).toList
    (recordedIn s ⟨ℓ, "tau1", none⟩).toList
    [productFrom s ℓ (fold30 r ℓ).vars (a, 0), productFrom s ℓ (fold30 r ℓ).vars (a', 1)]
    _ _ _ _ _ (by rw [Array.length_toList, sized]) arities (fun S member => by
      rcases List.mem_cons.mp member with rfl | member
      · exact ⟨length_roundsFrom _ _ _, lengths⟩
      · rw [List.mem_singleton] at member
        subst member
        exact ⟨length_roundsFrom _ _ _, lengths'⟩)
    positive (length_roundsFrom _ _ _) lengthsN small ran
  unfold normCut30
  rw [cutStages30_two stages2, based, limitEq, cutPoint30_eq]
  exact runs

end Runs

end NightstreamFPrime.Spec.Compression.Akita.Replay
