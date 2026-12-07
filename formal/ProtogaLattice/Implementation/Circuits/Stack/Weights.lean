import ProtogaLattice.Proofs.Circuits.Stack.Claims
import ProtogaLattice.Implementation.Folding.Stack.Computation.Acc

/-!
# The multipliers' twist and the output's weights, as formal circuits

Decision record: `paper/decisions/DR-027-stacked-claims.md`, section 5, unit A8a, with DR-018's
Phase 3e. `F'` on the lane cube computes its multipliers and the output's weights with them
(`Implementation.Circuits.Lane.Weights`).

* `negaTwRL`, `twRL`, `mulCoordCoeffL`: `negaTwRC`, `twRC` and `mulCoordCoeffC` on forms, with
  no row; `omegaL` and `eval_powTab_one`.
* `accWtFC`: `accWtC`, `μ_l = Σ_a K̃_{2l+a}(r'_lo) ẽ_a(r'_hi)`, at the weights `ω` and the point
  (`accWtFC_sound`, `accWtFC_assumptions`, `accWtFC_noPre`).
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ} [NeZero q] (r : ℕ)

/-! ## The accumulator and the multipliers' coefficients on forms -/

section Forms

variable {N : ℕ}

/-- `negaTwRC` on forms: `t_0 = c_0` and `t_i = −c_{N−i}` for `0 < i < N`, with no row. -/
def negaTwRL (c : Fin N → Lin q) : RLin q N :=
  fun i => if h : i.val = 0 then c i else -c ⟨N - i.val, by have := i.isLt; omega⟩

/-- `twRC` on forms: coordinate `a` of the multiplier `G_C`, with no row. -/
def twRL (C : Fin N → ELin q) (a : Fin 2) : RLin q N :=
  negaTwRL fun t => (C t).coord a

/-- `mulCoordCoeffC` on forms: `G_0` for `a = b`, `r G_1` for `(b, a) = (1, 0)` and `G_1` for
`(b, a) = (0, 1)`, with no row. -/
def mulCoordCoeffL (C : Fin N → ELin q) (b a : Fin 2) : RLin q N :=
  if a = b then twRL C 0
  else if a.val = 0 then fun i => Lin.smul (Fin.ofNat q r) (twRL C 1 i) else twRL C 1

theorem eval_negaTwRL [Fact q.Prime] [NeZero N] (c : Fin N → Lin q) (env : Env q) :
    (negaTwRL c).eval env = negaTwRC fun t => (c t).eval env := by
  unfold RLin.eval negaTwRL negaTwRC
  congr 1
  funext i
  by_cases h : i.val = 0
  · rw [dite_eq_left h, dite_eq_left h]
  · rw [dite_eq_right h, dite_eq_right h, Lin.eval_neg]

theorem negaTwRL_depends {c : Fin N → Lin q} {n : ℕ} (hc : ∀ t, (c t).DependsBelow n) :
    (negaTwRL c).DependsBelow n := fun i => by
  unfold negaTwRL
  split
  · exact hc i
  · exact (hc _).smul _

theorem eval_twRL [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] (C : Fin N → ELin q)
    (a : Fin 2) (env : Env q) :
    (twRL C a).eval env = twRC (fun t => ((C t).eval env : Fq2 q r)) a := by
  rw [twRL, eval_negaTwRL, twRC]
  congr 1
  funext t
  exact ELin.eval_coord r (C t) a env

theorem twRL_depends {C : Fin N → ELin q} {n : ℕ} (hC : ∀ t, (C t).DependsBelow n) (a : Fin 2) :
    (twRL C a).DependsBelow n :=
  negaTwRL_depends fun t => by
    unfold ELin.coord
    split
    · exact (hC t).1
    · exact (hC t).2

theorem eval_mulCoordCoeffL [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (C : Fin N → ELin q) (b a : Fin 2) (env : Env q) :
    (mulCoordCoeffL r C b a).eval env =
      mulCoordCoeffC (fun t => ((C t).eval env : Fq2 q r)) b a := by
  unfold mulCoordCoeffL mulCoordCoeffC
  split_ifs
  · exact eval_twRL r C 0 env
  · rw [← eval_twRL r C 1 env]
    simp only [RLin.eval, RqC.scale, Lin.eval_smul, RqC.coeff_ofFn]
  · exact eval_twRL r C 1 env

theorem mulCoordCoeffL_depends {C : Fin N → ELin q} {n : ℕ} (hC : ∀ t, (C t).DependsBelow n)
    (b a : Fin 2) : (mulCoordCoeffL r C b a).DependsBelow n := by
  unfold mulCoordCoeffL
  split_ifs
  · exact twRL_depends hC 0
  · exact fun i => (twRL_depends hC 1 i).smul _
  · exact twRL_depends hC 1

theorem RLin.getD_zero_depends {P : List (RLin q N)} {n : ℕ} (h : ∀ p ∈ P, p.DependsBelow n)
    (i : ℕ) : (P.getD i RLin.zero).DependsBelow n := by
  by_cases hi : i < P.length
  · rw [List.getD_eq_getElem _ _ hi]
    exact h _ (List.getElem_mem hi)
  · rw [List.getD_eq_default _ _ (by omega)]
    exact RLin.dependsBelow_zero n

/-- Entry `1` of a table that evaluates to `pow(β)` with `t ≥ 1` is `pow_1(β)`. -/
theorem eval_powTab_one [Fact q.Prime] [NeZero N] {t : ℕ} (ht : 1 ≤ t) {P : List (RLin q N)} {β : Fin t → RqC q N}
    {env : Env q} (hP : P.map (·.eval env) = List.ofFn fun i : Fin (2 ^ t) => Relations.pow β i) :
    (P.getD 1 RLin.one).eval env = Relations.pow β 1 := by
  have hPl : P.length = 2 ^ t := by
    rw [← List.length_map (f := fun v : RLin q N => v.eval env), hP, List.length_ofFn]
  have h1 : 1 < P.length := by
    have := Nat.pow_le_pow_right (by norm_num : 0 < 2) ht
    omega
  rw [List.getD_eq_getElem _ _ h1, getElem_of_map_eq hP 1 h1, List.getElem_ofFn]

end Forms

variable [Fact (Odd q)]

/-! ## The weights `ω` -/

section Omega

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t M : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)

/-- `ω_{2l+b} = mulCoordCoeff(G_l, b, 0) + W_{2l+b}`, from the products
`W_{2l+b} = pow_1(β) mulCoordCoeff(G_l, b, 1)`. -/
def omegaL (G : Fin (s + 1) → Fin N → ELin q) (W : List (RLin q N)) (i : Fin ((s + 1) * 2)) :
    RLin q N :=
  RLin.add (mulCoordCoeffL r (G (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 0)
    (W.getD i RLin.zero)

end Omega

/-! ## The weights `μ` of the accumulator's reading -/

section Weights

variable {N ℓ₀ ℓ₁ s M : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)

/-- DR-027's weights `μ_l = Σ_a K̃_{2l+a}(r'_lo) ẽ_a(r'_hi)` of the accumulator's reading,
`accWtC`, at the weights `ω` and the point `rc` of a linear accumulator equation, from the `eq`
tables `Tρ` over `r'_lo` and `Tβ` over `β_lo`: `K̃_i` is `kTildeFC` at `ω_i` and `ẽ` is
`eTildeFC`, then two products per weight. -/
def accWtFC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tρ Tβ : List (ELin q))
    (ω : Fin ((s + 1) * 2) → RLin q N) (rc : Fin ℓ₁ → ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) :
    FormalCircuit q (Fin (s + 1) → ELin q) :=
  (listFC (List.ofFn fun i => kTildeFC r hq idx Tρ Tβ (ω i))).andThen fun K =>
  (eTildeFC r rc fun j => ρ (Fin.natAdd ℓ₀ j)).andThen fun eT =>
  (listFC (List.ofFn fun l : Fin (s + 1) => dotFC r (List.ofFn fun a : Fin 2 =>
    (K.getD (finProdFinEquiv (l, a)) ELin.zero, eT a)))).mapOut fun D l => D.getD l ELin.zero

/-- Over tables that evaluate to `eqVec r'_lo` and `eqVec β_lo`, with `ω` and `rc` at the weights
and the point of a linear accumulator equation `L`, the rows give `accWtC` at `L`. -/
theorem accWtFC_sound [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (Tρ Tβ : List (ELin q)) (ω : Fin ((s + 1) * 2) → RLin q N) (rc : Fin ℓ₁ → ELin q)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (L : Protocols.AccLin (RqC q N) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (βlo : Fin ℓ₀ → Fq2 q r) (n : ℕ) (env : Env q)
    (hTρ : Tρ.map (fun p => (p.eval env : Fq2 q r)) =
      (eqVec fun j => ((ρ (Fin.castAdd ℓ₁ j)).eval env : Fq2 q r)).toList)
    (hTβ : Tβ.map (fun p => (p.eval env : Fq2 q r)) = (eqVec βlo).toList)
    (hω : ∀ i, (ω i).eval env = L.ω i) (hrc : ∀ j, ((rc j).eval env : Fq2 q r) = L.r j)
    (h : (accWtFC r hq idx Tρ Tβ ω rc ρ).Spec n env) (l : Fin (s + 1)) :
    (((accWtFC r hq idx Tρ Tβ ω rc ρ).main.output n l).eval env : Fq2 q r) =
      accWtC idx L βlo (fun j => (ρ j).eval env) l := by
  have hr : (fun j => ((rc j).eval env : Fq2 q r)) = L.r := funext hrc
  unfold accWtFC at h ⊢
  refine FormalCircuit.andThen_value (P := fun K : List (ELin q) =>
      K.map (fun p => (p.eval env : Fq2 q r)) = List.ofFn fun i : Fin ((s + 1) * 2) =>
        kTildeLC idx (L.ω i) βlo fun j => (ρ (Fin.castAdd ℓ₁ j)).eval env)
    (Q := fun μ : Fin (s + 1) → ELin q => ((μ l).eval env : Fq2 q r) =
      accWtC idx L βlo (fun j => (ρ j).eval env) l)
    (fun m hm => listFC_sound (fun p : ELin q => (p.eval env : Fq2 q r)) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        rw [kTildeFC_sound r hq idx _ hTρ hTβ m' hs, hω]
        rfl) hm)
    (fun K m hK h => ?_) h
  refine FormalCircuit.andThen_value (P := fun eT : Fin 2 → ELin q => ∀ a,
      ((eT a).eval env : Fq2 q r) =
        eTildeC (fun j => (rc j).eval env) (fun j => (ρ (Fin.natAdd ℓ₀ j)).eval env) a)
    (Q := fun μ : Fin (s + 1) → ELin q => ((μ l).eval env : Fq2 q r) =
      accWtC idx L βlo (fun j => (ρ j).eval env) l)
    (fun m hm => eTildeFC_sound r rc _ m env hm) (fun eT m heT h => ?_) h
  have hKl : K.length = (s + 1) * 2 := by
    rw [← List.length_map (f := fun p : ELin q => (p.eval env : Fq2 q r)), hK, List.length_ofFn]
  have hD := listFC_sound (fun p : ELin q => (p.eval env : Fq2 q r)) _
    (List.ofFn fun l : Fin (s + 1) => accWtC idx L βlo (fun j => (ρ j).eval env) l) (by simp) m
    env (fun j hj m' hs => by
      simp only [List.getElem_ofFn] at hs ⊢
      rw [dotFC_sound r _ m' env hs, List.map_ofFn, List.sum_ofFn, accWtC]
      refine Finset.sum_congr rfl fun a _ => ?_
      simp only [Function.comp]
      rw [eval_getD_of_map r env hK _ (by rw [hKl]; exact (finProdFinEquiv _).isLt),
        List.getElem_ofFn, heT, hr]) h
  have hDl : ((listFC (List.ofFn fun l : Fin (s + 1) => dotFC r (List.ofFn fun a : Fin 2 =>
      (K.getD (finProdFinEquiv (l, a)) ELin.zero, eT a)))).main.output m).length = s + 1 := by
    rw [listFC_length, List.length_ofFn]
  rw [FormalCircuit.mapOut_output, eval_getD_of_map r env hD l (by rw [hDl]; exact l.isLt),
    List.getElem_ofFn]

theorem accWtFC_assumptions (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {Tρ Tβ : List (ELin q)}
    {ω : Fin ((s + 1) * 2) → RLin q N} {rc : Fin ℓ₁ → ELin q} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q}
    {n : ℕ} (hTρ : ∀ p ∈ Tρ, p.DependsBelow n) (hTβ : ∀ p ∈ Tβ, p.DependsBelow n)
    (hω : ∀ i, (ω i).DependsBelow n) (hrc : ∀ j, (rc j).DependsBelow n)
    (hρ : ∀ j, (ρ j).DependsBelow n) :
    (accWtFC r hq idx Tρ Tβ ω rc ρ).Assumptions n ∧
      ∀ l, ((accWtFC r hq idx Tρ Tβ ω rc ρ).main.output n l).DependsBelow
        ((accWtFC r hq idx Tρ Tβ ω rc ρ).main.next n) := by
  unfold accWtFC
  refine FormalCircuit.andThen_assume (D₁ := fun K m => ∀ p ∈ K, ELin.DependsBelow p m)
    (D₂ := fun (μ : Fin (s + 1) → ELin q) m => ∀ l, ELin.DependsBelow (μ l) m)
    (listFC_assumptions (fun o m => ELin.DependsBelow o m) (fun _ _ _ h hm => h.mono hm) _ n
      fun c hc m hm => ?_) fun K m₁ hm₁ hK => ?_
  · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact kTildeFC_assumptions r idx hq (fun p hp => (hTρ p hp).mono hm)
      (fun p hp => (hTβ p hp).mono hm) ((hω i).mono hm)
  refine FormalCircuit.andThen_assume (D₁ := fun eT m => ∀ a, ELin.DependsBelow (eT a) m)
    (D₂ := fun (μ : Fin (s + 1) → ELin q) m => ∀ l, ELin.DependsBelow (μ l) m)
    (eTildeFC_assumptions r rc _ m₁ fun j => ⟨(hrc j).mono hm₁, (hρ _).mono hm₁⟩)
    fun eT m₂ hm₂ heT => ?_
  obtain ⟨hA, hD⟩ := listFC_assumptions (fun o m => ELin.DependsBelow o m)
    (fun _ _ _ h hm => h.mono hm) (List.ofFn fun l : Fin (s + 1) => dotFC r
      (List.ofFn fun a : Fin 2 => (K.getD (finProdFinEquiv (l, a)) ELin.zero, eT a))) m₂
    fun c hc m hm => by
      obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hc
      exact dotFC_assumptions r _ m fun p hp => by
        obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hp
        exact ⟨(getD_depends hK _).mono (by omega), (heT a).mono hm⟩
  refine ⟨hA, fun l => ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact getD_depends hD l

theorem accWtFC_noPre (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tρ Tβ : List (ELin q))
    (ω : Fin ((s + 1) * 2) → RLin q N) (rc : Fin ℓ₁ → ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) :
    (accWtFC r hq idx Tρ Tβ ω rc ρ).NoPre := by
  have hk : ∀ p, (kTildeFC r hq idx Tρ Tβ p).NoPre := fun p =>
    FormalCircuit.andThen_noPre (ringMulCircuit_noPre hq _ _) fun _ =>
      FormalCircuit.andThen_noPre (ringMulCircuit_noPre hq _ _) fun _ => ctFC_noPre r idx _ _
  unfold accWtFC
  refine FormalCircuit.andThen_noPre (listFC_noPre_ofFn _ fun _ => hk _) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => eTildeFC_pre r _ _ m env) fun _ => ?_
  exact fun m env => listFC_noPre_ofFn _ (fun _ m' env' => dotFC_pre r _ m' env') m env

end Weights

end ProtogaLattice.Exec.Circuit
