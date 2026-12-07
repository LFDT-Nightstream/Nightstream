
import ProtogaLattice.Implementation.Circuits.Stack.Weights
import ProtogaLattice.Implementation.Folding.Lane.Computation.Verifier
import ProtogaLattice.Implementation.Circuits.Gadgets.LaneBaseDot

/-!
# DR-030: the accumulator's multipliers on the lane cube, as formal circuits

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, section 3 and unit H4. The verifier
on the lane cube holds its input accumulator by its generators `(r, λ⃗, μ_0, K)` and reads it
through its linear equation `laneToLinC`, whose multipliers are
`G = stackCfC bits (laneCfOfC idx r_lo μ_0 K) λ⃗`. Each gadget is a formal circuit whose rows give
`Folding/Lane/Computation/`'s value.

* `laneMultFC`: the multipliers from the `eq` tables over `r'_lo` and `λ⃗`. With
  `w_k = eq(λ⃗, bits(k))`, `G_0(t) = (w_0 + w_{s+1} μ_0) ê(r'_lo)_t` and, for `l ≥ 1`,
  `G_l(t) = w_{s+1} K_{l−1}(t) + [t = 0] w_l`: a matrix claim's reading is its constant term,
  so its vector is `e_0`, and the accumulator's reading carries the dense vectors `K`. One product
  for `w_{s+1} μ_0`, then one per coefficient of each `G_l` (`laneMultFC_sound`,
  `laneMultFC_complete`).
* `laneAccEval`: the values of an accumulator in generator form over forms. `laneOmegaFC`, `laneC0FC`
  and `laneVAccFC`: the weights `ω`, `c_0` and `v_acc = ct(ê(β_lo) · c_0)` of `laneToLinC`, as
  DR-027's `stackOmegaFC`, `stackC0FC` and `stackVAccFC` compute them, with `laneMultFC`.
* `laneKFC`: `K(c)_t = kCoeffLC c β_lo t` at every `t` from two products in `R_q`, `tw(a_b) · c` for
  the coordinates `a_b` of `ê(β_lo)`, read through the twist (`twReadL`, `kCoeffLC_eq_twRead`).
  `laneWtKFC`: the output's multipliers `K'_l(t) = Σ_a ẽ_a(r, ρ) K(ω_{l+1,a})_t`, `laneWtKC`, one
  `laneKFC` a matrix claim's weight and two products a multiplier. The output's `μ'_0` is DR-027's
  `accWtFC` at `l = 0` (`laneWt0C_eq_accWtC`).
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ} [NeZero q] (r : ℕ)

/-! ## Forms with no row -/

section Forms

variable {ℓ ℓ₀ M N s : ℕ}

/-- The multiplier of `G_l`'s product: `w_0 + A_0` at `l = 0`, from the product
`A_0 = w_{s+1} μ_0`, and `w_{s+1}` after. -/
def laneCoefL (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) (T : List (ELin q)) (A0 : ELin q)
    (l : Fin (s + 1)) : ELin q :=
  if l.val = 0 then (lamWtL bits T 0).add A0 else lamWtL bits T (Fin.last (s + 1))

theorem laneCoefL_depends (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) {T : List (ELin q)} {A0 : ELin q}
    {n : ℕ} (hT : ∀ p ∈ T, p.DependsBelow n) (hA : A0.DependsBelow n) (l : Fin (s + 1)) :
    (laneCoefL bits T A0 l).DependsBelow n := by
  unfold laneCoefL
  split
  · exact (lamWtL_depends bits hT 0).add hA
  · exact lamWtL_depends bits hT _

/-- The other factor of `G_l(t)`'s product: `ê(r'_lo)_t` at `l = 0` and `K_{l−1}(t)` after. -/
def laneEntL (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (T : List (ELin q)) (K : Fin s → Fin N → ELin q)
    (l : Fin (s + 1)) (t : Fin N) : ELin q :=
  Fin.cases (motive := fun _ => ELin q) (eqLoL idx T t) (fun j => K j t) l

theorem laneEntL_depends (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {T : List (ELin q)}
    {K : Fin s → Fin N → ELin q} {n : ℕ} (hT : ∀ p ∈ T, p.DependsBelow n)
    (hK : ∀ j t, (K j t).DependsBelow n) (l : Fin (s + 1)) (t : Fin N) :
    (laneEntL idx T K l t).DependsBelow n := by
  unfold laneEntL
  cases l using Fin.cases with
  | zero => exact eqLoL_depends idx hT t
  | succ j => exact hK j t

/-- The part of `G_l(t)` off the product: `0` at `l = 0`, and `w_l` at `t = 0` after. -/
def laneConstL (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) (T : List (ELin q)) (l : Fin (s + 1))
    (t : Fin N) : ELin q :=
  if l.val = 0 then ELin.zero else if t.val = 0 then lamWtL bits T l.castSucc else ELin.zero

theorem laneConstL_depends (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) {T : List (ELin q)} {n : ℕ}
    (hT : ∀ p ∈ T, p.DependsBelow n) (l : Fin (s + 1)) (t : Fin N) :
    (laneConstL bits T l t).DependsBelow n := by
  unfold laneConstL
  split
  · exact ELin.dependsBelow_zero n
  · split
    · exact lamWtL_depends bits hT _
    · exact ELin.dependsBelow_zero n

end Forms

variable [Fact (Odd q)]

/-! ## The multipliers -/

section Mult

variable {ℓ₀ ℓ M s : ℕ} [Fact q.Prime] [Fact (NonSquare q r)]

/-- DR-030's multipliers `stackCfC bits (laneCfOfC idx r'_lo μ_0 K) λ⃗` from the `eq` tables `Tlo`
over `r'_lo` and `Tlam` over `λ⃗`: the product `A_0 = w_{s+1} μ_0`, then
`G_l(t) = laneCoefL_l · laneEntL_l(t) + laneConstL_l(t)`, one product per coefficient. `G_l(t)` is
entry `l N + t` of the products. -/
def laneMultFC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) (N : ℕ)
    (Tlo Tlam : List (ELin q)) (μ0 : ELin q) (K : Fin s → Fin N → ELin q) :
    FormalCircuit q (Fin (s + 1) → Fin N → ELin q) :=
  (eMulCircuit r (lamWtL bits Tlam (Fin.last (s + 1))) μ0).andThen fun A0 =>
  (listFC (List.ofFn fun i : Fin ((s + 1) * N) =>
    eMulCircuit r (laneCoefL bits Tlam A0 (finProdFinEquiv.symm i).1)
      (laneEntL idx Tlo K (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2))).mapOut
    fun P l t => (P.getD (finProdFinEquiv (l, t)) ELin.zero).add (laneConstL bits Tlam l t)

/-- Over tables that evaluate to `eqVec r'_lo` and `eqVec λ⃗`, the rows give the multipliers
`stackCfC bits (laneCfOfC idx r'_lo μ_0 K) λ⃗` on the generators' values. -/
theorem laneMultFC_sound (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ → Bool))
    (N : ℕ) (Tlo Tlam : List (ELin q)) (μ0 : ELin q) (K : Fin s → Fin N → ELin q)
    (rlo : Fin ℓ₀ → Fq2 q r) (lam : Fin ℓ → Fq2 q r) (n : ℕ) (env : Env q)
    (hlo : Tlo.map (fun p => (p.eval env : Fq2 q r)) = (eqVec rlo).toList)
    (hlam : Tlam.map (fun p => (p.eval env : Fq2 q r)) = (eqVec lam).toList)
    (h : (laneMultFC r idx bits N Tlo Tlam μ0 K).Spec n env) (l : Fin (s + 1)) (t : Fin N) :
    (((laneMultFC r idx bits N Tlo Tlam μ0 K).main.output n l t).eval env : Fq2 q r) =
      stackCfC bits (laneCfOfC idx rlo (μ0.eval env) fun j t => (K j t).eval env) lam l t := by
  have hw := eval_lamWtL r bits hlam
  unfold laneMultFC at h ⊢
  obtain ⟨hA, hP⟩ := h
  have hA0 : (((eMulCircuit r (lamWtL bits Tlam (Fin.last (s + 1))) μ0).main.output n).eval env :
      Fq2 q r) = (lamWtL bits Tlam (Fin.last (s + 1))).eval env * μ0.eval env := hA
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
  generalize (eMulCircuit r (lamWtL bits Tlam (Fin.last (s + 1))) μ0).main.output n = A0 at hA0 hP ⊢
  have hPv := listFC_sound (fun p : ELin q => (p.eval env : Fq2 q r)) _
    (List.ofFn fun i : Fin ((s + 1) * N) =>
      ((laneCoefL bits Tlam A0 (finProdFinEquiv.symm i).1).eval env : Fq2 q r) *
        (laneEntL idx Tlo K (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2).eval env)
    (by simp) _ env (fun j hj m hs => by
      simp only [List.getElem_ofFn] at hs ⊢
      exact hs) hP
  have hPl := congrArg List.length hPv
  rw [List.length_map, List.length_ofFn] at hPl
  rw [ELin.eval_add, eval_getD_of_map r env hPv _ (by rw [hPl]; exact (finProdFinEquiv (l, t)).isLt),
    List.getElem_ofFn]
  simp only [Fin.eta, Equiv.symm_apply_apply]
  rw [stackCfC, Fin.sum_univ_castSucc]
  simp only [laneCfOfC, Fin.snoc_castSucc, Fin.snoc_last]
  rw [Finset.sum_eq_single l (fun k _ hk => by rw [Pi.single_eq_of_ne hk.symm, Pi.zero_apply,
    mul_zero]) (fun h => absurd (Finset.mem_univ l) h), Pi.single_eq_same]
  cases l using Fin.cases with
  | zero =>
    simp only [laneCoefL, laneEntL, laneConstL, Fin.val_zero, ite_true, Fin.cases_zero,
      ELin.eval_add, ELin.eval_zero, hw, hA0, Fin.castSucc_zero, eval_eqLoL r idx hlo t]
    ring
  | succ j =>
    rw [laneCoefL, ite_eq_right (by simp), laneConstL, ite_eq_right (by simp), laneEntL,
      Fin.cases_succ, Fin.cases_succ, Fin.cases_succ, hw]
    by_cases ht : t.val = 0
    · rw [ite_eq_left ht, ite_eq_left ht, hw]
      ring
    · rw [ite_eq_right ht, ite_eq_right ht, ELin.eval_zero]
      ring

omit [Fact q.Prime] [Fact (NonSquare q r)] in
theorem laneMultFC_assumptions (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) (N : ℕ) {Tlo Tlam : List (ELin q)} {μ0 : ELin q}
    {K : Fin s → Fin N → ELin q} {n : ℕ} (hlo : ∀ p ∈ Tlo, p.DependsBelow n)
    (hlam : ∀ p ∈ Tlam, p.DependsBelow n) (hμ : μ0.DependsBelow n)
    (hK : ∀ j t, (K j t).DependsBelow n) :
    (laneMultFC r idx bits N Tlo Tlam μ0 K).Assumptions n ∧
      ∀ l t, ((laneMultFC r idx bits N Tlo Tlam μ0 K).main.output n l t).DependsBelow
        ((laneMultFC r idx bits N Tlo Tlam μ0 K).main.next n) := by
  unfold laneMultFC
  refine FormalCircuit.andThen_assume (D₁ := fun A m => ELin.DependsBelow A m)
    (D₂ := fun (G : Fin (s + 1) → Fin N → ELin q) m => ∀ l t, ELin.DependsBelow (G l t) m)
    (eMulCircuit_assume r (lamWtL_depends bits hlam _) hμ) fun A0 m₁ hm₁ hA => ?_
  obtain ⟨hA', hP⟩ := listFC_assumptions (fun o m => ELin.DependsBelow o m)
    (fun _ _ _ h hm => h.mono hm) (List.ofFn fun i : Fin ((s + 1) * N) =>
      eMulCircuit r (laneCoefL bits Tlam A0 (finProdFinEquiv.symm i).1)
        (laneEntL idx Tlo K (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2)) m₁
      fun c hc m hm => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
      exact eMulCircuit_assume r
        (laneCoefL_depends bits (fun p hp => (hlam p hp).mono (by omega)) (hA.mono hm) _)
        (laneEntL_depends idx (fun p hp => (hlo p hp).mono (by omega))
          (fun j t => (hK j t).mono (by omega)) _ _)
  have hle := (listFC (List.ofFn fun i : Fin ((s + 1) * N) =>
    eMulCircuit r (laneCoefL bits Tlam A0 (finProdFinEquiv.symm i).1)
      (laneEntL idx Tlo K (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2))).le_next m₁
  refine ⟨hA', fun l t => ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact (getD_depends hP _).add
    (laneConstL_depends bits (fun p hp => (hlam p hp).mono (by omega)) l t)

omit [Fact q.Prime] [Fact (NonSquare q r)] in
theorem laneMultFC_noPre (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ → Bool))
    (N : ℕ) (Tlo Tlam : List (ELin q)) (μ0 : ELin q) (K : Fin s → Fin N → ELin q) :
    (laneMultFC r idx bits N Tlo Tlam μ0 K).NoPre :=
  FormalCircuit.andThen_noPre (eMulCircuit_noPre r _ _) fun _ m env =>
    listFC_noPre_ofFn _ (fun _ => eMulCircuit_noPre r _ _) m env

omit [Fact q.Prime] [Fact (NonSquare q r)] in
/-- The multipliers' prover makes every row hold, and changes only its own columns. -/
theorem laneMultFC_complete (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ → Bool)) (N : ℕ) {Tlo Tlam : List (ELin q)} {μ0 : ELin q}
    {K : Fin s → Fin N → ELin q} {n : ℕ} (hlo : ∀ p ∈ Tlo, p.DependsBelow n)
    (hlam : ∀ p ∈ Tlam, p.DependsBelow n) (hμ : μ0.DependsBelow n)
    (hK : ∀ j t, (K j t).DependsBelow n) (env : Env q) :
    AgreesOutside env (fill ((laneMultFC r idx bits N Tlo Tlam μ0 K).main.ops n) env) n
        (width ((laneMultFC r idx bits N Tlo Tlam μ0 K).main.ops n)) ∧
      RowsHold (fill ((laneMultFC r idx bits N Tlo Tlam μ0 K).main.ops n) env)
        (rows ((laneMultFC r idx bits N Tlo Tlam μ0 K).main.ops n)) :=
  (laneMultFC r idx bits N Tlo Tlam μ0 K).complete n env
    (laneMultFC_assumptions r idx bits N hlo hlam hμ hK).1
    (laneMultFC_noPre r idx bits N Tlo Tlam μ0 K n env)

end Mult

/-! ## The accumulator on forms -/

/-- An accumulator in generator form `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)` over forms, at `env`. -/
def laneAccEval {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (env : Env q) : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N :=
  ⟨fun i => (a.cm i).eval env, fun j => (a.r j).eval env, fun j => (a.lam j).eval env,
    a.μ0.eval env, fun j t => (a.K j t).eval env, fun c => (a.Y c).eval env,
    fun l => (a.β l).eval env, a.e.eval env, a.u.eval env⟩

/-! ## The weights `ω` -/

section Omega

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t M : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)

/-- DR-030's weights `ω` of the input accumulator's linear equation, `laneToLinC`, from its
generators and the `pow` table `P` of its `β`: the `eq` tables over its `r'_lo` and `λ⃗`, its
multipliers `G = stackCfC bits (laneCfOfC idx r'_lo μ_0 K) λ⃗` (`laneMultFC`), then
`ω_{2l+b} = Σ_c pow_c(β) mulCoordCoeff(G_l, b, c)`, one product in `R_q` as `pow_0(β) = 1`. -/
def laneOmegaFC [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (P : List (RLin q N)) : FormalCircuit q (Fin ((s + 1) * 2) → RLin q N) :=
  (eqVecFC r ℓ₀ fun j => a.r (Fin.castAdd ℓ₁ j)).andThen fun Tlo =>
  (eqVecFC r ℓ₂ a.lam).andThen fun Tlam =>
  (laneMultFC r idx bits N Tlo Tlam a.μ0 a.K).andThen fun G =>
  (listFC (List.ofFn fun i : Fin ((s + 1) * 2) => ringMulCircuit hq (P.getD 1 RLin.one)
    (mulCoordCoeffL r (G (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 1))).mapOut
    (omegaL r G)

/-- With `P` at `pow(β)` and `t ≥ 1`, the rows give `toLinC`'s weights `ω` on the accumulator's
values. -/
theorem laneOmegaFC_sound [Fact (NonSquare q r)] (ht : 1 ≤ t) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (P : List (RLin q N)) (n : ℕ) (env : Env q)
    (hP : P.map (·.eval env) = List.ofFn fun i : Fin (2 ^ t) =>
      Relations.pow (fun l => (a.β l).eval env) i)
    (h : (laneOmegaFC r hq idx bits a P).Spec n env) (i : Fin ((s + 1) * 2)) :
    ((laneOmegaFC r hq idx bits a P).main.output n i).eval env =
      (laneToLinC idx bits (laneAccEval r a env)).ω i := by
  have hP1 := eval_powTab_one ht hP
  have hω : (laneToLinC idx bits (laneAccEval r a env)).ω i =
      ∑ c : Fin 2, Relations.pow (fun l => (a.β l).eval env) c *
        mulCoordCoeffC (stackCfC bits (laneCfOfC idx (fun j => (a.r (Fin.castAdd ℓ₁ j)).eval env)
          (a.μ0.eval env) fun j t => (a.K j t).eval env) (fun j => (a.lam j).eval env) (finProdFinEquiv.symm i).1)
          (finProdFinEquiv.symm i).2 c := rfl
  rw [hω, Fin.sum_univ_two, Fin.val_zero, Fin.val_one, pow_zero_index, one_mul]
  unfold laneOmegaFC at h ⊢
  refine FormalCircuit.andThen_value (P := fun Tlo : List (ELin q) =>
      Tlo.map (fun p => (p.eval env : Fq2 q r)) = (eqVec fun j => ((a.r (Fin.castAdd ℓ₁ j)).eval env : Fq2 q r)).toList)
    (Q := fun ω : Fin ((s + 1) * 2) → RLin q N => (ω i).eval env = _)
    (fun m hm => eqVecFC_sound r ℓ₀ (fun j => a.r (Fin.castAdd ℓ₁ j)) m env hm) (fun Tlo m hTlo h => ?_) h
  refine FormalCircuit.andThen_value (P := fun Tlam : List (ELin q) =>
      Tlam.map (fun p => (p.eval env : Fq2 q r)) = (eqVec fun j => ((a.lam j).eval env : Fq2 q r)).toList)
    (Q := fun ω : Fin ((s + 1) * 2) → RLin q N => (ω i).eval env = _)
    (fun m hm => eqVecFC_sound r ℓ₂ a.lam m env hm) (fun Tlam m hTlam h => ?_) h
  refine FormalCircuit.andThen_value (P := fun G : Fin (s + 1) → Fin N → ELin q =>
      ∀ l t, ((G l t).eval env : Fq2 q r) = stackCfC bits (laneCfOfC idx (fun j => (a.r (Fin.castAdd ℓ₁ j)).eval env)
          (a.μ0.eval env) fun j t => (a.K j t).eval env) (fun j => (a.lam j).eval env) l t)
    (Q := fun ω : Fin ((s + 1) * 2) → RLin q N => (ω i).eval env = _)
    (fun m hm => laneMultFC_sound r idx bits N Tlo Tlam a.μ0 a.K _ _ m env hTlo hTlam hm)
    (fun G m hG h => ?_) h
  have hGl : ∀ l, (fun t => ((G l t).eval env : Fq2 q r)) = stackCfC bits (laneCfOfC idx (fun j => (a.r (Fin.castAdd ℓ₁ j)).eval env)
          (a.μ0.eval env) fun j t => (a.K j t).eval env) (fun j => (a.lam j).eval env) l :=
    fun l => funext (hG l)
  have hW := listFC_sound (fun v : RLin q N => v.eval env) _
    (List.ofFn fun i : Fin ((s + 1) * 2) => Relations.pow (fun l => (a.β l).eval env) 1 *
      mulCoordCoeffC (stackCfC bits (laneCfOfC idx (fun j => (a.r (Fin.castAdd ℓ₁ j)).eval env)
          (a.μ0.eval env) fun j t => (a.K j t).eval env) (fun j => (a.lam j).eval env) (finProdFinEquiv.symm i).1)
        (finProdFinEquiv.symm i).2 1)
    (by simp) m env (fun j hj m' hs => by
      simp only [List.getElem_ofFn] at hs ⊢
      refine Eq.trans hs ?_
      rw [hP1, eval_mulCoordCoeffL, hGl]) h
  have hWl : (((listFC (List.ofFn fun i : Fin ((s + 1) * 2) =>
      ringMulCircuit hq (P.getD 1 RLin.one) (mulCoordCoeffL r (G (finProdFinEquiv.symm i).1)
        (finProdFinEquiv.symm i).2 1))).main.output m)).length = (s + 1) * 2 := by
    rw [listFC_length, List.length_ofFn]
  rw [FormalCircuit.mapOut_output, omegaL, RLin.eval_add, eval_mulCoordCoeffL, hGl,
    List.getD_eq_getElem _ _ (by rw [hWl]; exact i.isLt),
    getElem_of_map_eq hW i (by rw [hWl]; exact i.isLt), List.getElem_ofFn]

theorem laneOmegaFC_assumptions [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N}
    {P : List (RLin q N)} {n : ℕ} (hr : ∀ j, (a.r j).DependsBelow n)
    (hlam : ∀ j, (a.lam j).DependsBelow n) (hμ : a.μ0.DependsBelow n)
    (hK : ∀ j t, (a.K j t).DependsBelow n)
    (hP : ∀ p ∈ P, p.DependsBelow n) :
    (laneOmegaFC r hq idx bits a P).Assumptions n ∧
      ∀ i, ((laneOmegaFC r hq idx bits a P).main.output n i).DependsBelow
        ((laneOmegaFC r hq idx bits a P).main.next n) := by
  unfold laneOmegaFC
  refine FormalCircuit.andThen_assume (D₁ := fun T m => ∀ p ∈ T, ELin.DependsBelow p m)
    (D₂ := fun (ω : Fin ((s + 1) * 2) → RLin q N) m => ∀ i, RLin.DependsBelow (ω i) m)
    (eqVecFC_assumptions r ℓ₀ _ n fun j => hr _) fun Tlo m₁ hm₁ hTlo => ?_
  refine FormalCircuit.andThen_assume (D₁ := fun T m => ∀ p ∈ T, ELin.DependsBelow p m)
    (D₂ := fun (ω : Fin ((s + 1) * 2) → RLin q N) m => ∀ i, RLin.DependsBelow (ω i) m)
    (eqVecFC_assumptions r ℓ₂ _ m₁ fun j => (hlam j).mono hm₁) fun Tlam m₂ hm₂ hTlam => ?_
  refine FormalCircuit.andThen_assume
    (D₁ := fun (G : Fin (s + 1) → Fin N → ELin q) m => ∀ l t, ELin.DependsBelow (G l t) m)
    (D₂ := fun (ω : Fin ((s + 1) * 2) → RLin q N) m => ∀ i, RLin.DependsBelow (ω i) m)
    (laneMultFC_assumptions r idx bits N (fun p hp => (hTlo p hp).mono hm₂) hTlam
      (hμ.mono (by omega)) fun j t => (hK j t).mono (by omega)) fun G m₃ hm₃ hG => ?_
  obtain ⟨hA, hW⟩ := listFC_assumptions (fun p m => RLin.DependsBelow p m)
    (fun _ _ _ h hm => h.mono hm) (List.ofFn fun i : Fin ((s + 1) * 2) =>
      ringMulCircuit hq (P.getD 1 RLin.one) (mulCoordCoeffL r (G (finProdFinEquiv.symm i).1)
        (finProdFinEquiv.symm i).2 1)) m₃ fun c hc m hm => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
      exact ringMulCircuit_assume hq ((RLin.getD_depends hP 1).mono (by omega))
        (mulCoordCoeffL_depends r (fun t => (hG _ t).mono hm) _ _)
  have hle := (listFC (List.ofFn fun i : Fin ((s + 1) * 2) =>
    ringMulCircuit hq (P.getD 1 RLin.one) (mulCoordCoeffL r (G (finProdFinEquiv.symm i).1)
      (finProdFinEquiv.symm i).2 1))).le_next m₃
  refine ⟨hA, fun i => ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact (mulCoordCoeffL_depends r (fun t => (hG _ t).mono hle) _ _).add
    (RLin.getD_zero_depends hW _)

theorem laneOmegaFC_noPre [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (P : List (RLin q N)) : (laneOmegaFC r hq idx bits a P).NoPre := by
  unfold laneOmegaFC
  refine FormalCircuit.andThen_noPre (fun m env => eqVecFC_pre r _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => eqVecFC_pre r _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (laneMultFC_noPre r idx bits N _ _ _ _) fun _ => ?_
  exact fun m env => listFC_noPre_ofFn _ (fun _ => ringMulCircuit_noPre hq _ _) m env

/-- The weights' prover makes every row hold, and changes only its own columns. -/
theorem laneOmegaFC_complete [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N}
    {P : List (RLin q N)} {n : ℕ} (hr : ∀ j, (a.r j).DependsBelow n)
    (hlam : ∀ j, (a.lam j).DependsBelow n) (hμ : a.μ0.DependsBelow n)
    (hK : ∀ j t, (a.K j t).DependsBelow n)
    (hP : ∀ p ∈ P, p.DependsBelow n) (env : Env q) :
    AgreesOutside env (fill ((laneOmegaFC r hq idx bits a P).main.ops n) env) n
        (width ((laneOmegaFC r hq idx bits a P).main.ops n)) ∧
      RowsHold (fill ((laneOmegaFC r hq idx bits a P).main.ops n) env)
        (rows ((laneOmegaFC r hq idx bits a P).main.ops n)) :=
  (laneOmegaFC r hq idx bits a P).complete n env
    (laneOmegaFC_assumptions r hq idx bits hr hlam hμ hK hP).1
    (laneOmegaFC_noPre r hq idx bits a P n env)

end Omega

/-! ## `c_0` and `v_acc` -/

section VAcc

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t M : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)

/-- `c_0 = e + Σ_c pow_c(β) Ŷ_c` of the input accumulator's linear equation, `toLinC`, from the
`pow` table `P` of its `β`: `e + Ŷ_0 + pow_1(β) Ŷ_1`, one product in `R_q`. -/
def laneC0FC (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (P : List (RLin q N)) :
    FormalCircuit q (RLin q N) :=
  (ringMulCircuit hq (P.getD 1 RLin.one) (a.Y 1)).mapOut fun p =>
    RLin.add (RLin.add a.e (a.Y 0)) p

omit [Fact (Odd q)] in
/-- With `P` at `pow(β)` and `t ≥ 1`, the rows give `toLinC`'s `c_0` on the accumulator's values,
for any layout and readings' points. -/
theorem laneC0FC_sound [Fact (NonSquare q r)] (ht : 1 ≤ t) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (P : List (RLin q N)) (n : ℕ) (env : Env q)
    (hP : P.map (·.eval env) = List.ofFn fun i : Fin (2 ^ t) =>
      Relations.pow (fun l => (a.β l).eval env) i)
    (h : (laneC0FC hq a P).Spec n env) :
    ((laneC0FC hq a P).main.output n).eval env = (laneToLinC idx bits (laneAccEval r a env)).c0 := by
  have hm : ((ringMulCircuit hq (P.getD 1 RLin.one) (a.Y 1)).main.output n).eval env =
      (P.getD 1 RLin.one).eval env * (a.Y 1).eval env := h
  have hc : (laneToLinC idx bits (laneAccEval r a env)).c0 = a.e.eval env +
      ∑ c : Fin 2, Relations.pow (fun l => (a.β l).eval env) c * (a.Y c).eval env := rfl
  unfold laneC0FC
  rw [hc, FormalCircuit.mapOut_output, RLin.eval_add, RLin.eval_add, hm, eval_powTab_one ht hP,
    Fin.sum_univ_two, Fin.val_zero, Fin.val_one, pow_zero_index, one_mul, add_assoc]

omit [Fact (Odd q)] in
theorem laneC0FC_assumptions {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N}
    {P : List (RLin q N)} {n : ℕ} (he : a.e.DependsBelow n) (hY : ∀ c, (a.Y c).DependsBelow n)
    (hP : ∀ p ∈ P, p.DependsBelow n) :
    (laneC0FC hq a P).Assumptions n ∧
      ((laneC0FC hq a P).main.output n).DependsBelow ((laneC0FC hq a P).main.next n) := by
  obtain ⟨hA, hD⟩ := ringMulCircuit_assume hq (RLin.getD_depends hP 1) (hY 1)
  have hle := (ringMulCircuit hq (P.getD 1 RLin.one) (a.Y 1)).le_next n
  refine ⟨hA, ?_⟩
  unfold laneC0FC
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact ((he.mono hle).add ((hY 0).mono hle)).add hD

omit [Fact (Odd q)] in
theorem laneC0FC_noPre (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (P : List (RLin q N)) :
    (laneC0FC hq a P).NoPre :=
  ringMulCircuit_noPre hq (P.getD 1 RLin.one) (a.Y 1)

omit [Fact (Odd q)] in
/-- `c_0`'s prover makes every row hold, and changes only its own columns. -/
theorem laneC0FC_complete {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N}
    {P : List (RLin q N)} {n : ℕ} (he : a.e.DependsBelow n) (hY : ∀ c, (a.Y c).DependsBelow n)
    (hP : ∀ p ∈ P, p.DependsBelow n) (env : Env q) :
    AgreesOutside env (fill ((laneC0FC hq a P).main.ops n) env) n
        (width ((laneC0FC hq a P).main.ops n)) ∧
      RowsHold (fill ((laneC0FC hq a P).main.ops n) env) (rows ((laneC0FC hq a P).main.ops n)) :=
  (laneC0FC hq a P).complete n env (laneC0FC_assumptions hq he hY hP).1
    (laneC0FC_noPre hq a P n env)

/-- `v_acc = ct(ê(β_lo) · c_0)`, `vAccLC`, at the input accumulator's `c_0` (`laneC0FC`), from the
`eq` table `Tβ` over `β_lo`. -/
def laneVAccFC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q))
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (P : List (RLin q N)) :
    FormalCircuit q (ELin q) :=
  (laneC0FC hq a P).andThen fun c0 => baseDotFC (List.ofFn fun i => (eqLoL idx Tβ i, c0 i))

/-- Over a table that evaluates to `eqVec β_lo`, with `P` at `pow(β)` and `t ≥ 1`, the rows give
`vAccLC` at `toLinC`'s `c_0` on the accumulator's values. -/
theorem laneVAccFC_sound [Fact (NonSquare q r)] (ht : 1 ≤ t) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (Tβ : List (ELin q))
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (P : List (RLin q N))
    (βlo : Fin ℓ₀ → Fq2 q r) (n : ℕ) (env : Env q)
    (hTβ : Tβ.map (fun p => (p.eval env : Fq2 q r)) = (eqVec βlo).toList)
    (hP : P.map (·.eval env) = List.ofFn fun i : Fin (2 ^ t) =>
      Relations.pow (fun l => (a.β l).eval env) i)
    (h : (laneVAccFC hq idx Tβ a P).Spec n env) :
    (((laneVAccFC hq idx Tβ a P).main.output n).eval env : Fq2 q r) =
      vAccLC idx βlo (laneToLinC idx bits (laneAccEval r a env)).c0 := by
  unfold laneVAccFC at h ⊢
  obtain ⟨h₀, hc⟩ := h
  rw [FormalCircuit.andThen_output, baseDotFC_sound _ hc, List.map_ofFn, List.sum_ofFn,
    ← laneC0FC_sound r hq ht idx bits a P n env hP h₀, vAccLC, ctAtC, derivedClaim]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Function.comp_apply, eval_eqLoL r idx hTβ, eqLoC]
  congr 1
  simp [liftCoeff, Fq2.ofBase, RLin.eval, RqC.coeff_ofFn]
  exact (RqC.coeff_ofFn (fun _ => 0) i).symm

omit [Fact (Odd q)] in
theorem laneVAccFC_assumptions (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {Tβ : List (ELin q)}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {P : List (RLin q N)} {n : ℕ}
    (hTβ : ∀ p ∈ Tβ, p.DependsBelow n) (he : a.e.DependsBelow n)
    (hY : ∀ c, (a.Y c).DependsBelow n) (hP : ∀ p ∈ P, p.DependsBelow n) :
    (laneVAccFC hq idx Tβ a P).Assumptions n ∧
      ((laneVAccFC hq idx Tβ a P).main.output n).DependsBelow
        ((laneVAccFC hq idx Tβ a P).main.next n) := by
  unfold laneVAccFC
  refine FormalCircuit.andThen_assume (D₁ := fun c0 m => RLin.DependsBelow c0 m)
    (D₂ := fun o m => ELin.DependsBelow o m) (laneC0FC_assumptions hq he hY hP)
    fun c0 m hm hc0 => ?_
  apply baseDotFC_assumptions
  intro p hp
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hp
  exact ⟨(eqLoL_depends idx hTβ i).mono hm, hc0 i⟩

omit [Fact (Odd q)] in
theorem laneVAccFC_noPre (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q))
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (P : List (RLin q N)) :
    (laneVAccFC hq idx Tβ a P).NoPre :=
  FormalCircuit.andThen_noPre (laneC0FC_noPre hq a P) fun _ => baseDotFC_noPre _

omit [Fact (Odd q)] in
/-- `v_acc`'s prover makes every row hold, and changes only its own columns. -/
theorem laneVAccFC_complete (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {Tβ : List (ELin q)}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {P : List (RLin q N)} {n : ℕ}
    (hTβ : ∀ p ∈ Tβ, p.DependsBelow n) (he : a.e.DependsBelow n)
    (hY : ∀ c, (a.Y c).DependsBelow n) (hP : ∀ p ∈ P, p.DependsBelow n) (env : Env q) :
    AgreesOutside env (fill ((laneVAccFC hq idx Tβ a P).main.ops n) env) n
        (width ((laneVAccFC hq idx Tβ a P).main.ops n)) ∧
      RowsHold (fill ((laneVAccFC hq idx Tβ a P).main.ops n) env)
        (rows ((laneVAccFC hq idx Tβ a P).main.ops n)) :=
  (laneVAccFC hq idx Tβ a P).complete n env (laneVAccFC_assumptions hq idx hTβ he hY hP).1
    (laneVAccFC_noPre hq idx Tβ a P n env)

end VAcc


/-! ## The output's multipliers `K` -/

section KVec

variable {N ℓ₀ M : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)

/-- The twisted read on forms, `twReadC`: `y_0` at `t = 0` and `−y_{N−t}` after, with no row. -/
def twReadL (y : RLin q N) (t : Fin N) : Lin q :=
  if h : t.val = 0 then y ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩
  else -y ⟨N - t.val, by have := t.isLt; omega⟩

omit [Fact (Odd q)] [Fact q.Prime] in
theorem eval_twReadL (y : RLin q N) (t : Fin N) (env : Env q) :
    (twReadL y t).eval env = twReadC (y.eval env) t := by
  unfold twReadL twReadC RLin.eval
  by_cases h : t.val = 0
  · rw [dite_eq_left h, dite_eq_left h, RqC.coeff_ofFn]
  · rw [dite_eq_right h, dite_eq_right h, RqC.coeff_ofFn, Lin.eval_neg]

omit [Fact (Odd q)] [Fact q.Prime] in
theorem twReadL_depends {y : RLin q N} {n : ℕ} (hy : y.DependsBelow n) (t : Fin N) :
    (twReadL y t).DependsBelow n := by
  unfold twReadL
  split
  · exact hy _
  · exact (hy _).smul _

/-- `K(c)_t = kCoeffLC c β_lo t` at every `t`, from the `eq` table `Tβ` over `β_lo`: the products
`tw(a_b) · c` for the two coordinates `a_b` of `ê(β_lo)`, read through the twist
(`kCoeffLC_eq_twRead`). Two products in `R_q` give all `N` multipliers. -/
def laneKFC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q)) (c : RLin q N) :
    FormalCircuit q (Fin N → ELin q) :=
  (ringMulCircuit hq (negaTwRL (eqLoEltL idx Tβ 0)) c).andThen fun d0 =>
  (ringMulCircuit hq (negaTwRL (eqLoEltL idx Tβ 1)) c).mapOut fun d1 t =>
    ⟨twReadL d0 t, twReadL d1 t⟩

omit [Fact (Odd q)] in
/-- Over a table that evaluates to `eqVec β_lo`, the rows give `kCoeffLC c β_lo` on `c`'s value. -/
theorem laneKFC_sound [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q))
    (c : RLin q N) {βlo : Fin ℓ₀ → Fq2 q r} {env : Env q}
    (hβ : Tβ.map (fun e => (e.eval env : Fq2 q r)) = (eqVec βlo).toList) (n : ℕ)
    (h : (laneKFC hq idx Tβ c).Spec n env) (t : Fin N) :
    ((((laneKFC hq idx Tβ c).main.output n) t).eval env : Fq2 q r) =
      kCoeffLC idx (c.eval env) βlo t := by
  rw [laneKFC] at h ⊢
  obtain ⟨h₀, h₁⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
  have ha : ∀ b : Fin 2, (negaTwRL (eqLoEltL (μ := N) idx Tβ b)).eval env =
      negaTwRC fun j : Fin N => (eqLoC idx βlo j).coord b := fun b => by
    rw [eval_negaTwRL]
    congr 1
    funext j
    have hb := congrArg (fun x : RqC q N => x.coeff j) (eval_eqLoEltL (μ := N) r idx hβ b)
    simp only [RLin.eval, RqC.coeff_ofFn, eqLoEltC] at hb
    rw [hb]
    rfl
  have e₀ : ((ringMulCircuit hq (negaTwRL (eqLoEltL idx Tβ 0)) c).main.output n).eval env =
      negaTwRC (fun j => (eqLoC idx βlo j).re) * c.eval env := by
    rw [show (fun j => (eqLoC idx βlo j).re) = fun j => (eqLoC idx βlo j).coord 0 from rfl,
      ← ha 0]
    exact h₀
  have e₁ : ((ringMulCircuit hq (negaTwRL (eqLoEltL idx Tβ 1)) c).main.output
      ((ringMulCircuit hq (negaTwRL (eqLoEltL idx Tβ 0)) c).main.next n)).eval env =
      negaTwRC (fun j => (eqLoC idx βlo j).im) * c.eval env := by
    rw [show (fun j => (eqLoC idx βlo j).im) = fun j => (eqLoC idx βlo j).coord 1 from rfl,
      ← ha 1]
    exact h₁
  rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, kCoeffLC_eq_twRead]
  refine Fq2.ext' ?_ ?_
  · show (twReadL _ t).eval env = _
    rw [eval_twReadL, e₀]
  · show (twReadL _ t).eval env = _
    rw [eval_twReadL, e₁]

omit [Fact (Odd q)] in
theorem laneKFC_assumptions (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {Tβ : List (ELin q)} {c : RLin q N}
    {n : ℕ} (hTβ : ∀ e ∈ Tβ, e.DependsBelow n) (hc : c.DependsBelow n) :
    (laneKFC hq idx Tβ c).Assumptions n ∧
      ∀ t, ((laneKFC hq idx Tβ c).main.output n t).DependsBelow
        ((laneKFC hq idx Tβ c).main.next n) := by
  unfold laneKFC
  refine FormalCircuit.andThen_assume (D₁ := fun k m => RLin.DependsBelow k m)
    (D₂ := fun (K : Fin N → ELin q) m => ∀ t, ELin.DependsBelow (K t) m)
    (ringMulCircuit_assume hq (negaTwRL_depends (eqLoEltL_depends idx hTβ 0)) hc)
    fun d0 m hm hd0 => ?_
  obtain ⟨hA, hD⟩ := ringMulCircuit_assume hq
    (negaTwRL_depends (eqLoEltL_depends (μ := N) idx (fun e he => (hTβ e he).mono hm) 1))
    (fun i => (hc i).mono hm)
  have hle := (ringMulCircuit hq (negaTwRL (eqLoEltL idx Tβ 1)) c).le_next m
  refine ⟨hA, fun t => ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact ⟨twReadL_depends (fun i => (hd0 i).mono hle) t, twReadL_depends hD t⟩

omit [Fact (Odd q)] in
theorem laneKFC_noPre (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q)) (c : RLin q N) :
    (laneKFC hq idx Tβ c).NoPre :=
  FormalCircuit.andThen_noPre (ringMulCircuit_noPre hq _ _) fun _ m env =>
    ringMulCircuit_noPre hq (negaTwRL (eqLoEltL idx Tβ 1)) c m env

variable {s ℓ₁ : ℕ}

/-- DR-030's output multipliers `K'_l(t) = Σ_a ẽ_a(r, ρ) kCoeffLC(ω_{l+1,a}, β_lo, t)`,
`laneWtKC`, at the weights `ω` and the carried point `rc` of the input's linear equation and the
new point `ρ`, from the `eq` table `Tβ` over `β_lo`: `laneKFC` at each matrix claim's weight,
`ẽ` over the whole point (`eTildeFC`), then two products per multiplier. -/
def laneWtKFC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q))
    (ω : Fin ((s + 1) * 2) → RLin q N) (rc ρ : Fin (ℓ₀ + ℓ₁) → ELin q) :
    FormalCircuit q (Fin s → Fin N → ELin q) :=
  (listFC (List.ofFn fun i : Fin (s * 2) => laneKFC hq idx Tβ
    (ω (finProdFinEquiv ((finProdFinEquiv.symm i).1.succ, (finProdFinEquiv.symm i).2))))).andThen
    fun Ks =>
  (eTildeFC r rc ρ).andThen fun eT =>
  (listFC (List.ofFn fun i : Fin (s * N) => dotFC r (List.ofFn fun a : Fin 2 =>
    ((Ks.getD (finProdFinEquiv ((finProdFinEquiv.symm i).1, a)) fun _ => ELin.zero)
      (finProdFinEquiv.symm i).2, eT a)))).mapOut fun D l t =>
    D.getD (finProdFinEquiv (l, t)) ELin.zero

/-- Over a table that evaluates to `eqVec β_lo`, with `ω` and `rc` at the weights and the point of
a linear accumulator equation `L`, the rows give `laneWtKC` at `L` and `ρ`. -/
theorem laneWtKFC_sound [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (Tβ : List (ELin q)) (ω : Fin ((s + 1) * 2) → RLin q N) (rc ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (L : Protocols.AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
    (βlo : Fin ℓ₀ → Fq2 q r) (n : ℕ) (env : Env q)
    (hTβ : Tβ.map (fun p => (p.eval env : Fq2 q r)) = (eqVec βlo).toList)
    (hω : ∀ i, (ω i).eval env = L.ω i) (hrc : ∀ j, ((rc j).eval env : Fq2 q r) = L.r j)
    (h : (laneWtKFC r hq idx Tβ ω rc ρ).Spec n env) (l : Fin s) (t : Fin N) :
    (((laneWtKFC r hq idx Tβ ω rc ρ).main.output n l t).eval env : Fq2 q r) =
      laneWtKC idx L βlo (fun j => (ρ j).eval env) l t := by
  have hr : (fun j => ((rc j).eval env : Fq2 q r)) = L.r := funext hrc
  unfold laneWtKFC at h ⊢
  refine FormalCircuit.andThen_value (P := fun Ks : List (Fin N → ELin q) =>
      Ks.map (fun K t => ((K t).eval env : Fq2 q r)) = List.ofFn fun i : Fin (s * 2) => fun t =>
        kCoeffLC idx (L.ω (finProdFinEquiv ((finProdFinEquiv.symm i).1.succ,
          (finProdFinEquiv.symm i).2))) βlo t)
    (Q := fun K' : Fin s → Fin N → ELin q => ((K' l t).eval env : Fq2 q r) =
      laneWtKC idx L βlo (fun j => (ρ j).eval env) l t)
    (fun m hm => listFC_sound (fun K t => ((K t).eval env : Fq2 q r)) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        funext t
        rw [laneKFC_sound r hq idx _ _ hTβ m' hs, hω]) hm)
    (fun Ks m hKs h => ?_) h
  refine FormalCircuit.andThen_value (P := fun eT : Fin 2 → ELin q => ∀ a,
      ((eT a).eval env : Fq2 q r) = eTildeC (fun j => (rc j).eval env) (fun j => (ρ j).eval env) a)
    (Q := fun K' : Fin s → Fin N → ELin q => ((K' l t).eval env : Fq2 q r) =
      laneWtKC idx L βlo (fun j => (ρ j).eval env) l t)
    (fun m hm => eTildeFC_sound r rc _ m env hm) (fun eT m heT h => ?_) h
  have hKl : Ks.length = s * 2 := by
    rw [← List.length_map (f := fun K t => ((K t).eval env : Fq2 q r)), hKs, List.length_ofFn]
  have hKget : ∀ (i : Fin (s * 2)) (t : Fin N),
      (((Ks.getD i fun _ => ELin.zero) t).eval env : Fq2 q r) =
        kCoeffLC idx (L.ω (finProdFinEquiv ((finProdFinEquiv.symm i).1.succ,
          (finProdFinEquiv.symm i).2))) βlo t := fun i t => by
    rw [List.getD_eq_getElem _ _ (by rw [hKl]; exact i.isLt)]
    have := congrFun (getElem_of_map_eq hKs i (by rw [hKl]; exact i.isLt)) t
    rw [List.getElem_ofFn] at this
    exact this
  have hD := listFC_sound (fun p : ELin q => (p.eval env : Fq2 q r)) _
    (List.ofFn fun i : Fin (s * N) => laneWtKC idx L βlo (fun j => (ρ j).eval env)
      (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2) (by simp) m env
    (fun j hj m' hs => by
      simp only [List.getElem_ofFn] at hs ⊢
      rw [dotFC_sound r _ m' env hs, List.map_ofFn, List.sum_ofFn, laneWtKC]
      refine Finset.sum_congr rfl fun a _ => ?_
      simp only [Function.comp]
      rw [hKget, Equiv.symm_apply_apply, heT, hr, mul_comm]) h
  have hDl : ((listFC (List.ofFn fun i : Fin (s * N) => dotFC r (List.ofFn fun a : Fin 2 =>
      ((Ks.getD (finProdFinEquiv ((finProdFinEquiv.symm i).1, a)) fun _ => ELin.zero)
        (finProdFinEquiv.symm i).2, eT a)))).main.output m).length = s * N := by
    rw [listFC_length, List.length_ofFn]
  rw [FormalCircuit.mapOut_output,
    eval_getD_of_map r env hD _ (by rw [hDl]; exact (finProdFinEquiv (l, t)).isLt),
    List.getElem_ofFn]
  simp only [Fin.eta, Equiv.symm_apply_apply]

theorem laneWtKFC_assumptions (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {Tβ : List (ELin q)}
    {ω : Fin ((s + 1) * 2) → RLin q N} {rc ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {n : ℕ}
    (hTβ : ∀ p ∈ Tβ, p.DependsBelow n) (hω : ∀ i, (ω i).DependsBelow n)
    (hrc : ∀ j, (rc j).DependsBelow n) (hρ : ∀ j, (ρ j).DependsBelow n) :
    (laneWtKFC r hq idx Tβ ω rc ρ).Assumptions n ∧
      ∀ l t, ((laneWtKFC r hq idx Tβ ω rc ρ).main.output n l t).DependsBelow
        ((laneWtKFC r hq idx Tβ ω rc ρ).main.next n) := by
  unfold laneWtKFC
  refine FormalCircuit.andThen_assume
    (D₁ := fun Ks m => ∀ K ∈ Ks, ∀ t, ELin.DependsBelow (K t) m)
    (D₂ := fun (K' : Fin s → Fin N → ELin q) m => ∀ l t, ELin.DependsBelow (K' l t) m)
    (listFC_assumptions (fun (K : Fin N → ELin q) m => ∀ t, ELin.DependsBelow (K t) m)
      (fun _ _ _ h hm t => (h t).mono hm) _ n fun c hc m hm => ?_) fun Ks m₁ hm₁ hKs => ?_
  · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact laneKFC_assumptions hq idx (fun p hp => (hTβ p hp).mono hm)
      (fun j => (hω _ j).mono hm)
  refine FormalCircuit.andThen_assume (D₁ := fun eT m => ∀ a, ELin.DependsBelow (eT a) m)
    (D₂ := fun (K' : Fin s → Fin N → ELin q) m => ∀ l t, ELin.DependsBelow (K' l t) m)
    (eTildeFC_assumptions r rc _ m₁ fun j => ⟨(hrc j).mono hm₁, (hρ _).mono hm₁⟩)
    fun eT m₂ hm₂ heT => ?_
  have hKget : ∀ (i : ℕ) (t : Fin N),
      ((Ks.getD i fun _ => ELin.zero) t).DependsBelow m₁ := fun i t => by
    by_cases hi : i < Ks.length
    · rw [List.getD_eq_getElem _ _ hi]
      exact hKs _ (List.getElem_mem hi) t
    · rw [List.getD_eq_default _ _ (by omega)]
      exact ELin.dependsBelow_zero m₁
  obtain ⟨hA, hD⟩ := listFC_assumptions (fun o m => ELin.DependsBelow o m)
    (fun _ _ _ h hm => h.mono hm) (List.ofFn fun i : Fin (s * N) => dotFC r
      (List.ofFn fun a : Fin 2 => ((Ks.getD (finProdFinEquiv ((finProdFinEquiv.symm i).1, a))
        fun _ => ELin.zero) (finProdFinEquiv.symm i).2, eT a))) m₂
    fun c hc m hm => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
      exact dotFC_assumptions r _ m fun p hp => by
        obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hp
        exact ⟨(hKget _ _).mono (by omega), (heT a).mono hm⟩
  refine ⟨hA, fun l t => ?_⟩
  rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next]
  exact getD_depends hD _

theorem laneWtKFC_noPre (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q))
    (ω : Fin ((s + 1) * 2) → RLin q N) (rc ρ : Fin (ℓ₀ + ℓ₁) → ELin q) :
    (laneWtKFC r hq idx Tβ ω rc ρ).NoPre := by
  unfold laneWtKFC
  refine FormalCircuit.andThen_noPre (listFC_noPre_ofFn _ fun _ => laneKFC_noPre hq idx _ _)
    fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => eTildeFC_pre r _ _ m env) fun _ => ?_
  exact fun m env => listFC_noPre_ofFn _ (fun _ m' env' => dotFC_pre r _ m' env') m env

/-- The output multipliers' prover makes every row hold, and changes only its own columns. -/
theorem laneWtKFC_complete (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {Tβ : List (ELin q)}
    {ω : Fin ((s + 1) * 2) → RLin q N} {rc ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {n : ℕ}
    (hTβ : ∀ p ∈ Tβ, p.DependsBelow n) (hω : ∀ i, (ω i).DependsBelow n)
    (hrc : ∀ j, (rc j).DependsBelow n) (hρ : ∀ j, (ρ j).DependsBelow n) (env : Env q) :
    AgreesOutside env (fill ((laneWtKFC r hq idx Tβ ω rc ρ).main.ops n) env) n
        (width ((laneWtKFC r hq idx Tβ ω rc ρ).main.ops n)) ∧
      RowsHold (fill ((laneWtKFC r hq idx Tβ ω rc ρ).main.ops n) env)
        (rows ((laneWtKFC r hq idx Tβ ω rc ρ).main.ops n)) :=
  (laneWtKFC r hq idx Tβ ω rc ρ).complete n env
    (laneWtKFC_assumptions r hq idx hTβ hω hrc hρ).1 (laneWtKFC_noPre r hq idx Tβ ω rc ρ n env)

omit [Fact (Odd q)] [NeZero N] in
/-- `μ'_0`, `laneWt0C`, is DR-027's `accWtC` at `l = 0` on the first two weights and the carried
point's last `ℓ₁` coordinates. -/
theorem laneWt0C_eq_accWtC [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (L : Protocols.AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) :
    laneWt0C idx L βlo ρ = accWtC (s := 0) idx
      ⟨fun j => L.r (Fin.natAdd ℓ₀ j), fun i => L.ω (Fin.castLE (by
        have := Nat.mul_le_mul_right 2 (Nat.le_add_left 1 s); omega) i), 0, 0⟩ βlo ρ 0 := by
  rw [laneWt0C, accWtC]
  refine Finset.sum_congr rfl fun a _ => ?_
  congr 3

end KVec

end ProtogaLattice.Exec.Circuit
