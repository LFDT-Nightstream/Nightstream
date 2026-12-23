import ProtogaLattice.Implementation.Circuits.Lane.Final
import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStepSpec
import ProtogaLattice.Implementation.Folding.Lane.Computation.Rounds

/-!
# The refresh step's checks on the lane cube, as formal circuits

Decision record: `paper/decisions/DR-020-refresh.md`, sections 2 and 3, as the light step's
`Implementation.Circuits.Lane.Final`. The refresh verifier checks that the children's commitments
recombine to the accumulator's, runs the sum-check's claims from `γ² v_acc` through the round
messages, compares the last with `laneRefreshFinalVC` on the values, and checks `λ⃗` for the fresh
input and every child: `recomb d π.cms = st.acc.cm` and `laneRefreshHolds`.

* `ELin.sum`, `RLin.smul`, `parentL`, `recombL`: sums and constant multiples of forms, which cost
  no row; the parent's last reading `∑_j d^j v_{j,s+1}` and the recombination `∑_j d^j cm_j`.
* `condEqsFC`: `e = 0` or `x = y` on a list of pairs, one row each. `recombCheckFC`: the
  recombination's coefficients equal to the accumulator commitment's, enabled by `e`
  (`recombCheckFC_sound`, `recombCheckFC_pre`).
* `refreshNcFC`: the refresh's extra term `θ eq(ρ, α) ∑_j θ^j NC(v_{j,0})`, the sum by Horner's
  rule (`refreshNcFC_sound`).
* `lamChecksFC`: the check of `λ⃗` on a list of instances, enabled by `e`.
* `laneRefreshCheckFC`: the light step's values (`laneValuesFC`) on the fresh input and the
  parent's last reading, the extra term, then, enabled by `e`, the last claim equal to the final
  value and the checks of `λ⃗`. Its result is the output's multipliers `(μ_0, K)`.
  `laneRefreshCheckFC_sound`: with `e ≠ 0` its rows give `laneRefreshHolds`.
  `laneRefreshCheckFC_pre`: its precondition holds when `e = 0` or `laneRefreshHolds` accepts.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

variable {q : ℕ} [NeZero q]

/-! ## Sums and constant multiples of forms -/

section Linear

variable (r : ℕ) {N K κ : ℕ}

/-- The sum of a list of elements of `E`, with no row. -/
def ELin.sum (xs : List (ELin q)) : ELin q :=
  xs.foldr ELin.add ELin.zero

theorem ELin.eval_sum (env : Env q) : ∀ xs : List (ELin q),
    ((ELin.sum xs).eval env : Fq2 q r) = (xs.map fun x => (x.eval env : Fq2 q r)).sum
  | [] => ELin.eval_zero env
  | x :: xs => by
    rw [ELin.sum, List.foldr_cons, ELin.eval_add, List.map_cons, List.sum_cons, ← ELin.sum,
      ELin.eval_sum env xs]

theorem ELin.dependsBelow_sum {n : ℕ} : ∀ xs : List (ELin q),
    (∀ x ∈ xs, x.DependsBelow n) → (ELin.sum xs).DependsBelow n
  | [], _ => ELin.dependsBelow_zero n
  | x :: xs, h => (h x (List.mem_cons_self ..)).add
      (ELin.dependsBelow_sum xs fun y hy => h y (List.mem_cons_of_mem _ hy))

/-- `c x` on every coefficient of a ring element, for a constant `c ∈ F_q`, with no row. -/
def RLin.smul (c : Fin q) (x : RLin q N) : RLin q N :=
  fun i => Lin.smul c (x i)

theorem RLin.eval_smul (c : Fin q) (x : RLin q N) (env : Env q) :
    (RLin.smul c x).eval env = Exec.RqC.scale c (x.eval env) := by
  simp only [RLin.eval, RLin.smul, Exec.RqC.scale, Lin.eval_smul, RqC.coeff_ofFn]

theorem RLin.DependsBelow.smul {x : RLin q N} {n : ℕ} (c : Fin q) (hx : x.DependsBelow n) :
    (RLin.smul c x).DependsBelow n :=
  fun i => (hx i).smul c

/-- The parent's value `∑_j d^j v_j` of the children's values `v_j`, with no row. -/
def parentL (d : ℕ) (v : Fin K → ELin q) : ELin q :=
  ELin.sum (List.ofFn fun j : Fin K => ELin.smul (Fin.ofNat q (d ^ (j : ℕ))) (v j))

theorem eval_parentL [Fact q.Prime] [Fact (NonSquare q r)] (d : ℕ) (v : Fin K → ELin q)
    (env : Env q) :
    ((parentL d v).eval env : Fq2 q r) = ∑ j : Fin K, (d : Fq2 q r) ^ (j : ℕ) * (v j).eval env := by
  rw [parentL, ELin.eval_sum, List.map_ofFn, List.sum_ofFn]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Function.comp_apply, ELin.eval_smul, ofBase_ofNat_fq2, Nat.cast_pow]

theorem parentL_depends {d : ℕ} {v : Fin K → ELin q} {n : ℕ} (hv : ∀ j, (v j).DependsBelow n) :
    (parentL d v).DependsBelow n :=
  ELin.dependsBelow_sum _ fun x hx => by
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hx
    exact (hv j).smul _

/-- The recombination `∑_j d^j cm_j` of the children's commitments, with no row. -/
def recombL (d : ℕ) (cms : Fin K → Fin κ → RLin q N) : Fin κ → RLin q N :=
  fun i => RLin.sum (List.ofFn fun j : Fin K => RLin.smul (Fin.ofNat q (d ^ (j : ℕ))) (cms j i))

theorem scale_ofNat [Fact (1 < q)] [NeZero N] (n : ℕ) (x : RqC q N) :
    Exec.RqC.scale (Fin.ofNat q n) x = (n : RqC q N) * x :=
  RqC.toRq_injective (by
    rw [RqC.toRq_scale, toZ_ofNat, map_natCast, RqC.toRq_mul, RqC.toRq_natCast])

theorem eval_recombL [Fact (1 < q)] [NeZero N] (d : ℕ) (cms : Fin K → Fin κ → RLin q N)
    (env : Env q) :
    (fun i => (recombL d cms i).eval env) = recomb d fun j i => (cms j i).eval env := by
  funext i
  simp only [recombL, RLin.eval_sum, List.map_ofFn, List.sum_ofFn, Function.comp_apply,
    RLin.eval_smul, scale_ofNat, recomb, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    Nat.cast_pow]

theorem recombL_depends {d : ℕ} {cms : Fin K → Fin κ → RLin q N} {n : ℕ}
    (h : ∀ j i, (cms j i).DependsBelow n) (i : Fin κ) : (recombL d cms i).DependsBelow n :=
  RLin.dependsBelow_sum _ fun x hx => by
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hx
    exact (h j i).smul _

end Linear

/-! ## Equalities enabled by `e` -/

section CondEqs

variable [Fact q.Prime]

/-- `e = 0` or `x = y` for every pair of `ps`: the row `e · (x − y) = 0` each. -/
def condEqsFC (e : Lin q) : List (Lin q × Lin q) → FormalCircuit q Unit
  | [] => FormalCircuit.pureFC ()
  | p :: ps => (condEqCircuit e p.1 p.2).andThen fun _ => condEqsFC e ps

theorem condEqsFC_sound (e : Lin q) : ∀ (ps : List (Lin q × Lin q)) (n : ℕ) (env : Env q),
    (condEqsFC e ps).Spec n env → e.eval env ≠ 0 → ∀ p ∈ ps, p.1.eval env = p.2.eval env
  | [], _, _, _, _, _, hp => absurd hp List.not_mem_nil
  | p :: ps, n, env, h, he, p', hp' => by
    rw [condEqsFC] at h
    rcases List.mem_cons.mp hp' with rfl | hp'
    · exact h.1.resolve_left he
    · exact condEqsFC_sound e ps _ env h.2 he p' hp'

theorem condEqsFC_assumptions {e : Lin q} : ∀ (ps : List (Lin q × Lin q)) (n : ℕ),
    e.DependsBelow n → (∀ p ∈ ps, p.1.DependsBelow n ∧ p.2.DependsBelow n) →
      (condEqsFC e ps).Assumptions n
  | [], _, _, _ => trivial
  | p :: ps, n, he, hp => by
    rw [condEqsFC]
    have h := hp p (List.mem_cons_self ..)
    exact ⟨condEqCircuit_assumptions he h.1 h.2,
      condEqsFC_assumptions ps _ he fun p' hp' => hp p' (List.mem_cons_of_mem _ hp')⟩

theorem condEqsFC_pre {e : Lin q} : ∀ (ps : List (Lin q × Lin q)) (n : ℕ) (env : Env q),
    (e.eval env = 0 ∨ ∀ p ∈ ps, p.1.eval env = p.2.eval env) → (condEqsFC e ps).Pre n env
  | [], _, _, _ => trivial
  | p :: ps, n, env, h => by
    rw [condEqsFC]
    exact ⟨h.imp_right fun h => h p (List.mem_cons_self ..),
      condEqsFC_pre ps _ env (h.imp_right fun h p' hp' => h p' (List.mem_cons_of_mem _ hp'))⟩

variable {N K κ : ℕ}

/-- The pairs of the recombination check: each coefficient of `∑_j d^j cm_j` with the
accumulator commitment's. -/
def recombPairs (d : ℕ) (cms : Fin K → Fin κ → RLin q N) (cm : Fin κ → RLin q N) :
    List (Lin q × Lin q) :=
  (List.ofFn fun i : Fin κ => List.ofFn fun t : Fin N => (recombL d cms i t, cm i t)).flatten

omit [Fact q.Prime] in
theorem mem_recombPairs {d : ℕ} {cms : Fin K → Fin κ → RLin q N} {cm : Fin κ → RLin q N}
    {p : Lin q × Lin q} : p ∈ recombPairs d cms cm ↔ ∃ i t, (recombL d cms i t, cm i t) = p := by
  simp only [recombPairs, List.mem_flatten, List.mem_ofFn]
  constructor
  · rintro ⟨l, ⟨i, rfl⟩, hp⟩
    obtain ⟨t, rfl⟩ := List.mem_ofFn.mp hp
    exact ⟨i, t, rfl⟩
  · rintro ⟨i, t, rfl⟩
    exact ⟨_, ⟨i, rfl⟩, List.mem_ofFn.mpr ⟨t, rfl⟩⟩

/-- The refresh verifier's recombination check, enabled by `e`: `e = 0` or
`∑_j d^j cm_j = cm`, one row a coefficient. -/
def recombCheckFC (e : Lin q) (d : ℕ) (cms : Fin K → Fin κ → RLin q N) (cm : Fin κ → RLin q N) :
    FormalCircuit q Unit :=
  condEqsFC e (recombPairs d cms cm)

/-- With `e ≠ 0`, the check's rows give `recomb d cms = cm` on the values. -/
theorem recombCheckFC_sound [NeZero N] (e : Lin q) (d : ℕ) (cms : Fin K → Fin κ → RLin q N)
    (cm : Fin κ → RLin q N) (n : ℕ) (env : Env q) (h : (recombCheckFC e d cms cm).Spec n env)
    (he : e.eval env ≠ 0) :
    recomb d (fun j i => (cms j i).eval env) = fun i => (cm i).eval env := by
  have : Fact (1 < q) := ⟨(Fact.out : q.Prime).one_lt⟩
  rw [← eval_recombL]
  funext i
  refine congrArg RqC.ofFn (funext fun t => ?_)
  exact condEqsFC_sound e _ n env h he _ (mem_recombPairs.mpr ⟨i, t, rfl⟩)

theorem recombCheckFC_assumptions {e : Lin q} {d : ℕ} {cms : Fin K → Fin κ → RLin q N}
    {cm : Fin κ → RLin q N} {n : ℕ} (he : e.DependsBelow n)
    (hcms : ∀ j i, (cms j i).DependsBelow n) (hcm : ∀ i, (cm i).DependsBelow n) :
    (recombCheckFC e d cms cm).Assumptions n :=
  condEqsFC_assumptions _ n he fun p hp => by
    obtain ⟨i, t, rfl⟩ := mem_recombPairs.mp hp
    exact ⟨recombL_depends hcms i t, hcm i t⟩

/-- The check's precondition holds when it is off or the children's commitments recombine to
`cm` on the values. -/
theorem recombCheckFC_pre [NeZero N] {e : Lin q} {d : ℕ} {cms : Fin K → Fin κ → RLin q N}
    {cm : Fin κ → RLin q N} (n : ℕ) (env : Env q)
    (h : e.eval env = 0 ∨
      recomb d (fun j i => (cms j i).eval env) = fun i => (cm i).eval env) :
    (recombCheckFC e d cms cm).Pre n env := by
  have : Fact (1 < q) := ⟨(Fact.out : q.Prime).one_lt⟩
  refine condEqsFC_pre _ n env (h.imp_right fun h p hp => ?_)
  obtain ⟨i, t, rfl⟩ := mem_recombPairs.mp hp
  rw [← eval_recombL] at h
  have hi := congrArg (fun x : RqC q N => x.coeff t) (congrFun h i)
  simpa only [RLin.eval, RqC.coeff_ofFn] using hi

end CondEqs

/-! ## A list of circuits whose preconditions read only earlier columns -/

/-- The precondition of a list of circuits, when each one's holds at every assignment that agrees
with `env` below the list's start. -/
theorem listFC_pre_of_agree {α : Type} : ∀ (cs : List (FormalCircuit q α)) (n m : ℕ)
    (env env' : Env q), n ≤ m → (∀ i < n, env' i = env i) →
    (∀ c ∈ cs, ∀ k, n ≤ k → c.Assumptions k) →
    (∀ c ∈ cs, ∀ k E, n ≤ k → (∀ i < n, E i = env i) → c.Pre k E) → (listFC cs).Pre m env'
  | [], _, _, _, _, _, _, _, _ => trivial
  | c :: cs, n, m, env, env', hm, hag, hA, hp => by
    rw [listFC]
    have hc := hp c (List.mem_cons_self ..) m env' hm hag
    obtain ⟨hag', -⟩ := c.complete m env' (hA c (List.mem_cons_self ..) m hm) hc
    exact ⟨hc, listFC_pre_of_agree cs n _ env _ (hm.trans (c.le_next m))
      (fun i hi => (hag' i (Or.inl (by omega))).trans (hag i hi))
      (fun c' hc' => hA c' (List.mem_cons_of_mem _ hc'))
      fun c' hc' => hp c' (List.mem_cons_of_mem _ hc')⟩

variable [Fact (Odd q)] (r : ℕ)

/-! ## The refresh's extra term -/

section Nc

theorem upoly_eval_ofFn {E : Type} [CommRing E] (θ : E) : ∀ {k : ℕ} (f : Fin k → E),
    UPoly.eval θ ⟨List.ofFn f⟩ = ∑ i : Fin k, θ ^ (i : ℕ) * f i
  | 0, _ => rfl
  | k + 1, f => by
    have ih := upoly_eval_ofFn θ fun i => f i.succ
    rw [UPoly.eval] at ih ⊢
    rw [List.ofFn_succ, List.foldr_cons, ih, Fin.sum_univ_succ, Finset.mul_sum]
    simp only [Fin.val_zero, pow_zero, one_mul, Fin.val_succ, pow_succ']
    congr 1
    exact Finset.sum_congr rfl fun i _ => (mul_assoc _ _ _).symm

variable {ℓ K : ℕ}

/-- DR-020's extra term of the refresh's final check, `θ eq(ρ, α) ∑_j θ^j NC(y_j)`: equation (6)
on each child's value, Horner's rule in `θ`, `eq(α, ρ)` and two products. -/
def refreshNcFC (b : ℕ) (α ρ : Fin ℓ → ELin q) (θ : ELin q) (y : Fin K → ELin q) :
    FormalCircuit q (ELin q) :=
  (listFC (List.ofFn fun j => ncFC r b (y j))).andThen fun ncs =>
  (hornerFC r θ ncs).andThen fun h =>
  (eqFC r (List.ofFn fun j => (α j, ρ j))).andThen fun eq =>
  (eMulCircuit r eq h).andThen fun eh => eMulCircuit r θ eh

theorem refreshNcFC_sound [Fact q.Prime] [Fact (NonSquare q r)] (b : ℕ) (α ρ : Fin ℓ → ELin q)
    (θ : ELin q) (y : Fin K → ELin q) (n : ℕ) (env : Env q)
    (h : (refreshNcFC r b α ρ θ y).Spec n env) :
    (((refreshNcFC r b α ρ θ y).main.output n).eval env : Fq2 q r) =
      θ.eval env * (eqVal (fun j => (α j).eval env) (fun j => (ρ j).eval env) *
        ncTheta b (θ.eval env) fun j => (y j).eval env) := by
  unfold refreshNcFC at h ⊢
  refine andThen_eval r (fun ncs : List (ELin q) => ncs.map (fun p => (p.eval env : Fq2 q r)) =
      List.ofFn fun j : Fin K => ncTheta b 1 fun _ : Fin 1 => ((y j).eval env : Fq2 q r))
    (fun m hm => listFC_sound (fun p : ELin q => (p.eval env : Fq2 q r)) _ _ (by simp) m env
      (fun j hj m' hs => by
        simp only [List.getElem_ofFn] at hs ⊢
        exact ncFC_sound r b _ m' env hs) hm)
    (fun ncs m hncs h => ?_) h
  refine andThen_eval r (fun hv : ELin q => (hv.eval env : Fq2 q r) =
      ncTheta b (θ.eval env) fun j => (y j).eval env)
    (fun m hm => by
      rw [hornerFC_sound r θ ncs m env hm, hncs, upoly_eval_ofFn]
      simp only [ncTheta, Fin.sum_univ_one, Fin.val_zero, pow_zero, one_mul])
    (fun hv m hhv h => ?_) h
  refine andThen_eval r (fun e : ELin q => (e.eval env : Fq2 q r) =
      eqVal (fun j => (α j).eval env) (fun j => (ρ j).eval env))
    (fun m hm => eq_sound r α ρ m env hm) (fun e m he h => ?_) h
  refine andThen_eval r (fun eh : ELin q => (eh.eval env : Fq2 q r) = e.eval env * hv.eval env)
    (fun m hm => eMulCircuit_sound r hm) (fun eh m heh h => ?_) h
  rw [eMulCircuit_sound r h, heh, he, hhv]

theorem refreshNcFC_assumptions (b : ℕ) {α ρ : Fin ℓ → ELin q} {θ : ELin q}
    {y : Fin K → ELin q} {n : ℕ} (hα : ∀ j, (α j).DependsBelow n)
    (hρ : ∀ j, (ρ j).DependsBelow n) (hθ : θ.DependsBelow n) (hy : ∀ j, (y j).DependsBelow n) :
    (refreshNcFC r b α ρ θ y).Assumptions n ∧
      ((refreshNcFC r b α ρ θ y).main.output n).DependsBelow
        ((refreshNcFC r b α ρ θ y).main.next n) := by
  unfold refreshNcFC
  refine FormalCircuit.andThen_assume (D₂ := fun o m => ELin.DependsBelow o m)
    (D₁ := fun ncs m => ∀ p ∈ ncs, ELin.DependsBelow p m)
    (listFC_assumptions (fun o m => ELin.DependsBelow o m) (fun _ _ _ h hm => h.mono hm) _ n
      fun c hc m hm => by
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hc
        exact ncFC_assumptions r b ((hy j).mono hm)) fun ncs m₁ hm₁ hncs => ?_
  refine FormalCircuit.andThen_assume (D₂ := fun o m => ELin.DependsBelow o m)
    (D₁ := fun o m => ELin.DependsBelow o m)
    (hornerFC_assumptions r θ ncs m₁ (hθ.mono hm₁) hncs) fun hv m₂ hm₂ hhv => ?_
  refine FormalCircuit.andThen_assume (D₂ := fun o m => ELin.DependsBelow o m)
    (D₁ := fun o m => ELin.DependsBelow o m ∧ ELin.DependsBelow hv m)
    ⟨(eqFC_assumptions r _ m₂ fun p hp => by
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
        exact ⟨(hα j).mono (by omega), (hρ j).mono (by omega)⟩).1,
      (eqFC_assumptions r _ m₂ fun p hp => by
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
        exact ⟨(hα j).mono (by omega), (hρ j).mono (by omega)⟩).2,
      hhv.mono (FormalCircuit.le_next _ _)⟩ fun e m₃ hm₃ he => ?_
  refine FormalCircuit.andThen_assume (D₂ := fun o m => ELin.DependsBelow o m)
    (D₁ := fun o m => ELin.DependsBelow o m) (eMulCircuit_assume r he.1 he.2)
    fun eh m₄ hm₄ heh => ?_
  exact eMulCircuit_assume r (hθ.mono (by omega)) heh

theorem refreshNcFC_noPre (b : ℕ) (α ρ : Fin ℓ → ELin q) (θ : ELin q) (y : Fin K → ELin q) :
    (refreshNcFC r b α ρ θ y).NoPre := by
  unfold refreshNcFC
  refine FormalCircuit.andThen_noPre (listFC_noPre_ofFn _ fun _ m env => prodFC_pre r _ m env)
    fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => hornerFC_pre r _ _ m env) fun _ => ?_
  refine FormalCircuit.andThen_noPre (fun m env => eqFC_pre r _ m env) fun _ => ?_
  exact FormalCircuit.andThen_noPre (eMulCircuit_noPre r _ _) fun _ => eMulCircuit_noPre r _ _

end Nc

/-! ## The checks of `λ⃗` on a list of instances -/

section Lams

variable {ℓ J N : ℕ} [Fact q.Prime] [NeZero N]

/-- DR-027's check of `λ⃗`, enabled by `e`, on every instance `(v, Ŷ)` of `vs`. -/
def lamChecksFC (bits : Fin J ↪ (Fin ℓ → Bool)) (T : List (ELin q)) (e : Lin q)
    (vs : List ((Fin J → ELin q) × (Fin 2 → RLin q N))) : FormalCircuit q Unit :=
  (listFC (vs.map fun p => lamCheckFC r bits T e p.1 p.2)).mapOut fun _ => ()

theorem lamChecksFC_sound [Fact (NonSquare q r)] (bits : Fin J ↪ (Fin ℓ → Bool))
    (T : List (ELin q)) (e : Lin q) (vs : List ((Fin J → ELin q) × (Fin 2 → RLin q N)))
    (lam : Fin ℓ → Fq2 q r) (n : ℕ) (env : Env q)
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec lam).toList)
    (h : (lamChecksFC r bits T e vs).Spec n env) (he : e.eval env ≠ 0) :
    ∀ p ∈ vs, (ctRC fun a => (p.2 a).eval env : Fq2 q r) =
      ∑ k, eqVal lam (cube (bits k)) * (p.1 k).eval env := by
  intro p hp
  obtain ⟨m, hs⟩ := listFC_spec _ h _ (List.mem_map.mpr ⟨p, hp, rfl⟩)
  exact lamCheckFC_sound r bits T e p.1 p.2 lam m env hT hs he

theorem lamChecksFC_assumptions {bits : Fin J ↪ (Fin ℓ → Bool)} {T : List (ELin q)} {e : Lin q}
    {vs : List ((Fin J → ELin q) × (Fin 2 → RLin q N))} {n : ℕ}
    (hT : ∀ p ∈ T, p.DependsBelow n)
    (hvs : ∀ p ∈ vs, (∀ k, (p.1 k).DependsBelow n) ∧ ∀ a t, (p.2 a t).DependsBelow n)
    (he : e.DependsBelow n) : (lamChecksFC r bits T e vs).Assumptions n :=
  (listFC_assumptions (fun _ _ => True) (fun _ _ _ _ _ => trivial) _ n fun c hc m hm => by
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hc
    exact ⟨lamCheckFC_assumptions r (fun x hx => (hT x hx).mono hm)
      (fun k => ((hvs p hp).1 k).mono hm) (fun a t => ((hvs p hp).2 a t).mono hm) (he.mono hm),
      trivial⟩).1

/-- The checks' precondition holds when they are off, or when every instance's claim is its
values' stack: each check's prover changes no input. -/
theorem lamChecksFC_pre [Fact (NonSquare q r)] {bits : Fin J ↪ (Fin ℓ → Bool)}
    {T : List (ELin q)} {e : Lin q} {vs : List ((Fin J → ELin q) × (Fin 2 → RLin q N))}
    {lam : Fin ℓ → Fq2 q r} {n : ℕ} (hTd : ∀ p ∈ T, p.DependsBelow n)
    (hvs : ∀ p ∈ vs, (∀ k, (p.1 k).DependsBelow n) ∧ ∀ a t, (p.2 a t).DependsBelow n)
    (he : e.DependsBelow n) (env : Env q)
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec lam).toList)
    (hh : e.eval env = 0 ∨ ∀ p ∈ vs, (ctRC fun a => (p.2 a).eval env : Fq2 q r) =
      ∑ k, eqVal lam (cube (bits k)) * (p.1 k).eval env) :
    (lamChecksFC r bits T e vs).Pre n env := by
  refine listFC_pre_of_agree _ n n env env le_rfl (fun _ _ => rfl) (fun c hc k hk => ?_)
    fun c hc k E hk hag => ?_
  · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hc
    exact lamCheckFC_assumptions r (fun x hx => (hTd x hx).mono hk)
      (fun k' => ((hvs p hp).1 k').mono hk) (fun a t => ((hvs p hp).2 a t).mono hk) (he.mono hk)
  · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hc
    have hTE : T.map (fun x => (x.eval E : Fq2 q r)) = (eqVec lam).toList := by
      rw [← hT]
      exact List.map_congr_left fun x hx => eLin_eval_agree r (hTd x hx) hag
    refine lamCheckFC_pre r (fun x hx => (hTd x hx).mono hk)
      (fun k' => ((hvs p hp).1 k').mono hk) (fun a t => ((hvs p hp).2 a t).mono hk) (he.mono hk)
      E hTE ?_
    rw [show e.eval E = e.eval env from he _ _ hag,
      show (fun a => (p.2 a).eval E) = fun a => (p.2 a).eval env from
        funext fun a => rLin_eval_agree ((hvs p hp).2 a) hag]
    simp only [fun k' => eLin_eval_agree r ((hvs p hp).1 k') hag]
    exact hh.imp_right fun h => h p hp

end Lams

/-! ## The check -/

section Check

variable {N κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M K : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))

/-- The instances whose claims the refresh checks: the fresh input, then each child. -/
def refreshInstances (vf : Fin (s + 2) → ELin q) (vc : Fin K → Fin (s + 2) → ELin q)
    (Yf : Fin 2 → RLin q N) (Yc : Fin K → Fin 2 → RLin q N) :
    List ((Fin (s + 2) → ELin q) × (Fin 2 → RLin q N)) :=
  (vf, Yf) :: List.ofFn fun j => (vc j, Yc j)

/-- The refresh verifier's check, `laneRefreshHolds`, enabled by `e`: the light step's values on
the fresh input's readings and the parent's last reading `∑_j d^j v_{j,s+1}`, the extra term
`θ eq(ρ, α) ∑_j θ^j NC(v_{j,0})`, then `e = 0` or the last claim equal to the final value, and the
check of `λ⃗` on the fresh input and on every child. Its result is the output's multipliers
`(μ_0, K)`. -/
def laneRefreshCheckFC [Fact (NonSquare q r)] (d b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (e : Lin q) (x : Fin (cs.w + cs.w) → Lin q) (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (α : Fin (ℓ₀ + ℓ₁) → ELin q) (βlo : Fin ℓ₀ → ELin q) (θ γ : ELin q)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q) (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q))
    (vf : Fin (s + 2) → ELin q) (vc : Fin K → Fin (s + 2) → ELin q) (Yf : Fin 2 → RLin q N)
    (Yc : Fin K → Fin 2 → RLin q N) : FormalCircuit q (ELin q × (Fin s → Fin N → ELin q)) :=
  (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms vf
    fun _ => parentL d fun j => vc j (Fin.last _)).andThen fun v =>
  (refreshNcFC r b α ρ θ fun j => vc j (0 : Fin (s + 1)).castSucc).andThen fun nc =>
  (condEqECircuit e v.1 (v.2.1.add nc)).andThen fun _ =>
  (lamChecksFC r bits v.2.2.2 e (refreshInstances vf vc Yf Yc)).mapOut fun _ => v.2.2.1

omit [Fact (Odd q)] in
/-- `laneRefreshHolds` from its three parts. -/
theorem laneRefreshHolds_of [Fact (NonSquare q r)] {d b : ℕ}
    {cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s} {x : Fin (cs.w + cs.w) → Fin q}
    {a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N} {α : Fin (ℓ₀ + ℓ₁) → Fq2 q r}
    {βlo : Fin ℓ₀ → Fq2 q r} {θ γ : Fq2 q r} {ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r}
    {lam : Fin ℓ₂ → Fq2 q r} {ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)}
    {vf : Fin (s + 2) → Fq2 q r} {vc : Fin K → Fin (s + 2) → Fq2 q r} {Yf : Fin 2 → RqC q N}
    {Yc : Fin K → Fin 2 → RqC q N} :
    laneRefreshHolds idx bits d b cs x a α βlo θ γ ρ lam ms vf vc Yf Yc = true ↔
      roundClaim ms ρ (γ ^ 2 * vAccLC idx βlo (laneToLinC idx bits a).c0) (ℓ₀ + ℓ₁) le_rfl =
          laneRefreshFinalVC d b cs x α θ γ ρ vf vc ∧
        ctRC Yf = ∑ k, eqVal lam (cube (bits k)) * vf k ∧
        ∀ j, ctRC (Yc j) = ∑ k, eqVal lam (cube (bits k)) * vc j k := by
  rw [laneRefreshHolds, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff,
    decide_eq_true_iff, List.all_eq_true, and_assoc]
  simp only [List.mem_finRange, decide_eq_true_iff, forall_const]

omit [Fact (Odd q)] in
/-- The refresh's final value on the forms' values. -/
theorem eval_refreshFinal [Fact (NonSquare q r)] (d b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Lin q)
    (α : Fin (ℓ₀ + ℓ₁) → ELin q) (θ γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (vf : Fin (s + 2) → ELin q) (vc : Fin K → Fin (s + 2) → ELin q) (fin nc : ELin q)
    (env : Env q)
    (hfin : (fin.eval env : Fq2 q r) = laneFinalVC b cs (fun i => (x i).eval env)
      (fun j => (α j).eval env) (γ.eval env) (fun j => (ρ j).eval env)
      (fun l => (vf l.castSucc).eval env) ((parentL d fun j => vc j (Fin.last _)).eval env))
    (hnc : (nc.eval env : Fq2 q r) = θ.eval env *
      (eqVal (fun j => (α j).eval env) (fun j => (ρ j).eval env) *
        ncTheta b (θ.eval env) fun j => (vc j (0 : Fin (s + 1)).castSucc).eval env)) :
    ((fin.add nc).eval env : Fq2 q r) =
      laneRefreshFinalVC d b cs (fun i => (x i).eval env) (fun j => (α j).eval env)
        (θ.eval env) (γ.eval env) (fun j => (ρ j).eval env) (fun k => (vf k).eval env)
        fun j k => (vc j k).eval env := by
  rw [ELin.eval_add, hfin, hnc, eval_parentL, laneRefreshFinalVC]

/-- With `e ≠ 0` and `t ≥ 1`, the check's rows give `laneRefreshHolds` on the inputs' values, and
its result is the output's multipliers `laneWt0C` and `laneWtKC` of the input's linear
equation. -/
theorem laneRefreshCheckFC_sound [Fact (NonSquare q r)] (ht : 1 ≤ t) (d b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (e : Lin q) (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (θ γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (vf : Fin (s + 2) → ELin q)
    (vc : Fin K → Fin (s + 2) → ELin q) (Yf : Fin 2 → RLin q N) (Yc : Fin K → Fin 2 → RLin q N)
    (n : ℕ) (env : Env q)
    (h : (laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf Yc).Spec n
      env) (hen : e.eval env ≠ 0) :
    laneRefreshHolds idx bits d b cs (fun i => (x i).eval env) (laneAccEval r a env)
        (fun j => (α j).eval env) (fun j => (βlo j).eval env) (θ.eval env) (γ.eval env)
        (fun j => (ρ j).eval env) (fun j => (lam j).eval env) (fun i => (ms i).map (·.eval env))
        (fun k => (vf k).eval env) (fun j k => (vc j k).eval env) (fun c => (Yf c).eval env)
        (fun j c => (Yc j c).eval env) = true ∧
      (((laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf
          Yc).main.output n).1.eval env : Fq2 q r) =
        laneWt0C idx (laneToLinC idx bits (laneAccEval r a env)) (fun j => (βlo j).eval env)
          (fun j => (ρ j).eval env) ∧
      ∀ l t, (((laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf
          Yc).main.output n |>.2 l t).eval env : Fq2 q r) =
        laneWtKC idx (laneToLinC idx bits (laneAccEval r a env)) (fun j => (βlo j).eval env)
          (fun j => (ρ j).eval env) l t := by
  unfold laneRefreshCheckFC at h ⊢
  obtain ⟨hv, hnc, hc, hl⟩ := h
  obtain ⟨hclaim, hfin, hμ, hK, hT⟩ :=
    laneValuesFC_sound r hq idx bits ht b cs x a α βlo γ ρ lam ms vf _ n env hv
  have hncv := refreshNcFC_sound r b α ρ θ _ _ env hnc
  have heq := condEqECircuit_spec r hc hen
  have hl' : (lamChecksFC r bits _ e (refreshInstances vf vc Yf Yc)).Spec _ env := hl
  have hls := lamChecksFC_sound r bits _ e (refreshInstances vf vc Yf Yc) _ _ env hT hl' hen
  refine ⟨(laneRefreshHolds_of r idx bits).mpr ⟨?_, ?_, fun j => ?_⟩, hμ, hK⟩
  · rw [← hclaim, heq]
    exact eval_refreshFinal r d b cs x α θ γ ρ vf vc _ _ env hfin hncv
  · exact hls (vf, Yf) (List.mem_cons_self ..)
  · exact hls (vc j, Yc j) (List.mem_cons_of_mem _ (List.mem_ofFn.mpr ⟨j, rfl⟩))

omit [Fact (Odd q)] [Fact (Nat.Prime q)] [NeZero N] in
theorem refreshInstances_depends {vf : Fin (s + 2) → ELin q} {vc : Fin K → Fin (s + 2) → ELin q}
    {Yf : Fin 2 → RLin q N} {Yc : Fin K → Fin 2 → RLin q N} {n : ℕ}
    (hvf : ∀ k, (vf k).DependsBelow n) (hvc : ∀ j k, (vc j k).DependsBelow n)
    (hYf : ∀ c, (Yf c).DependsBelow n) (hYc : ∀ j c, (Yc j c).DependsBelow n) :
    ∀ p ∈ refreshInstances vf vc Yf Yc,
      (∀ k, (p.1 k).DependsBelow n) ∧ ∀ a t, (p.2 a t).DependsBelow n := by
  intro p hp
  rcases List.mem_cons.mp hp with rfl | hp
  · exact ⟨hvf, hYf⟩
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    exact ⟨hvc j, hYc j⟩

theorem laneRefreshCheckFC_assumptions [Fact (NonSquare q r)] (d b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) {e : Lin q} {x : Fin (cs.w + cs.w) → Lin q}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {α : Fin (ℓ₀ + ℓ₁) → ELin q}
    {βlo : Fin ℓ₀ → ELin q} {θ γ : ELin q} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {lam : Fin ℓ₂ → ELin q}
    {ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)} {vf : Fin (s + 2) → ELin q}
    {vc : Fin K → Fin (s + 2) → ELin q} {Yf : Fin 2 → RLin q N} {Yc : Fin K → Fin 2 → RLin q N}
    {n : ℕ} (hx : ∀ i, (x i).DependsBelow n) (ha : LaneAccDepends a n)
    (hα : ∀ j, (α j).DependsBelow n) (hβlo : ∀ j, (βlo j).DependsBelow n) (hθ : θ.DependsBelow n)
    (hγ : γ.DependsBelow n) (hρ : ∀ j, (ρ j).DependsBelow n) (hlam : ∀ j, (lam j).DependsBelow n)
    (hms : ∀ i, ∀ c ∈ ms i, c.DependsBelow n) (hvf : ∀ k, (vf k).DependsBelow n)
    (hvc : ∀ j k, (vc j k).DependsBelow n) (hYf : ∀ c, (Yf c).DependsBelow n)
    (hYc : ∀ j c, (Yc j c).DependsBelow n) (hen : e.DependsBelow n) :
    (laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf Yc).Assumptions n ∧
      ((laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf
          Yc).main.output n).1.DependsBelow
          ((laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf
            Yc).main.next n) ∧
      ∀ l t, (((laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf
          Yc).main.output n).2 l t).DependsBelow
          ((laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf
            Yc).main.next n) := by
  unfold laneRefreshCheckFC
  refine FormalCircuit.andThen_assume
    (D₂ := fun (μK : ELin q × (Fin s → Fin N → ELin q)) k =>
      μK.1.DependsBelow k ∧ ∀ l t, (μK.2 l t).DependsBelow k) (D₁ := LaneValuesDepend)
    (laneValuesFC_assumptions r hq idx bits b cs hx ha hα hβlo hγ hρ hlam hms hvf
      fun _ => parentL_depends fun j => hvc j _) fun v m hm hD => ?_
  refine FormalCircuit.andThen_assume
    (D₂ := fun (μK : ELin q × (Fin s → Fin N → ELin q)) k =>
      μK.1.DependsBelow k ∧ ∀ l t, (μK.2 l t).DependsBelow k)
    (D₁ := fun (o : ELin q) k => o.DependsBelow k)
    (refreshNcFC_assumptions r b (fun j => (hα j).mono hm) (fun j => (hρ j).mono hm)
      (hθ.mono hm) fun j => (hvc j _).mono hm) fun nc m₁ hm₁ hnc => ?_
  have hfin := (hD.2.1.mono hm₁).add hnc
  refine FormalCircuit.andThen_assume
    (D₂ := fun (μK : ELin q × (Fin s → Fin N → ELin q)) k =>
      μK.1.DependsBelow k ∧ ∀ l t, (μK.2 l t).DependsBelow k) (D₁ := fun _ k => m₁ ≤ k)
    ⟨⟨condEqCircuit_assumptions (hen.mono (hm.trans hm₁)) (hD.1.1.mono hm₁) hfin.1,
      condEqCircuit_assumptions (hen.mono (hm.trans hm₁)) (hD.1.2.mono hm₁) hfin.2⟩, le_rfl⟩
    fun _ m₂ _ h2 => ?_
  have hle : n ≤ m₂ := hm.trans (hm₁.trans h2)
  refine ⟨lamChecksFC_assumptions r (fun p hp => (hD.2.2.2.2 p hp).mono (hm₁.trans h2))
    (refreshInstances_depends (fun k => (hvf k).mono hle) (fun j k => (hvc j k).mono hle)
      (fun c => (hYf c).mono hle) fun j c => (hYc j c).mono hle) (hen.mono hle), ?_,
    fun l t => ?_⟩
  · rw [FormalCircuit.mapOut_next, FormalCircuit.mapOut_output]
    exact hD.2.2.1.mono ((hm₁.trans h2).trans (FormalCircuit.le_next _ _))
  · rw [FormalCircuit.mapOut_next, FormalCircuit.mapOut_output]
    exact (hD.2.2.2.1 l t).mono ((hm₁.trans h2).trans (FormalCircuit.le_next _ _))

/-- The check's precondition holds when it is off, or when `laneRefreshHolds` accepts the inputs'
values: the values' and the extra term's provers change no input, so the last claim equals the
final value and each instance's claim its values' stack on their assignment. -/
theorem laneRefreshCheckFC_pre [Fact (NonSquare q r)] (ht : 1 ≤ t) (d b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) {e : Lin q} {x : Fin (cs.w + cs.w) → Lin q}
    {a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N} {α : Fin (ℓ₀ + ℓ₁) → ELin q}
    {βlo : Fin ℓ₀ → ELin q} {θ γ : ELin q} {ρ : Fin (ℓ₀ + ℓ₁) → ELin q} {lam : Fin ℓ₂ → ELin q}
    {ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)} {vf : Fin (s + 2) → ELin q}
    {vc : Fin K → Fin (s + 2) → ELin q} {Yf : Fin 2 → RLin q N} {Yc : Fin K → Fin 2 → RLin q N}
    {n : ℕ} (hx : ∀ i, (x i).DependsBelow n) (ha : LaneAccDepends a n)
    (hα : ∀ j, (α j).DependsBelow n) (hβlo : ∀ j, (βlo j).DependsBelow n) (hθ : θ.DependsBelow n)
    (hγ : γ.DependsBelow n) (hρ : ∀ j, (ρ j).DependsBelow n) (hlam : ∀ j, (lam j).DependsBelow n)
    (hms : ∀ i, ∀ c ∈ ms i, c.DependsBelow n) (hvf : ∀ k, (vf k).DependsBelow n)
    (hvc : ∀ j k, (vc j k).DependsBelow n) (hYf : ∀ c, (Yf c).DependsBelow n)
    (hYc : ∀ j c, (Yc j c).DependsBelow n) (hen : e.DependsBelow n) (env : Env q)
    (hh : e.eval env = 0 ∨ laneRefreshHolds idx bits d b cs (fun i => (x i).eval env)
        (laneAccEval r a env) (fun j => (α j).eval env) (fun j => (βlo j).eval env) (θ.eval env)
        (γ.eval env) (fun j => (ρ j).eval env) (fun j => (lam j).eval env)
        (fun i => (ms i).map (·.eval env)) (fun k => (vf k).eval env)
        (fun j k => (vc j k).eval env) (fun c => (Yf c).eval env)
        (fun j c => (Yc j c).eval env) = true) :
    (laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf Yc).Pre n env := by
  have hpar : ∀ _ : Fin (s + 2), (parentL d fun j => vc j (Fin.last _)).DependsBelow n :=
    fun _ => parentL_depends fun j => hvc j _
  obtain ⟨hAV, hD⟩ := laneValuesFC_assumptions r hq idx bits b cs hx ha hα hβlo hγ hρ hlam hms
    hvf hpar
  have hpre := laneValuesFC_noPre r hq idx bits b cs x a α βlo γ ρ lam ms vf
    fun _ => parentL d fun j => vc j (Fin.last _)
  have hle := (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms vf
    fun _ => parentL d fun j => vc j (Fin.last _)).le_next n
  unfold laneRefreshCheckFC
  refine FormalCircuit.andThen_pre_of hAV (hpre n env) fun E hsV hb => ?_
  have hv := laneValuesFC_sound r hq idx bits ht b cs x a α βlo γ ρ lam ms vf _ n E hsV
  generalize (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms vf
    fun _ => parentL d fun j => vc j (Fin.last _)).main.output n = v at hD hv ⊢
  generalize (laneValuesFC r hq idx bits b cs x a α βlo γ ρ lam ms vf
    fun _ => parentL d fun j => vc j (Fin.last _)).main.next n = m at hD hle ⊢
  obtain ⟨hclaim, hfin, -, -, hT⟩ := hv
  obtain ⟨hAN, hDN⟩ := refreshNcFC_assumptions r b (fun j => (hα j).mono hle)
    (fun j => (hρ j).mono hle) (hθ.mono hle)
    (y := fun j => vc j (0 : Fin (s + 1)).castSucc) fun j => (hvc j _).mono hle
  refine FormalCircuit.andThen_pre_of hAN (refreshNcFC_noPre r b α ρ θ _ m E) fun E₁ hsN hb₁ => ?_
  have hncv := refreshNcFC_sound r b α ρ θ _ m E₁ hsN
  have hle₁ := (refreshNcFC r b α ρ θ fun j => vc j (0 : Fin (s + 1)).castSucc).le_next m
  generalize (refreshNcFC r b α ρ θ fun j => vc j (0 : Fin (s + 1)).castSucc).main.output m = nc
    at hDN hncv ⊢
  generalize (refreshNcFC r b α ρ θ fun j => vc j (0 : Fin (s + 1)).castSucc).main.next m = m₁
    at hDN hle₁ ⊢
  have hbn : ∀ i < n, E₁ i = env i := fun i hi => (hb₁ i (by omega)).trans (hb i hi)
  have hL : ∀ f : Lin q, f.DependsBelow n → f.eval E₁ = f.eval env := fun f hf => hf _ _ hbn
  have hEl : ∀ y : ELin q, y.DependsBelow n → (y.eval E₁ : Fq2 q r) = y.eval env :=
    fun y hy => eLin_eval_agree r hy hbn
  have hRl : ∀ y : RLin q N, y.DependsBelow n → y.eval E₁ = y.eval env :=
    fun y hy => rLin_eval_agree hy hbn
  have hclaim₁ : (v.1.eval E₁ : Fq2 q r) = v.1.eval E := eLin_eval_agree r hD.1 hb₁
  have hfin₁ : (v.2.1.eval E₁ : Fq2 q r) = v.2.1.eval E := eLin_eval_agree r hD.2.1 hb₁
  have hT₁ : v.2.2.2.map (fun p => (p.eval E₁ : Fq2 q r)) =
      (eqVec fun j => ((lam j).eval E₁ : Fq2 q r)).toList := by
    rw [show (fun j => ((lam j).eval E₁ : Fq2 q r)) = fun j => (lam j).eval E from
      funext fun j => eLin_eval_agree r ((hlam j).mono hle) hb₁, ← hT]
    exact List.map_congr_left fun p hp => eLin_eval_agree r (hD.2.2.2.2 p hp) hb₁
  have hhE : e.eval E₁ = 0 ∨ laneRefreshHolds idx bits d b cs (fun i => (x i).eval E₁)
      (laneAccEval r a E₁) (fun j => (α j).eval E₁) (fun j => (βlo j).eval E₁) (θ.eval E₁)
      (γ.eval E₁) (fun j => (ρ j).eval E₁) (fun j => (lam j).eval E₁)
      (fun i => (ms i).map (·.eval E₁)) (fun k => (vf k).eval E₁)
      (fun j k => (vc j k).eval E₁) (fun c => (Yf c).eval E₁)
      (fun j c => (Yc j c).eval E₁) = true := by
    have hmsE : (fun i => (ms i).map fun c : ELin q => (c.eval E₁ : Fq2 q r)) =
        fun i => (ms i).map fun c : ELin q => (c.eval env : Fq2 q r) :=
      funext fun i => List.map_congr_left fun c hc => hEl c (hms i c hc)
    simp only [laneAccEval_agree r ha hbn, hL e hen, fun i => hL _ (hx i), fun j => hEl _ (hα j),
      fun j => hEl _ (hβlo j), hEl _ hθ, hEl _ hγ, fun j => hEl _ (hρ j),
      fun j => hEl _ (hlam j), fun k => hEl _ (hvf k), fun j k => hEl _ (hvc j k),
      fun c => hRl _ (hYf c), fun j c => hRl _ (hYc j c), hmsE]
    exact hh
  have hEE : ∀ y : ELin q, y.DependsBelow n → (y.eval E : Fq2 q r) = y.eval E₁ :=
    fun y hy => (eLin_eval_agree r (hy.mono hle) hb₁).symm
  have hfinal : e.eval E₁ = 0 ∨ (v.1.eval E₁ : Fq2 q r) = (v.2.1.add nc).eval E₁ := by
    refine hhE.imp_right fun hs => ?_
    obtain ⟨hs₁, -, -⟩ := (laneRefreshHolds_of r idx bits).mp hs
    rw [hclaim₁, hclaim, eval_refreshFinal r d b cs x α θ γ ρ vf vc _ _ E₁ ?_ hncv, ← hs₁]
    · simp only [laneAccEval_agree r (ha.mono hle) hb₁, hEE _ hγ, fun j => hEE _ (hβlo j),
        fun j => hEE _ (hρ j)]
      congr 2
      exact funext fun i => List.map_congr_left fun c hc => hEE c (hms i c hc)
    · rw [hfin₁, hfin]
      simp only [fun i => ((hx i).mono hle) _ _ hb₁ |>.symm, fun j => hEE _ (hα j), hEE _ hγ,
        fun j => hEE _ (hρ j), fun l : Fin (s + 1) => hEE _ (hvf l.castSucc),
        hEE _ (hpar 0)]
  have hAC : (condEqECircuit e v.1 (v.2.1.add nc)).Assumptions m₁ :=
    ⟨condEqCircuit_assumptions (hen.mono (hle.trans hle₁)) (hD.1.1.mono hle₁)
        ((hD.2.1.mono hle₁).add hDN).1,
      condEqCircuit_assumptions (hen.mono (hle.trans hle₁)) (hD.1.2.mono hle₁)
        ((hD.2.1.mono hle₁).add hDN).2⟩
  refine FormalCircuit.andThen_pre_of hAC
    ⟨hfinal.imp_right (congrArg Fq2.re), hfinal.imp_right (congrArg Fq2.im)⟩ fun E₂ _ hb₂ => ?_
  have hle₂ := (condEqECircuit e v.1 (v.2.1.add nc)).le_next m₁
  generalize (condEqECircuit e v.1 (v.2.1.add nc)).main.next m₁ = m₂ at hle₂ ⊢
  have hn₂ : n ≤ m₂ := hle.trans (hle₁.trans hle₂)
  have hbn₂ : ∀ i < n, E₂ i = E₁ i := fun i hi => hb₂ i (by omega)
  have hT₂ : v.2.2.2.map (fun p => (p.eval E₂ : Fq2 q r)) =
      (eqVec fun j => ((lam j).eval E₁ : Fq2 q r)).toList := by
    rw [← hT₁]
    exact List.map_congr_left fun p hp => eLin_eval_agree r ((hD.2.2.2.2 p hp).mono hle₁) hb₂
  refine lamChecksFC_pre r (fun p hp => (hD.2.2.2.2 p hp).mono (hle₁.trans hle₂))
    (refreshInstances_depends (fun k => (hvf k).mono hn₂) (fun j k => (hvc j k).mono hn₂)
      (fun c => (hYf c).mono hn₂) fun j c => (hYc j c).mono hn₂) (hen.mono hn₂) E₂ hT₂ ?_
  rw [show e.eval E₂ = e.eval E₁ from hen _ _ hbn₂]
  refine hhE.imp_right fun hs p hp => ?_
  obtain ⟨-, hs₂, hs₃⟩ := (laneRefreshHolds_of r idx bits).mp hs
  rcases List.mem_cons.mp hp with rfl | hp
  · rw [show (fun a => (Yf a).eval E₂) = fun a => (Yf a).eval E₁ from
      funext fun a => rLin_eval_agree (hYf a) hbn₂]
    simp only [fun k => eLin_eval_agree r (hvf k) hbn₂]
    exact hs₂
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    rw [show (fun a => (Yc j a).eval E₂) = fun a => (Yc j a).eval E₁ from
      funext fun a => rLin_eval_agree (hYc j a) hbn₂]
    simp only [fun k => eLin_eval_agree r (hvc j k) hbn₂]
    exact hs₃ j

end Check

end ProtogaLattice.Exec.Circuit
