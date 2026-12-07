import ProtogaLattice.Implementation.Circuits.Gadgets.SumCheck
import ProtogaLattice.Implementation.Circuits.Gadgets.RingMul
import ProtogaLattice.Proofs.Folding.PGLFold.Seed

/-!
# The merged verifier's claims, tables and products over `E` and `R_q` as formal circuits

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3e. The pieces of the merged
verifier's final value (`Implementation.Folding.Merged.Computation.Verifier`), each a formal circuit whose rows give the
executable verifier's value. `Implementation.Circuits.Stack.Final` assembles them into the stacked step's check.

* `eqVecFC r n α`: `Foundations.Sumcheck.Computation.SumCheckTab`'s `eqVec α`, the `eq` table over `{0,1}^n` low bit first.
  Each variable doubles the table with one product per entry of the half table, `2^n − 1` in all.
* `ctFC`: DR-003's claim `ct(ê(x) · y) = Σ_{t<μ} eq(x, idx⁻¹ t) ŷ_t`, `derivedClaim`, from the
  `eq` table over `x`, `μ` products.
* `ncFC`, `termsFC`, `claimValL`, `pubValFC`: `NC` at one claim, the CCS's combination, the claims'
  values `θ(y₀) + θ(y₁) u` (linear) and DR-014's public values `P_l`.
* `powTabFC`: `pow_i(β)` for every `i < 2^t`, `2^t − t − 1` products in `R_q`, Phase 0's count.
  `kTildeFC`: `K̃_i`, two products in `R_q` and a claim. `eTildeFC`: `ẽ_a`, two `eq`s.
* `listFC`: circuits in turn, their results as a list, for one circuit per index.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

/-! ## Lists of elements of `E` -/

omit [Fact (Odd q)] in
theorem eval_getElem_of_map {L : List (ELin q)} {l : List (Fq2 q r)} (env : Env q)
    (h : L.map (·.eval env) = l) (i : ℕ) (hi : i < L.length) :
    ((L[i]).eval env : Fq2 q r) = l[i]'(by rw [← h, List.length_map]; exact hi) := by
  subst h
  rw [List.getElem_map]

omit [Fact (Odd q)] in
theorem eval_getD_of_map {L : List (ELin q)} {l : List (Fq2 q r)} (env : Env q)
    (h : L.map (·.eval env) = l) (i : ℕ) (hi : i < L.length) :
    ((L.getD i ELin.zero).eval env : Fq2 q r) = l[i]'(by rw [← h, List.length_map]; exact hi) := by
  rw [List.getD_eq_getElem _ _ hi, eval_getElem_of_map r env h i hi]

omit [Fact (Odd q)] in
theorem getD_depends {L : List (ELin q)} {m : ℕ} (h : ∀ v ∈ L, v.DependsBelow m) (i : ℕ) :
    (L.getD i ELin.zero).DependsBelow m := by
  by_cases hi : i < L.length
  · rw [List.getD_eq_getElem _ _ hi]
    exact h _ (List.getElem_mem hi)
  · rw [List.getD_eq_default _ _ (by omega)]
    exact ELin.dependsBelow_zero m

/-! ## Products by one factor -/

/-- `a · v` for each `v` in `vs`, one product each. -/
def mulEachFC (a : ELin q) : List (ELin q) → FormalCircuit q (List (ELin q))
  | [] => FormalCircuit.pureFC []
  | v :: vs => (eMulCircuit r a v).andThen fun p => (mulEachFC a vs).mapOut (p :: ·)

theorem mulEachFC_sound (a : ELin q) : ∀ (vs : List (ELin q)) (n : ℕ) (env : Env q),
    (mulEachFC r a vs).Spec n env →
      ((mulEachFC r a vs).main.output n).map (fun p => (p.eval env : Fq2 q r)) =
        vs.map fun v => a.eval env * v.eval env
  | [], _, _, _ => rfl
  | v :: vs, n, env, h => by
    rw [mulEachFC] at h ⊢
    obtain ⟨hm, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.map_cons, List.map_cons,
      mulEachFC_sound a vs _ env hrest]
    exact congrArg (· :: _) hm

theorem mulEachFC_assumptions (a : ELin q) : ∀ (vs : List (ELin q)) (n : ℕ), a.DependsBelow n →
    (∀ v ∈ vs, v.DependsBelow n) →
      (mulEachFC r a vs).Assumptions n ∧
        ∀ p ∈ (mulEachFC r a vs).main.output n, p.DependsBelow ((mulEachFC r a vs).main.next n)
  | [], _, _, _ => ⟨trivial, fun _ h => absurd h List.not_mem_nil⟩
  | v :: vs, n, ha, hv => by
    obtain ⟨hA, hD⟩ := mulEachFC_assumptions a vs (n + 3) (ha.mono (by omega))
      fun w hw => (hv w (List.mem_cons_of_mem _ hw)).mono (by omega)
    rw [mulEachFC]
    refine ⟨⟨⟨ha, hv v (List.mem_cons_self ..)⟩, ?_⟩, ?_⟩
    · show (mulEachFC r a vs).Assumptions ((eMulCircuit r a v).main.next n)
      rw [eMulCircuit_next]
      exact hA
    · rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
        FormalCircuit.mapOut_next, eMulCircuit_next]
      intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · exact (eMul_output_depends r a v n).mono ((mulEachFC r a vs).le_next _)
      · exact hD p hp

theorem mulEachFC_pre (a : ELin q) : ∀ (vs : List (ELin q)) (n : ℕ) (env : Env q),
    (mulEachFC r a vs).Pre n env
  | [], _, _ => trivial
  | _ :: vs, n, env => by
    rw [mulEachFC]
    exact ⟨trivial, mulEachFC_pre a vs _ _⟩

theorem mulEachFC_length (a : ELin q) : ∀ (vs : List (ELin q)) (n : ℕ),
    ((mulEachFC r a vs).main.output n).length = vs.length
  | [], _ => rfl
  | v :: vs, n => by
    rw [mulEachFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.length_cons,
      mulEachFC_length a vs, List.length_cons]

theorem mulEachFC_rows_length (a : ELin q) : ∀ (vs : List (ELin q)) (n : ℕ),
    (rows ((mulEachFC r a vs).main.ops n)).length = 3 * vs.length
  | [], _ => rfl
  | v :: vs, n => by
    rw [mulEachFC, FormalCircuit.rows_andThen, List.length_append, eMulCircuit_rows_length,
      FormalCircuit.mapOut_ops, mulEachFC_rows_length a vs, List.length_cons]
    ring

/-! ## The `eq` table -/

/-- Entry `j` of the doubled table from the half table `V` and the products `P = α₀ V`: `P_{j/2}`
at odd `j`, and `V_{j/2} − P_{j/2}` at even `j`. -/
def doubleTab (n : ℕ) (V P : List (ELin q)) : List (ELin q) :=
  List.ofFn fun j : Fin (2 ^ (n + 1)) =>
    if j.val % 2 = 1 then P.getD (j / 2) ELin.zero
    else (V.getD (j / 2) ELin.zero).sub (P.getD (j / 2) ELin.zero)

/-- `eqVec α` over `{0,1}^n`, low bit first: each variable doubles the table, one product per
entry of the half table. -/
def eqVecFC : (n : ℕ) → (Fin n → ELin q) → FormalCircuit q (List (ELin q))
  | 0, _ => FormalCircuit.pureFC [ELin.one]
  | n + 1, α => (eqVecFC n (Fin.tail α)).andThen fun V =>
      (mulEachFC r (α 0) V).mapOut (doubleTab n V)

theorem eqVecFC_sound : ∀ (n : ℕ) (α : Fin n → ELin q) (n₀ : ℕ) (env : Env q),
    (eqVecFC r n α).Spec n₀ env →
      ((eqVecFC r n α).main.output n₀).map (fun p => (p.eval env : Fq2 q r)) =
        (eqVec fun j => ((α j).eval env : Fq2 q r)).toList
  | 0, _, _, env, _ => by
    show [(ELin.one.eval env : Fq2 q r)] = [1]
    rw [ELin.eval_one]
  | n + 1, α, n₀, env, h => by
    rw [eqVecFC] at h ⊢
    obtain ⟨hV, hP⟩ := (FormalCircuit.andThen_spec _ _ n₀ env).mp h
    have ihV := eqVecFC_sound n (Fin.tail α) n₀ env hV
    have ihP := mulEachFC_sound r (α 0) _ _ env hP
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
    generalize (eqVecFC r n (Fin.tail α)).main.output n₀ = V at ihV ihP ⊢
    generalize (mulEachFC r (α 0) V).main.output ((eqVecFC r n (Fin.tail α)).main.next n₀) = P
      at ihP ⊢
    have hVl : V.length = 2 ^ n := by
      rw [← List.length_map (f := fun p : ELin q => (p.eval env : Fq2 q r)), ihV, Vector.length_toList]
    have hPl : P.length = 2 ^ n := by
      rw [← List.length_map (f := fun p : ELin q => (p.eval env : Fq2 q r)), ihP, List.length_map, hVl]
    rw [doubleTab, List.map_ofFn, eqVec, Vector.toList_ofFn]
    congr 1
    funext j
    have hj : j.val / 2 < 2 ^ n := by
      have := j.isLt
      have h2 : 2 ^ (n + 1) = 2 ^ n * 2 := pow_succ ..
      omega
    simp only [Function.comp]
    have hPj := eval_getD_of_map r env ihP (j / 2) (by rw [hPl]; exact hj)
    have hVj := eval_getElem_of_map r env ihV (j / 2) (by rw [hVl]; exact hj)
    simp only [List.getElem_map] at hPj
    split_ifs with hodd
    · rw [hPj, hVj, Vector.getElem_toList]
      rfl
    · rw [ELin.eval_sub, hPj, List.getD_eq_getElem _ _ (by rw [hVl]; exact hj), hVj,
        Vector.getElem_toList]
      show _ = (1 - (α 0).eval env) * (eqVec fun j => ((Fin.tail α j).eval env : Fq2 q r))[j.val / 2]
      ring

theorem eqVecFC_length : ∀ (n : ℕ) (α : Fin n → ELin q) (n₀ : ℕ),
    ((eqVecFC r n α).main.output n₀).length = 2 ^ n
  | 0, _, _ => rfl
  | n + 1, α, n₀ => by
    rw [eqVecFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, doubleTab,
      List.length_ofFn]

theorem eqVecFC_assumptions : ∀ (n : ℕ) (α : Fin n → ELin q) (n₀ : ℕ), (∀ j, (α j).DependsBelow n₀) →
    (eqVecFC r n α).Assumptions n₀ ∧
      ∀ p ∈ (eqVecFC r n α).main.output n₀, p.DependsBelow ((eqVecFC r n α).main.next n₀)
  | 0, _, n₀, _ => ⟨trivial, fun p hp => by
      rw [List.mem_singleton.mp hp]
      exact ELin.dependsBelow_one _⟩
  | n + 1, α, n₀, hα => by
    obtain ⟨hA, hD⟩ := eqVecFC_assumptions n (Fin.tail α) n₀ fun j => hα j.succ
    have hle := (eqVecFC r n (Fin.tail α)).le_next n₀
    obtain ⟨hA', hD'⟩ := mulEachFC_assumptions r (α 0) ((eqVecFC r n (Fin.tail α)).main.output n₀)
      _ ((hα 0).mono hle) hD
    have hle' := (mulEachFC r (α 0) ((eqVecFC r n (Fin.tail α)).main.output n₀)).le_next
      ((eqVecFC r n (Fin.tail α)).main.next n₀)
    rw [eqVecFC]
    refine ⟨⟨hA, hA'⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next]
    intro p hp
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    split_ifs
    · exact getD_depends hD' _
    · exact (getD_depends (fun v hv => (hD v hv).mono hle') _).sub (getD_depends hD' _)

theorem eqVecFC_pre : ∀ (n : ℕ) (α : Fin n → ELin q) (n₀ : ℕ) (env : Env q),
    (eqVecFC r n α).Pre n₀ env
  | 0, _, _, _ => trivial
  | n + 1, α, n₀, env => by
    rw [eqVecFC]
    exact ⟨eqVecFC_pre n _ _ _, mulEachFC_pre r _ _ _ _⟩

theorem eqVecFC_rows_length : ∀ (n : ℕ) (α : Fin n → ELin q) (n₀ : ℕ),
    (rows ((eqVecFC r n α).main.ops n₀)).length = 3 * (2 ^ n - 1)
  | 0, _, _ => rfl
  | n + 1, α, n₀ => by
    rw [eqVecFC, FormalCircuit.rows_andThen, List.length_append, eqVecFC_rows_length n,
      FormalCircuit.mapOut_ops, mulEachFC_rows_length, eqVecFC_length, pow_succ]
    have := Nat.one_le_two_pow (n := n)
    omega

/-! ## Inner products and the claims `ct(ê(x) · y)` -/

/-- `Σ_i a_i b_i` over the pairs `ps`, one product each. -/
def dotFC : List (ELin q × ELin q) → FormalCircuit q (ELin q)
  | [] => FormalCircuit.pureFC ELin.zero
  | (a, b) :: ps => (eMulCircuit r a b).andThen fun p => (dotFC ps).mapOut (ELin.add p)

theorem dotFC_sound : ∀ (ps : List (ELin q × ELin q)) (n : ℕ) (env : Env q),
    (dotFC r ps).Spec n env →
      (((dotFC r ps).main.output n).eval env : Fq2 q r) =
        (ps.map fun p => p.1.eval env * p.2.eval env).sum
  | [], _, env, _ => ELin.eval_zero env
  | (a, b) :: ps, n, env, h => by
    rw [dotFC] at h ⊢
    obtain ⟨hm, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have hm' : (((eMulCircuit r a b).main.output n).eval env : Fq2 q r) =
        a.eval env * b.eval env := hm
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, ELin.eval_add, hm',
      dotFC_sound ps _ env hrest, List.map_cons, List.sum_cons]

theorem dotFC_assumptions : ∀ (ps : List (ELin q × ELin q)) (n : ℕ),
    (∀ p ∈ ps, p.1.DependsBelow n ∧ p.2.DependsBelow n) →
      (dotFC r ps).Assumptions n ∧
        ((dotFC r ps).main.output n).DependsBelow ((dotFC r ps).main.next n)
  | [], n, _ => ⟨trivial, ELin.dependsBelow_zero n⟩
  | (a, b) :: ps, n, hp => by
    have h := hp (a, b) (List.mem_cons_self ..)
    obtain ⟨hA, hD⟩ := dotFC_assumptions ps (n + 3) fun p hp' =>
      have h' := hp p (List.mem_cons_of_mem _ hp')
      ⟨h'.1.mono (by omega), h'.2.mono (by omega)⟩
    rw [dotFC]
    refine ⟨⟨h, ?_⟩, ?_⟩
    · show (dotFC r ps).Assumptions ((eMulCircuit r a b).main.next n)
      rw [eMulCircuit_next]
      exact hA
    · rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
        FormalCircuit.mapOut_next, eMulCircuit_next]
      exact ((eMul_output_depends r a b n).mono ((dotFC r ps).le_next _)).add hD

theorem dotFC_pre : ∀ (ps : List (ELin q × ELin q)) (n : ℕ) (env : Env q), (dotFC r ps).Pre n env
  | [], _, _ => trivial
  | _ :: ps, n, env => by
    rw [dotFC]
    exact ⟨trivial, dotFC_pre ps _ _⟩

theorem dotFC_rows_length : ∀ (ps : List (ELin q × ELin q)) (n : ℕ),
    (rows ((dotFC r ps).main.ops n)).length = 3 * ps.length
  | [], _ => rfl
  | _ :: ps, n => by
    rw [dotFC, FormalCircuit.rows_andThen, List.length_append, eMulCircuit_rows_length,
      FormalCircuit.mapOut_ops, dotFC_rows_length ps, List.length_cons]
    ring

section Claims

variable {ℓ₀ M μ : ℕ}

/-- The pairs of `ct(ê(r₀) · ŷ)` from the `eq` table `T` over `r₀` and the coordinates `y` of
`ŷ = y₀ + y₁ u`: for each coefficient `t < μ`, `eq(r₀, idx⁻¹ t)` and `ŷ_t`. -/
def ctPairs (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (T : List (ELin q)) (y : Fin 2 → RLin q μ) :
    List (ELin q × ELin q) :=
  List.ofFn fun t : Fin μ =>
    (if ht : (t : ℕ) < M then T.getD (binEquiv ℓ₀ (idx.symm ⟨t, ht⟩)) ELin.zero else ELin.zero,
      ⟨y 0 t, y 1 t⟩)

/-- DR-003's `y' = Σ_{t<μ} eq(r₀, idx⁻¹ t) ŷ_t`, from the `eq` table over `r₀`: one product per
coefficient, `μ` in all. -/
def ctFC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (T : List (ELin q)) (y : Fin 2 → RLin q μ) :
    FormalCircuit q (ELin q) :=
  dotFC r (ctPairs idx T y)

/-- Over a table that evaluates to `eqVec r₀`, the rows give `derivedClaim`. -/
theorem ctFC_sound [Fact q.Prime] [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (T : List (ELin q)) (y : Fin 2 → RLin q μ) (r₀ : Fin ℓ₀ → Fq2 q r) (n : ℕ) (env : Env q)
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec r₀).toList)
    (h : (ctFC r idx T y).Spec n env) :
    (((ctFC r idx T y).main.output n).eval env : Fq2 q r) =
      derivedClaim idx r₀ fun a => (y a).eval env := by
  have hTl : T.length = 2 ^ ℓ₀ := by
    rw [← List.length_map (f := fun p : ELin q => (p.eval env : Fq2 q r)), hT, Vector.length_toList]
  rw [ctFC, dotFC_sound r _ n env h, ctPairs, List.map_ofFn, List.sum_ofFn, derivedClaim]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [Function.comp]
  congr 1
  · by_cases ht : (t : ℕ) < M
    · rw [dite_eq_left ht, dite_eq_left ht,
        eval_getD_of_map r env hT _ (by rw [hTl]; exact (binEquiv ℓ₀ _).isLt), Protocols.eqVal_cube,
        ← cubeGet_eqVec]
      simp only [Vector.getElem_toList]
      rfl
    · rw [dite_eq_right ht, dite_eq_right ht, ELin.eval_zero]
  · show (⟨(y 0 t).eval env, (y 1 t).eval env⟩ : Fq2 q r) = ⟨((y 0).eval env).coeff t,
      ((y 1).eval env).coeff t⟩
    rw [RLin.eval, RLin.eval, RqC.coeff_ofFn, RqC.coeff_ofFn]

omit [Fact (Odd q)] in
theorem ctPairs_depends (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {T : List (ELin q)} {y : Fin 2 → RLin q μ}
    {n : ℕ} (hT : ∀ p ∈ T, p.DependsBelow n) (hy : ∀ a t, (y a t).DependsBelow n) :
    ∀ p ∈ ctPairs idx T y, p.1.DependsBelow n ∧ p.2.DependsBelow n := by
  intro p hp
  obtain ⟨t, rfl⟩ := List.mem_ofFn.mp hp
  refine ⟨?_, hy 0 t, hy 1 t⟩
  show ELin.DependsBelow (dite _ _ _) n
  split
  · exact getD_depends hT _
  · exact ELin.dependsBelow_zero n

theorem ctFC_rows_length (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (T : List (ELin q))
    (y : Fin 2 → RLin q μ) (n : ℕ) : (rows ((ctFC r idx T y).main.ops n)).length = 3 * μ := by
  rw [ctFC, dotFC_rows_length, ctPairs, List.length_ofFn]

end Claims

/-! ## Products of lists, `NC` and the CCS combination -/

/-- `∏_i a_i`, `k − 1` products for `k` factors. -/
def prodFC : List (ELin q) → FormalCircuit q (ELin q)
  | [] => FormalCircuit.pureFC ELin.one
  | [a] => FormalCircuit.pureFC a
  | a :: b :: as => (prodFC (b :: as)).andThen fun p => eMulCircuit r a p

theorem prodFC_sound : ∀ (as : List (ELin q)) (n : ℕ) (env : Env q), (prodFC r as).Spec n env →
    (((prodFC r as).main.output n).eval env : Fq2 q r) = (as.map (·.eval env)).prod
  | [], _, env, _ => ELin.eval_one env
  | [a], _, env, _ => by
    show (a.eval env : Fq2 q r) = [a.eval env].prod
    rw [List.prod_singleton]
  | a :: b :: as, n, env, h => by
    rw [prodFC] at h ⊢
    obtain ⟨hrest, hm⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have hm' : (((eMulCircuit r a ((prodFC r (b :: as)).main.output n)).main.output
        ((prodFC r (b :: as)).main.next n)).eval env : Fq2 q r) =
        a.eval env * ((prodFC r (b :: as)).main.output n).eval env := hm
    rw [FormalCircuit.andThen_output, hm', prodFC_sound (b :: as) n env hrest]
    simp only [List.map_cons, List.prod_cons]

theorem prodFC_assumptions : ∀ (as : List (ELin q)) (n : ℕ), (∀ a ∈ as, a.DependsBelow n) →
    (prodFC r as).Assumptions n ∧
      ((prodFC r as).main.output n).DependsBelow ((prodFC r as).main.next n)
  | [], n, _ => ⟨trivial, ELin.dependsBelow_one n⟩
  | [a], _, ha => ⟨trivial, ha a (List.mem_singleton_self a)⟩
  | a :: b :: as, n, ha => by
    obtain ⟨hA, hD⟩ := prodFC_assumptions (b :: as) n fun c hc => ha c (List.mem_cons_of_mem _ hc)
    have hle := (prodFC r (b :: as)).le_next n
    rw [prodFC]
    refine ⟨⟨hA, (ha a (List.mem_cons_self ..)).mono hle, hD⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, eMulCircuit_next]
    exact eMul_output_depends r _ _ _

theorem prodFC_pre : ∀ (as : List (ELin q)) (n : ℕ) (env : Env q), (prodFC r as).Pre n env
  | [], _, _ => trivial
  | [_], _, _ => trivial
  | _ :: b :: as, n, env => by
    rw [prodFC]
    exact ⟨prodFC_pre (b :: as) n env, trivial⟩

theorem prodFC_rows_length : ∀ (as : List (ELin q)) (n : ℕ),
    (rows ((prodFC r as).main.ops n)).length = 3 * (as.length - 1)
  | [], _ => rfl
  | [_], _ => rfl
  | _ :: b :: as, n => by
    rw [prodFC, FormalCircuit.rows_andThen, List.length_append, prodFC_rows_length (b :: as) n,
      eMulCircuit_rows_length]
    simp only [List.length_cons]
    omega

/-- The constant `a ∈ ℤ` of `E`. -/
def ELin.ofInt (a : ℤ) : ELin q :=
  ⟨Lin.ofConst (ProtogaLattice.Exec.ofInt a), 0⟩

omit [Fact (Odd q)] in
theorem ELin.eval_ofInt (a : ℤ) (env : Env q) : ((ELin.ofInt a).eval env : Fq2 q r) = (a : Fq2 q r) := by
  simp only [ELin.ofInt, ELin.eval, Lin.eval_ofConst, Lin.eval_zero]
  rfl

/-- Equation (6) at one claim with `γ = 1`, `∏_{a=−b+1}^{b−1} (y − a)`: `2b − 2` products. -/
def ncFC (b : ℕ) (y : ELin q) : FormalCircuit q (ELin q) :=
  prodFC r ((rangeList b).map fun a => y.sub (ELin.ofInt a))

theorem ncFC_sound [Fact q.Prime] [Fact (NonSquare q r)] (b : ℕ) (y : ELin q) (n : ℕ)
    (env : Env q) (h : (ncFC r b y).Spec n env) :
    (((ncFC r b y).main.output n).eval env : Fq2 q r) =
      Protocols.ncTheta b 1 fun _ : Fin 1 => (y.eval env : Fq2 q r) := by
  rw [ncFC, prodFC_sound r _ n env h, Protocols.ncTheta, Fin.sum_univ_one, Fin.val_zero, pow_zero,
    one_mul, ← toFinset_rangeList, List.prod_toFinset _ (rangeList_nodup b), List.map_map]
  congr 1
  refine List.map_congr_left fun a _ => ?_
  rw [Function.comp_apply, ELin.eval_sub, ELin.eval_ofInt]

theorem ncFC_rows_length (b : ℕ) (y : ELin q) (n : ℕ) :
    (rows ((ncFC r b y).main.ops n)).length = 3 * (2 * b - 2) := by
  rw [ncFC, prodFC_rows_length, List.length_map, rangeList, List.length_map, List.length_range]
  omega

/-- `c x` for a constant `c ∈ F_q`, with no row. -/
def ELin.smul (c : Fin q) (x : ELin q) : ELin q :=
  ⟨Lin.smul c x.re, Lin.smul c x.im⟩

omit [Fact (Odd q)] in
theorem ELin.DependsBelow.smul {x : ELin q} {n : ℕ} (c : Fin q) (hx : x.DependsBelow n) :
    (ELin.smul c x).DependsBelow n :=
  ⟨hx.1.smul c, hx.2.smul c⟩

omit [Fact (Odd q)] in
theorem ELin.eval_smul (c : Fin q) (x : ELin q) (env : Env q) :
    ((ELin.smul c x).eval env : Fq2 q r) = Fq2.ofBase c * x.eval env := by
  simp only [ELin.smul, ELin.eval, Lin.eval_smul, Fq2.ofBase]
  rw [Fq2.mul_def]
  congr 1 <;> ring

/-- `Σ_j c_j ∏_{l ∈ S_j} y_l` over the terms `ts`, one product chain per term. -/
def termsFC {s : ℕ} (y : Fin s → ELin q) : List (Fin q × List (Fin s)) → FormalCircuit q (ELin q)
  | [] => FormalCircuit.pureFC ELin.zero
  | (c, ls) :: ts => (prodFC r (ls.map y)).andThen fun p =>
      (termsFC y ts).mapOut (ELin.add (ELin.smul c p))

theorem termsFC_sound {s : ℕ} (y : Fin s → ELin q) : ∀ (ts : List (Fin q × List (Fin s))) (n : ℕ)
    (env : Env q), (termsFC r y ts).Spec n env →
      (((termsFC r y ts).main.output n).eval env : Fq2 q r) =
        (ts.map fun T => Fq2.ofBase T.1 * (T.2.map fun l => (y l).eval env).prod).sum
  | [], _, env, _ => ELin.eval_zero env
  | (c, ls) :: ts, n, env, h => by
    rw [termsFC] at h ⊢
    obtain ⟨hp, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, ELin.eval_add, ELin.eval_smul,
      prodFC_sound r _ n env hp, termsFC_sound y ts _ env hrest, List.map_cons, List.sum_cons,
      List.map_map]
    rfl

/-- The CCS's `Σ_j c_j ∏_{l ∈ S_j} y_l` over `E`, `combineC`. -/
theorem combine_sound [Fact q.Prime] [Fact (NonSquare q r)] {ℓn ℓz s : ℕ}
    (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (y : Fin s → ELin q) (n : ℕ)
    (env : Env q) (h : (termsFC r y C.terms).Spec n env) :
    (((termsFC r y C.terms).main.output n).eval env : Fq2 q r) =
      combineC C fun l => (y l).eval env := by
  rw [termsFC_sound r y _ n env h, combineC]

theorem termsFC_assumptions {s : ℕ} (y : Fin s → ELin q) : ∀ (ts : List (Fin q × List (Fin s)))
    (n : ℕ), (∀ l, (y l).DependsBelow n) →
      (termsFC r y ts).Assumptions n ∧
        ((termsFC r y ts).main.output n).DependsBelow ((termsFC r y ts).main.next n)
  | [], n, _ => ⟨trivial, ELin.dependsBelow_zero n⟩
  | (c, ls) :: ts, n, hy => by
    obtain ⟨hA, hD⟩ := prodFC_assumptions r (ls.map y) n fun a ha => by
      obtain ⟨l, _, rfl⟩ := List.mem_map.mp ha
      exact hy l
    have hle := (prodFC r (ls.map y)).le_next n
    obtain ⟨hA', hD'⟩ := termsFC_assumptions y ts _ fun l => (hy l).mono hle
    rw [termsFC]
    refine ⟨⟨hA, hA'⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next]
    exact ((hD.smul c).mono ((termsFC r y ts).le_next _)).add hD'

theorem termsFC_pre {s : ℕ} (y : Fin s → ELin q) : ∀ (ts : List (Fin q × List (Fin s))) (n : ℕ)
    (env : Env q), (termsFC r y ts).Pre n env
  | [], _, _ => trivial
  | _ :: ts, n, env => by
    rw [termsFC]
    exact ⟨prodFC_pre r _ _ _, termsFC_pre y ts _ _⟩

/-! ## The claims' values -/

/-- `θ(x) = Σ_t x_t 3^t` as a form. -/
def thetaL {μ : ℕ} (x : RLin q μ) : Lin q :=
  linSum fun t => Lin.smul (Fin.ofNat q (3 ^ (t : ℕ))) (x t)

omit [Fact (Odd q)] in
theorem eval_thetaL {μ : ℕ} (x : RLin q μ) (env : Env q) :
    (thetaL x).eval env = thetaC (x.eval env) := by
  apply toZ_injective
  rw [thetaL, toZ_eval_linSum, thetaC, toZ_sumFin]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Lin.eval_smul, toZ_mul, toZ_mul, RLin.eval, RqC.coeff_ofFn, mul_comm]

/-- `claimValC`, the verifier's value `θ(y₀) + θ(y₁) u` of a claim: linear, no row. -/
def claimValL {μ : ℕ} (y : Fin 2 → RLin q μ) : ELin q :=
  ⟨thetaL (y 0), thetaL (y 1)⟩

omit [Fact (Odd q)] in
theorem eval_claimValL [Fact q.Prime] [Fact (NonSquare q r)] {μ : ℕ} [NeZero μ]
    (y : Fin 2 → RLin q μ) (env : Env q) :
    ((claimValL y).eval env : Fq2 q r) = claimValC fun a => (y a).eval env := by
  rw [claimValL, ELin.eval, claimValC, eval_thetaL, eval_thetaL]

omit [Fact (Odd q)] in
theorem thetaL_depends {μ n : ℕ} {x : RLin q μ} (hx : ∀ t, (x t).DependsBelow n) :
    (thetaL x).DependsBelow n :=
  linSum_depends _ fun t => (hx t).smul _

/-! ## Linear maps of `E` and `ẽ` -/

/-- The conjugate `a − b u`, with no row. -/
def ELin.conj (x : ELin q) : ELin q :=
  ⟨x.re, -x.im⟩

omit [Fact (Odd q)] in
theorem ELin.eval_conj (x : ELin q) (env : Env q) :
    ((ELin.conj x).eval env : Fq2 q r) = Fq2.conj (x.eval env) := by
  simp only [ELin.conj, ELin.eval, Lin.eval_neg]
  rfl

omit [Fact (Odd q)] in
theorem ELin.DependsBelow.conj {x : ELin q} {n : ℕ} (hx : x.DependsBelow n) :
    (ELin.conj x).DependsBelow n :=
  ⟨hx.1, hx.2.smul _⟩

/-- `c x` for a constant `c ∈ E`, with no row. -/
def ELin.cmul {r : ℕ} (c : Fq2 q r) (x : ELin q) : ELin q :=
  ⟨Lin.smul c.re x.re + Lin.smul (Fin.ofNat q r * c.im) x.im,
    Lin.smul c.im x.re + Lin.smul c.re x.im⟩

omit [Fact (Odd q)] in
theorem ELin.eval_cmul (c : Fq2 q r) (x : ELin q) (env : Env q) :
    ((ELin.cmul c x).eval env : Fq2 q r) = c * x.eval env := by
  simp only [ELin.cmul, ELin.eval, Lin.eval_add, Lin.eval_smul]
  rw [Fq2.mul_def]
  congr 1 <;> ring

omit [Fact (Odd q)] in
theorem ELin.DependsBelow.cmul {r : ℕ} {x : ELin q} {n : ℕ} (c : Fq2 q r) (hx : x.DependsBelow n) :
    (ELin.cmul c x).DependsBelow n :=
  ⟨(hx.1.smul _).add (hx.2.smul _), (hx.1.smul _).add (hx.2.smul _)⟩

section ETilde

variable {ℓ : ℕ}

/-- `ẽ_a(x)` at the carried point `rc`: `(eq(rc, x) + eq(r̄c, x))/2` at `a = 0` and
`(eq(rc, x) − eq(r̄c, x))/(2u)` at `a = 1`. Two `eq`s; the conjugate and the constant factors take
no row. -/
def eTildeFC (rc x : Fin ℓ → ELin q) : FormalCircuit q (Fin 2 → ELin q) :=
  (eqFC r (List.ofFn fun j => (rc j, x j))).andThen fun e₁ =>
    (eqFC r (List.ofFn fun j => ((rc j).conj, x j))).mapOut fun e₂ a =>
      if a = 0 then ELin.cmul (2 : Fq2 q r)⁻¹ (e₁.add e₂)
      else ELin.cmul (2 * ⟨0, 1⟩ : Fq2 q r)⁻¹ (e₁.sub e₂)

theorem eTildeFC_sound [Fact q.Prime] [Fact (NonSquare q r)] (rc x : Fin ℓ → ELin q) (n : ℕ)
    (env : Env q) (h : (eTildeFC r rc x).Spec n env) (a : Fin 2) :
    ((((eTildeFC r rc x).main.output n) a).eval env : Fq2 q r) =
      eTildeC (fun j => (rc j).eval env) (fun j => (x j).eval env) a := by
  rw [eTildeFC] at h ⊢
  obtain ⟨h₁, h₂⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
  have e₁ := eq_sound r rc x n env h₁
  have e₂ := eq_sound r (fun j => (rc j).conj) x _ env h₂
  simp only [ELin.eval_conj] at e₂
  rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, eTildeC]
  split_ifs
  · rw [ELin.eval_cmul, ELin.eval_add, e₁, e₂, div_eq_mul_inv, mul_comm]
  · rw [ELin.eval_cmul, ELin.eval_sub, e₁, e₂, div_eq_mul_inv, mul_comm]

theorem eTildeFC_assumptions (rc x : Fin ℓ → ELin q) (n : ℕ)
    (hd : ∀ j, (rc j).DependsBelow n ∧ (x j).DependsBelow n) :
    (eTildeFC r rc x).Assumptions n ∧
      ∀ a, (((eTildeFC r rc x).main.output n) a).DependsBelow ((eTildeFC r rc x).main.next n) := by
  obtain ⟨hA, hD⟩ := eqFC_assumptions r (List.ofFn fun j => (rc j, x j)) n fun p hp => by
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    exact hd j
  have hle := (eqFC r (List.ofFn fun j => (rc j, x j))).le_next n
  obtain ⟨hA', hD'⟩ := eqFC_assumptions r (List.ofFn fun j => ((rc j).conj, x j))
    ((eqFC r (List.ofFn fun j => (rc j, x j))).main.next n) fun p hp => by
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
      exact ⟨((hd j).1.mono hle).conj, (hd j).2.mono hle⟩
  have hle' := (eqFC r (List.ofFn fun j => ((rc j).conj, x j))).le_next
    ((eqFC r (List.ofFn fun j => (rc j, x j))).main.next n)
  rw [eTildeFC]
  refine ⟨⟨hA, hA'⟩, fun a => ?_⟩
  rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
    FormalCircuit.mapOut_next]
  split_ifs
  · exact ((hD.mono hle').add hD').cmul _
  · exact ((hD.mono hle').sub hD').cmul _

theorem eTildeFC_pre (rc x : Fin ℓ → ELin q) (n : ℕ) (env : Env q) :
    (eTildeFC r rc x).Pre n env := by
  rw [eTildeFC]
  exact ⟨eqFC_pre r _ _ _, eqFC_pre r _ _ _⟩

end ETilde

/-! ## Lists of results -/

theorem getElem_of_map_eq {α β : Type} {f : α → β} {L : List α} {l : List β} (h : L.map f = l)
    (i : ℕ) (hi : i < L.length) : f L[i] = l[i]'(by rw [← h, List.length_map]; exact hi) := by
  subst h
  rw [List.getElem_map]

/-- The circuits `cs` in turn, their results as a list. -/
def listFC {α : Type} : List (FormalCircuit q α) → FormalCircuit q (List α)
  | [] => FormalCircuit.pureFC []
  | c :: cs => c.andThen fun o => (listFC cs).mapOut (o :: ·)

omit [Fact (Odd q)] in
theorem listFC_length {α : Type} : ∀ (cs : List (FormalCircuit q α)) (n : ℕ),
    ((listFC cs).main.output n).length = cs.length
  | [], _ => rfl
  | c :: cs, n => by
    rw [listFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.length_cons,
      listFC_length cs, List.length_cons]

omit [Fact (Odd q)] in
/-- Each result meets the value `v j` of its circuit's meaning. -/
theorem listFC_sound {α β : Type} (f : α → β) : ∀ (cs : List (FormalCircuit q α)) (v : List β)
    (_ : cs.length = v.length) (n : ℕ) (env : Env q),
    (∀ j (hj : j < cs.length) m, (cs[j]).Spec m env → f ((cs[j]).main.output m) = v[j]'(by omega)) →
      (listFC cs).Spec n env → ((listFC cs).main.output n).map f = v
  | [], [], _, _, _, _, _ => rfl
  | c :: cs, w :: v, hl, n, env, hv, h => by
    rw [listFC] at h ⊢
    obtain ⟨hc, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have h0 : f (c.main.output n) = w := hv 0 (by simp) n hc
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.map_cons, h0,
      listFC_sound f cs v (by simpa using hl) _ env
        (fun j hj m hs => hv (j + 1) (by simp; omega) m hs) hrest]

omit [Fact (Odd q)] in
/-- With every circuit's assumptions at any start from `n` on, and each result depending only on
the columns below its end, the assumptions hold and every result depends only on the columns
below the end. -/
theorem listFC_assumptions {α : Type} (D : α → ℕ → Prop) (hDm : ∀ a m m', D a m → m ≤ m' → D a m') :
    ∀ (cs : List (FormalCircuit q α)) (n : ℕ),
      (∀ c ∈ cs, ∀ m, n ≤ m → c.Assumptions m ∧ D (c.main.output m) (c.main.next m)) →
        (listFC cs).Assumptions n ∧ ∀ o ∈ (listFC cs).main.output n, D o ((listFC cs).main.next n)
  | [], _, _ => ⟨trivial, fun _ h => absurd h List.not_mem_nil⟩
  | c :: cs, n, hc => by
    obtain ⟨hA, hD⟩ := hc c (List.mem_cons_self ..) n le_rfl
    have hle := c.le_next n
    obtain ⟨hA', hD'⟩ := listFC_assumptions D hDm cs (c.main.next n) fun c' hc' m hm =>
      hc c' (List.mem_cons_of_mem _ hc') m (hle.trans hm)
    rw [listFC]
    refine ⟨⟨hA, hA'⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next]
    intro o ho
    rcases List.mem_cons.mp ho with rfl | ho
    · exact hDm _ _ _ hD ((listFC cs).le_next _)
    · exact hD' o ho

omit [Fact (Odd q)] in
theorem listFC_pre {α : Type} : ∀ (cs : List (FormalCircuit q α)) (n : ℕ) (env : Env q),
    (∀ c ∈ cs, ∀ m env', c.Pre m env') → (listFC cs).Pre n env
  | [], _, _, _ => trivial
  | c :: cs, n, env, hp => by
    rw [listFC]
    exact ⟨hp c (List.mem_cons_self ..) _ _,
      listFC_pre cs _ _ fun c' hc' => hp c' (List.mem_cons_of_mem _ hc')⟩

/-! ## Ring elements: `pow(β)` and `K̃` -/

/-- Every coefficient depends only on the columns below `n`. -/
def RLin.DependsBelow {μ : ℕ} (x : RLin q μ) (n : ℕ) : Prop :=
  ∀ i, (x i).DependsBelow n

omit [Fact (Odd q)] in
theorem RLin.DependsBelow.mono {μ : ℕ} {x : RLin q μ} {n m : ℕ} (h : x.DependsBelow n)
    (hm : n ≤ m) : x.DependsBelow m :=
  fun i => (h i).mono hm

/-- The constant `1` of `R_q`. -/
def RLin.one {μ : ℕ} : RLin q μ :=
  fun i => if (i : ℕ) = 0 then Lin.ofConst 1 else 0

omit [Fact (Odd q)] in
theorem RLin.eval_one {μ : ℕ} (env : Env q) : (RLin.one.eval env : RqC q μ) = 1 := by
  show RqC.ofFn _ = RqC.ofFn _
  congr 1
  funext i
  simp only [RLin.one]
  split_ifs
  · rw [Lin.eval_ofConst]
  · rw [Lin.eval_zero]

omit [Fact (Odd q)] in
theorem RLin.dependsBelow_one {μ : ℕ} (n : ℕ) : (RLin.one : RLin q μ).DependsBelow n := fun i => by
  simp only [RLin.one]
  split_ifs
  · exact Lin.dependsBelow_ofConst 1 n
  · exact Lin.dependsBelow_zero n

section Ring

variable {μ : ℕ} [Fact q.Prime] [NeZero μ] (hq : 2 * μ < q)

omit [Fact (Odd q)] in
theorem ringMulCircuit_next (x y : RLin q μ) (n : ℕ) :
    (ringMulCircuit hq x y).main.next n = n + (2 * μ - 1) := by
  rw [(ringMulCircuit hq x y).next_eq, show (ringMulCircuit hq x y).main = ringMul x y from rfl,
    width_ringMul]

/-- `a · v` in `R_q` for each `v` in `vs`. -/
def ringMulEach (a : RLin q μ) : List (RLin q μ) → FormalCircuit q (List (RLin q μ))
  | [] => FormalCircuit.pureFC []
  | v :: vs => (ringMulCircuit hq a v).andThen fun p => (ringMulEach a vs).mapOut (p :: ·)

omit [Fact (Odd q)] in
theorem ringMulEach_sound (a : RLin q μ) : ∀ (vs : List (RLin q μ)) (n : ℕ) (env : Env q),
    (ringMulEach hq a vs).Spec n env →
      ((ringMulEach hq a vs).main.output n).map (·.eval env) = vs.map fun v => a.eval env * v.eval env
  | [], _, _, _ => rfl
  | v :: vs, n, env, h => by
    rw [ringMulEach] at h ⊢
    obtain ⟨hm, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.map_cons, List.map_cons,
      ringMulEach_sound a vs _ env hrest]
    exact congrArg (· :: _) hm

omit [Fact (Odd q)] in
theorem ringMulEach_assumptions (a : RLin q μ) : ∀ (vs : List (RLin q μ)) (n : ℕ),
    a.DependsBelow n → (∀ v ∈ vs, v.DependsBelow n) →
      (ringMulEach hq a vs).Assumptions n ∧
        ∀ p ∈ (ringMulEach hq a vs).main.output n, p.DependsBelow ((ringMulEach hq a vs).main.next n)
  | [], _, _, _ => ⟨trivial, fun _ h => absurd h List.not_mem_nil⟩
  | v :: vs, n, ha, hv => by
    obtain ⟨hA, hD⟩ := ringMulEach_assumptions a vs (n + (2 * μ - 1)) (ha.mono (by omega))
      fun w hw => (hv w (List.mem_cons_of_mem _ hw)).mono (by omega)
    rw [ringMulEach]
    refine ⟨⟨⟨ha, hv v (List.mem_cons_self ..)⟩, ?_⟩, ?_⟩
    · show (ringMulEach hq a vs).Assumptions ((ringMulCircuit hq a v).main.next n)
      rw [ringMulCircuit_next]
      exact hA
    · rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
        FormalCircuit.mapOut_next, ringMulCircuit_next]
      intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · exact fun i => (ringMul_output_depends a v n i).mono ((ringMulEach hq a vs).le_next _)
      · exact hD p hp

omit [Fact (Odd q)] in
theorem ringMulEach_pre (a : RLin q μ) : ∀ (vs : List (RLin q μ)) (n : ℕ) (env : Env q),
    (ringMulEach hq a vs).Pre n env
  | [], _, _ => trivial
  | _ :: vs, n, env => by
    rw [ringMulEach]
    exact ⟨trivial, ringMulEach_pre a vs _ _⟩

omit [Fact (Odd q)] in
theorem ringMulEach_length (a : RLin q μ) : ∀ (vs : List (RLin q μ)) (n : ℕ),
    ((ringMulEach hq a vs).main.output n).length = vs.length
  | [], _ => rfl
  | v :: vs, n => by
    rw [ringMulEach, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.length_cons,
      ringMulEach_length a vs, List.length_cons]

/-- `pow_i(β)` for every `i < 2^t`, `⊗_l (1, β_l)`: bit `l` appends `β_l` and `β_l · T_j` for
`j ≥ 1`, so `2^t − t − 1` products in all. -/
def powTabFC : (t : ℕ) → (Fin t → RLin q μ) → FormalCircuit q (List (RLin q μ))
  | 0, _ => FormalCircuit.pureFC [RLin.one]
  | t + 1, β => (powTabFC t fun l => β l.castSucc).andThen fun T =>
      (ringMulEach hq (β (Fin.last t)) T.tail).mapOut fun P => T ++ β (Fin.last t) :: P

theorem pow_zero_index {R : Type*} [CommRing R] {t : ℕ} (β : Fin t → R) : Relations.pow β 0 = 1 := by
  simp [Relations.pow]

omit [Fact (Odd q)] in
theorem powTabFC_sound : ∀ (t : ℕ) (β : Fin t → RLin q μ) (n : ℕ) (env : Env q),
    (powTabFC hq t β).Spec n env →
      ((powTabFC hq t β).main.output n).map (·.eval env) =
        List.ofFn fun i : Fin (2 ^ t) => Relations.pow (fun l => (β l).eval env) i
  | 0, β, _, env, _ => by
    show [RLin.one.eval env] = [Relations.pow _ 0]
    rw [RLin.eval_one, pow_zero_index]
  | t + 1, β, n, env, h => by
    rw [powTabFC] at h ⊢
    obtain ⟨hT, hP⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have ihT := powTabFC_sound t (fun l => β l.castSucc) n env hT
    have ihP := ringMulEach_sound hq (β (Fin.last t)) _ _ env hP
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
    generalize (powTabFC hq t fun l => β l.castSucc).main.output n = T at ihT ihP ⊢
    generalize (ringMulEach hq (β (Fin.last t)) T.tail).main.output _ = P at ihP ⊢
    have hTl : T.length = 2 ^ t := by
      rw [← List.length_map (f := fun v : RLin q μ => v.eval env), ihT, List.length_ofFn]
    have hPl : P.length = 2 ^ t - 1 := by
      rw [← List.length_map (f := fun v : RLin q μ => v.eval env), ihP, List.length_map,
        List.length_tail, hTl]
    have h1 := Nat.one_le_two_pow (n := t)
    have h2 : 2 ^ (t + 1) = 2 ^ t + 2 ^ t := by rw [pow_succ]; ring
    apply List.ext_getElem
    · simp only [List.length_map, List.length_append, List.length_cons, List.length_ofFn, hTl, hPl]
      omega
    intro i hi₁ hi₂
    rw [List.getElem_map, List.getElem_ofFn]
    rcases lt_trichotomy i (2 ^ t) with hi | rfl | hi
    · rw [List.getElem_append_left (by rw [hTl]; exact hi), getElem_of_map_eq ihT i (by omega),
        List.getElem_ofFn, Protocols.pow_castSucc_of_lt _ hi]
    · rw [List.getElem_append_right (by rw [hTl]), List.getElem_cons]
      simp only [hTl, Nat.sub_self]
      have := Protocols.pow_two_pow_add (fun l => (β l).eval env) (i := 0) (Nat.two_pow_pos t)
      rw [add_zero, pow_zero_index, one_mul] at this
      exact this.symm
    · obtain ⟨j, rfl⟩ : ∃ j, i = 2 ^ t + 1 + j := ⟨i - (2 ^ t + 1), by omega⟩
      have hi₃ : 2 ^ t + 1 + j < 2 ^ (t + 1) := by simpa using hi₂
      have hj : j < P.length := by omega
      rw [List.getElem_append_right (by rw [hTl]; omega)]
      simp only [hTl, show 2 ^ t + 1 + j - 2 ^ t = j + 1 by omega, List.getElem_cons_succ]
      rw [getElem_of_map_eq ihP j hj, List.getElem_map, List.getElem_tail,
        getElem_of_map_eq ihT (j + 1) (by omega), List.getElem_ofFn,
        show 2 ^ t + 1 + j = 2 ^ t + (j + 1) by omega,
        Protocols.pow_two_pow_add _ (by omega : j + 1 < 2 ^ t), mul_comm]

omit [Fact (Odd q)] in
theorem powTabFC_length : ∀ (t : ℕ) (β : Fin t → RLin q μ) (n : ℕ),
    ((powTabFC hq t β).main.output n).length = 2 ^ t
  | 0, _, _ => rfl
  | t + 1, β, n => by
    rw [powTabFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.length_append,
      List.length_cons, ringMulEach_length, List.length_tail, powTabFC_length t, pow_succ]
    have := Nat.one_le_two_pow (n := t)
    omega

omit [Fact (Odd q)] in
theorem powTabFC_assumptions : ∀ (t : ℕ) (β : Fin t → RLin q μ) (n : ℕ),
    (∀ l, (β l).DependsBelow n) →
      (powTabFC hq t β).Assumptions n ∧
        ∀ p ∈ (powTabFC hq t β).main.output n, p.DependsBelow ((powTabFC hq t β).main.next n)
  | 0, _, n, _ => ⟨trivial, fun p hp => by
      rw [List.mem_singleton.mp hp]
      exact RLin.dependsBelow_one n⟩
  | t + 1, β, n, hβ => by
    obtain ⟨hA, hD⟩ := powTabFC_assumptions t (fun l => β l.castSucc) n fun l => hβ _
    have hle := (powTabFC hq t fun l => β l.castSucc).le_next n
    obtain ⟨hA', hD'⟩ := ringMulEach_assumptions hq (β (Fin.last t))
      ((powTabFC hq t fun l => β l.castSucc).main.output n).tail _ ((hβ _).mono hle)
      fun v hv => hD v (List.mem_of_mem_tail hv)
    have hle' := (ringMulEach hq (β (Fin.last t))
      ((powTabFC hq t fun l => β l.castSucc).main.output n).tail).le_next
      ((powTabFC hq t fun l => β l.castSucc).main.next n)
    rw [powTabFC]
    refine ⟨⟨hA, hA'⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next]
    intro p hp
    rcases List.mem_append.mp hp with hp | hp
    · exact (hD p hp).mono hle'
    · rcases List.mem_cons.mp hp with rfl | hp
      · exact (hβ _).mono (hle.trans hle')
      · exact hD' p hp

omit [Fact (Odd q)] in
theorem powTabFC_pre : ∀ (t : ℕ) (β : Fin t → RLin q μ) (n : ℕ) (env : Env q),
    (powTabFC hq t β).Pre n env
  | 0, _, _, _ => trivial
  | t + 1, β, n, env => by
    rw [powTabFC]
    exact ⟨powTabFC_pre t _ _ _, ringMulEach_pre hq _ _ _ _⟩

end Ring

/-- Coordinate `b` of an element of `E`: its real part at `0`, its imaginary part at `1`. -/
def ELin.coord (e : ELin q) (b : Fin 2) : Lin q :=
  if b.val = 0 then e.re else e.im

omit [Fact (Odd q)] in
theorem ELin.eval_coord (e : ELin q) (b : Fin 2) (env : Env q) :
    (e.coord b).eval env = (e.eval env : Fq2 q r).coord b := by
  unfold ELin.coord Fq2.coord
  split_ifs <;> rfl

section Tables

variable {ℓ₀ M μ : ℕ}

omit [Fact (Odd q)] in
/-- An entry of a table that evaluates to `eqVec r₀` is `eq(x, r₀)`. -/
theorem eval_tabEntry [Fact q.Prime] [Fact (NonSquare q r)] {T : List (ELin q)}
    {r₀ : Fin ℓ₀ → Fq2 q r} {env : Env q} (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec r₀).toList)
    (x : Fin ℓ₀ → Bool) :
    ((T.getD (binEquiv ℓ₀ x) ELin.zero).eval env : Fq2 q r) = Protocols.eqVal (RoK.cube x) r₀ := by
  have hTl : T.length = 2 ^ ℓ₀ := by
    rw [← List.length_map (f := fun p : ELin q => (p.eval env : Fq2 q r)), hT, Vector.length_toList]
  rw [eval_getD_of_map r env hT _ (by rw [hTl]; exact (binEquiv ℓ₀ x).isLt), Protocols.eqVal_cube,
    ← cubeGet_eqVec]
  simp only [Vector.getElem_toList]
  rfl

/-- Coordinate `b` of `a(x)`, the element of `R_q ⊗ E` with coefficient `k` equal to
`eq(idx⁻¹(k), x)`, from the `eq` table over `x`: no row. -/
def eqLoEltL (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (T : List (ELin q)) (b : Fin 2) : RLin q μ :=
  fun k => if h : (k : ℕ) < M then (T.getD (binEquiv ℓ₀ (idx.symm ⟨k, h⟩)) ELin.zero).coord b
    else 0

omit [Fact (Odd q)] in
theorem eval_eqLoEltL [Fact q.Prime] [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    {T : List (ELin q)} {r₀ : Fin ℓ₀ → Fq2 q r} {env : Env q}
    (hT : T.map (fun p => (p.eval env : Fq2 q r)) = (eqVec r₀).toList) (b : Fin 2) :
    (eqLoEltL idx T b).eval env = eqLoEltC (μ := μ) idx r₀ b := by
  rw [RLin.eval, eqLoEltC]
  congr 1
  funext k
  unfold eqLoEltL
  by_cases h : (k : ℕ) < M
  · rw [dite_eq_left h, dite_eq_left h, ELin.eval_coord r, eval_tabEntry r hT]
  · rw [dite_eq_right h, dite_eq_right h, Lin.eval_zero]
    unfold Fq2.coord
    split_ifs <;> rfl

omit [Fact (Odd q)] in
theorem eqLoEltL_depends (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {T : List (ELin q)} {n : ℕ}
    (hT : ∀ p ∈ T, p.DependsBelow n) (b : Fin 2) : (eqLoEltL (μ := μ) idx T b).DependsBelow n :=
  fun k => by
    unfold eqLoEltL
    split
    · unfold ELin.coord
      split
      · exact (getD_depends hT _).1
      · exact (getD_depends hT _).2
    · exact Lin.dependsBelow_zero n

variable [Fact q.Prime] [NeZero μ] (hq : 2 * μ < q)

/-- `K̃_i(x) = ct(ê(β_lo) · pow_i(β) · a(x))` from `p = pow_i(β)` and the `eq` tables over `x` and
`β_lo`: two products in `R_q`, then the claim. -/
def kTildeFC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tx Tβ : List (ELin q)) (p : RLin q μ) :
    FormalCircuit q (ELin q) :=
  (ringMulCircuit hq p (eqLoEltL idx Tx 0)).andThen fun k₀ =>
    (ringMulCircuit hq p (eqLoEltL idx Tx 1)).andThen fun k₁ =>
      ctFC r idx Tβ fun b => if b = 0 then k₀ else k₁

theorem kTildeFC_sound [Fact (NonSquare q r)] (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    {Tx Tβ : List (ELin q)} (p : RLin q μ) {x βlo : Fin ℓ₀ → Fq2 q r} {env : Env q}
    (hx : Tx.map (fun e => (e.eval env : Fq2 q r)) = (eqVec x).toList)
    (hβ : Tβ.map (fun e => (e.eval env : Fq2 q r)) = (eqVec βlo).toList) (n : ℕ)
    (h : (kTildeFC r hq idx Tx Tβ p).Spec n env) :
    (((kTildeFC r hq idx Tx Tβ p).main.output n).eval env : Fq2 q r) =
      derivedClaim idx βlo fun b => p.eval env * eqLoEltC idx x b := by
  rw [kTildeFC] at h ⊢
  obtain ⟨h₀, h₁, hc⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
  rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output, ctFC_sound r idx Tβ _ βlo _ env hβ hc]
  congr 1
  funext b
  have e₀ : ((ringMulCircuit hq p (eqLoEltL idx Tx 0)).main.output n).eval env =
      p.eval env * eqLoEltC idx x 0 := by
    rw [← eval_eqLoEltL r idx hx 0]
    exact h₀
  have e₁ : ((ringMulCircuit hq p (eqLoEltL idx Tx 1)).main.output
      ((ringMulCircuit hq p (eqLoEltL idx Tx 0)).main.next n)).eval env =
      p.eval env * eqLoEltC idx x 1 := by
    rw [← eval_eqLoEltL r idx hx 1]
    exact h₁
  by_cases hb : b = 0
  · subst hb
    rw [ite_eq_left rfl, e₀]
  · obtain rfl : b = 1 := by omega
    rw [ite_eq_right (by decide), e₁]

end Tables

/-! ## The public values' term -/

section Public

variable {ℓn M : ℕ}

/-- The public value at column `c`: `x_{c−1}` for `c ∈ [1, 2w]`, `0` elsewhere. -/
def pubAtL {w : ℕ} (x : Fin (w + w) → Lin q) (c : Fin M) : Lin q :=
  if h : 0 < c.val ∧ c.val ≤ w + w then x ⟨c.val - 1, by omega⟩ else 0

omit [Fact (Odd q)] in
theorem eval_pubAtL {ℓz s : ℕ} (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (x : Fin (C.w + C.w) → Lin q)
    (c : Fin (2 ^ ℓz)) (env : Env q) :
    (pubAtL x c).eval env = C.pubAt (fun i => (x i).eval env) c := by
  unfold pubAtL FqCCS.pubAt
  split_ifs
  · rfl
  · exact Lin.eval_zero env

/-- `Σ_{(row, col, v)} eq(u, row) v x_col` over the cells `cs`: per cell, `eq` at the row's bits,
`ℓn − 1` products, and one product by the cell's value. -/
def pubCellsFC {w : ℕ} (u : Fin ℓn → ELin q) (x : Fin (w + w) → Lin q) :
    List (FqCell q (2 ^ ℓn) M) → FormalCircuit q (ELin q)
  | [] => FormalCircuit.pureFC ELin.zero
  | c :: cs => (prodFC r (List.ofFn fun j =>
        if (binEquiv ℓn).symm c.row j then u j else ELin.one.sub (u j))).andThen fun e =>
      (eMulCircuit r e ⟨Lin.smul c.val (pubAtL x c.col), 0⟩).andThen fun p =>
        (pubCellsFC u x cs).mapOut (ELin.add p)

theorem pubCellsFC_sound [Fact q.Prime] [Fact (NonSquare q r)] {ℓz s : ℕ}
    (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (u : Fin ℓn → ELin q) (x : Fin (C.w + C.w) → Lin q) :
    ∀ (cs : List (FqCell q (2 ^ ℓn) (2 ^ ℓz))) (n : ℕ) (env : Env q),
      (pubCellsFC r u x cs).Spec n env →
        (((pubCellsFC r u x cs).main.output n).eval env : Fq2 q r) =
          cs.foldr (fun c acc => Protocols.eqVal (RoK.cube ((binEquiv ℓn).symm c.row))
            (fun j => (u j).eval env) *
              Fq2.ofBase (c.val * C.pubAt (fun i => (x i).eval env) c.col) + acc) 0
  | [], _, env, _ => ELin.eval_zero env
  | c :: cs, n, env, h => by
    rw [pubCellsFC] at h ⊢
    obtain ⟨he, hp, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output, FormalCircuit.mapOut_output,
      ELin.eval_add, pubCellsFC_sound C u x cs _ env hrest, List.foldr_cons]
    congr 1
    have hp' := hp
    simp only [eMulCircuit] at hp'
    rw [show ((eMulCircuit r _ _).main : Program q (ELin q)) = eMul r _ _ from rfl]
    rw [hp', prodFC_sound r _ n env he, Protocols.eqVal_cube, ← List.prod_ofFn, List.map_ofFn]
    congr 1
    · refine congrArg List.prod (congrArg List.ofFn (funext fun j => ?_))
      simp only [Function.comp]
      split_ifs
      · rfl
      · rw [ELin.eval_sub, ELin.eval_one]
    · show (⟨(Lin.smul c.val (pubAtL x c.col)).eval env, (0 : Lin q).eval env⟩ : Fq2 q r) = _
      rw [Lin.eval_smul, Lin.eval_zero, eval_pubAtL C]
      rfl

/-- DR-014's `P_l(u)`, `pubValC`: the cells of `M_l` in public columns. -/
def pubValFC {ℓz s : ℕ} (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (x : Fin (C.w + C.w) → Lin q)
    (u : Fin ℓn → ELin q) (l : Fin s) : FormalCircuit q (ELin q) :=
  pubCellsFC r u x ((C.mats l).filter fun c => C.isPub c.col)

theorem pubValFC_sound [Fact q.Prime] [Fact (NonSquare q r)] {ℓz s : ℕ}
    (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (x : Fin (C.w + C.w) → Lin q) (u : Fin ℓn → ELin q)
    (l : Fin s) (n : ℕ) (env : Env q) (h : (pubValFC r C x u l).Spec n env) :
    (((pubValFC r C x u l).main.output n).eval env : Fq2 q r) =
      pubValC C (fun i => (x i).eval env) (fun j => (u j).eval env) l :=
  pubCellsFC_sound r C u x _ n env h

theorem pubCellsFC_assumptions {w : ℕ} (u : Fin ℓn → ELin q) (x : Fin (w + w) → Lin q) :
    ∀ (cs : List (FqCell q (2 ^ ℓn) M)) (n : ℕ), (∀ j, (u j).DependsBelow n) →
      (∀ i, (x i).DependsBelow n) →
        (pubCellsFC r u x cs).Assumptions n ∧
          ((pubCellsFC r u x cs).main.output n).DependsBelow ((pubCellsFC r u x cs).main.next n)
  | [], n, _, _ => ⟨trivial, ELin.dependsBelow_zero n⟩
  | c :: cs, n, hu, hx => by
    have hpub : ∀ m, n ≤ m → (pubAtL x c.col).DependsBelow m := fun m hm => by
      unfold pubAtL
      split
      · exact (hx _).mono hm
      · exact Lin.dependsBelow_zero m
    obtain ⟨hA, hD⟩ := prodFC_assumptions r (List.ofFn fun j =>
      if (binEquiv ℓn).symm c.row j then u j else ELin.one.sub (u j)) n fun a ha => by
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp ha
        split
        · exact hu j
        · exact (ELin.dependsBelow_one n).sub (hu j)
    set n₁ := (prodFC r (List.ofFn fun j =>
      if (binEquiv ℓn).symm c.row j then u j else ELin.one.sub (u j))).main.next n with hn₁
    have hle : n ≤ n₁ := (prodFC r _).le_next n
    obtain ⟨hA', hD'⟩ := pubCellsFC_assumptions u x cs (n₁ + 3)
      (fun j => (hu j).mono (by omega)) fun i => (hx i).mono (by omega)
    rw [pubCellsFC]
    refine ⟨⟨hA, ⟨hD, ((hpub n₁ hle).smul _), Lin.dependsBelow_zero _⟩, ?_⟩, ?_⟩
    · show (pubCellsFC r u x cs).Assumptions ((eMulCircuit r _ _).main.next n₁)
      rw [eMulCircuit_next]
      exact hA'
    · rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.andThen_output,
        FormalCircuit.andThen_next, FormalCircuit.mapOut_output, FormalCircuit.mapOut_next,
        eMulCircuit_next]
      exact ((eMul_output_depends r _ _ n₁).mono ((pubCellsFC r u x cs).le_next _)).add hD'

theorem pubCellsFC_pre {w : ℕ} (u : Fin ℓn → ELin q) (x : Fin (w + w) → Lin q) :
    ∀ (cs : List (FqCell q (2 ^ ℓn) M)) (n : ℕ) (env : Env q), (pubCellsFC r u x cs).Pre n env
  | [], _, _ => trivial
  | _ :: cs, n, env => by
    rw [pubCellsFC]
    exact ⟨prodFC_pre r _ _ _, trivial, pubCellsFC_pre u x cs _ _⟩

end Public

/-! ## Products of three -/

/-- `Σ_i a_i b_i c_i`, two products per term. -/
def dot3FC : List (ELin q × ELin q × ELin q) → FormalCircuit q (ELin q)
  | [] => FormalCircuit.pureFC ELin.zero
  | (a, b, c) :: ts => (eMulCircuit r a b).andThen fun p => (eMulCircuit r p c).andThen fun pc =>
      (dot3FC ts).mapOut (ELin.add pc)

theorem dot3FC_sound : ∀ (ts : List (ELin q × ELin q × ELin q)) (n : ℕ) (env : Env q),
    (dot3FC r ts).Spec n env →
      (((dot3FC r ts).main.output n).eval env : Fq2 q r) =
        (ts.map fun t => t.1.eval env * t.2.1.eval env * t.2.2.eval env).sum
  | [], _, env, _ => ELin.eval_zero env
  | (a, b, c) :: ts, n, env, h => by
    rw [dot3FC] at h ⊢
    obtain ⟨h₁, h₂, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have e₁ : (((eMulCircuit r a b).main.output n).eval env : Fq2 q r) = a.eval env * b.eval env := h₁
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output, FormalCircuit.mapOut_output,
      ELin.eval_add, dot3FC_sound ts _ env hrest, List.map_cons, List.sum_cons]
    congr 1
    rw [← e₁]
    exact h₂

theorem dot3FC_assumptions : ∀ (ts : List (ELin q × ELin q × ELin q)) (n : ℕ),
    (∀ t ∈ ts, t.1.DependsBelow n ∧ t.2.1.DependsBelow n ∧ t.2.2.DependsBelow n) →
      (dot3FC r ts).Assumptions n ∧
        ((dot3FC r ts).main.output n).DependsBelow ((dot3FC r ts).main.next n)
  | [], n, _ => ⟨trivial, ELin.dependsBelow_zero n⟩
  | (a, b, c) :: ts, n, ht => by
    have h := ht (a, b, c) (List.mem_cons_self ..)
    obtain ⟨hA, hD⟩ := dot3FC_assumptions ts (n + 3 + 3) fun t ht' =>
      have h' := ht t (List.mem_cons_of_mem _ ht')
      ⟨h'.1.mono (by omega), h'.2.1.mono (by omega), h'.2.2.mono (by omega)⟩
    rw [dot3FC]
    refine ⟨⟨⟨h.1, h.2.1⟩, ?_⟩, ?_⟩
    · show (eMulCircuit r ((eMulCircuit r a b).main.output n) c).Assumptions
          ((eMulCircuit r a b).main.next n) ∧ _
      rw [eMulCircuit_next]
      refine ⟨⟨eMul_output_depends r a b n, h.2.2.mono (by omega)⟩, ?_⟩
      show (dot3FC r ts).Assumptions ((eMulCircuit r _ c).main.next (n + 3))
      rw [eMulCircuit_next]
      exact hA
    · rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.andThen_output,
        FormalCircuit.andThen_next, FormalCircuit.mapOut_output, FormalCircuit.mapOut_next,
        eMulCircuit_next, eMulCircuit_next]
      exact ((eMul_output_depends r _ c (n + 3)).mono ((dot3FC r ts).le_next _)).add hD

theorem dot3FC_pre : ∀ (ts : List (ELin q × ELin q × ELin q)) (n : ℕ) (env : Env q),
    (dot3FC r ts).Pre n env
  | [], _, _ => trivial
  | _ :: ts, n, env => by
    rw [dot3FC]
    exact ⟨trivial, trivial, dot3FC_pre ts _ _⟩

/-! ## Sums in `R_q` and the claims of `Y` -/

/-- The sum in `R_q`, with no row. -/
def RLin.add {μ : ℕ} (x y : RLin q μ) : RLin q μ :=
  fun i => x i + y i

/-- The constant `0` of `R_q`. -/
def RLin.zero {μ : ℕ} : RLin q μ :=
  fun _ => 0

omit [Fact (Odd q)] in
theorem RLin.eval_add {μ : ℕ} (x y : RLin q μ) (env : Env q) :
    (RLin.add x y).eval env = x.eval env + y.eval env := by
  show RqC.ofFn _ = RqC.ofFn _
  congr 1
  funext i
  rw [RLin.add, Lin.eval_add, RLin.eval, RLin.eval, RqC.coeff_ofFn, RqC.coeff_ofFn]

omit [Fact (Odd q)] in
theorem RLin.eval_zero {μ : ℕ} (env : Env q) : (RLin.zero.eval env : RqC q μ) = 0 := by
  show RqC.ofFn _ = RqC.ofFn _
  congr 1

/-- `Σ_i x_i` in `R_q`. -/
def RLin.sum {μ : ℕ} (xs : List (RLin q μ)) : RLin q μ :=
  xs.foldr RLin.add RLin.zero

omit [Fact (Odd q)] in
theorem RLin.eval_sum {μ : ℕ} (env : Env q) : ∀ xs : List (RLin q μ),
    (RLin.sum xs).eval env = (xs.map (·.eval env)).sum
  | [] => RLin.eval_zero env
  | x :: xs => by
    rw [RLin.sum, List.foldr_cons, RLin.eval_add, ← RLin.sum, RLin.eval_sum env xs, List.map_cons,
      List.sum_cons]

omit [Fact (Odd q)] in
theorem RLin.DependsBelow.add {μ : ℕ} {x y : RLin q μ} {n : ℕ} (hx : x.DependsBelow n)
    (hy : y.DependsBelow n) : (RLin.add x y).DependsBelow n :=
  fun i => (hx i).add (hy i)

omit [Fact (Odd q)] in
theorem RLin.dependsBelow_zero {μ : ℕ} (n : ℕ) : (RLin.zero : RLin q μ).DependsBelow n :=
  fun _ => Lin.dependsBelow_zero n

omit [Fact (Odd q)] in
theorem RLin.dependsBelow_sum {μ : ℕ} {n : ℕ} : ∀ xs : List (RLin q μ),
    (∀ x ∈ xs, x.DependsBelow n) → (RLin.sum xs).DependsBelow n
  | [], _ => RLin.dependsBelow_zero n
  | x :: xs, h => (h x (List.mem_cons_self ..)).add
      (RLin.dependsBelow_sum xs fun y hy => h y (List.mem_cons_of_mem _ hy))

/-- `claimOf` on forms: the claim `l`'s two ring elements. -/
def claimOfL {μ ν s : ℕ} (Y : Fin ((s + 1) * ν) → RLin q μ) (l : Fin (s + 1)) : Fin ν → RLin q μ :=
  fun a => Y (finProdFinEquiv (l, a))

/-! ## Locality -/

omit [Fact (Odd q)] in
theorem ELin.dependsBelow_ofInt (a : ℤ) (n : ℕ) : (ELin.ofInt a : ELin q).DependsBelow n :=
  ⟨Lin.dependsBelow_ofConst _ n, Lin.dependsBelow_zero n⟩

omit [Fact (Odd q)] in
theorem RLin.getD_depends {μ : ℕ} {P : List (RLin q μ)} {n : ℕ} (h : ∀ p ∈ P, p.DependsBelow n)
    (i : ℕ) : (P.getD i RLin.one).DependsBelow n := by
  by_cases hi : i < P.length
  · rw [List.getD_eq_getElem _ _ hi]
    exact h _ (List.getElem_mem hi)
  · rw [List.getD_eq_default _ _ (by omega)]
    exact RLin.dependsBelow_one n

theorem ctFC_assumptions {ℓ₀ M μ : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {T : List (ELin q)}
    {y : Fin 2 → RLin q μ} {n : ℕ} (hT : ∀ p ∈ T, p.DependsBelow n)
    (hy : ∀ a t, (y a t).DependsBelow n) :
    (ctFC r idx T y).Assumptions n ∧
      ((ctFC r idx T y).main.output n).DependsBelow ((ctFC r idx T y).main.next n) :=
  dotFC_assumptions r _ n (ctPairs_depends idx hT hy)

theorem ncFC_assumptions (b : ℕ) {y : ELin q} {n : ℕ} (hy : y.DependsBelow n) :
    (ncFC r b y).Assumptions n ∧
      ((ncFC r b y).main.output n).DependsBelow ((ncFC r b y).main.next n) :=
  prodFC_assumptions r _ n fun a ha => by
    obtain ⟨z, _, rfl⟩ := List.mem_map.mp ha
    exact hy.sub (ELin.dependsBelow_ofInt z n)

theorem eMulCircuit_assume {x y : ELin q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    (eMulCircuit r x y).Assumptions n ∧
      ((eMulCircuit r x y).main.output n).DependsBelow ((eMulCircuit r x y).main.next n) := by
  refine ⟨⟨hx, hy⟩, ?_⟩
  rw [eMulCircuit_next]
  exact eMul_output_depends r x y n

section LocalityPieces

variable {ℓ₀ ℓ₁ M μ s t : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M) [Fact q.Prime] [NeZero μ]
  (hq : 2 * μ < q)

omit [Fact (Odd q)] in
theorem ringMulCircuit_assume {x y : RLin q μ} {n : ℕ} (hx : x.DependsBelow n)
    (hy : y.DependsBelow n) :
    (ringMulCircuit hq x y).Assumptions n ∧
      ((ringMulCircuit hq x y).main.output n).DependsBelow ((ringMulCircuit hq x y).main.next n) := by
  refine ⟨⟨hx, hy⟩, ?_⟩
  rw [ringMulCircuit_next]
  exact ringMul_output_depends x y n

theorem kTildeFC_assumptions {Tx Tβ : List (ELin q)} {p : RLin q μ} {n : ℕ}
    (hTx : ∀ e ∈ Tx, e.DependsBelow n) (hTβ : ∀ e ∈ Tβ, e.DependsBelow n) (hp : p.DependsBelow n) :
    (kTildeFC r hq idx Tx Tβ p).Assumptions n ∧
      ((kTildeFC r hq idx Tx Tβ p).main.output n).DependsBelow
        ((kTildeFC r hq idx Tx Tβ p).main.next n) := by
  unfold kTildeFC
  refine FormalCircuit.andThen_assume (D₁ := fun k m => RLin.DependsBelow k m)
    (ringMulCircuit_assume hq hp (eqLoEltL_depends idx hTx 0)) fun k₀ m hm hk₀ => ?_
  refine FormalCircuit.andThen_assume (D₁ := fun k m => RLin.DependsBelow k m)
    (ringMulCircuit_assume hq (hp.mono hm) (eqLoEltL_depends idx (fun e he => (hTx e he).mono hm) 1))
    fun k₁ m' hm' hk₁ => ?_
  refine ctFC_assumptions r idx (fun e he => (hTβ e he).mono (by omega)) fun a t => ?_
  by_cases ha : a = 0
  · rw [ite_eq_left ha]
    exact (hk₀ t).mono hm'
  · rw [ite_eq_right ha]
    exact hk₁ t

end LocalityPieces

end ProtogaLattice.Exec.Circuit
