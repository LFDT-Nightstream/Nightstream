import ProtogaLattice.Implementation.Circuits.Gadgets.Ext
import ProtogaLattice.Implementation.Folding.Merged.Computation.Verifier

/-!
# The sum-check verifier over `E` as formal circuits

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3d. DR-015's merged
sum-check verifier recovers each round polynomial from its message and claim, evaluates it at the
round's challenge (`Implementation.Folding.Merged.Computation.Verifier`'s `roundClaim`), and weighs the final value by
`eq(α, ρ)` (`eqVal`). Over `E` each of these is products in `E` (`eMulCircuit`) and linear forms.

* `hornerFC r x as`: `UPoly.eval` at `x` of the coefficients `as`, constant first, by Horner's
  rule from the top coefficient down, `k − 1` products for `k` coefficients.
* `roundForms ms c`: `roundPoly`'s coefficients as forms; the linear one,
  `c − 2c₀ − Σ_{j ≥ 2} c_j`, takes no row. `chainFC r c₀ rounds`: each round's polynomial at its
  challenge, from the claimed sum `c₀`; its result is `roundClaim`'s last claim (`chain_sound`),
  in `3 Σ_i |m_i|` rows for the messages `m_i`.
* `eqFC r ps`: `eq(α, ρ) = ∏_j (α_j ρ_j + (1 − α_j)(1 − ρ_j))`, each factor `2 α_j ρ_j − α_j − ρ_j + 1`
  from one product, `2ℓ − 1` products for `ℓ` coordinates; its result is `eqVal` (`eq_sound`).
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Protocols (eqVal)

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

/-! ## Horner's rule -/

/-- `UPoly.eval` at `x` of the coefficients `as`, constant first: `a + x · (the rest's value)`, as
`UPoly.eval`'s `foldr`. The top coefficient takes no product. -/
def hornerFC (x : ELin q) : List (ELin q) → FormalCircuit q (ELin q)
  | [] => FormalCircuit.pureFC ELin.zero
  | [a] => FormalCircuit.pureFC a
  | a :: b :: as =>
    (hornerFC x (b :: as)).andThen fun acc => (eMulCircuit r x acc).mapOut (ELin.add a)

theorem hornerFC_sound (x : ELin q) : ∀ (as : List (ELin q)) (n : ℕ) (env : Env q),
    (hornerFC r x as).Spec n env →
      (((hornerFC r x as).main.output n).eval env : Fq2 q r) =
        UPoly.eval (x.eval env) ⟨as.map (·.eval env)⟩
  | [], _, env, _ => by
    show (ELin.zero.eval env : Fq2 q r) = 0
    rw [ELin.eval_zero]
  | [a], _, env, _ => by
    show (a.eval env : Fq2 q r) = a.eval env + x.eval env * 0
    rw [mul_zero, add_zero]
  | a :: b :: as, n, env, h => by
    rw [hornerFC] at h ⊢
    obtain ⟨hrest, hmul⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have hm : (((eMulCircuit r x ((hornerFC r x (b :: as)).main.output n)).main.output
        ((hornerFC r x (b :: as)).main.next n)).eval env : Fq2 q r) =
        x.eval env * ((hornerFC r x (b :: as)).main.output n).eval env := hmul
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, ELin.eval_add, hm,
      hornerFC_sound x (b :: as) n env hrest]
    rfl

/-- The inputs depending only on the columns below the start make the assumptions hold, and the
result depends only on the columns below the end. -/
theorem hornerFC_assumptions (x : ELin q) : ∀ (as : List (ELin q)) (n : ℕ), x.DependsBelow n →
    (∀ a ∈ as, a.DependsBelow n) →
      (hornerFC r x as).Assumptions n ∧
        ((hornerFC r x as).main.output n).DependsBelow ((hornerFC r x as).main.next n)
  | [], n, _, _ => ⟨trivial, ELin.dependsBelow_zero n⟩
  | [a], _, _, ha => ⟨trivial, ha a (List.mem_singleton_self a)⟩
  | a :: b :: as, n, hx, ha => by
    obtain ⟨hA, hD⟩ := hornerFC_assumptions x (b :: as) n hx
      fun c hc => ha c (List.mem_cons_of_mem _ hc)
    have hle := (hornerFC r x (b :: as)).le_next n
    rw [hornerFC]
    refine ⟨⟨hA, hx.mono hle, hD⟩, ?_⟩
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_next, FormalCircuit.mapOut_output,
      FormalCircuit.mapOut_next, eMulCircuit_next]
    exact ((ha a (List.mem_cons_self ..)).mono (by omega)).add (eMul_output_depends r x _ _)

theorem hornerFC_pre (x : ELin q) : ∀ (as : List (ELin q)) (n : ℕ) (env : Env q),
    (hornerFC r x as).Pre n env
  | [], _, _ => trivial
  | [_], _, _ => trivial
  | a :: b :: as, n, env => by
    rw [hornerFC]
    exact ⟨hornerFC_pre x (b :: as) n env, trivial⟩

theorem hornerFC_rows_length (x : ELin q) : ∀ (as : List (ELin q)) (n : ℕ),
    (rows ((hornerFC r x as).main.ops n)).length = 3 * (as.length - 1)
  | [], _ => rfl
  | [_], _ => rfl
  | a :: b :: as, n => by
    rw [hornerFC, FormalCircuit.rows_andThen, List.length_append, hornerFC_rows_length x (b :: as) n,
      FormalCircuit.mapOut_ops, eMulCircuit_rows_length]
    simp only [List.length_cons]
    omega

/-! ## The round chain -/

/-- `roundPoly`'s coefficients from the message `ms = (c₀, c₂, c₃, …)` and the claim `c`, as forms:
the linear coefficient `c − 2c₀ − Σ_{j ≥ 2} c_j` is a form and takes no row. -/
def roundForms (ms : List (ELin q)) (c : ELin q) : List (ELin q) :=
  match ms with
  | [] => []
  | c₀ :: rest => c₀ :: (c.sub (c₀.add c₀)).sub (rest.foldr ELin.add ELin.zero) :: rest

omit [Fact (Odd q)] in
theorem eval_foldr_add (env : Env q) : ∀ l : List (ELin q),
    ((l.foldr ELin.add ELin.zero).eval env : Fq2 q r) = (l.map (·.eval env)).foldr (· + ·) 0
  | [] => ELin.eval_zero env
  | a :: l => by
    rw [List.foldr_cons, ELin.eval_add, eval_foldr_add env l]
    rfl

omit [Fact (Odd q)] in
theorem eval_roundForms (ms : List (ELin q)) (c : ELin q) (env : Env q) :
    (roundForms ms c).map (·.eval env) = (roundPoly (ms.map (·.eval env)) (c.eval env : Fq2 q r)).coeffs := by
  cases ms with
  | nil => rfl
  | cons c₀ rest =>
    simp only [roundForms, roundPoly, List.map_cons, ELin.eval_sub, ELin.eval_add, eval_foldr_add]

omit [Fact (Odd q)] in
theorem foldr_add_depends {n : ℕ} : ∀ l : List (ELin q), (∀ a ∈ l, a.DependsBelow n) →
    (l.foldr ELin.add ELin.zero).DependsBelow n
  | [], _ => ELin.dependsBelow_zero n
  | a :: l, h => (h a (List.mem_cons_self ..)).add
      (foldr_add_depends l fun b hb => h b (List.mem_cons_of_mem _ hb))

omit [Fact (Odd q)] in
theorem roundForms_depends {ms : List (ELin q)} {c : ELin q} {n : ℕ} (hm : ∀ a ∈ ms, a.DependsBelow n)
    (hc : c.DependsBelow n) : ∀ a ∈ roundForms ms c, a.DependsBelow n := by
  cases ms with
  | nil => exact fun _ h => absurd h List.not_mem_nil
  | cons c₀ rest =>
    have h₀ := hm c₀ (List.mem_cons_self ..)
    have hr : ∀ a ∈ rest, a.DependsBelow n := fun a ha => hm a (List.mem_cons_of_mem _ ha)
    intro a ha
    simp only [roundForms, List.mem_cons] at ha
    rcases ha with rfl | rfl | ha
    · exact h₀
    · exact (hc.sub (h₀.add h₀)).sub (foldr_add_depends rest hr)
    · exact hr a ha

omit [Fact (Odd q)] in
theorem length_roundForms (ms : List (ELin q)) (c : ELin q) :
    (roundForms ms c).length - 1 = ms.length := by
  cases ms with
  | nil => rfl
  | cons c₀ rest => simp [roundForms]

/-- A round on values: its polynomial, from its message and the claim, at its challenge. -/
def roundStep (c : Fq2 q r) (m : List (Fq2 q r) × Fq2 q r) : Fq2 q r :=
  (roundPoly m.1 c).eval m.2

/-- The sum-check rounds from the claimed sum `c`, each round a message and its challenge: each
round's polynomial from its message and the claim so far, at its challenge, gives the next claim. -/
def chainFC : ELin q → List (List (ELin q) × ELin q) → FormalCircuit q (ELin q)
  | c, [] => FormalCircuit.pureFC c
  | c, (ms, ρ) :: rounds => (hornerFC r ρ (roundForms ms c)).andThen fun c' => chainFC c' rounds

theorem chainFC_sound : ∀ (rounds : List (List (ELin q) × ELin q)) (c : ELin q) (n : ℕ)
    (env : Env q), (chainFC r c rounds).Spec n env →
      (((chainFC r c rounds).main.output n).eval env : Fq2 q r) =
        (rounds.map fun p => (p.1.map (·.eval env), p.2.eval env)).foldl (roundStep r) (c.eval env)
  | [], _, _, _, _ => rfl
  | (ms, ρ) :: rounds, c, n, env, h => by
    rw [chainFC] at h ⊢
    obtain ⟨hh, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, chainFC_sound rounds _ _ env hrest, List.map_cons,
      List.foldl_cons, hornerFC_sound r ρ _ n env hh, eval_roundForms]
    rfl

theorem chainFC_assumptions : ∀ (rounds : List (List (ELin q) × ELin q)) (c : ELin q) (n : ℕ),
    c.DependsBelow n → (∀ p ∈ rounds, (∀ a ∈ p.1, a.DependsBelow n) ∧ p.2.DependsBelow n) →
      (chainFC r c rounds).Assumptions n ∧
        ((chainFC r c rounds).main.output n).DependsBelow ((chainFC r c rounds).main.next n)
  | [], _, _, hc, _ => ⟨trivial, hc⟩
  | (ms, ρ) :: rounds, c, n, hc, hr => by
    have h₀ := hr (ms, ρ) (List.mem_cons_self ..)
    obtain ⟨hA, hD⟩ := hornerFC_assumptions r ρ (roundForms ms c) n h₀.2 (roundForms_depends h₀.1 hc)
    have hle := (hornerFC r ρ (roundForms ms c)).le_next n
    rw [chainFC]
    obtain ⟨hA', hD'⟩ := chainFC_assumptions rounds _ _ hD fun p hp =>
      have h := hr p (List.mem_cons_of_mem _ hp)
      ⟨fun a ha => (h.1 a ha).mono hle, h.2.mono hle⟩
    exact ⟨⟨hA, hA'⟩, hD'⟩

theorem chainFC_pre : ∀ (rounds : List (List (ELin q) × ELin q)) (c : ELin q) (n : ℕ) (env : Env q),
    (chainFC r c rounds).Pre n env
  | [], _, _, _ => trivial
  | (ms, ρ) :: rounds, c, n, env => by
    rw [chainFC]
    exact ⟨hornerFC_pre r ρ _ n env, chainFC_pre rounds _ _ _⟩

theorem chainFC_rows_length : ∀ (rounds : List (List (ELin q) × ELin q)) (c : ELin q) (n : ℕ),
    (rows ((chainFC r c rounds).main.ops n)).length = 3 * (rounds.map (·.1.length)).sum
  | [], _, _ => rfl
  | (ms, ρ) :: rounds, c, n => by
    rw [chainFC, FormalCircuit.rows_andThen, List.length_append, hornerFC_rows_length,
      length_roundForms, chainFC_rows_length rounds, List.map_cons, List.sum_cons]
    ring

variable {r}

omit [Fact (Odd q)] in
/-- `roundClaim`'s claims fold `roundStep` over the rounds so far. -/
theorem roundClaim_eq_foldl {ℓ : ℕ} (ms : Fin ℓ → List (Fq2 q r)) (ρ : Fin ℓ → Fq2 q r)
    (c₀ : Fq2 q r) : ∀ (i : ℕ) (h : i ≤ ℓ),
      roundClaim ms ρ c₀ i h = ((List.ofFn fun j => (ms j, ρ j)).take i).foldl (roundStep r) c₀
  | 0, _ => rfl
  | i + 1, h => by
    rw [roundClaim, roundClaim_eq_foldl ms ρ c₀ i (Nat.le_of_succ_le h), List.take_add_one,
      List.foldl_append, List.getElem?_ofFn, dite_eq_left (show i < ℓ from h)]
    rfl

variable (r)

/-- The rounds' rows give `roundClaim`'s last claim, from the messages `ms`, the challenges `ρ`
and the claimed sum `c₀`, as the verifier computes it. -/
theorem chain_sound {ℓ : ℕ} (ms : Fin ℓ → List (ELin q)) (ρ : Fin ℓ → ELin q) (c₀ : ELin q) (n : ℕ)
    (env : Env q) (h : (chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).Spec n env) :
    (((chainFC r c₀ (List.ofFn fun i => (ms i, ρ i))).main.output n).eval env : Fq2 q r) =
      roundClaim (fun i => (ms i).map (·.eval env)) (fun i => (ρ i).eval env) (c₀.eval env) ℓ
        le_rfl := by
  rw [chainFC_sound r _ c₀ n env h, roundClaim_eq_foldl, List.take_of_length_le (by simp),
    List.map_ofFn]
  rfl

/-! ## `eq` -/

/-- `α ρ + (1 − α)(1 − ρ)` from the product `p = α ρ`: `2p − α − ρ + 1`, with no row. -/
def eqFactor (a b p : ELin q) : ELin q :=
  (((p.add p).sub a).sub b).add ELin.one

/-- `eq` over the coordinate pairs `ps`, `∏_j (α_j ρ_j + (1 − α_j)(1 − ρ_j))`: one product for each
factor, and one to multiply each factor but the last into the rest. -/
def eqFC : List (ELin q × ELin q) → FormalCircuit q (ELin q)
  | [] => FormalCircuit.pureFC ELin.one
  | [(a, b)] => (eMulCircuit r a b).mapOut (eqFactor a b)
  | (a, b) :: p :: ps => (eqFC (p :: ps)).andThen fun e =>
      (eMulCircuit r a b).andThen fun m => eMulCircuit r (eqFactor a b m) e

/-- A factor of `eq` on values. -/
def eqFactorV (α ρ : Fq2 q r) : Fq2 q r :=
  α * ρ + (1 - α) * (1 - ρ)

omit [Fact (Odd q)] in
theorem eval_eqFactor (a b p : ELin q) (env : Env q)
    (hp : (p.eval env : Fq2 q r) = a.eval env * b.eval env) :
    ((eqFactor a b p).eval env : Fq2 q r) = eqFactorV r (a.eval env) (b.eval env) := by
  rw [eqFactor, ELin.eval_add, ELin.eval_sub, ELin.eval_sub, ELin.eval_add, ELin.eval_one, hp,
    eqFactorV]
  ring

theorem eqFC_sound : ∀ (ps : List (ELin q × ELin q)) (n : ℕ) (env : Env q), (eqFC r ps).Spec n env →
    (((eqFC r ps).main.output n).eval env : Fq2 q r) =
      (ps.map fun p => eqFactorV r (p.1.eval env) (p.2.eval env)).prod
  | [], _, env, _ => by
    show (ELin.one.eval env : Fq2 q r) = 1
    rw [ELin.eval_one]
  | [(a, b)], n, env, h => by
    rw [eqFC] at h ⊢
    have hm : (((eMulCircuit r a b).main.output n).eval env : Fq2 q r) =
        a.eval env * b.eval env := h
    rw [FormalCircuit.mapOut_output, eval_eqFactor r a b _ env hm, List.map_singleton,
      List.prod_singleton]
  | (a, b) :: p :: ps, n, env, h => by
    rw [eqFC] at h ⊢
    obtain ⟨hrest, hm₁, hm₂⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have ih := eqFC_sound (p :: ps) n env hrest
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output]
    generalize (eqFC r (p :: ps)).main.next n = n₁ at hm₁ hm₂ ⊢
    generalize (eqFC r (p :: ps)).main.output n = e at ih hm₂ ⊢
    have hm : (((eMulCircuit r a b).main.output n₁).eval env : Fq2 q r) =
        a.eval env * b.eval env := hm₁
    have h₂ : (((eMulCircuit r (eqFactor a b ((eMulCircuit r a b).main.output n₁)) e).main.output
        ((eMulCircuit r a b).main.next n₁)).eval env : Fq2 q r) =
        (eqFactor a b ((eMulCircuit r a b).main.output n₁)).eval env * e.eval env := hm₂
    rw [h₂, eval_eqFactor r a b _ env hm, List.map_cons, List.prod_cons, ih]

theorem eqFC_assumptions : ∀ (ps : List (ELin q × ELin q)) (n : ℕ),
    (∀ p ∈ ps, p.1.DependsBelow n ∧ p.2.DependsBelow n) →
      (eqFC r ps).Assumptions n ∧
        ((eqFC r ps).main.output n).DependsBelow ((eqFC r ps).main.next n)
  | [], n, _ => ⟨trivial, ELin.dependsBelow_one n⟩
  | [(a, b)], n, hp => by
    have h := hp (a, b) (List.mem_singleton_self _)
    rw [eqFC]
    refine ⟨h, ?_⟩
    rw [FormalCircuit.mapOut_output, FormalCircuit.mapOut_next, eMulCircuit_next]
    exact (((eMul_output_depends r a b n).add (eMul_output_depends r a b n)).sub
      (h.1.mono (by omega))).sub (h.2.mono (by omega)) |>.add (ELin.dependsBelow_one _)
  | (a, b) :: p :: ps, n, hp => by
    have h := hp (a, b) (List.mem_cons_self ..)
    obtain ⟨hA, hD⟩ := eqFC_assumptions (p :: ps) n fun x hx => hp x (List.mem_cons_of_mem _ hx)
    have hle := (eqFC r (p :: ps)).le_next n
    rw [eqFC]
    simp only [FormalCircuit.andThen_assumptions, FormalCircuit.andThen_output,
      FormalCircuit.andThen_next, eMulCircuit_next]
    generalize (eqFC r (p :: ps)).main.next n = n₁ at hle hD ⊢
    have hf : (eqFactor a b ((eMul r a b).output n₁)).DependsBelow (n₁ + 3) :=
      ((((eMul_output_depends r a b n₁).add (eMul_output_depends r a b n₁)).sub
        (h.1.mono (by omega))).sub (h.2.mono (by omega))).add (ELin.dependsBelow_one _)
    exact ⟨⟨hA, ⟨h.1.mono hle, h.2.mono hle⟩, hf, hD.mono (by omega)⟩, eMul_output_depends r _ _ _⟩

theorem eqFC_pre : ∀ (ps : List (ELin q × ELin q)) (n : ℕ) (env : Env q), (eqFC r ps).Pre n env
  | [], _, _ => trivial
  | [_], _, _ => trivial
  | (a, b) :: p :: ps, n, env => by
    rw [eqFC]
    exact ⟨eqFC_pre (p :: ps) n env, trivial, trivial⟩

theorem eqFC_rows_length : ∀ (ps : List (ELin q × ELin q)) (n : ℕ),
    (rows ((eqFC r ps).main.ops n)).length = 3 * (2 * ps.length - 1)
  | [], _ => rfl
  | [(a, b)], n => by
    rw [eqFC, FormalCircuit.mapOut_ops, eMulCircuit_rows_length]
    rfl
  | (a, b) :: p :: ps, n => by
    rw [eqFC, FormalCircuit.rows_andThen, List.length_append, eqFC_rows_length (p :: ps) n,
      FormalCircuit.rows_andThen, List.length_append, eMulCircuit_rows_length,
      eMulCircuit_rows_length]
    simp only [List.length_cons]
    omega

/-- `eq`'s rows give `eqVal` of the coordinates' values, over a field `E`. -/
theorem eq_sound [Fact q.Prime] [Fact (NonSquare q r)] {ℓ : ℕ} (α ρ : Fin ℓ → ELin q) (n : ℕ)
    (env : Env q) (h : (eqFC r (List.ofFn fun j => (α j, ρ j))).Spec n env) :
    (((eqFC r (List.ofFn fun j => (α j, ρ j))).main.output n).eval env : Fq2 q r) =
      eqVal (fun j => (α j).eval env) (fun j => (ρ j).eval env) := by
  rw [eqFC_sound r _ n env h, List.map_ofFn, List.prod_ofFn]
  rfl

end ProtogaLattice.Exec.Circuit
