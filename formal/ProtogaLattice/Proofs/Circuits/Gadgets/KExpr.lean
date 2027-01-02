import ProtogaLattice.Implementation.Circuits.Gadgets.KExpr
import ProtogaLattice.Proofs.Folding.Range.NC

/-!
# Formulas over `K` as circuits: values, assumptions and preconditions

Roadmap of variant R, unit U5b. The meaning of the circuits of
`Implementation.Circuits.Gadgets.KExpr`.

* `KExpr.compile_sound`: a formula's circuit results in forms of the formula's value.
  `KExpr.compile_assume`: it assumes only that its names' forms depend on the columns below its
  start. `KExpr.compile_noPre`: its prover needs nothing of the assignment.
* `diffsFC_sound`, `diffsFC_assume`, `diffsFC_noPre`: the same for a list of formulas.
* `zerosFC_sound`, `zerosFC_assume`, `zerosFC_pre`: the rows of `zerosFC` hold exactly of
  elements that are `0`. `diffs_zero`: formulas whose results it takes have the value `0`.
* `eqTab`: the table of `eq(i, γ)` in the binary order. `eqTab_getD`: its entry at the index of
  `i` is `eqVal (cube i) γ`. `eqTabFC_sound`, `eqTabFC_assume`, `eqTabFC_noPre`.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit RoK Protocols

variable {q : ℕ} [NeZero q]

namespace KExpr

variable {ι σ : Type} [Fact q.Prime] [Fact (5 < q)] (r : ℕ) (cK : ι → KLin q) (cF : σ → Lin q)

/-- **A formula's circuit computes the formula.** Where its rows' meaning holds, its result is
forms of `KExpr.eval` at the values of its names' forms. -/
theorem compile_sound : ∀ (e : KExpr ι σ) (n : ℕ) (env : Env q), (compile r cK cF e).Spec n env →
    (((compile r cK cF e).main.output n).eval env : Fq4 q r) =
      e.eval (fun i => (cK i).eval env) fun s => (cF s).eval env
  | leaf _, _, _, _ => rfl
  | zero, _, env, _ => KLin.eval_zero env
  | add a b, n, env, h => by
    obtain ⟨ha, hb⟩ := h
    rw [compile, andThen_output, mapOut_output, KLin.eval_add, compile_sound a n env ha,
      compile_sound b _ env hb]
    rfl
  | sub a b, n, env, h => by
    obtain ⟨ha, hb⟩ := h
    rw [compile, andThen_output, mapOut_output, KLin.eval_sub, compile_sound a n env ha,
      compile_sound b _ env hb]
    rfl
  | mul a b, n, env, h => by
    obtain ⟨ha, hb, hm⟩ := h
    rw [compile, andThen_output, andThen_output, kMulFC_sound r hm, compile_sound a n env ha,
      compile_sound b _ env hb]
    rfl
  | scale s a, n, env, h => by
    obtain ⟨ha, hs⟩ := h
    rw [compile, andThen_output, kScaleFC_sound _ _ hs, compile_sound a n env ha]
    rfl

/-- A formula's circuit assumes that its names' forms depend only on the columns below its
start, and its result depends only on the columns below its end. -/
theorem compile_assume : ∀ (e : KExpr ι σ) (n : ℕ), (∀ i, (cK i).DependsBelow n) →
    (∀ s, (cF s).DependsBelow n) →
      (compile r cK cF e).Assumptions n ∧
        ((compile r cK cF e).main.output n).DependsBelow ((compile r cK cF e).main.next n)
  | leaf i, _, hK, _ => ⟨trivial, hK i⟩
  | zero, n, _, _ => ⟨trivial, KLin.dependsBelow_zero n⟩
  | add a b, n, hK, hF => by
    obtain ⟨hA, hD⟩ := compile_assume a n hK hF
    have hle := (compile r cK cF a).le_next n
    obtain ⟨hB, hD'⟩ := compile_assume b _ (fun i => (hK i).mono hle) fun s => (hF s).mono hle
    exact ⟨⟨hA, hB⟩, (hD.mono ((compile r cK cF b).le_next _)).add hD'⟩
  | sub a b, n, hK, hF => by
    obtain ⟨hA, hD⟩ := compile_assume a n hK hF
    have hle := (compile r cK cF a).le_next n
    obtain ⟨hB, hD'⟩ := compile_assume b _ (fun i => (hK i).mono hle) fun s => (hF s).mono hle
    exact ⟨⟨hA, hB⟩, (hD.mono ((compile r cK cF b).le_next _)).sub hD'⟩
  | mul a b, n, hK, hF => by
    obtain ⟨hA, hD⟩ := compile_assume a n hK hF
    have hle := (compile r cK cF a).le_next n
    obtain ⟨hB, hD'⟩ := compile_assume b _ (fun i => (hK i).mono hle) fun s => (hF s).mono hle
    obtain ⟨hM, hD''⟩ := kMulFC_assumptions r (hD.mono ((compile r cK cF b).le_next _)) hD'
    exact ⟨⟨hA, hB, hM⟩, hD''⟩
  | scale s a, n, hK, hF => by
    obtain ⟨hA, hD⟩ := compile_assume a n hK hF
    obtain ⟨hS, hD'⟩ := kScaleFC_assumptions ((hF s).mono ((compile r cK cF a).le_next n)) hD
    exact ⟨⟨hA, hS⟩, hD'⟩

theorem compile_noPre : ∀ e : KExpr ι σ, (compile r cK cF e).NoPre
  | leaf _ => fun _ _ => trivial
  | zero => fun _ _ => trivial
  | add a b => andThen_noPre (compile_noPre a) fun _ => compile_noPre b
  | sub a b => andThen_noPre (compile_noPre a) fun _ => compile_noPre b
  | mul a b => andThen_noPre (compile_noPre a) fun _ =>
      andThen_noPre (compile_noPre b) fun _ => kMulFC_noPre r _ _
  | scale _ a => andThen_noPre (compile_noPre a) fun _ => kScaleFC_noPre _ _

end KExpr

section Lists

variable {ι σ : Type} [Fact q.Prime] [Fact (5 < q)] (r : ℕ) (cK : ι → KLin q) (cF : σ → Lin q)

/-- The formulas' circuits result in forms of the formulas' values. -/
theorem diffsFC_sound (es : List (KExpr ι σ)) {n : ℕ} {env : Env q}
    (h : (diffsFC r cK cF es).Spec n env) :
    ((diffsFC r cK cF es).main.output n).map (fun d => (d.eval env : Fq4 q r)) =
      es.map fun e => e.eval (fun i => (cK i).eval env) fun s => (cF s).eval env :=
  listFC_sound _ _ _ (by rw [List.length_map, List.length_map]) n env (fun j hj m hs => by
    simp only [List.getElem_map] at hs ⊢
    exact KExpr.compile_sound r cK cF _ m env hs) h

theorem diffsFC_assume (es : List (KExpr ι σ)) {n : ℕ} (hK : ∀ i, (cK i).DependsBelow n)
    (hF : ∀ s, (cF s).DependsBelow n) :
    (diffsFC r cK cF es).Assumptions n ∧
      ∀ d ∈ (diffsFC r cK cF es).main.output n,
        d.DependsBelow ((diffsFC r cK cF es).main.next n) :=
  listFC_assumptions (fun (d : KLin q) m => d.DependsBelow m) (fun _ _ _ h hm => h.mono hm) _ n
    fun c hc m hm => by
      obtain ⟨e, -, rfl⟩ := List.mem_map.mp hc
      exact KExpr.compile_assume r cK cF e m (fun i => (hK i).mono hm) fun s => (hF s).mono hm

theorem diffsFC_noPre (es : List (KExpr ι σ)) : (diffsFC r cK cF es).NoPre := fun n env =>
  listFC_pre _ n env fun c hc m env' => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hc
    exact KExpr.compile_noPre r cK cF e m env'

omit [Fact q.Prime] [Fact (5 < q)] in
/-- The rows of `zerosFC` mean that every element is `0`. -/
theorem zerosFC_sound {ds : List (KLin q)} {n : ℕ} {env : Env q} (h : (zerosFC ds).Spec n env) :
    ∀ d ∈ ds, (d.eval env : Fq4 q r) = 0 := fun d hd => by
  obtain ⟨m, hm⟩ := listFC_spec _ h (kEqFC d KLin.zero) (List.mem_map.mpr ⟨d, hd, rfl⟩)
  rw [kEqFC_sound (r := r) hm, KLin.eval_zero]

omit [Fact q.Prime] [Fact (5 < q)] in
theorem zerosFC_assume {ds : List (KLin q)} {n : ℕ} (hd : ∀ d ∈ ds, d.DependsBelow n) :
    (zerosFC ds).Assumptions n :=
  (listFC_assumptions (fun (_ : Unit) _ => True) (fun _ _ _ _ _ => trivial) _ n
    fun c hc m hm => by
      obtain ⟨d, hdm, rfl⟩ := List.mem_map.mp hc
      exact ⟨kEqFC_assumptions ((hd d hdm).mono hm) (KLin.dependsBelow_zero m), trivial⟩).1

omit [Fact q.Prime] [Fact (5 < q)] in
/-- The rows of `zerosFC` hold at an assignment where every element is `0`. -/
theorem zerosFC_pre {ds : List (KLin q)} {n : ℕ} {env : Env q}
    (h : ∀ d ∈ ds, (d.eval env : Fq4 q r) = 0) : (zerosFC ds).Pre n env :=
  listFC_pre_rows _ n env (fun c hc m => by
    obtain ⟨d, -, rfl⟩ := List.mem_map.mp hc
    rfl) fun c hc m => by
    obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hc
    exact kEqFC_pre (r := r) (by rw [h d hd, KLin.eval_zero])

/-- Formulas whose results `zerosFC` asks to vanish have the value `0`. -/
theorem diffs_zero (es : List (KExpr ι σ)) {n m : ℕ} {env : Env q}
    (hD : (diffsFC r cK cF es).Spec n env)
    (hz : (zerosFC ((diffsFC r cK cF es).main.output n)).Spec m env) :
    ∀ e ∈ es, e.eval (fun i => (cK i).eval env) (fun s => (cF s).eval env) = (0 : Fq4 q r) :=
  fun e he => by
    have hmem := List.mem_map_of_mem
      (f := fun e : KExpr ι σ => e.eval (fun i => ((cK i).eval env : Fq4 q r))
        fun s => (cF s).eval env) he
    rw [← diffsFC_sound r cK cF es hD] at hmem
    obtain ⟨d, hd, hde⟩ := List.mem_map.mp hmem
    rw [← hde]
    exact zerosFC_sound (r := r) hz d hd

end Lists

/-! ## The table of `eq` -/

section Table

/-- The table of `eq(i, γ)` for `i` in `{0,1}^n` in the binary order. -/
def eqTab {K : Type*} [Ring K] : (n : ℕ) → (Fin n → K) → List K
  | 0, _ => [1]
  | n + 1, γ =>
    List.zipWith (· - ·) (eqTab n (Fin.init γ)) ((eqTab n (Fin.init γ)).map (· * γ (Fin.last n))) ++
      (eqTab n (Fin.init γ)).map (· * γ (Fin.last n))

theorem length_eqTab {K : Type*} [Ring K] : ∀ (n : ℕ) (γ : Fin n → K), (eqTab n γ).length = 2 ^ n
  | 0, _ => rfl
  | n + 1, γ => by
    rw [eqTab, List.length_append, List.length_zipWith, List.length_map, length_eqTab n,
      Nat.min_self, pow_succ]
    omega

/-- The index of a point is that of its first `n` coordinates, and `2^n` more where the last
is set. -/
theorem val_binEquiv_succ (n : ℕ) (i : Fin (n + 1) → Bool) :
    (binEquiv (n + 1) i).val =
      (binEquiv n (Fin.init i)).val + if i (Fin.last n) then 2 ^ n else 0 := by
  rw [val_binEquiv, val_binEquiv, Fin.sum_univ_castSucc]
  rfl

/-- **The table's entry at the index of `i` is `eq(i, γ)`.** -/
theorem eqTab_getD {K : Type*} [Field K] : ∀ (n : ℕ) (γ : Fin n → K) (i : Fin n → Bool),
    (eqTab n γ).getD (binEquiv n i).val 0 = eqVal (cube i) γ
  | 0, γ, i => by
    have h0 : (binEquiv 0 i).val = 0 := by
      have := (binEquiv 0 i).isLt
      omega
    rw [h0, eqVal_cube, Finset.univ_eq_empty, Finset.prod_empty]
    rfl
  | n + 1, γ, i => by
    have ih := eqTab_getD n (Fin.init γ) (Fin.init i)
    have hlt := (binEquiv n (Fin.init i)).isLt
    have hlen := length_eqTab n (Fin.init γ)
    have hprod : eqVal (cube i) γ =
        eqVal (cube (Fin.init i)) (Fin.init γ) *
          (if i (Fin.last n) then γ (Fin.last n) else 1 - γ (Fin.last n)) := by
      rw [eqVal_cube, eqVal_cube, Fin.prod_univ_castSucc]
      rfl
    rw [List.getD_eq_getElem _ _ (by rw [hlen]; exact hlt)] at ih
    rw [hprod, ← ih, eqTab, val_binEquiv_succ]
    by_cases hb : i (Fin.last n)
    · rw [ite_eq_left hb, ite_eq_left hb, List.getD_eq_getElem?_getD, List.getElem?_append_right (by
        rw [List.length_zipWith, List.length_map, hlen, Nat.min_self]; omega)]
      simp only [List.length_zipWith, List.length_map, hlen, Nat.min_self, Nat.add_sub_cancel,
        List.getElem?_map, List.getElem?_eq_getElem (show (binEquiv n (Fin.init i)).val <
          (eqTab n (Fin.init γ)).length by rw [hlen]; exact hlt), Option.map_some,
        Option.getD_some]
    · rw [ite_eq_right hb, ite_eq_right hb]
      simp only [Nat.add_zero]
      rw [List.getD_eq_getElem?_getD,
        List.getElem?_append_left (by
          rw [List.length_zipWith, List.length_map, hlen, Nat.min_self]; exact hlt)]
      simp only [List.getElem?_zipWith, List.getElem?_map, List.getElem?_eq_getElem
        (show (binEquiv n (Fin.init i)).val < (eqTab n (Fin.init γ)).length by
          rw [hlen]; exact hlt), Option.map_some, Option.getD_some]
      ring

variable [Fact q.Prime] [Fact (5 < q)] (r : ℕ)

/-- **The table's circuit results in forms of `eqTab`** at the values of `γ`. -/
theorem eqTabFC_sound : ∀ (n : ℕ) (γ : Fin n → KLin q) (m : ℕ) (env : Env q),
    (eqTabFC r n γ).Spec m env →
      ((eqTabFC r n γ).main.output m).map (fun e => (e.eval env : Fq4 q r)) =
        eqTab n fun i => (γ i).eval env
  | 0, _, _, env, _ => by
    show [(KLin.one.eval env : Fq4 q r)] = [1]
    rw [KLin.eval_one]
  | n + 1, γ, m, env, h => by
    obtain ⟨htab, hhi⟩ := h
    have ih : ((eqTabFC r n (Fin.init γ)).main.output m).map (fun e => (e.eval env : Fq4 q r)) =
        eqTab n (Fin.init fun i => (γ i).eval env) := eqTabFC_sound n (Fin.init γ) m env htab
    have hhi' := listFC_sound (fun e : KLin q => (e.eval env : Fq4 q r))
      (((eqTabFC r n (Fin.init γ)).main.output m).map fun e => kMulFC r e (γ (Fin.last n)))
      ((eqTab n (Fin.init fun i => ((γ i).eval env : Fq4 q r))).map
        (· * (γ (Fin.last n)).eval env))
      (by rw [List.length_map, List.length_map, length_eqTab, eqTabFC_length]) _ env
      (fun j hj k hs => by
        simp only [List.getElem_map] at hs ⊢
        rw [kMulFC_sound r hs]
        congr 1
        have := congrArg (·[j]?) ih
        simp only [List.getElem?_map] at this
        rw [List.getElem?_eq_getElem (by simpa using hj), List.getElem?_eq_getElem (by
          rw [length_eqTab]; simpa [eqTabFC_length] using hj)] at this
        simpa using this) hhi
    rw [eqTabFC, andThen_output, mapOut_output, List.map_append, hhi', eqTab]
    congr 1
    rw [List.map_zipWith, ← hhi', ← ih]
    simp only [List.zipWith_map, KLin.eval_sub]

theorem eqTabFC_assume : ∀ (n : ℕ) (γ : Fin n → KLin q) (m : ℕ), (∀ i, (γ i).DependsBelow m) →
    (eqTabFC r n γ).Assumptions m ∧
      ∀ e ∈ (eqTabFC r n γ).main.output m, e.DependsBelow ((eqTabFC r n γ).main.next m)
  | 0, _, m, _ => ⟨trivial, fun e he => by
      rw [List.mem_singleton.mp he]
      exact KLin.dependsBelow_one m⟩
  | n + 1, γ, m, hγ => by
    obtain ⟨hA, hD⟩ := eqTabFC_assume n (Fin.init γ) m fun i => hγ _
    have hle := (eqTabFC r n (Fin.init γ)).le_next m
    obtain ⟨hB, hD'⟩ := listFC_assumptions (fun (d : KLin q) k => d.DependsBelow k)
      (fun _ _ _ h hm => h.mono hm)
      (((eqTabFC r n (Fin.init γ)).main.output m).map fun e => kMulFC r e (γ (Fin.last n))) _
      fun c hc k hk => by
        obtain ⟨e, he, rfl⟩ := List.mem_map.mp hc
        exact kMulFC_assumptions r ((hD e he).mono hk) ((hγ _).mono (hle.trans hk))
    refine ⟨⟨hA, hB⟩, fun e he => ?_⟩
    rw [eqTabFC, andThen_output, mapOut_output] at he
    rw [eqTabFC, andThen_next, mapOut_next]
    rcases List.mem_append.mp he with he | he
    · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem he
      rw [List.getElem_zipWith]
      exact ((hD _ (List.getElem_mem _)).mono (FormalCircuit.le_next _ _)).sub
        (hD' _ (List.getElem_mem _))
    · exact hD' e he

theorem eqTabFC_noPre : ∀ (n : ℕ) (γ : Fin n → KLin q), (eqTabFC r n γ).NoPre
  | 0, _ => fun _ _ => trivial
  | n + 1, γ => andThen_noPre (eqTabFC_noPre n (Fin.init γ)) fun tab k env =>
      listFC_pre _ k env fun c hc k' env' => by
        obtain ⟨e, -, rfl⟩ := List.mem_map.mp hc
        exact kMulFC_noPre r e _ k' env'

end Table

end ProtogaLattice.Exec.Circuit
