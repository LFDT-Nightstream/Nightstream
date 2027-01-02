import ProtogaLattice.Proofs.Circuits.Gadgets.Tower4

/-!
# Formulas over `K` as formal circuits

Roadmap of variant R, unit U5. The compiled accumulation verifier
(`Spec.Accumulation.Hash.Compiled`, `Decides`) asks for equalities between formulas in elements of
the challenge field `K = Exec.Fq4`: sums, products, and products with elements of `F_q`. This
module is those formulas as data, and one compiler from a formula to a formal circuit, so that a
circuit's meaning is the formula's value and its size is the formula's count of products.

* `FormalCircuit.atStart`: a circuit chosen from its own first column.
* `KExpr ι σ`: a formula over named elements `ι` of `K` and named elements `σ` of `F_q`.
  `KExpr.eval` is its value in `K`, and `KExpr.cost` is `7` for each product in `K` and `4` for
  each product with an element of `F_q`.
* `KExpr.sumE`, `prodE`, `hornerE`, `roundChecks`: a sum, a product, a polynomial at a point by
  Horner's rule, and the differences that the decision of a sum-check asks to vanish.
* `KExpr.compile`: a formula on the forms that its names stand for, with `kMulFC` for each
  product and `kScaleFC` for each product with a form of `F_q`. `KExpr.compile_sized`: its
  columns and rows are `KExpr.cost`.
* `diffsFC`, `zerosFC`: a list of formulas in turn, and the rows that ask a list of elements of
  `K` to be `0`.
* `eqTabFC r n γ`: the `2^n` values `eq(i, γ)` in the binary order, the last coordinate the
  high bit, in `2^n − 1` products.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit

variable {q : ℕ} [NeZero q]

/-- The circuit `c n` from the column `n`: a circuit that reads its own first column. -/
def FormalCircuit.atStart {α : Type} (c : ℕ → FormalCircuit q α) : FormalCircuit q α where
  main n := (c n).main n
  Assumptions n := (c n).Assumptions n
  Spec n env := (c n).Spec n env
  Pre n env := (c n).Pre n env
  next_eq n := (c n).next_eq n
  sound n env := (c n).sound n env
  complete n env := (c n).complete n env
  rows_depend n := (c n).rows_depend n

theorem FormalCircuit.Sized.atStart {α : Type} {c : ℕ → FormalCircuit q α} {w k : ℕ}
    (h : ∀ n, (c n).Sized w k) : (FormalCircuit.atStart c).Sized w k :=
  fun n => h n n

/-- A constant of `K` as forms. -/
def KLin.const {r : ℕ} (c : Fq4 q r) : KLin q :=
  ⟨⟨Lin.ofConst c.lo.re, Lin.ofConst c.lo.im⟩, ⟨Lin.ofConst c.hi.re, Lin.ofConst c.hi.im⟩⟩

/-- A formula over elements of `K` named by `ι` and elements of `F_q` named by `σ`. -/
inductive KExpr (ι σ : Type) where
  | leaf (i : ι)
  | zero
  | add (a b : KExpr ι σ)
  | sub (a b : KExpr ι σ)
  | mul (a b : KExpr ι σ)
  | scale (s : σ) (a : KExpr ι σ)

namespace KExpr

variable {ι σ : Type}

/-- The formula's value in `K` at the values `vK` and `vF` of its names. -/
def eval {r : ℕ} (vK : ι → Fq4 q r) (vF : σ → Fin q) : KExpr ι σ → Fq4 q r
  | leaf i => vK i
  | zero => 0
  | add a b => eval vK vF a + eval vK vF b
  | sub a b => eval vK vF a - eval vK vF b
  | mul a b => eval vK vF a * eval vK vF b
  | scale s a => Fq4.scale (vF s) (eval vK vF a)

/-- The columns of the formula's circuit: `7` for a product in `K`, `4` for a product with an
element of `F_q`. -/
def cost : KExpr ι σ → ℕ
  | leaf _ => 0
  | zero => 0
  | add a b => a.cost + b.cost
  | sub a b => a.cost + b.cost
  | mul a b => a.cost + b.cost + 7
  | scale _ a => a.cost + 4

/-- The sum of a list of formulas. -/
def sumE (l : List (KExpr ι σ)) : KExpr ι σ :=
  l.foldr add zero

/-- The product of a list of formulas, `one` for the empty list. -/
def prodE (one : KExpr ι σ) : List (KExpr ι σ) → KExpr ι σ
  | [] => one
  | [a] => a
  | a :: b :: l => mul a (prodE one (b :: l))

/-- The polynomial with the coefficients `as`, constant first, at `x`, by Horner's rule. -/
def hornerE (x : KExpr ι σ) : List (KExpr ι σ) → KExpr ι σ
  | [] => zero
  | [a] => a
  | a :: b :: l => add a (mul x (hornerE x (b :: l)))

/-- The differences that the decision of a sum-check of `n` rounds asks to vanish
(`HashAccumulation.roundsAccept`): for each round, the message's values at `0` and `1` less the
running claim, and the last claim less `final`. -/
def roundChecks {D : ℕ} : (n : ℕ) → (Fin n → Fin (D + 1) → KExpr ι σ) → (Fin n → KExpr ι σ) →
    KExpr ι σ → KExpr ι σ → List (KExpr ι σ)
  | 0, _, _, claim, final => [sub claim final]
  | n + 1, msgs, pt, claim, final =>
    sub (add (msgs 0 0) (sumE (List.ofFn (msgs 0)))) claim ::
      roundChecks n (Fin.tail msgs) (Fin.tail pt) (hornerE (pt 0) (List.ofFn (msgs 0))) final

theorem length_roundChecks {D : ℕ} : ∀ (n : ℕ) (msgs : Fin n → Fin (D + 1) → KExpr ι σ)
    (pt : Fin n → KExpr ι σ) (claim final : KExpr ι σ),
      (roundChecks n msgs pt claim final).length = n + 1
  | 0, _, _, _, _ => rfl
  | n + 1, msgs, pt, _, _ => by
    rw [roundChecks, List.length_cons, length_roundChecks n]

theorem cost_sumE (l : List (KExpr ι σ)) : (sumE l).cost = (l.map cost).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, ← ih]
    rfl

theorem cost_sumE_ofFn {n : ℕ} (f : Fin n → KExpr ι σ) :
    (sumE (List.ofFn f)).cost = ∑ i, (f i).cost := by
  rw [cost_sumE, List.map_ofFn, List.sum_ofFn]
  rfl

theorem cost_prodE {one : KExpr ι σ} (hone : one.cost = 0) :
    ∀ l : List (KExpr ι σ), (prodE one l).cost = (l.map cost).sum + 7 * (l.length - 1)
  | [] => hone
  | [a] => by simp [prodE]
  | a :: b :: l => by
    rw [prodE, cost, cost_prodE hone (b :: l)]
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    omega

theorem cost_prodE_ofFn {one : KExpr ι σ} (hone : one.cost = 0) {n : ℕ} (f : Fin n → KExpr ι σ) :
    (prodE one (List.ofFn f)).cost = ∑ i, (f i).cost + 7 * (n - 1) := by
  rw [cost_prodE hone, List.map_ofFn, List.sum_ofFn, List.length_ofFn]
  rfl

theorem cost_hornerE {x : KExpr ι σ} (hx : x.cost = 0) :
    ∀ l : List (KExpr ι σ), (∀ a ∈ l, a.cost = 0) → (hornerE x l).cost = 7 * (l.length - 1)
  | [], _ => rfl
  | [a], h => h a (List.mem_singleton_self a)
  | a :: b :: l, h => by
    rw [hornerE, cost, cost, cost_hornerE hx (b :: l) fun c hc => h c (List.mem_cons_of_mem _ hc),
      h a (List.mem_cons_self ..), hx]
    simp only [List.length_cons]
    omega

/-- The decision of a sum-check on named messages and challenges costs the running claim, the
last claim, and `D` products a round. -/
theorem cost_roundChecks {D : ℕ} : ∀ (n : ℕ) (msgs : Fin n → Fin (D + 1) → KExpr ι σ)
    (pt : Fin n → KExpr ι σ) (claim final : KExpr ι σ), (∀ j d, (msgs j d).cost = 0) →
      (∀ j, (pt j).cost = 0) →
        ((roundChecks n msgs pt claim final).map cost).sum = claim.cost + final.cost + n * (7 * D)
  | 0, _, _, claim, final, _, _ => by simp [roundChecks, cost]
  | n + 1, msgs, pt, claim, final, hm, hp => by
    have hs : (sumE (List.ofFn (msgs 0))).cost = 0 := by
      rw [cost_sumE_ofFn]
      exact Finset.sum_eq_zero fun d _ => hm 0 d
    have hh : (hornerE (pt 0) (List.ofFn (msgs 0))).cost = 7 * D := by
      rw [cost_hornerE (hp 0) _ fun a ha => by
        obtain ⟨d, rfl⟩ := List.mem_ofFn.mp ha
        exact hm 0 d, List.length_ofFn, Nat.add_sub_cancel]
    rw [roundChecks, List.map_cons, List.sum_cons,
      cost_roundChecks n (Fin.tail msgs) (Fin.tail pt) _ _ (fun j d => hm j.succ d)
        fun j => hp j.succ, hh]
    simp only [cost, hm 0 0, hs]
    ring

section Compile

variable [Fact q.Prime] [Fact (5 < q)] (r : ℕ) (cK : ι → KLin q) (cF : σ → Lin q)

/-- **A formula as a formal circuit** on the forms `cK` and `cF` of its names: its result is
forms of the formula's value. -/
def compile : KExpr ι σ → FormalCircuit q (KLin q)
  | leaf i => pureFC (cK i)
  | zero => pureFC KLin.zero
  | add a b => (compile a).andThen fun x => (compile b).mapOut (KLin.add x)
  | sub a b => (compile a).andThen fun x => (compile b).mapOut (KLin.sub x)
  | mul a b => (compile a).andThen fun x => (compile b).andThen fun y => kMulFC r x y
  | scale s a => (compile a).andThen fun x => kScaleFC (cF s) x

/-- **A formula's size**: `KExpr.cost` columns and as many rows. -/
theorem compile_sized : ∀ e : KExpr ι σ, (compile r cK cF e).Sized e.cost e.cost
  | leaf _ => pureFC_sized _
  | zero => pureFC_sized _
  | add a b => (compile_sized a).andThen fun _ => (compile_sized b).mapOut _
  | sub a b => (compile_sized a).andThen fun _ => (compile_sized b).mapOut _
  | mul a b => ((compile_sized a).andThen fun _ =>
      (compile_sized b).andThen fun _ => kMulFC_sized r _ _).congr (Nat.add_assoc ..).symm
        (Nat.add_assoc ..).symm
  | scale _ a => (compile_sized a).andThen fun _ => kScaleFC_sized _ _

end Compile

end KExpr

section Lists

variable [Fact q.Prime] [Fact (5 < q)] (r : ℕ) {ι σ : Type} (cK : ι → KLin q) (cF : σ → Lin q)

/-- The formulas `es` in turn, their results as a list. -/
def diffsFC (es : List (KExpr ι σ)) : FormalCircuit q (List (KLin q)) :=
  listFC (es.map (KExpr.compile r cK cF))

theorem diffsFC_length (es : List (KExpr ι σ)) (n : ℕ) :
    ((diffsFC r cK cF es).main.output n).length = es.length := by
  rw [diffsFC, listFC_length, List.length_map]

theorem diffsFC_sized : ∀ es : List (KExpr ι σ),
    (diffsFC r cK cF es).Sized (es.map KExpr.cost).sum (es.map KExpr.cost).sum
  | [] => pureFC_sized _
  | e :: es => (KExpr.compile_sized r cK cF e).andThen fun _ => (diffsFC_sized es).mapOut _

omit [Fact q.Prime] [Fact (5 < q)] in
/-- Each element of `K` in `ds` is `0`: four rows an element. -/
def zerosFC (ds : List (KLin q)) : FormalCircuit q Unit :=
  (listFC (ds.map fun d => kEqFC d KLin.zero)).mapOut fun _ => ()

omit [Fact q.Prime] [Fact (5 < q)] in
theorem zerosFC_sized (ds : List (KLin q)) : (zerosFC ds).Sized 0 (ds.length * 4) :=
  ((listFC_sized _ fun c hc => by
    obtain ⟨d, -, rfl⟩ := List.mem_map.mp hc
    exact kEqFC_sized d KLin.zero).mapOut _).congr (by rw [Nat.mul_zero])
      (by rw [List.length_map])

/-- **The table of `eq(i, γ)`** for `i` in `{0,1}^n` in the binary order: the table of the first
`n` coordinates, each entry times `γ_n` in the upper half and less that product in the lower. -/
def eqTabFC : (n : ℕ) → (Fin n → KLin q) → FormalCircuit q (List (KLin q))
  | 0, _ => pureFC [KLin.one]
  | n + 1, γ =>
    (eqTabFC n (Fin.init γ)).andThen fun tab =>
      (listFC (tab.map fun e => kMulFC r e (γ (Fin.last n)))).mapOut fun hi =>
        List.zipWith KLin.sub tab hi ++ hi

theorem eqTabFC_length : ∀ (n : ℕ) (γ : Fin n → KLin q) (m : ℕ),
    ((eqTabFC r n γ).main.output m).length = 2 ^ n
  | 0, _, _ => rfl
  | n + 1, γ, m => by
    rw [eqTabFC, andThen_output, mapOut_output, List.length_append, List.length_zipWith,
      listFC_length, List.length_map, eqTabFC_length n, Nat.min_self, pow_succ]
    omega

/-- The table of `2^n` entries takes `2^n − 1` products. -/
theorem eqTabFC_sized : ∀ (n : ℕ) (γ : Fin n → KLin q),
    (eqTabFC r n γ).Sized (7 * (2 ^ n - 1)) (7 * (2 ^ n - 1))
  | 0, _ => pureFC_sized _
  | n + 1, γ => by
    have hp : 0 < 2 ^ n := Nat.two_pow_pos n
    refine ((eqTabFC_sized n (Fin.init γ)).andThen (w₂ := 2 ^ n * 7) (k₂ := 2 ^ n * 7)
      fun m => ?_).congr (by rw [pow_succ]; omega) (by rw [pow_succ]; omega)
    have h := (listFC_sized (((eqTabFC r n (Fin.init γ)).main.output m).map fun e =>
      kMulFC r e (γ (Fin.last n))) fun c hc => by
        obtain ⟨e, -, rfl⟩ := List.mem_map.mp hc
        exact kMulFC_sized r e _).mapOut fun hi =>
          List.zipWith KLin.sub ((eqTabFC r n (Fin.init γ)).main.output m) hi ++ hi
    rwa [List.length_map, eqTabFC_length] at h

end Lists

end ProtogaLattice.Exec.Circuit
