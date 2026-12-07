import ProtogaLattice.Implementation.Folding.Lane.Computation.Prover
import ProtogaLattice.Implementation.Folding.Merged.Computation.Columns
import ProtogaLattice.Implementation.Folding.Merged.Computation.BindLinear

/-!
# DR-030: the claims and the twisted reads on the lane cube, by element

DR-030's units H6b and H6c ("The lane fold's cost", items 1 and 5), Rust's `lane::claims` and
`lane::layout::Owners`. Rust reads a secret witness one ring element at a time. Here its two
kernels are stated by element and proved equal to Lean's references, `laneValC` for the claims
and `laneVTab` for the accumulator's matrix tables, column `c`'s ring value being
`col_c = ∑_i 3^i X^{−t_i} w_{k_i}` (`colDigC`).

* `lanesOf`, `blockC`, `pieceC`: element `k`'s lanes in the span (Rust's `Owners::of`), the
  public block `B(k) = ∑ μ(c) 3^i X^{−t}` over them for column weights `μ`, and column `c`'s piece
  `P_{k,c} = ∑ 3^i X^{−t}` over its lanes on `k` (DR-033, item 4). `Pieces`: Rust's elements read
  by their pieces (`Owners::pieces`), each piece's pattern from a list; `blockC_eq_sum_pieceC`:
  `B(k) = ∑_c μ(c) P_{k,c}`.
* `laneValC_succ_eq_sum_col`: matrix claim `(l + 1, a)` at `ρ` is `∑_c μ_{l,a}(c) · col_c`, the
  weights `μ_{l,a}(c) = ∑ coord_a(eq(ρ, y)) v` over column `c`'s cells (`colWeightC`, Rust's
  `weights`). `sum_col_eq_blocks`: that is `μ(0) u + ∑_k B_{l,a}(k) · w_k`, and
  `sum_blocks_pieces`: on elements read by their pieces `P · ∑_{(k,c)} μ(c) w_k` for each
  pattern `P`.
* `ctAtC_eq_coeff_zero`: the reading `ct(ê(β_lo) · p)` is coefficient `0` of `tw(ê_b) · p` in each
  coordinate `b` (`ct(tw(e) · p) = ⟨e, cf(p)⟩`). `ctAtC_mul_monoInvC_mul`: so
  `ct(ê(β_lo) · ω · X^{−t} · w)` is coefficient `t` of `g_b · w`, `g_b = tw(ê_b) · ω`
  (`twFactorC`). `ctAtC_mul_mul_dot`: and `ct(ê(β_lo) · ω · P · w) = ∑_t tw(g_b P)_t cf(w)_t`.
* `colDigC_pieces`, `ctAtC_mul_colDigC`: a column's twisted read `κ(c) = ct(ê(β_lo) · ω · col_c)`
  is `∑_i 3^i (g_b w_{k_i})_{t_i}` over its digits on elements read by their blocks, plus each
  piece's `∑_t tw(g_b P)_t cf(w_k)_t`; column `0` reads `(g_b u)_0`.
* `laneVTab_eq_mulVecE`: `V_{l,a}(y)` is row `y`'s cells applied to the columns' twisted reads,
  `∑ v · κ_{2l+a}(c)` (Rust's `row_reads`); `mulVecE_eq_zero`: a row with no cell reads `0`.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Protocols

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {ℓ₀ ℓ₁ ℓz m s : ℕ}

/-! ## Ring identities -/

/-- `X^{−t}`, the twist of the unit vector `e_t`: `1` at `t = 0` and `−X^{N−t}` after it (Rust's
`(at, sign)`). -/
def monoInvC (t : Fin N) : RqC q N :=
  negaTwRC fun j => if j = t then 1 else 0

theorem RqC.scale_scale (a b : Fin q) (x : RqC q N) :
    RqC.scale a (RqC.scale b x) = RqC.scale (a * b) x :=
  RqC.toRq_injective (by
    rw [RqC.toRq_scale, RqC.toRq_scale, RqC.toRq_scale, toZ_mul, map_mul, mul_assoc])

theorem RqC.mul_scale (a : Fin q) (x y : RqC q N) : x * RqC.scale a y = RqC.scale a (x * y) := by
  rw [mul_comm, RqC.scale_mul_left, mul_comm]

/-- The twist undoes the twisted read: `tw(twRead(y)) = y`. -/
theorem negaTwRC_twReadC (y : RqC q N) : negaTwRC (twReadC y) = y := by
  refine RqC.zcoeff_injective (funext fun i => ?_)
  rw [zcoeff_negaTwRC]
  by_cases hi : i.val = 0
  · rw [dite_eq_left hi]
    obtain rfl : i = ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ := Fin.ext hi
    unfold twReadC
    rw [dite_eq_left rfl]
    rfl
  · rw [dite_eq_right hi]
    have hN : N - i.val ≠ 0 := by have := i.isLt; omega
    have h : twReadC y ⟨N - i.val, by omega⟩ = -y.coeff i := by
      unfold twReadC
      rw [dite_eq_right hN]
      exact congrArg (fun j => -y.coeff j) (Fin.ext (by have := i.isLt; simp only; omega))
    rw [h, toZ_neg, neg_neg]
    rfl

/-- Coefficient `0` of `tw(c) · p` is `∑_t c_t p_t` (`cf_negaTwR_mul`). -/
theorem toZ_coeff_zero_negaTwRC_mul (c : Fin N → Fin q) (p : RqC q N) :
    toZ ((negaTwRC c * p).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩) =
      ∑ t, toZ (c t) * toZ (p.coeff t) := by
  have h := congrFun ((RqC.toRq_eq_iff (x := negaTwRC c * p)).mp rfl)
    ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩
  rw [show toZ ((negaTwRC c * p).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩) =
    RqC.zcoeff (negaTwRC c * p) ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ from rfl, h, RqC.toRq_mul,
    negaTwRC_eq, show (⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ : Fin N) = 0 from rfl,
    Math.cf_negaTwR_mul]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [RqC.cf_toRq]
  rfl

/-- Coefficient `0` of `y · w` is `∑_t twRead(y)_t w_t`. -/
theorem toZ_coeff_zero_mul (y w : RqC q N) :
    toZ ((y * w).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩) =
      ∑ t, toZ (twReadC y t) * toZ (w.coeff t) := by
  conv_lhs => rw [← negaTwRC_twReadC y]
  exact toZ_coeff_zero_negaTwRC_mul _ _

/-- Coefficient `0` of `y · X^{−t}` is coefficient `t` of `y`. -/
theorem coeff_zero_mul_monoInvC (y : RqC q N) (t : Fin N) :
    (y * monoInvC t).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩ = y.coeff t := by
  apply toZ_injective
  rw [mul_comm, monoInvC, toZ_coeff_zero_negaTwRC_mul]
  simp only [apply_ite toZ, toZ_one, toZ_zero, ite_mul, one_mul, zero_mul, sum_ite_eq',
    mem_univ, ite_true]

/-! ## The readings by coefficient -/

/-- Rust's twisted copies' public factors `g_b = tw(ê_b(β_lo)) · ω`, `b = 0, 1`, from the two
coordinates of `ê(β_lo)` (`LaneTables::new`'s `g`). -/
def twFactorC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (ω : RqC q N) :
    RqC q N × RqC q N :=
  (negaTwRC (fun j => (eqLoC idx βlo j).re) * ω, negaTwRC (fun j => (eqLoC idx βlo j).im) * ω)

omit [NeZero N] in
/-- The reading `ct(ê(β_lo) · p)` is `entryC` of `p` at `ê(β_lo)`. -/
theorem ctAtC_eq_entryC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (p : RqC q N) :
    ctAtC idx βlo p = entryC (eqLoC idx βlo) p := by
  rw [ctAtC, derivedClaim, entryC]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [mul_comm, liftCoeff]
  congr 1
  refine Fq2.ext' rfl ?_
  show (0 : RqC q N).coeff t = 0
  exact RqC.coeff_ofFn _ _

omit [NeZero N] in
theorem ctAtC_add (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (x y : RqC q N) :
    ctAtC idx βlo (x + y) = ctAtC idx βlo x + ctAtC idx βlo y := by
  simp only [ctAtC_eq_entryC, entryC_add]

omit [NeZero N] in
theorem ctAtC_scale (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (c : Fin q)
    (x : RqC q N) : ctAtC idx βlo (RqC.scale c x) = Fq2.ofBase c * ctAtC idx βlo x := by
  simp only [ctAtC_eq_entryC, entryC_scale]

theorem ctAtC_sum {ι : Type*} (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r)
    (S : Finset ι) (f : ι → RqC q N) :
    ctAtC idx βlo (∑ i ∈ S, f i) = ∑ i ∈ S, ctAtC idx βlo (f i) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp only [sum_empty, ctAtC_eq_entryC, entryC_zero]
  | insert a S ha ih => rw [sum_insert ha, sum_insert ha, ctAtC_add, ih]

/-- `ct(tw(e) · p) = ⟨e, cf(p)⟩`, DR-003: the reading `ct(ê(β_lo) · p)` is coefficient `0` of
`tw(ê_b) · p` in each coordinate `b`. -/
theorem ctAtC_eq_coeff_zero (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r)
    (p : RqC q N) :
    ctAtC idx βlo p =
      ⟨(negaTwRC (fun j => (eqLoC idx βlo j).re) * p).coeff
          ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩,
        (negaTwRC (fun j => (eqLoC idx βlo j).im) * p).coeff
          ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩⟩ := by
  rw [ctAtC_eq_entryC, entryC]
  apply Fq2.toQA_injective
  rw [← Fq2.equivQA_apply, map_sum]
  ext
  · rw [← QuadraticAlgebra.reₗ_apply, map_sum, Fq2.re_toQA, toZ_coeff_zero_negaTwRC_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [QuadraticAlgebra.reₗ_apply, map_mul, Fq2.equivQA_apply, Fq2.equivQA_apply,
      QuadraticAlgebra.re_mul]
    simp [Fq2.ofBase, toZ_zero, mul_comm]
  · rw [← QuadraticAlgebra.imₗ_apply, map_sum, Fq2.im_toQA, toZ_coeff_zero_negaTwRC_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [QuadraticAlgebra.imₗ_apply, map_mul, Fq2.equivQA_apply, Fq2.equivQA_apply,
      QuadraticAlgebra.im_mul]
    simp [Fq2.ofBase, toZ_zero, mul_comm]

/-- A lane's twisted read: `ct(ê(β_lo) · ω · X^{−t} · w)` is coefficient `t` of `g_b · w` in each
coordinate `b`, the twisted copies `g_b · w` giving every lane of `w` (`twisted_reads`). -/
theorem ctAtC_mul_monoInvC_mul (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r)
    (ω w : RqC q N) (t : Fin N) :
    ctAtC idx βlo (ω * (monoInvC t * w)) =
      ⟨((twFactorC idx βlo ω).1 * w).coeff t, ((twFactorC idx βlo ω).2 * w).coeff t⟩ := by
  rw [ctAtC_eq_coeff_zero]
  have h : ∀ g : RqC q N, g * (ω * (monoInvC t * w)) = g * ω * w * monoInvC t := fun g => by ring
  rw [h, h, coeff_zero_mul_monoInvC, coeff_zero_mul_monoInvC]
  rfl

/-- An aligned element's twisted read: `ct(ê(β_lo) · ω · P · w) = ∑_t tw(g_b P)_t cf(w)_t` in each
coordinate `b`, one product in `E` a coefficient against the public `tw(g_b P)` (`Secret::dot`). -/
theorem ctAtC_mul_mul_dot (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r)
    (ω P w : RqC q N) :
    ctAtC idx βlo (ω * (P * w)) =
      ∑ t, ⟨twReadC ((twFactorC idx βlo ω).1 * P) t, twReadC ((twFactorC idx βlo ω).2 * P) t⟩ *
        Fq2.ofBase (w.coeff t) := by
  rw [← mul_assoc, ctAtC_mul_eq_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [kCoeffLC_eq_twRead, twFactorC, mul_assoc, mul_assoc]

/-! ## The layout by element -/

namespace LaneLayoutC

variable (L : LaneLayoutC ℓz m N)

/-- Element `k`'s lanes (Rust's `Owners::of`): the digits `x = ⟨c, i⟩` of the span on a
coefficient of `k`. -/
def lanesOf (k : Fin m) : Finset (Σ c : Fin ℓz → Bool, Fin (L.span.width c)) :=
  univ.filter fun x => (L.span.lane x).1 = k

/-- The public block of column weights `μ` on element `k`: `B(k) = ∑ μ(c) 3^i X^{−t}` over its
lanes `(t, c, i)` (Rust's `blocks` in `secret_claims`). -/
def blockC (μ : Fin (2 ^ ℓz) → Fin q) (k : Fin m) : RqC q N :=
  ∑ x ∈ L.lanesOf k,
    RqC.scale (μ (binEquiv ℓz x.1) * Fin.ofNat q (3 ^ (x.2 : ℕ))) (monoInvC (L.span.lane x).2)

/-- Column `c`'s piece on element `k`, `P_{k,c} = ∑ 3^i X^{−t}` over its digits' lanes `(t, i)` on
`k` (Rust's `Owners::pieces`). -/
def pieceC (k : Fin m) (c : Fin ℓz → Bool) : RqC q N :=
  ∑ i : Fin (L.span.width c), if (L.span.lane ⟨c, i⟩).1 = k then
    RqC.scale (Fin.ofNat q (3 ^ (i : ℕ))) (monoInvC (L.span.lane ⟨c, i⟩).2) else 0

/-- Column `c` has a digit on element `k`. -/
def onC (k : Fin m) (c : Fin ℓz → Bool) : Prop :=
  ∃ i : Fin (L.span.width c), (L.span.lane ⟨c, i⟩).1 = k

instance (k : Fin m) (c : Fin ℓz → Bool) : Decidable (L.onC k c) :=
  inferInstanceAs (Decidable (∃ i : Fin (L.span.width c), (L.span.lane ⟨c, i⟩).1 = k))

/-- Rust's pieces (`Owners::pieces`): on each element `k` with `sel k`, the piece of each column `c`
with a digit on `k` has the pattern `P (pat k c)` from a list. Any other element is read by its
block. -/
structure Pieces (q : ℕ) [Fact q.Prime] (np : ℕ) where
  sel : Fin m → Bool
  pat : Fin m → (Fin ℓz → Bool) → Fin np
  P : Fin np → RqC q N
  P_eq : ∀ k c, sel k = true → L.onC k c → P (pat k c) = L.pieceC k c

omit [NeZero N] in
/-- A sum over all digits is a sum over the elements of their lanes. -/
theorem sum_sigma_eq_sum_lanesOf {α : Type*} [AddCommMonoid α]
    (f : (Σ c : Fin ℓz → Bool, Fin (L.span.width c)) → α) :
    ∑ x, f x = ∑ k, ∑ x ∈ L.lanesOf k, f x :=
  (sum_fiberwise univ (fun x => (L.span.lane x).1) f).symm

/-- A column with no digit on element `k` has no piece there. -/
theorem pieceC_of_not_onC {k : Fin m} {c : Fin ℓz → Bool} (h : ¬ L.onC k c) :
    L.pieceC (q := q) k c = 0 :=
  sum_eq_zero fun i _ => ite_eq_right fun hi => absurd ⟨i, hi⟩ h

/-- An element's block is its pieces weighted: `B(k) = ∑_c μ(c) P_{k,c}`. -/
theorem blockC_eq_sum_pieceC (μ : Fin (2 ^ ℓz) → Fin q) (k : Fin m) :
    L.blockC μ k = ∑ c, RqC.scale (μ (binEquiv ℓz c)) (L.pieceC k c) := by
  rw [blockC, lanesOf, sum_filter, Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [pieceC, RqC.scale_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  split_ifs
  · rw [RqC.scale_scale]
  · exact (RqC.toRq_injective (by rw [RqC.toRq_scale, RqC.toRq_zero, mul_zero])).symm

end LaneLayoutC

/-! ## The claims by element -/

/-- Matrix claim `(l + 1, a)` at `ρ` is `∑_c μ_{l,a}(c) · col_c`, with the column weights
`μ_{l,a}(c) = ∑ coord_a(eq(ρ, y)) · v` over the cells `(y, c, v)` of the private matrix `l`
(`colWeightC`, Rust's `weights`) and `col_c` the columns' ring values (`colDigC`). -/
theorem laneValC_succ_eq_sum_col (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N)
    (w : Fin (2 ^ ℓ₁) → RqC q N) (l : Fin s) (a : Fin 2) :
    laneValC L cs ρ u w (finProdFinEquiv (l.succ, a)) =
      sumCube ℓz fun b => RqC.scale (colWeightC cs ρ l a (binEquiv ℓz b))
        (L.colDigC u w (binEquiv ℓz b)) := by
  rw [laneValC]
  simp only [Equiv.symm_apply_apply, Fin.cases_succ, withTab]
  rw [claimsOfTab_eq]
  exact claimsOfVec_mulVecRing cs _ ρ l a

/-- By element: `∑_c μ(c) · col_c = μ(0) u + ∑_k B(k) · w_k`, with the public blocks
`B(k) = ∑ μ(c) 3^i X^{−t}` over element `k`'s lanes (Rust's `secret_claims`), when the constant
column has no digit (Rust's `LayoutError::ConstantColumn`). -/
theorem sum_col_eq_blocks (L : LaneLayoutC ℓz m N) (hconst : L.span.width (fun _ => false) = 0)
    (μ : Fin (2 ^ ℓz) → Fin q) (u : RqC q N) (w : Fin m → RqC q N) :
    sumCube ℓz (fun b => RqC.scale (μ (binEquiv ℓz b)) (L.colDigC u w (binEquiv ℓz b))) =
      RqC.scale (μ (binEquiv ℓz fun _ => false)) u + ∑ k, L.blockC μ k * w k := by
  classical
  rw [sumCube_eq, ← add_sum_erase univ
    (fun b => RqC.scale (μ (binEquiv ℓz b)) (L.colDigC u w (binEquiv ℓz b)))
    (mem_univ (fun _ : Fin ℓz => false))]
  congr 1
  · rw [LaneLayoutC.colDigC, ite_eq_left ((binEquiv_eq_zero_iff ℓz _).mpr rfl)]
  -- The other columns' digits, then every column's: the constant one has none.
  have hcol : ∀ b ∈ univ.erase (fun _ : Fin ℓz => false),
      RqC.scale (μ (binEquiv ℓz b)) (L.colDigC u w (binEquiv ℓz b)) =
        ∑ i : Fin (L.span.width b), RqC.scale (μ (binEquiv ℓz b) * Fin.ofNat q (3 ^ (i : ℕ)))
          (monoInvC (L.span.lane ⟨b, i⟩).2) * w (L.span.lane ⟨b, i⟩).1 := fun b hb => by
    rw [LaneLayoutC.colDigC, ite_eq_right (fun h => (mem_erase.mp hb).1
      ((binEquiv_eq_zero_iff ℓz b).mp h)), Equiv.symm_apply_apply, RqC.scale_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [RqC.scale_scale, RqC.scale_mul_left]
    rfl
  rw [sum_congr rfl hcol]
  have hall : ∑ b ∈ univ.erase (fun _ : Fin ℓz => false), ∑ i : Fin (L.span.width b),
      RqC.scale (μ (binEquiv ℓz b) * Fin.ofNat q (3 ^ (i : ℕ)))
        (monoInvC (L.span.lane ⟨b, i⟩).2) * w (L.span.lane ⟨b, i⟩).1 =
      ∑ x : (Σ c : Fin ℓz → Bool, Fin (L.span.width c)),
        RqC.scale (μ (binEquiv ℓz x.1) * Fin.ofNat q (3 ^ (x.2 : ℕ)))
          (monoInvC (L.span.lane x).2) * w (L.span.lane x).1 := by
    rw [Fintype.sum_sigma, ← add_sum_erase univ (fun b => ∑ i : Fin (L.span.width b),
      RqC.scale (μ (binEquiv ℓz b) * Fin.ofNat q (3 ^ (i : ℕ)))
        (monoInvC (L.span.lane ⟨b, i⟩).2) * w (L.span.lane ⟨b, i⟩).1)
      (mem_univ (fun _ : Fin ℓz => false))]
    have h0 : ∑ i : Fin (L.span.width fun _ => false),
        RqC.scale (μ (binEquiv ℓz fun _ => false) * Fin.ofNat q (3 ^ (i : ℕ)))
          (monoInvC (L.span.lane ⟨fun _ => false, i⟩).2) *
          w (L.span.lane ⟨fun _ => false, i⟩).1 = 0 := by
      have : IsEmpty (Fin (L.span.width fun _ => false)) := by rw [hconst]; infer_instance
      exact Finset.sum_of_isEmpty _
    rw [h0, zero_add]
  rw [hall, L.sum_sigma_eq_sum_lanesOf]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [LaneLayoutC.blockC, sum_mul]
  refine Finset.sum_congr rfl fun x hx => ?_
  rw [(mem_filter.mp hx).2]

/-- By pieces: `∑_k B(k) · w_k = ∑_P P · ∑_{(k,c)} μ(c) w_k + ∑_{k not by pieces} B(k) · w_k`, the
first sum over the pieces `(k, c)` of each pattern `P`, each pattern's pieces read through one
scaled sum and one ring product (Rust's `Scaled`). -/
theorem sum_blocks_pieces (L : LaneLayoutC ℓz m N) {np : ℕ} (A : L.Pieces q np)
    (μ : Fin (2 ^ ℓz) → Fin q) (w : Fin m → RqC q N) :
    ∑ k, L.blockC μ k * w k =
      ∑ p : Fin np, A.P p * ∑ kc ∈ univ.filter (fun kc : Fin m × (Fin ℓz → Bool) =>
          A.sel kc.1 = true ∧ L.onC kc.1 kc.2 ∧ A.pat kc.1 kc.2 = p),
          RqC.scale (μ (binEquiv ℓz kc.2)) (w kc.1) +
        ∑ k ∈ univ.filter (fun k => A.sel k = false), L.blockC μ k * w k := by
  classical
  rw [← sum_filter_add_sum_filter_not univ (fun k => A.sel k = true)]
  have hf : (univ.filter fun k => ¬ A.sel k = true) = univ.filter fun k => A.sel k = false := by
    ext k
    simp
  rw [hf]
  congr 1
  have lhs : ∑ k ∈ univ.filter (fun k => A.sel k = true), L.blockC μ k * w k =
      ∑ kc : Fin m × (Fin ℓz → Bool), if A.sel kc.1 = true ∧ L.onC kc.1 kc.2 then
        A.P (A.pat kc.1 kc.2) * RqC.scale (μ (binEquiv ℓz kc.2)) (w kc.1) else 0 := by
    rw [Fintype.sum_prod_type, sum_filter]
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hk : A.sel k = true
    · rw [ite_eq_left hk, L.blockC_eq_sum_pieceC, sum_mul]
      refine Finset.sum_congr rfl fun c _ => ?_
      by_cases hc : L.onC k c
      · rw [ite_eq_left ⟨hk, hc⟩, A.P_eq k c hk hc, RqC.scale_mul_left, RqC.mul_scale]
      · rw [ite_eq_right (fun h => hc h.2), L.pieceC_of_not_onC hc,
          show RqC.scale (μ (binEquiv ℓz c)) (0 : RqC q N) = 0 from
            RqC.toRq_injective (by rw [RqC.toRq_scale, RqC.toRq_zero, mul_zero]), zero_mul]
    · rw [ite_eq_right hk]
      exact (sum_eq_zero fun c _ => ite_eq_right fun h => hk h.1).symm
  rw [lhs]
  simp_rw [mul_sum, sum_filter]
  rw [sum_comm]
  refine Finset.sum_congr rfl fun kc _ => ?_
  by_cases h : A.sel kc.1 = true ∧ L.onC kc.1 kc.2
  · rw [ite_eq_left h, sum_eq_single (A.pat kc.1 kc.2)
      (fun p _ hp => ite_eq_right fun h' => hp h'.2.2.symm) (fun h' => absurd (mem_univ _) h'),
      ite_eq_left ⟨h.1, h.2, rfl⟩]
  · rw [ite_eq_right h]
    exact (sum_eq_zero fun p _ => ite_eq_right fun h' => h ⟨h'.1, h'.2.1⟩).symm

/-! ## The twisted reads by element -/

namespace LaneLayoutC

variable (L : LaneLayoutC ℓz m N)

/-- Column `c ≠ 0`'s ring value by pieces: its digits on elements read by their blocks, plus
`P_{k,c} · w_k` for each element `k` read by its pieces with a digit of the column (Rust's
`twisted_reads`, which reads such a piece once, at its first digit). -/
theorem colDigC_pieces {np : ℕ} (A : L.Pieces q np) (u : RqC q N) (w : Fin m → RqC q N)
    (c : Fin (2 ^ ℓz)) (hc : c.val ≠ 0) :
    L.colDigC u w c =
      ∑ i ∈ univ.filter (fun i : Fin (L.span.width ((binEquiv ℓz).symm c)) =>
          A.sel (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1 = false),
        RqC.scale (Fin.ofNat q (3 ^ (i : ℕ)))
          (monoInvC (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2 *
            w (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1) +
      ∑ k ∈ univ.filter (fun k => A.sel k = true ∧ L.onC k ((binEquiv ℓz).symm c)),
        A.P (A.pat k ((binEquiv ℓz).symm c)) * w k := by
  classical
  set c' := (binEquiv ℓz).symm c
  set f : Fin (L.span.width c') → RqC q N := fun i =>
    RqC.scale (Fin.ofNat q (3 ^ (i : ℕ))) (monoInvC (L.span.lane ⟨c', i⟩).2 *
      w (L.span.lane ⟨c', i⟩).1) with hf
  rw [colDigC, ite_eq_right hc]
  show ∑ i, f i = _
  rw [← sum_filter_add_sum_filter_not univ (fun i => A.sel (L.span.lane ⟨c', i⟩).1 = false)]
  congr 1
  -- The digits on elements read by their pieces, by element.
  have hk : ∀ k ∈ univ.filter (fun k => A.sel k = true ∧ L.onC k c'),
      A.P (A.pat k c') * w k = ∑ i, if (L.span.lane ⟨c', i⟩).1 = k then f i else 0 := by
    intro k hk
    obtain ⟨hs, ho⟩ := (mem_filter.mp hk).2
    rw [A.P_eq k c' hs ho, pieceC, sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    split_ifs with h
    · rw [RqC.scale_mul_left, ← h]
    · exact zero_mul _
  rw [sum_congr rfl hk, sum_comm, sum_filter]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sum_ite_eq]
  by_cases hi : A.sel (L.span.lane ⟨c', i⟩).1 = false
  · rw [ite_eq_right (fun h => h hi), ite_eq_right (fun h => by
      have h' := (mem_filter.mp h).2.1
      rw [hi] at h'
      exact Bool.false_ne_true h')]
  · rw [ite_eq_left hi, ite_eq_left (mem_filter.mpr ⟨mem_univ _, by simpa using hi, ⟨i, rfl⟩⟩)]

end LaneLayoutC

/-- A column's twisted read `κ(c) = ct(ê(β_lo) · ω · col_c)` (Rust's `twisted_reads`): at column
`0`, `(g_b u)_0`; at column `c ≠ 0`, `∑_i 3^i (g_b w_{k_i})_{t_i}` over its digits on elements read
by their blocks, from the twisted copies `g_b · w_k`, plus `∑_t tw(g_b P)_t cf(w_k)_t` for each
element `k` read by its pieces with a digit of the column, `P` its piece's pattern, in each
coordinate `b`. -/
theorem ctAtC_mul_colDigC (L : LaneLayoutC ℓz m N) {np : ℕ} (A : L.Pieces q np)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (βlo : Fin ℓ₀ → Fq2 q r) (ω u : RqC q N)
    (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)) :
    ctAtC idx βlo (ω * L.colDigC u w c) =
      if c.val = 0 then
        ⟨((twFactorC idx βlo ω).1 * u).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩,
          ((twFactorC idx βlo ω).2 * u).coeff ⟨0, Nat.pos_of_ne_zero (NeZero.ne N)⟩⟩
      else
        ∑ i ∈ univ.filter (fun i : Fin (L.span.width ((binEquiv ℓz).symm c)) =>
            A.sel (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1 = false),
          Fq2.ofBase (Fin.ofNat q (3 ^ (i : ℕ))) *
            ⟨((twFactorC idx βlo ω).1 * w (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1).coeff
                (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2,
              ((twFactorC idx βlo ω).2 * w (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1).coeff
                (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2⟩ +
        ∑ k ∈ univ.filter (fun k => A.sel k = true ∧ L.onC k ((binEquiv ℓz).symm c)),
          ∑ t, ⟨twReadC ((twFactorC idx βlo ω).1 * A.P (A.pat k ((binEquiv ℓz).symm c))) t,
              twReadC ((twFactorC idx βlo ω).2 * A.P (A.pat k ((binEquiv ℓz).symm c))) t⟩ *
            Fq2.ofBase ((w k).coeff t) := by
  by_cases hc : c.val = 0
  · rw [ite_eq_left hc, LaneLayoutC.colDigC, ite_eq_left hc, ctAtC_eq_coeff_zero, twFactorC,
      mul_assoc, mul_assoc]
  rw [ite_eq_right hc, L.colDigC_pieces A u w c hc, mul_add, mul_sum, mul_sum, ctAtC_add,
    ctAtC_sum, ctAtC_sum]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [RqC.mul_scale, ctAtC_scale, ctAtC_mul_monoInvC_mul]
  · exact Finset.sum_congr rfl fun k _ => ctAtC_mul_mul_dot idx βlo ω _ (w k)

/-! ## The rows' reads -/

theorem mul_mulVecRing {ℓn : ℕ} (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s)
    (ω : RqC q N) (w' : Fin (2 ^ ℓz) → RqC q N) (y : Fin (2 ^ ℓn)) :
    ω * mulVecRing C l w' y = mulVecRing C l (fun b => ω * w' b) y := by
  rw [mulVecRing, mulVecRing]
  generalize (C.mats l).filter (fun c => c.row = y) = L
  induction L with
  | nil => exact mul_zero ω
  | cons c L ih => rw [List.foldr_cons, List.foldr_cons, mul_add, ih, RqC.mul_scale]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- A row with no cell of `M_l` reads `0` (Rust's `slot_reads` and `positions` read the rows'
reads on the elements up to the last row with a cell alone). -/
theorem mulVecE_eq_zero {n M' : ℕ} (C : FqCCS q n M' s) (l : Fin s) (v : Fin M' → Fq2 q r)
    (j : Fin n) (hj : ∀ c ∈ C.mats l, c.row ≠ j) : mulVecE C l v j = 0 := by
  have h : (C.mats l).filter (fun c => c.row = j) = [] :=
    List.filter_eq_nil_iff.mpr fun c hc => by simpa using hj c hc
  rw [mulVecE, h, List.foldr_nil]

/-- The accumulator's matrix table `V_{l,a}(y) = ct(ê(β_lo) · ω_{l+1,a} · ρ_l(y))` (`laneVTab`) is
row `y`'s private cells applied to the columns' twisted reads `κ_{2l+a}(c)`, `∑ v · κ_{2l+a}(c)`
(Rust's `row_reads`; `U_a = ∑_l V_{l,a}`). -/
theorem laneVTab_eq_mulVecE (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
    (βlo : Fin ℓ₀ → Fq2 q r) (col : Fin (2 ^ ℓz) → RqC q N) (l : Fin s) (a : Fin 2)
    (y : Fin (ℓ₀ + ℓ₁) → Bool) :
    laneVTab (laneVK idx Lin βlo) (fun l => mulVecRing (privCCS cs) l col)
        (finProdFinEquiv (l, a)) y =
      mulVecE (privCCS cs) l (fun c => ctAtC idx βlo (Lin.ω (finProdFinEquiv (l.succ, a)) * col c))
        (binEquiv _ y) := by
  rw [laneVTab]
  simp only [laneVK, Equiv.symm_apply_apply]
  rw [← ctAtC_mul_eq_sum, mul_mulVecRing, ctAtC_eq_entryC, entryC_mulVecRing]
  simp only [ctAtC_eq_entryC]

end ProtogaLattice.Exec
