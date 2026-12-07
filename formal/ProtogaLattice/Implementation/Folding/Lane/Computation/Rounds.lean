import ProtogaLattice.Implementation.Folding.Lane.Computation.Prover
import ProtogaLattice.Implementation.Folding.Merged.Computation.CoeffRounds

/-!
# DR-030: the accumulator's term on the lane cube, in the coefficient and the position rounds

DR-030's units H6b and H6c ("The lane fold's cost", item 2), Rust's `lane::tables` and
`sumcheck::eq_prefix`. Lean's `laneScC` folds tables over the whole cube in `E`; Rust's
`LaneTables` holds none. Its coefficient rounds act inside each ring element's 64 lanes: summed
over the positions, the accumulator's term is a polynomial on the 64 slots alone, of the carried
witness claim and of the matrix claims' tables summed by slot. After them, its position rounds
read the term as `T_+ · eq(r_hi, ·) + T_− · eq(r̄_hi, ·)` through the conjugate, each eq table
made on a prefix of the positions.

* `cubeGet_eqVec_append`: `eq(r, (y, z)) = eq(r_lo, y) · eq(r_hi, z)`; `eCoordC_append`: so
  `e_0(y, z) = L_0(y) H_0(z) + r L_1(y) H_1(z)` and `e_1(y, z) = L_0(y) H_1(z) + L_1(y) H_0(z)`, the
  coordinates `L_b` of `eq(r_lo, ·)` and `H_b` of `eq(r_hi, ·)`.
* `laneUTab`, `laneSlotReads`, `laneSlotVPoly`: `U_a = ∑_l V_{l,a}` (Rust's `row_reads`),
  `U'_{a,b}(t) = ∑_p H_b(p) U_a(t + 64p)` (`slot_reads`), and the slot polynomial
  `∑_a K̃_{0,a} X̃_{0,a} + L̃_0 Ũ'_{0,0} + r L̃_1 Ũ'_{0,1} + L̃_0 Ũ'_{1,1} + L̃_1 Ũ'_{1,0}` of
  `Coefficients::slots`. `sum_laneVTab_tabPoly`: `∑_{l,a} ẽ_a Ṽ_{l,a} = ∑_a ẽ_a Ũ_a`.
* `sum_aeval_laneAccVPoly`: the accumulator's term (`laneAccVPoly`) summed over the positions is
  the slot polynomial, the witness claim's from the carried claim `X_{0,a}` at `r`.
  `msgs_laneScC_coeff`: so in each coefficient round `laneScC`'s message is the message of `Q`
  with the accumulator's tables zero (`laneQ0`) plus `γ²` times the honest slot polynomial's
  (`laneSlotHonest`).
* `aeval_append_C_tabPoly`: a table's extension at `(ρ_lo, X)` is the extension of the bound table
  `boundLo ρ_lo T` (Rust's `entry` at `ρ_lo`). `aeval_laneAccVPoly_positions`: at `(ρ_lo, X)` the
  accumulator's term is `T̃_+ · ẽq(r_hi, ·) + T̃_− · ẽq(r̄_hi, ·)`, with
  `T_± = S_0/2 ± S_1/(2u)` (`lanePosT`, `Coefficients::positions`); `inv_two_mul_u_v1`: at `r = 2`,
  `(2u)⁻¹ = u/4`, Rust's `quarter_u`. `honest_msgs_natAdd`: a position round's honest message is
  that of `Q(ρ_lo, X)`; `msgs_laneScC_pos`: so it is `laneQ0`'s plus `γ²` times the honest position
  term's (`lanePosHonest`).
* `cubeGet_eqVec_prefix`: entry `x < 2^b` of `eq(·, p)` is the first `b` coordinates' entry times
  `∏_{j ≥ b} (1 − p_j)` (`eq_prefix`); `cubeGet_foldVec_eqVec`: a bind leaves the factor
  `eq(ρ, p_0)` times the table of the coordinates after (`Positions::bind`).
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

/-! ## Tables -/

section Generic

variable {R : Type*} [CommRing R]

theorem tabPoly_add {n : ℕ} (f g : (Fin n → Bool) → R) :
    VPoly.tabPoly (fun y => f y + g y) = VPoly.tabPoly f + VPoly.tabPoly g := by
  simp only [VPoly.tabPoly, map_add, add_mul, sum_add_distrib]

theorem tabPoly_sub {n : ℕ} (f g : (Fin n → Bool) → R) :
    VPoly.tabPoly (fun y => f y - g y) = VPoly.tabPoly f - VPoly.tabPoly g := by
  simp only [VPoly.tabPoly, map_sub, sub_mul, sum_sub_distrib]

theorem tabPoly_C_mul {n : ℕ} (c : R) (f : (Fin n → Bool) → R) :
    VPoly.tabPoly (fun y => c * f y) = C c * VPoly.tabPoly f := by
  simp only [VPoly.tabPoly, map_mul, mul_sum, mul_assoc]

theorem tabPoly_sum {n : ℕ} {ι : Type*} [Fintype ι] (f : ι → (Fin n → Bool) → R) :
    VPoly.tabPoly (fun y => ∑ i, f i y) = ∑ i, VPoly.tabPoly (f i) := by
  have h := sum_C_mul_tabPoly (fun _ : ι => (1 : R)) f
  simp only [map_one, one_mul] at h
  exact h.symm

/-- The eq table splits at the coefficient bits: `eq(p, (y, z)) = eq(p_lo, y) · eq(p_hi, z)`
(`eq_table`'s `low[x & mask] · high[x >> bits]`). -/
theorem cubeGet_eqVec_append {a b : ℕ} (p : Fin (a + b) → R) (y : Fin a → Bool)
    (z : Fin b → Bool) :
    cubeGet (eqVec p) (Fin.append y z) =
      cubeGet (eqVec fun j => p (Fin.castAdd b j)) y *
        cubeGet (eqVec fun j => p (Fin.natAdd a j)) z := by
  simp only [cubeGet_eqVec, Fin.prod_univ_add, Fin.append_left, Fin.append_right]

/-- Rust's `eq_prefix`: an entry of `eq(·, p)` whose bits past the first `a` are zero is the first
`a` coordinates' entry times `∏_j (1 − p_{a+j})`. -/
theorem cubeGet_eqVec_prefix {a b : ℕ} (p : Fin (a + b) → R) (y : Fin a → Bool) :
    cubeGet (eqVec p) (Fin.append y fun _ => false) =
      cubeGet (eqVec fun j => p (Fin.castAdd b j)) y * ∏ j, (1 - p (Fin.natAdd a j)) := by
  rw [cubeGet_eqVec_append, cubeGet_eqVec (fun j => p (Fin.natAdd a j))]
  simp only [Bool.false_eq_true, ite_false]

/-- Rust's `Positions::bind`: binding the first coordinate of `eq(·, p)` at `ρ` leaves
`eq(ρ, p_0) = ρ p_0 + (1 − ρ)(1 − p_0)` times the table of the coordinates after it. -/
theorem cubeGet_foldVec_eqVec {n : ℕ} (ρ : R) (p : Fin (n + 1) → R) (y : Fin n → Bool) :
    cubeGet (foldVec ρ (eqVec p)) y =
      (ρ * p 0 + (1 - ρ) * (1 - p 0)) * cubeGet (eqVec (Fin.tail p)) y := by
  rw [cubeGet_foldVec, cubeGet_eqVec, cubeGet_eqVec, cubeGet_eqVec, Fin.prod_univ_succ,
    Fin.prod_univ_succ]
  simp only [Fin.cons_zero, Fin.cons_succ, ite_true, Bool.false_eq_true, ite_false, Fin.tail]
  ring

/-- A table's extension with its first `a` variables at `ρ`: the extension of the bound table
`z ↦ T̃(ρ, z)`. -/
theorem aeval_append_C_tabPoly {a b : ℕ} (ρ : Fin a → R) (T : (Fin (a + b) → Bool) → R) :
    aeval (Fin.append (fun j => C (ρ j)) X : Fin (a + b) → MvPolynomial (Fin b) R)
        (VPoly.tabPoly T) =
      VPoly.tabPoly fun z => eval ρ (VPoly.tabPoly fun y => T (Fin.append y z)) := by
  rw [VPoly.aeval_tabPoly, ← (Fin.appendEquiv a b).sum_comp, Fintype.sum_prod_type, sum_comm]
  simp only [VPoly.tabPoly]
  refine sum_congr rfl fun z _ => ?_
  simp only [show ∀ y, (Fin.appendEquiv a b) (y, z) = Fin.append y z from fun _ => rfl,
    Fin.prod_univ_add, Fin.append_left, Fin.append_right, algebraMap_eq, eval_C,
    apply_ite (eval ρ), eval_X, map_sum, map_mul, map_prod, apply_ite C, map_sub, map_one,
    sum_mul]
  refine sum_congr rfl fun y _ => ?_
  ring

/-- If the first `a` variables of `Q` are bound to `r`'s, the honest messages of `Q` in its last `b`
rounds are those of `Q(r_lo, X)`, on the last `b` challenges. -/
theorem honest_msgs_natAdd {a b : ℕ} (Q : MvPolynomial (Fin (a + b)) R) (r : Fin (a + b) → R)
    (j : Fin b) :
    (honest Q).msgs r (Fin.natAdd a j) =
      (honest (aeval (Fin.append (fun k => C (r (Fin.castAdd b k))) X :
        Fin (a + b) → MvPolynomial (Fin b) R) Q)).msgs (fun k => r (Fin.natAdd a k)) j := by
  have hpt : ∀ z : Fin b → Bool, roundPt r (Fin.append (fun _ => false) z) (Fin.natAdd a j) =
      Fin.append (fun k => Polynomial.C (r (Fin.castAdd b k)))
        (roundPt (fun k => r (Fin.natAdd a k)) z j) := fun z => by
    funext k
    refine Fin.addCases (fun k => ?_) (fun k => ?_) k
    · have hlt : Fin.castAdd b k < Fin.natAdd a j := by
        rw [Fin.lt_def, Fin.val_castAdd, Fin.val_natAdd]
        omega
      simp only [roundPt, Fin.append_left, hlt, ite_true]
    · have hlt : Fin.natAdd a k < Fin.natAdd a j ↔ k < j := by
        rw [Fin.lt_def, Fin.lt_def, Fin.val_natAdd, Fin.val_natAdd]
        omega
      have heq : Fin.natAdd a k = Fin.natAdd a j ↔ k = j := by
        rw [Fin.ext_iff, Fin.ext_iff, Fin.val_natAdd, Fin.val_natAdd]
        omega
      simp only [roundPt, Fin.append_right, hlt, heq, cube]
  have hc : ∀ z : Fin b → Bool, (∀ k, k ≤ Fin.natAdd a j → Fin.append (fun _ => false) z k = false)
      ↔ ∀ k, k ≤ j → z k = false := fun z => by
    constructor
    · intro h k hk
      have h' := h (Fin.natAdd a k) (by rw [Fin.le_def, Fin.val_natAdd, Fin.val_natAdd]; rw [Fin.le_def] at hk; omega)
      rwa [Fin.append_right] at h'
    · intro h k
      refine Fin.addCases (fun k _ => ?_) (fun k hk => ?_) k
      · rw [Fin.append_left]
      · rw [Fin.append_right]
        exact h k (by rw [Fin.le_def, Fin.val_natAdd, Fin.val_natAdd] at hk; rw [Fin.le_def]; omega)
  rw [honest_msgs_eq, honest_msgs_eq, sum_filter, sum_filter, ← (Fin.appendEquiv a b).sum_comp,
    Fintype.sum_prod_type, sum_eq_single (fun _ => false)]
  · refine sum_congr rfl fun z _ => ?_
    simp only [show (Fin.appendEquiv a b) (fun _ => false, z) = Fin.append (fun _ => false) z
      from rfl, hc]
    split_ifs
    · rw [hpt, ← AlgHom.comp_apply, comp_aeval]
      congr 2
      funext k
      refine Fin.addCases (fun k => ?_) (fun k => ?_) k
      · rw [Fin.append_left, Fin.append_left, aeval_C, Polynomial.algebraMap_eq]
      · rw [Fin.append_right, Fin.append_right, aeval_X]
    · rfl
  · intro y _ hy
    refine sum_eq_zero fun z _ => ite_eq_right fun h => absurd (funext fun k => ?_) hy
    have h' := h (Fin.castAdd b k) (by rw [Fin.le_def, Fin.val_castAdd, Fin.val_natAdd]; omega)
    rwa [show (Fin.appendEquiv a b) (y, z) = Fin.append y z from rfl, Fin.append_left] at h'
  · exact fun h => absurd (mem_univ _) h

end Generic

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {ℓ₀ ℓ₁ ℓz s : ℕ}

/-! ## The split of `e_a` -/

omit [Fact (NonSquare q r)] in
theorem ofBase_add_fq2 (a b : Fin q) :
    (Fq2.ofBase (a + b) : Fq2 q r) = Fq2.ofBase a + Fq2.ofBase b := by
  simp only [ofBase_eq_algebraMap, toZ_add, map_add]

omit [Fact (NonSquare q r)] in
theorem ofBase_mul_fq2 (a b : Fin q) :
    (Fq2.ofBase (a * b) : Fq2 q r) = Fq2.ofBase a * Fq2.ofBase b := by
  simp only [ofBase_eq_algebraMap, toZ_mul, map_mul]

theorem ofBase_ofNat_fq2 (n : ℕ) : (Fq2.ofBase (Fin.ofNat q n) : Fq2 q r) = (n : Fq2 q r) := by
  rw [ofBase_eq_algebraMap, toZ_ofNat, map_natCast]

/-- `e_a(y, z) = coord_a(eq(r_lo, y) · eq(r_hi, z))`: `e_0 = L_0 H_0 + r L_1 H_1` and
`e_1 = L_0 H_1 + L_1 H_0`, with `L_b = coord_b(eq(r_lo, ·))` over the 64 slots (Rust's `lo`) and
`H_b = coord_b(eq(r_hi, ·))` over the positions (`slot_reads`' `eq_r_hi[p].coord(b)`). -/
theorem eCoordC_append (rc : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (y : Fin ℓ₀ → Bool) (z : Fin ℓ₁ → Bool) :
    eCoordC (eqVec rc) 0 (Fin.append y z) =
        eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 0 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 0 z +
          (r : Fq2 q r) * (eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 1 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 1 z) ∧
      eCoordC (eqVec rc) 1 (Fin.append y z) =
        eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 0 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 1 z +
          eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) 1 y *
            eCoordC (eqVec fun j => rc (Fin.natAdd ℓ₀ j)) 0 z := by
  constructor
  · simp only [eCoordC, cubeGet_eqVec_append, Fq2.mul_def, Fq2.coord, Fin.val_zero, Fin.val_one,
      ite_true, one_ne_zero, ite_false, ofBase_add_fq2, ofBase_mul_fq2, ofBase_ofNat_fq2]
  · simp only [eCoordC, cubeGet_eqVec_append, Fq2.mul_def, Fq2.coord, Fin.val_zero, Fin.val_one,
      ite_true, one_ne_zero, ite_false, ofBase_add_fq2, ofBase_mul_fq2]

/-! ## The coefficient rounds -/

/-- `U_a = ∑_l V_{l,a}`: the matrix claims' tables summed over the matrices (Rust's
`row_reads`' `u_a`). -/
def laneUTab {n : ℕ} (VT : Fin (s * 2) → (Fin n → Bool) → Fq2 q r) (a : Fin 2)
    (y : Fin n → Bool) : Fq2 q r :=
  ∑ l : Fin s, VT (finProdFinEquiv (l, a)) y

/-- `U'_{a,b}(t) = ∑_p H_b(p) · U_a(t + 64p)`, `H_b = coord_b(eq(r_hi, ·))`: `U_a` summed over the
positions against `H_b`, a table of the 64 slots (Rust's `slot_reads`). -/
def laneSlotReads (rhi : Fin ℓ₁ → Fq2 q r) (U : Fin 2 → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (a b : Fin 2) (y : Fin ℓ₀ → Bool) : Fq2 q r :=
  ∑ z : Fin ℓ₁ → Bool, eCoordC (eqVec rhi) b z * U a (Fin.append y z)

/-- The accumulator's term on the 64 slots (Rust's `Coefficients::slots`):
`∑_a K̃_{0,a} X̃_{0,a} + L̃_0 Ũ'_{0,0} + r L̃_1 Ũ'_{0,1} + L̃_0 Ũ'_{1,1} + L̃_1 Ũ'_{1,0}`, with `kT a`
the vectors `K_{0,a}`, `X0 a` the carried witness claim's coefficients, `Lo b` the tables `L_b` and
`U'` the slot reads. -/
def laneSlotVPoly (kT X0 Lo : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r)
    (U' : Fin 2 → Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r) : VPoly (Fq2 q r) ℓ₀ :=
  .add (.add (.mul (.tab (kT 0)) (.tab (X0 0))) (.mul (.tab (kT 1)) (.tab (X0 1))))
    (.add (.add (.mul (.tab (Lo 0)) (.tab (U' 0 0)))
        (.mul (.const (r : Fq2 q r)) (.mul (.tab (Lo 1)) (.tab (U' 0 1)))))
      (.add (.mul (.tab (Lo 0)) (.tab (U' 1 1))) (.mul (.tab (Lo 1)) (.tab (U' 1 0)))))

/-- The accumulator's term of `laneVPoly`: `∑_a K̃_{0,a}(X_lo) ẽ^hi_a(X_hi) w̃₀(X) + ∑_{l,a} ẽ_a Ṽ_{l,a}`. -/
def laneAccVPoly (kT : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r) (eTh : Fin 2 → (Fin ℓ₁ → Bool) → Fq2 q r)
    (cf0 : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (eT : Fin 2 → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (VT : Fin (s * 2) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) : VPoly (Fq2 q r) (ℓ₀ + ℓ₁) :=
  .add (VPoly.sumList (List.ofFn fun a : Fin 2 =>
      .mul (.mul (.tab fun x => kT a fun j => x (Fin.castAdd ℓ₁ j))
        (.tab fun x => eTh a fun j => x (Fin.natAdd ℓ₀ j))) (.tab cf0)))
    (VPoly.sumList (List.ofFn fun i : Fin (s * 2) =>
      .mul (.tab (eT (finProdFinEquiv.symm i).2)) (.tab (VT i))))

omit [Fact (NonSquare q r)] in
theorem toMv_laneAccVPoly (kT : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r)
    (eTh : Fin 2 → (Fin ℓ₁ → Bool) → Fq2 q r) (cf0 : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (eT : Fin 2 → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (VT : Fin (s * 2) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) :
    VPoly.toMv (laneAccVPoly kT eTh cf0 eT VT) =
      ∑ a : Fin 2, VPoly.tabPoly (fun x => kT a fun j => x (Fin.castAdd ℓ₁ j)) *
          VPoly.tabPoly (fun x => eTh a fun j => x (Fin.natAdd ℓ₀ j)) * VPoly.tabPoly cf0 +
        ∑ i : Fin (s * 2), VPoly.tabPoly (eT (finProdFinEquiv.symm i).2) * VPoly.tabPoly (VT i) := by
  simp only [laneAccVPoly, VPoly.toMv_add, VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn,
    Function.comp_def, VPoly.toMv_mul, VPoly.toMv_tab]

/-- The matrix claims' term by `U_a = ∑_l V_{l,a}`: `∑_{l,a} ẽ_a Ṽ_{l,a} = ∑_a ẽ_a Ũ_a`, the
extension being linear. -/
theorem sum_laneVTab_tabPoly {n : ℕ} (eT : Fin 2 → (Fin n → Bool) → Fq2 q r)
    (VT : Fin (s * 2) → (Fin n → Bool) → Fq2 q r) :
    ∑ i : Fin (s * 2), VPoly.tabPoly (eT (finProdFinEquiv.symm i).2) * VPoly.tabPoly (VT i) =
      ∑ a : Fin 2, VPoly.tabPoly (eT a) * VPoly.tabPoly (laneUTab VT a) := by
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, sum_comm]
  refine sum_congr rfl fun a _ => ?_
  simp only [Equiv.symm_apply_apply]
  rw [← mul_sum]
  congr 1
  exact (tabPoly_sum fun l y => VT (finProdFinEquiv (l, a)) y).symm

/-- `Q` on its tables is `Q` with the accumulator's tables zero plus `γ²` times the accumulator's
term. -/
theorem toMv_laneVPoly_split (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (cf : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (ccsT : Fin s → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (kT : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r) (eTh : Fin 2 → (Fin ℓ₁ → Bool) → Fq2 q r)
    (cf0 : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (eT : Fin 2 → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (VT : Fin (s * 2) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (γ : Fq2 q r) :
    VPoly.toMv (laneVPoly b cs cf ccsT kT eTh cf0 eT VT α γ) =
      VPoly.toMv (laneVPoly b cs cf ccsT kT eTh (fun _ => 0) eT (fun _ _ => 0) α γ) +
        C (γ ^ 2) * VPoly.toMv (laneAccVPoly kT eTh cf0 eT VT) := by
  simp only [laneVPoly, laneAccVPoly, VPoly.toMv_add, VPoly.toMv_mul, VPoly.toMv_const,
    VPoly.toMv_tab, VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn, Function.comp_def,
    tabPoly_const, C_0, mul_zero, sum_const_zero, add_zero]

omit [NeZero N] in
/-- The accumulator's term summed over the positions is the slot polynomial (Rust's
`Coefficients::slots`): the witness claim's `K̃_{0,a} X̃_{0,a}` from the claim
`X_{0,a} = ∑_p coord_a(eq(r_hi, p)) w_{0,p}` at the carried point, and the matrix claims' from
the split of `e_a` and `U'_{a,b}`. -/
theorem sum_aeval_laneAccVPoly (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (kT : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r) (rc : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (w0 : Fin (2 ^ ℓ₁) → RqC q N) (VT : Fin (s * 2) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) :
    ∑ z : Fin ℓ₁ → Bool, aeval (Fin.append X fun j => C (cube z j) :
        Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₀) (Fq2 q r))
      (VPoly.toMv (laneAccVPoly kT (eCoordC (eqVec fun k => rc (Fin.natAdd ℓ₀ k)))
        (cfTab idx (binEquiv ℓ₁) w0) (eCoordC (eqVec rc)) VT)) =
      VPoly.toMv (laneSlotVPoly kT
        (fun a => cfLoC idx (claimsOfVec (Vector.ofFn w0) (fun k => rc (Fin.natAdd ℓ₀ k)) a))
        (eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)))
        (laneSlotReads (fun k => rc (Fin.natAdd ℓ₀ k)) (laneUTab VT))) := by
  set rhi : Fin ℓ₁ → Fq2 q r := fun k => rc (Fin.natAdd ℓ₀ k)
  set Lo := eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j))
  set H := eCoordC (eqVec rhi)
  -- The witness claim's term.
  have hW : ∑ z : Fin ℓ₁ → Bool, aeval (Fin.append X fun j => C (cube z j) :
        Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₀) (Fq2 q r))
      (∑ a : Fin 2, VPoly.tabPoly (fun x => kT a fun j => x (Fin.castAdd ℓ₁ j)) *
        VPoly.tabPoly (fun x => H a fun j => x (Fin.natAdd ℓ₀ j)) *
        VPoly.tabPoly (cfTab (r := r) idx (binEquiv ℓ₁) w0)) =
      ∑ a : Fin 2, VPoly.tabPoly (kT a) *
        VPoly.tabPoly (cfLoC idx (claimsOfVec (Vector.ofFn w0) rhi a)) := by
    simp only [map_sum, map_mul, aeval_append_tabPoly, Fin.append_left, Fin.append_right,
      tabPoly_const]
    rw [sum_comm]
    refine sum_congr rfl fun a _ => ?_
    simp only [mul_assoc, ← mul_sum]
    congr 1
    rw [sum_C_mul_tabPoly]
    congr 1
    funext y
    exact sum_eCoord_mul_cfTab idx w0 rhi a y
  -- The matrix claims' term, at each position.
  have hz : ∀ z : Fin ℓ₁ → Bool, aeval (Fin.append X fun j => C (cube z j) :
        Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₀) (Fq2 q r))
      (∑ i : Fin (s * 2), VPoly.tabPoly (eCoordC (eqVec rc) (finProdFinEquiv.symm i).2) *
        VPoly.tabPoly (VT i)) =
      C (H 0 z) * (VPoly.tabPoly (Lo 0) *
          VPoly.tabPoly (fun y => laneUTab VT 0 (Fin.append y z))) +
        C (r : Fq2 q r) * (C (H 1 z) * (VPoly.tabPoly (Lo 1) *
          VPoly.tabPoly (fun y => laneUTab VT 0 (Fin.append y z)))) +
        (C (H 1 z) * (VPoly.tabPoly (Lo 0) *
            VPoly.tabPoly (fun y => laneUTab VT 1 (Fin.append y z))) +
          C (H 0 z) * (VPoly.tabPoly (Lo 1) *
            VPoly.tabPoly (fun y => laneUTab VT 1 (Fin.append y z)))) := fun z => by
    rw [sum_laneVTab_tabPoly, map_sum, Fin.sum_univ_two]
    simp only [map_mul, aeval_append_tabPoly]
    have he0 : (fun y => eCoordC (eqVec rc) 0 (Fin.append y z)) =
        fun y => H 0 z * Lo 0 y + ((r : Fq2 q r) * H 1 z) * Lo 1 y :=
      funext fun y => by rw [(eCoordC_append rc y z).1]; ring
    have he1 : (fun y => eCoordC (eqVec rc) 1 (Fin.append y z)) =
        fun y => H 1 z * Lo 0 y + H 0 z * Lo 1 y :=
      funext fun y => by rw [(eCoordC_append rc y z).2]; ring
    rw [he0, he1, tabPoly_add, tabPoly_add, tabPoly_C_mul, tabPoly_C_mul, tabPoly_C_mul,
      tabPoly_C_mul, map_mul]
    ring
  have hU : ∀ a b, VPoly.tabPoly (laneSlotReads rhi (laneUTab VT) a b) =
      ∑ z, C (H b z) * VPoly.tabPoly (fun y => laneUTab VT a (Fin.append y z)) := fun a b => by
    rw [sum_C_mul_tabPoly]
    rfl
  have hM : ∑ z : Fin ℓ₁ → Bool, aeval (Fin.append X fun j => C (cube z j) :
        Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₀) (Fq2 q r))
      (∑ i : Fin (s * 2), VPoly.tabPoly (eCoordC (eqVec rc) (finProdFinEquiv.symm i).2) *
        VPoly.tabPoly (VT i)) =
      VPoly.tabPoly (Lo 0) * VPoly.tabPoly (laneSlotReads rhi (laneUTab VT) 0 0) +
          C (r : Fq2 q r) * (VPoly.tabPoly (Lo 1) *
            VPoly.tabPoly (laneSlotReads rhi (laneUTab VT) 0 1)) +
        (VPoly.tabPoly (Lo 0) * VPoly.tabPoly (laneSlotReads rhi (laneUTab VT) 1 1) +
          VPoly.tabPoly (Lo 1) * VPoly.tabPoly (laneSlotReads rhi (laneUTab VT) 1 0)) := by
    rw [hU, hU, hU, hU]
    simp only [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun z _ => ?_
    rw [hz z]
    ring
  rw [toMv_laneAccVPoly]
  simp only [map_add]
  rw [sum_add_distrib, hW, hM]
  simp only [laneSlotVPoly, VPoly.toMv_add, VPoly.toMv_mul, VPoly.toMv_tab, VPoly.toMv_const,
    Fin.sum_univ_two]

/-- `sum_aeval_laneAccVPoly` with the honest tables: matrix claim `l + 1`'s `V_{l,a}` read from
the rows `M_l` applied to the columns' ring values `colDigC`. -/
theorem toSpec_run_laneScC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    (laneScC b L idx cs x Lin w0 w1 α βlo γ).run.toSpec =
      honest (VPoly.toMv (laneVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
        (fun l => mulVecTab cs l (pubZC L cs x w1))
        (fun a => kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo)
        (eCoordC (eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k))) (cfTab idx (binEquiv ℓ₁) w0)
        (eCoordC (eqVec Lin.r))
        (laneVTab (laneVK idx Lin βlo) fun l => mulVecRing (privCCS cs) l (L.colDigC Lin.u w0))
        α γ)) := by
  rw [laneScC]
  simp only [withTab, withTab₂]
  rw [TExpr.toSpec_prover, toV_laneTExpr, toSpec_prover]
  simp only [cfTabVec, cubeGet_ofFn]

/-- `Q` on the honest tables with the accumulator's tables zero: its range and CCS terms, which
Rust's rounds read from `w₁` and the rows `M_l z` (`Coefficients::evals`, `position_evals`). -/
def laneQ0 (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    VPoly (Fq2 q r) (ℓ₀ + ℓ₁) :=
  laneVPoly b cs (cfTab idx (binEquiv ℓ₁) w1) (fun l => mulVecTab cs l (pubZC L cs x w1))
    (fun a => kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo)
    (eCoordC (eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k))) (fun _ => 0) (eCoordC (eqVec Lin.r))
    (fun _ _ => 0) α γ

/-- The honest slot polynomial (Rust's `LaneTables::new`): `K_{0,a}` from the weights `ω_{0,a}`
(`k_table`), the carried witness claim `X_{0,a} = laneValC` at `r` (`claim`), `L_b` from `r_lo`
(`lo`), and the slot reads of `U_a = ∑_l V_{l,a}`, `V_{l,a}` from the rows `M_l` applied to the
columns' ring values `colDigC`. -/
def laneSlotHonest (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 : Fin (2 ^ ℓ₁) → RqC q N)
    (βlo : Fin ℓ₀ → Fq2 q r) : VPoly (Fq2 q r) ℓ₀ :=
  laneSlotVPoly (fun a => kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo)
    (fun a => cfLoC idx (laneValC L cs Lin.r Lin.u w0 (finProdFinEquiv (0, a))))
    (eCoordC (eqVec fun j => Lin.r (Fin.castAdd ℓ₁ j)))
    (laneSlotReads (fun k => Lin.r (Fin.natAdd ℓ₀ k))
      (laneUTab (laneVTab (laneVK idx Lin βlo) fun l =>
        mulVecRing (privCCS cs) l (L.colDigC Lin.u w0))))

/-- The coefficient rounds by ring element: in round `i < ℓ₀`, on any challenge path `ρ`,
`laneScC`'s message is the message of `Q` with the accumulator's tables zero plus `γ²` times the
honest slot polynomial's message on the 64 slots alone (Rust's `Coefficients::evals`). -/
theorem msgs_laneScC_coeff (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r)
    (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (i : Fin ℓ₀) :
    ((laneScC b L idx cs x Lin w0 w1 α βlo γ).run.msgs ρ (Fin.castAdd ℓ₁ i)).toPoly =
      ((VPoly.prover (laneQ0 b L idx cs x Lin w1 α βlo γ)).msgs ρ (Fin.castAdd ℓ₁ i)).toPoly +
        Polynomial.C (γ ^ 2) * ((VPoly.prover (laneSlotHonest L idx cs Lin w0 βlo)).msgs
          (fun j => ρ (Fin.castAdd ℓ₁ j)) i).toPoly := by
  have hm : ∀ {ℓ : ℕ} (P : SumcheckProverC (Fq2 q r) ℓ) (ρ : Fin ℓ → Fq2 q r) (i : Fin ℓ),
      (P.msgs ρ i).toPoly = P.toSpec.msgs ρ i := fun _ _ _ => rfl
  have hX : (fun a => cfLoC (r := r) idx (laneValC L cs Lin.r Lin.u w0 (finProdFinEquiv (0, a)))) =
      fun a => cfLoC idx (claimsOfVec (Vector.ofFn w0) (fun k => Lin.r (Fin.natAdd ℓ₀ k)) a) := by
    funext a
    rw [laneValC]
    simp only [Equiv.symm_apply_apply, Fin.cases_zero]
  rw [hm, hm, hm, toSpec_run_laneScC, toSpec_prover, toSpec_prover, toMv_laneVPoly_split,
    honest_msgs_add, honest_msgs_C_mul,
    honest_msgs_castAdd _ _ (sum_aeval_laneAccVPoly idx _ Lin.r w0 _) ρ i, laneSlotHonest, hX]
  rfl

/-! ## The position rounds -/

/-- A whole-cube table bound at the coefficient bits `ρ_lo`: `z ↦ T̃(ρ_lo, z)`, each position's
entry `∑_t eq(ρ_lo, t) · T(t + 64z)` (Rust's `entry` at `ρ_lo`). -/
noncomputable def boundLo (ρlo : Fin ℓ₀ → Fq2 q r) (T : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (z : Fin ℓ₁ → Bool) : Fq2 q r :=
  eval ρlo (VPoly.tabPoly fun y => T (Fin.append y z))

/-- A table's extension with the coefficient bits at `ρ_lo` is the bound table's. -/
theorem aeval_tabPoly_boundLo (ρlo : Fin ℓ₀ → Fq2 q r) (T : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) :
    aeval (Fin.append (fun j => C (ρlo j)) X : Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₁) (Fq2 q r))
      (VPoly.tabPoly T) = VPoly.tabPoly (boundLo ρlo T) :=
  aeval_append_C_tabPoly ρlo T

/-- Rust's `Coefficients::positions`' coefficients of `T_±` on `(w̃₀, Ũ_0, Ũ_1)` at `ρ_lo`, for the
sign `±1`: `T_± = S_0/2 ± S_1/(2u)`, `S_0 = K_{0,0} w̃₀ + L̃_0 Ũ_0 + L̃_1 Ũ_1` and
`S_1 = K_{0,1} w̃₀ + r L̃_1 Ũ_0 + L̃_0 Ũ_1`, from the bound slot tables `K_{0,a}(ρ_lo)` and
`L̃_b(ρ_lo)`. -/
def lanePosCoef (K l : Fin 2 → Fq2 q r) (sgn : Fq2 q r) : Fin 3 → Fq2 q r :=
  ![K 0 * 2⁻¹ + sgn * (K 1 * (2 * ⟨0, 1⟩)⁻¹),
    l 0 * 2⁻¹ + sgn * ((r : Fq2 q r) * l 1 * (2 * ⟨0, 1⟩)⁻¹),
    l 1 * 2⁻¹ + sgn * (l 0 * (2 * ⟨0, 1⟩)⁻¹)]

/-- `T_±` on the positions: `w̃₀ c_0 + Ũ_0 c_1 + Ũ_1 c_2` (Rust's `positions`' `cube` tables). -/
def lanePosT (c : Fin 3 → Fq2 q r) (W : (Fin ℓ₁ → Bool) → Fq2 q r)
    (U : Fin 2 → (Fin ℓ₁ → Bool) → Fq2 q r) (z : Fin ℓ₁ → Bool) : Fq2 q r :=
  W z * c 0 + U 0 z * c 1 + U 1 z * c 2

/-- `H_0 = (E + Ē)/2` and `H_1 = (E − Ē)/(2u)` on the cube, `E = eq(r_hi, ·)`, `Ē = eq(r̄_hi, ·)`. -/
theorem eCoordC_eq_conj (rc : Fin ℓ₁ → Fq2 q r) (z : Fin ℓ₁ → Bool) :
    eCoordC (eqVec rc) 0 z =
        (cubeGet (eqVec rc) z + cubeGet (eqVec fun k => Fq2.conj (rc k)) z) * 2⁻¹ ∧
      eCoordC (eqVec rc) 1 z =
        (cubeGet (eqVec rc) z - cubeGet (eqVec fun k => Fq2.conj (rc k)) z) * (2 * ⟨0, 1⟩)⁻¹ := by
  have hb0 : (Fq2.basis 0 : Fq2 q r) = 1 := Fq2.basis_zero
  have hσ : Fq2.conjAlgHom (Fq2.basis 1 : Fq2 q r) = -Fq2.basis 1 := Fq2.conjAlgHom_basis_one
  have hc : cubeGet (eqVec fun k => Fq2.conj (rc k)) z = Fq2.conjAlgHom (cubeGet (eqVec rc) z) := by
    simp only [cubeGet_eqVec, map_prod]
    refine prod_congr rfl fun j _ => ?_
    split_ifs
    · rw [Fq2.conjAlgHom_apply]
    · rw [map_sub, map_one, Fq2.conjAlgHom_apply]
  have he : ∀ a, eCoordC (eqVec rc) a z =
      algebraMap (ZMod q) (Fq2 q r) (Fq2.basis.repr (cubeGet (eqVec rc) z) a) := fun a => by
    rw [eCoordC, ofBase_eq_algebraMap, Fq2.basis_repr]
  have h0 := algebraMap_repr_zero (E := Fq2 q r) Fq2.basis Fq2.conjAlgHom hb0 hσ two_ne_zero_fq2
    (cubeGet (eqVec rc) z)
  have h1 := algebraMap_repr_one (E := Fq2 q r) Fq2.basis Fq2.conjAlgHom hb0 hσ two_ne_zero_fq2
    (cubeGet (eqVec rc) z)
  rw [Fq2.basis_one, div_eq_mul_inv] at h1
  rw [div_eq_mul_inv] at h0
  rw [he, he, hc]
  exact ⟨h0, h1⟩

/-- The accumulator's term in the position rounds: with the coefficient bits at `ρ_lo` it is
`T̃_+ · ẽq(r_hi, ·) + T̃_− · ẽq(r̄_hi, ·)`, `r̄` the conjugate, for the bound tables `w̃₀(ρ_lo, ·)`
and `Ũ_a(ρ_lo, ·)` and the bound slot tables `K_{0,a}(ρ_lo)`, `L̃_b(ρ_lo)` (Rust's
`Coefficients::positions` and `Positions::evals`). -/
theorem aeval_laneAccVPoly_positions (ρlo : Fin ℓ₀ → Fq2 q r)
    (kT : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r) (cf0 : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (rc : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (VT : Fin (s * 2) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) :
    aeval (Fin.append (fun j => C (ρlo j)) X : Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₁) (Fq2 q r))
        (VPoly.toMv (laneAccVPoly kT (eCoordC (eqVec fun k => rc (Fin.natAdd ℓ₀ k))) cf0
          (eCoordC (eqVec rc)) VT)) =
      VPoly.tabPoly (lanePosT (lanePosCoef (fun a => eval ρlo (VPoly.tabPoly (kT a)))
          (fun b => eval ρlo (VPoly.tabPoly (eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) b))) 1)
          (boundLo ρlo cf0) fun a => boundLo ρlo (laneUTab VT a)) *
          VPoly.tabPoly (cubeGet (eqVec fun k => rc (Fin.natAdd ℓ₀ k))) +
        VPoly.tabPoly (lanePosT (lanePosCoef (fun a => eval ρlo (VPoly.tabPoly (kT a)))
          (fun b => eval ρlo (VPoly.tabPoly (eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j)) b))) (-1))
          (boundLo ρlo cf0) fun a => boundLo ρlo (laneUTab VT a)) *
          VPoly.tabPoly (cubeGet (eqVec fun k => Fq2.conj (rc (Fin.natAdd ℓ₀ k)))) := by
  set rhi : Fin ℓ₁ → Fq2 q r := fun k => rc (Fin.natAdd ℓ₀ k)
  set Lo := eCoordC (eqVec fun j => rc (Fin.castAdd ℓ₁ j))
  set E := cubeGet (eqVec rhi)
  set Eb := cubeGet (eqVec fun k => Fq2.conj (rhi k))
  set K := fun a => eval ρlo (VPoly.tabPoly (kT a))
  set l := fun b => eval ρlo (VPoly.tabPoly (Lo b))
  set u : Fq2 q r := (2 * ⟨0, 1⟩)⁻¹
  -- `H_0` and `H_1` from `E` and `Ē`.
  have hH0 : VPoly.tabPoly (eCoordC (eqVec rhi) 0) =
      C 2⁻¹ * (VPoly.tabPoly E + VPoly.tabPoly Eb) := by
    rw [← tabPoly_add, ← tabPoly_C_mul]
    congr 1
    funext z
    rw [(eCoordC_eq_conj rhi z).1, mul_comm]
  have hH1 : VPoly.tabPoly (eCoordC (eqVec rhi) 1) =
      C u * (VPoly.tabPoly E - VPoly.tabPoly Eb) := by
    rw [← tabPoly_sub, ← tabPoly_C_mul]
    congr 1
    funext z
    rw [(eCoordC_eq_conj rhi z).2, mul_comm]
  -- The bound `e_a`.
  have hb0 : boundLo ρlo (eCoordC (eqVec rc) 0) =
      fun z => eCoordC (eqVec rhi) 0 z * l 0 + (r : Fq2 q r) * eCoordC (eqVec rhi) 1 z * l 1 :=
    funext fun z => by
      have h : (fun y => eCoordC (eqVec rc) 0 (Fin.append y z)) =
          fun y => eCoordC (eqVec rhi) 0 z * Lo 0 y +
            ((r : Fq2 q r) * eCoordC (eqVec rhi) 1 z) * Lo 1 y :=
        funext fun y => by rw [(eCoordC_append rc y z).1]; ring
      rw [boundLo, h, tabPoly_add, tabPoly_C_mul, tabPoly_C_mul, map_add, map_mul, map_mul,
        eval_C, eval_C]
  have hb1 : boundLo ρlo (eCoordC (eqVec rc) 1) =
      fun z => eCoordC (eqVec rhi) 1 z * l 0 + eCoordC (eqVec rhi) 0 z * l 1 :=
    funext fun z => by
      have h : (fun y => eCoordC (eqVec rc) 1 (Fin.append y z)) =
          fun y => eCoordC (eqVec rhi) 1 z * Lo 0 y + eCoordC (eqVec rhi) 0 z * Lo 1 y :=
        funext fun y => by rw [(eCoordC_append rc y z).2]; ring
      rw [boundLo, h, tabPoly_add, tabPoly_C_mul, tabPoly_C_mul, map_add, map_mul, map_mul,
        eval_C, eval_C]
  have hK : ∀ a, VPoly.tabPoly (boundLo ρlo fun x => kT a fun j => x (Fin.castAdd ℓ₁ j)) =
      C (K a) := fun a => by
    unfold boundLo
    simp only [Fin.append_left, tabPoly_const]
    rfl
  have hT : ∀ a, VPoly.tabPoly (boundLo ρlo fun x => eCoordC (eqVec rhi) a fun j =>
      x (Fin.natAdd ℓ₀ j)) = VPoly.tabPoly (eCoordC (eqVec rhi) a) := fun a => by
    unfold boundLo
    simp only [Fin.append_right, tabPoly_const, eval_C]
  rw [toMv_laneAccVPoly, sum_laneVTab_tabPoly]
  simp only [map_add, map_mul, aeval_tabPoly_boundLo, Fin.sum_univ_two]
  rw [hK, hK, hT, hT, hb0, hb1]
  -- Every table is now a combination of `E`, `Ē`, `w̃₀(ρ_lo, ·)` and `Ũ_a(ρ_lo, ·)`.
  have hP : ∀ c : Fin 3 → Fq2 q r, VPoly.tabPoly (lanePosT c (boundLo ρlo cf0)
      fun a => boundLo ρlo (laneUTab VT a)) =
      VPoly.tabPoly (boundLo ρlo cf0) * C (c 0) +
        VPoly.tabPoly (boundLo ρlo (laneUTab VT 0)) * C (c 1) +
        VPoly.tabPoly (boundLo ρlo (laneUTab VT 1)) * C (c 2) := fun c => by
    unfold lanePosT
    rw [tabPoly_add, tabPoly_add]
    simp only [mul_comm _ (c _), tabPoly_C_mul]
    ring
  have he0 : VPoly.tabPoly (fun z => eCoordC (eqVec rhi) 0 z * l 0 +
      (r : Fq2 q r) * eCoordC (eqVec rhi) 1 z * l 1) =
      C (l 0) * VPoly.tabPoly (eCoordC (eqVec rhi) 0) +
        C ((r : Fq2 q r) * l 1) * VPoly.tabPoly (eCoordC (eqVec rhi) 1) := by
    rw [← tabPoly_C_mul, ← tabPoly_C_mul, ← tabPoly_add]
    congr 1
    funext z
    ring
  have he1 : VPoly.tabPoly (fun z => eCoordC (eqVec rhi) 1 z * l 0 +
      eCoordC (eqVec rhi) 0 z * l 1) =
      C (l 0) * VPoly.tabPoly (eCoordC (eqVec rhi) 1) +
        C (l 1) * VPoly.tabPoly (eCoordC (eqVec rhi) 0) := by
    rw [← tabPoly_C_mul, ← tabPoly_C_mul, ← tabPoly_add]
    congr 1
    funext z
    ring
  rw [he0, he1, hP, hP, hH0, hH1]
  simp only [lanePosCoef, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons, map_add, map_mul, map_neg, map_one]
  ring

/-- The position rounds' accumulator term `T̃_+ · ẽq(r_hi, ·) + T̃_− · ẽq(r̄_hi, ·)` (Rust's
`Positions::evals`' two claims). -/
def lanePosVPoly (Tp Tm E Eb : (Fin ℓ₁ → Bool) → Fq2 q r) : VPoly (Fq2 q r) ℓ₁ :=
  .add (.mul (.tab Tp) (.tab E)) (.mul (.tab Tm) (.tab Eb))

/-- The honest position term at `ρ_lo` (Rust's `Coefficients::positions`): `T_±` from the bound
slot tables `K_{0,a}(ρ_lo)`, `L̃_b(ρ_lo)` and the bound tables `w̃₀(ρ_lo, ·)`, `Ũ_a(ρ_lo, ·)`, with
`eq(r_hi, ·)` and `eq(r̄_hi, ·)`. -/
noncomputable def lanePosHonest (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 : Fin (2 ^ ℓ₁) → RqC q N)
    (βlo : Fin ℓ₀ → Fq2 q r) (ρlo : Fin ℓ₀ → Fq2 q r) : VPoly (Fq2 q r) ℓ₁ :=
  let K := fun a => eval ρlo (VPoly.tabPoly (kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo))
  let l := fun c => eval ρlo (VPoly.tabPoly (eCoordC (eqVec fun j => Lin.r (Fin.castAdd ℓ₁ j)) c))
  let W := boundLo ρlo (cfTab idx (binEquiv ℓ₁) w0)
  let U := fun a => boundLo ρlo (laneUTab (laneVTab (laneVK idx Lin βlo) fun l =>
    mulVecRing (privCCS cs) l (L.colDigC Lin.u w0)) a)
  lanePosVPoly (lanePosT (lanePosCoef K l 1) W U) (lanePosT (lanePosCoef K l (-1)) W U)
    (cubeGet (eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k)))
    (cubeGet (eqVec fun k => Fq2.conj (Lin.r (Fin.natAdd ℓ₀ k))))

/-- The position rounds by element: in round `ℓ₀ + j`, on any challenge path `ρ`, `laneScC`'s
message is the message of `Q` with the accumulator's tables zero plus `γ²` times the message of
the honest position term `T̃_+ · ẽq(r_hi, ·) + T̃_− · ẽq(r̄_hi, ·)` at `ρ_lo` (Rust's
`Positions::evals`). -/
theorem msgs_laneScC_pos (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r)
    (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (j : Fin ℓ₁) :
    ((laneScC b L idx cs x Lin w0 w1 α βlo γ).run.msgs ρ (Fin.natAdd ℓ₀ j)).toPoly =
      ((VPoly.prover (laneQ0 b L idx cs x Lin w1 α βlo γ)).msgs ρ (Fin.natAdd ℓ₀ j)).toPoly +
        Polynomial.C (γ ^ 2) * ((VPoly.prover (lanePosHonest L idx cs Lin w0 βlo
          fun k => ρ (Fin.castAdd ℓ₁ k))).msgs (fun k => ρ (Fin.natAdd ℓ₀ k)) j).toPoly := by
  have hm : ∀ {ℓ : ℕ} (P : SumcheckProverC (Fq2 q r) ℓ) (ρ : Fin ℓ → Fq2 q r) (i : Fin ℓ),
      (P.msgs ρ i).toPoly = P.toSpec.msgs ρ i := fun _ _ _ => rfl
  unfold laneQ0
  rw [hm, hm, hm, toSpec_run_laneScC, toSpec_prover, toSpec_prover, toMv_laneVPoly_split,
    honest_msgs_add, honest_msgs_C_mul, honest_msgs_natAdd _ ρ j, honest_msgs_natAdd _ ρ j,
    aeval_laneAccVPoly_positions]
  rfl

/-- At `r = 2`, `(2u)⁻¹ = u/4`: Rust's `quarter_u = E { re: 0, im: 4⁻¹ }`, with `u² = 2`. -/
theorem inv_two_mul_u_v1 [Fact (NonSquare q 2)] :
    ((2 : Fq2 q 2) * ⟨0, 1⟩)⁻¹ = ⟨0, 1⟩ * (4 : Fq2 q 2)⁻¹ := by
  have hu : (⟨0, 1⟩ : Fq2 q 2) * ⟨0, 1⟩ = ((2 : ℕ) : Fq2 q 2) := by
    rw [Fq2.mul_def]
    exact Fq2.ext' (by show (0 : Fin q) * 0 + Fin.ofNat q 2 * (1 * 1) = Fin.ofNat q 2; simp)
      (by show (0 : Fin q) * 1 + 1 * 0 = 0; simp)
  have h4 : (4 : Fq2 q 2) ≠ 0 := by
    have h2 := two_ne_zero_fq2 (q := q) (r := 2)
    rw [show (4 : Fq2 q 2) = 2 * 2 by norm_num]
    exact mul_ne_zero h2 h2
  apply inv_eq_of_mul_eq_one_right
  calc (2 : Fq2 q 2) * ⟨0, 1⟩ * (⟨0, 1⟩ * 4⁻¹) = 2 * ((⟨0, 1⟩ : Fq2 q 2) * ⟨0, 1⟩) * 4⁻¹ := by
        ring
    _ = 2 * 2 * 4⁻¹ := by rw [hu, Nat.cast_ofNat]
    _ = 1 := by rw [show (2 : Fq2 q 2) * 2 = 4 by norm_num, mul_inv_cancel₀ h4]

end ProtogaLattice.Exec
