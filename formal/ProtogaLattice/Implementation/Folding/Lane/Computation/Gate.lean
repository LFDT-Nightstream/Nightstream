import ProtogaLattice.Implementation.Folding.Lane.Computation.Extend
import ProtogaLattice.Proofs.Circuits.Assembly.Bridge
import ProtogaLattice.Implementation.Circuits.Gadgets.Field
import Mathlib.Tactic.Ring

/-!
# Four-point recovery for sparse seventh-power gates
-/
namespace ProtogaLattice.Exec

open Finset Polynomial

section Polynomial

variable {F : Type*} [Field F]

noncomputable def gateLine (a d : F) : F[X] := C a + X * C d

/-- The weighted sum for one or more public row blocks without any S cell. -/
noncomputable def gateRound {ι : Type*} (s : Finset ι)
    (h a da b db c dc e de : ι → F) : F[X] :=
  ∑ y ∈ s, C (h y) * (gateLine (a y) (da y) * gateLine (b y) (db y) -
    gateLine (c y) (dc y)) * gateLine (e y) (de y)

theorem natDegree_gateRound {ι : Type*} (s : Finset ι)
    (h a da b db c dc e de : ι → F) :
    (gateRound s h a da b db c dc e de).natDegree ≤ 3 := by
  unfold gateRound
  refine natDegree_sum_le_of_forall_le _ _ fun y _ => ?_
  have hl (v d : F) : (gateLine v d).natDegree ≤ 1 := natDegree_lin_le v d
  have hg : (gateLine (a y) (da y) * gateLine (b y) (db y) - gateLine (c y) (dc y)).natDegree ≤ 2 := by
    apply (natDegree_sub_le _ _).trans
    apply max_le
    · exact (natDegree_mul_le.trans (add_le_add (hl _ _) (hl _ _)))
    · exact (hl _ _).trans (by decide)
  calc
    (C (h y) * (gateLine (a y) (da y) * gateLine (b y) (db y) - gateLine (c y) (dc y)) *
      gateLine (e y) (de y)).natDegree
        ≤ (C (h y) * (gateLine (a y) (da y) * gateLine (b y) (db y) - gateLine (c y) (dc y))).natDegree +
          (gateLine (e y) (de y)).natDegree := natDegree_mul_le
    _ ≤ 3 := by have := (natDegree_C_mul_le (h y) _).trans hg; have := hl (e y) (de y); omega

theorem eval_gateRound {ι : Type*} (s : Finset ι)
    (h a da b db c dc e de : ι → F) (x : F) :
    (gateRound s h a da b db c dc e de).eval x =
      ∑ y ∈ s, h y * ((a y + x * da y) * (b y + x * db y) - (c y + x * dc y)) * (e y + x * de y) := by
  simp only [gateRound, gateLine, eval_finsetSum, eval_mul, eval_sub, eval_add, eval_C, eval_X]

theorem gateRound_extend {ι : Type*} (s : Finset ι)
    (hk : Set.InjOn (fun n : ℕ => (n : F)) (range 4))
    (h a da b db c dc e de : ι → F) (x : ℕ) :
    (gateRound s h a da b db c dc e de).eval (x : F) =
      extendAt 4 (fun j => (gateRound s h a da b db c dc e de).eval (j : F)) x := by
  apply eval_eq_extendAt hk
  exact (degree_le_natDegree).trans_lt (by exact_mod_cast Nat.lt_succ_of_le (natDegree_gateRound s h a da b db c dc e de))

end Polynomial

section Row

variable {q r : ℕ} [Fact q.Prime] [Fact (NonSquare q r)]

open Fin.CommRing in
theorem fAtE_gate (v : Fin 4 → Fq2 q r) :
    fAtE [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] v =
      v 0 * v 1 - v 2 + v 3 ^ 7 := by
  simp only [fAtE, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.sum_cons, List.sum_nil]
  have h1 : Fq2.ofBase (1 : Fin q) = (1 : Fq2 q r) := rfl
  have hn : Fq2.ofBase (-1 : Fin q) = (-1 : Fq2 q r) := by
    rw [ofBase_eq_algebraMap, toZ_neg, toZ_one, map_neg, map_one]
  rw [h1, hn]
  ring

open Fin.CommRing in
theorem fAtE_gate_noS (v : Fin 4 → Fq2 q r) (h : v 3 = 0) :
    fAtE [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] v = v 0 * v 1 - v 2 := by
  rw [fAtE_gate, h]
  simp

theorem gateRound_fq2_extend {ι : Type*} (s : Finset ι) (hq : 4 ≤ q)
    (h a da b db c dc e de : ι → Fq2 q r) (x : ℕ) :
    (gateRound s h a da b db c dc e de).eval (x : Fq2 q r) =
      extendAt 4 (fun j => (gateRound s h a da b db c dc e de).eval (j : Fq2 q r)) x :=
  gateRound_extend s (natCast_injOn_fq2 hq) h a da b db c dc e de x

open Fin.CommRing in
/-- The unbound base-field gate lifts to the same extension-field gate. -/
theorem gate_ofBase (a b c t : Fin q) :
    (Fq2.ofBase (a * b - c + t ^ 7) : Fq2 q r) =
      Fq2.ofBase a * Fq2.ofBase b - Fq2.ofBase c + Fq2.ofBase t ^ 7 := by
  simp only [ofBase_eq_algebraMap, toZ_add, toZ_sub, toZ_mul, Circuit.toZ_pow, map_add, map_sub, map_mul, map_pow]

/-- The optimized formula equals the generic CCS gate for the actual compiled row terms. -/
theorem compiled_gate (n M w : ℕ) (rows : List (Circuit.Row q)) (v : Fin 4 → Fq2 q r) :
    fAtE (Circuit.compile n M w rows).terms v = v 0 * v 1 - v 2 + v 3 ^ 7 := by
  exact fAtE_gate v

/-- Every evaluated S-absent block uses exactly the same generic CCS gate. -/
theorem gateRound_eq_generic {ι : Type*} (s : Finset ι)
    (h a da b db c dc e de : ι → Fq2 q r) (x : Fq2 q r) :
    (gateRound s h a da b db c dc e de).eval x =
      ∑ y ∈ s, h y * fAtE [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]
        ![a y + x * da y, b y + x * db y, c y + x * dc y, 0] * (e y + x * de y) := by
  rw [eval_gateRound]
  apply sum_congr rfl
  intro y hy
  rw [fAtE_gate_noS _ (by simp)]
  simp

omit [Fact (NonSquare q r)] in
/-- No S cell in either the private or public row implies a zero S matrix value. -/
theorem absentS_mulVecTab {ℓn ℓz : ℕ} (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) 4)
    (privateCells publicCells : List (FqCell q (2 ^ ℓn) (2 ^ ℓz)))
    (hsplit : ∀ c, c ∈ C.mats 3 → c ∈ privateCells ∨ c ∈ publicCells) (z : Fin (2 ^ ℓz) → Fin q)
    (y : Fin ℓn → Bool)
    (hprivate : ∀ c ∈ privateCells, c.row ≠ binEquiv ℓn y)
    (hpublic : ∀ c ∈ publicCells, c.row ≠ binEquiv ℓn y) :
    mulVecTab (r := r) C 3 z y = 0 := by
  apply mulVecTab_eq_zero
  intro c hc
  rcases hsplit c hc with hc | hc
  · exact hprivate c hc
  · exact hpublic c hc

omit [Fact (NonSquare q r)] in
/-- The actual public/private cell filters cover the S matrix. -/
theorem absentS_filtered {ℓn ℓz : ℕ} (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) 4)
    (z : Fin (2 ^ ℓz) → Fin q) (y : Fin ℓn → Bool)
    (hp : ∀ c ∈ (privCCS C).mats 3, c.row ≠ binEquiv ℓn y)
    (hu : ∀ c ∈ (C.mats 3).filter (fun c => C.isPub c.col), c.row ≠ binEquiv ℓn y) :
    mulVecTab (r := r) C 3 z y = 0 := by
  apply mulVecTab_eq_zero
  intro c hc
  cases h : C.isPub c.col with
  | false =>
    apply hp c
    simp [privCCS, hc, h]
  | true =>
    apply hu c
    simp [hc, h]

/-- Binding any selection of S-zero rows preserves their zero value. -/
theorem absentS_bind {ι : Type*} (s : Finset ι) (weights : ι → Fq2 q r)
    (values : ι → Fin 4 → Fq2 q r) (h : ∀ i ∈ s, values i 3 = 0) :
    ∑ i ∈ s, weights i * values i 3 = 0 := by
  apply sum_eq_zero
  intro i hi
  rw [h i hi, mul_zero]

end Row

section Differences
variable {R : Type*} [CommRing R]

def cubic (c0 c1 c2 c3 x : R) : R := c0 + c1*x + c2*x^2 + c3*x^3

theorem cubic_differences (c0 c1 c2 c3 x : R) :
    6 * cubic c0 c1 c2 c3 x =
      6 * cubic c0 c1 c2 c3 0 +
      6 * x * (cubic c0 c1 c2 c3 1 - cubic c0 c1 c2 c3 0) +
      3 * x * (x - 1) * (cubic c0 c1 c2 c3 2 - 2 * cubic c0 c1 c2 c3 1 + cubic c0 c1 c2 c3 0) +
      x * (x - 1) * (x - 2) * (cubic c0 c1 c2 c3 3 - 3 * cubic c0 c1 c2 c3 2 + 3 * cubic c0 c1 c2 c3 1 - cubic c0 c1 c2 c3 0) := by
  simp only [cubic]
  ring

end Differences

section Recovery

variable {F : Type*} [Field F]

noncomputable def gateCoeff {ι : Type*} (s : Finset ι)
    (h a da b db c dc e de : ι → F) : Fin 4 → F := ![
  ∑ y ∈ s, h y * (a y * b y - c y) * e y,
  ∑ y ∈ s, h y * ((a y * b y - c y) * de y + (a y * db y + da y * b y - dc y) * e y),
  ∑ y ∈ s, h y * ((a y * db y + da y * b y - dc y) * de y + (da y * db y) * e y),
  ∑ y ∈ s, h y * (da y * db y) * de y]

theorem eval_gateRound_cubic {ι : Type*} (s : Finset ι)
    (h a da b db c dc e de : ι → F) (x : F) :
    (gateRound s h a da b db c dc e de).eval x =
      cubic (gateCoeff s h a da b db c dc e de 0) (gateCoeff s h a da b db c dc e de 1)
        (gateCoeff s h a da b db c dc e de 2) (gateCoeff s h a da b db c dc e de 3) x := by
  rw [eval_gateRound]
  simp only [cubic, gateCoeff, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.cons_val_three, Matrix.head_cons, Matrix.tail_cons]
  simp only [sum_mul, ← sum_add_distrib]
  apply sum_congr rfl
  intro y hy
  ring

/-- Four evaluations recover the aggregate via the first three forward differences. -/
theorem gateRound_differences {ι : Type*} (s : Finset ι)
    (h a da b db c dc e de : ι → F) (x : F) :
    let p := gateRound s h a da b db c dc e de
    6 * p.eval x = 6 * p.eval 0 + 6 * x * (p.eval 1 - p.eval 0) +
      3 * x * (x - 1) * (p.eval 2 - 2 * p.eval 1 + p.eval 0) +
      x * (x - 1) * (x - 2) * (p.eval 3 - 3 * p.eval 2 + 3 * p.eval 1 - p.eval 0) := by
  dsimp only
  simp only [eval_gateRound_cubic]
  exact cubic_differences _ _ _ _ _

/-- Recover the aggregate at any field point from its first four values. -/
theorem gateRound_recover {ι : Type*} (s : Finset ι) (h6 : (6 : F) ≠ 0)
    (h a da b db c dc e de : ι → F) (x : F) :
    let p := gateRound s h a da b db c dc e de
    p.eval x = (6 * p.eval 0 + 6 * x * (p.eval 1 - p.eval 0) +
      3 * x * (x - 1) * (p.eval 2 - 2 * p.eval 1 + p.eval 0) +
      x * (x - 1) * (x - 2) * (p.eval 3 - 3 * p.eval 2 + 3 * p.eval 1 - p.eval 0)) / 6 := by
  dsimp only
  apply (eq_div_iff h6).2
  simpa [mul_comm] using gateRound_differences s h a da b db c dc e de x

/-- The finite-difference recovery and the production Lagrange extension agree. -/
theorem gateRound_recover_eq_extendAt {ι : Type*} (s : Finset ι) (h6 : (6 : F) ≠ 0)
    (hk : Set.InjOn (fun n : ℕ => (n : F)) (range 4))
    (h a da b db c dc e de : ι → F) (x : ℕ) :
    let p := gateRound s h a da b db c dc e de
    extendAt 4 (fun j => p.eval (j : F)) x =
      (6 * p.eval 0 + 6 * (x : F) * (p.eval 1 - p.eval 0) +
      3 * (x : F) * ((x : F) - 1) * (p.eval 2 - 2 * p.eval 1 + p.eval 0) +
      (x : F) * ((x : F) - 1) * ((x : F) - 2) *
        (p.eval 3 - 3 * p.eval 2 + 3 * p.eval 1 - p.eval 0)) / 6 := by
  dsimp only
  rw [← gateRound_extend s hk h a da b db c dc e de x]
  exact gateRound_recover s h6 h a da b db c dc e de x

end Recovery

end ProtogaLattice.Exec
