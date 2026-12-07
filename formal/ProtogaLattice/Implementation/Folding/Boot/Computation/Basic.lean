import ProtogaLattice.Implementation.Folding.Boot.Computation.Divide
import ProtogaLattice.Implementation.Folding.SlackFold.Computation.CCS
import ProtogaLattice.Foundations.Ring.Rq.Digits
import ProtogaLattice.Proofs.Folding.Boot.Basis
import ProtogaLattice.Spec.Folding.V1.Schedule

/-!
# PGL-Boot on the homogenized accumulator, executable

Figure 3 (lines 640–715) and Theorem 3 (line 719) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`, with ERR-PGL-001, 004 and 011,
on DR-001's homogenized accumulator (`paper/decisions/DR-001-homogenized-fold.md`, item 8). The
spec is `Proofs.Folding.Boot.Homog`: `bootChecks`, `hbootVerifier` and `bootHonest` for
`f_u = homogAt d u f`. Here `f = ccs.toMvPoly` for a `CCS`, `k' = k + 1`, and every function is
computable.

The message, `ExecBootMsg`, is v1's format (`Params.bootMsgs`, DR-005's "Figure 3's quotients"):
the commitments `t_j`, the errors `e_j`, and the quotients `K_rs` for `r ≤ s`, `(r, s) ≠ (0, 0)`,
on the slice `Y_0 = 1`, each a `DPoly` of degree at most `d − 2` in `Y_1, …, Y_k`. Figure 3's
verifier reads the quotients only at points with `y_0 = 1`, the challenges `(1, y)` and `D`, where
`Z_00 = Y_0(Y_0 − 1)` vanishes; so the format leaves out `K_00` and the dependence on `Y_0`.
`ExecBootMsg.toBootMsg` reads a message as Figure 3's `BootMsg`: `K_rs(Y_1, …, Y_k)` in
`Y_0, …, Y_k` and `K_00 = 0`. At v1 the quotients and errors are `2 · 24 + 2 = 50` ring elements,
`Params.bootMsgs`; the commitments are counted apart.

* `execBootChecks` decides Figure 3's checks for every message (`execBootChecks_iff`): the degree
  check holds by the format, and the `D` check has ERR-PGL-004's sign,
  `∑_j b^j e_j = e − ∑ Z_rs(D) K_rs(D)`. `execBootVerifier` is `hbootVerifier`
  (`execBootVerifier_eq`).
* `execBootHonest` is the honest prover. `execH` builds `H(Y) = Φ(∑_j L_j(Y) ω_j)` from products
  of linear forms in `Y` (`toMv_execH`, against `bootH`), `execPhi` computes `e_j = Φ(ω_j)` by
  `CCS.evalH`, and `execDefect` is `H − ∑_j L_j e_j`, Theorem 1's defect (`toMv_execDefect`). Its
  executable division (`Implementation.Folding.Boot.Computation.Divide`) has `∑_{r ≤ s} Z_rs K_rs = H − ∑_j L_j e_j` as
  `MvPolynomial`s in `Y_0, …, Y_k` (`quotPart_execDefect`). The message's quotients are their
  slices; the slice of their quotient part is that of `bootHonest`'s, as `MvPolynomial`s
  (`sliceOne_quotPart_execBootHonest`). So the honest message has the spec's checks and outputs
  (`bootChecks_execBootHonest_iff`, `hbootVerifier_execBootHonest`). The spec's `divQuot` is a
  choice, so its quotients are not equal to these entry by entry.
* `exec_boot_complete` transfers `hboot_complete`.
* For a schedule, `Scheme.step`'s boot is `execBootHonest` on the scheme's digit maps
  (`execBootChecks_scheme_iff`, `execBootStep_eq`). Over `RqC q N` the signed digits
  `RqC.vecDigits` are correct digit maps when `γ + 1 ≤ b^{k+1}` (`digitsCorrect_vecDigits`).

All of it needs `|S_j| ≤ d` for the CCS terms (`ccs.degree ≤ d`), so that `f^h` is `CCS.evalH`.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols
open scoped Matrix

variable {R : Type*} [CommRing R]

/-! ## Lagrange coefficients -/

/-- Definition 10's `L_j` in `Y_0, …, Y_k`: `L_0 = Y_0` and `L_j = Y_j − Y_{j−1}`. -/
def lagrP (k : ℕ) (j : Fin (k + 1)) : MPoly R (k + 1) :=
  Fin.cases (MPoly.X 0) (fun i => MPoly.X i.succ - MPoly.X i.castSucc) j

theorem toMv_lagrP (k : ℕ) (j : Fin (k + 1)) :
    (lagrP (R := R) k j).toMv = lagrange R (k + 1) j.castSucc := by
  induction j using Fin.cases with
  | zero =>
    rw [lagrP, Fin.cases_zero, MPoly.toMv_X, Fin.castSucc_zero, lagrange_zero,
      show (0 : Fin (k + 2)) = (0 : Fin (k + 1)).castSucc from rfl, yVar_castSucc]
  | succ i =>
    rw [lagrP, Fin.cases_succ, MPoly.toMv_sub, MPoly.toMv_X, MPoly.toMv_X, ← Fin.succ_castSucc,
      lagrange_succ, Fin.succ_castSucc, yVar_castSucc, yVar_castSucc]

theorem degree_lagrP_le (k : ℕ) (j : Fin (k + 1)) : (lagrP (R := R) k j).degree ≤ 1 := by
  induction j using Fin.cases with
  | zero => exact MPoly.degree_X_le _
  | succ i => exact MPoly.degree_sub_le (MPoly.degree_X_le _) (MPoly.degree_X_le _)

/-- `L_j(v)`. -/
def lagrAt {k : ℕ} (v : Fin (k + 1) → R) (j : Fin (k + 1)) : R :=
  Fin.cases (v 0) (fun i => v i.succ - v i.castSucc) j

theorem lagrAt_eq {k : ℕ} (v : Fin (k + 1) → R) (j : Fin (k + 1)) :
    lagrAt v j = eval v (lagrange R (k + 1) j.castSucc) := by
  induction j using Fin.cases with
  | zero => rw [lagrAt, Fin.cases_zero, eval_lagrange_castSucc_zero]
  | succ i => rw [lagrAt, Fin.cases_succ, eval_lagrange_succ_castSucc]

/-- `∑_j L_j(v) w_j`, Figure 2's and Figure 3's combination. -/
def combAt {k m : ℕ} (v : Fin (k + 1) → R) (w : Fin (k + 1) → Fin m → R) : Fin m → R :=
  fun c => ∑ j, lagrAt v j * w j c

theorem combAt_eq {k m : ℕ} (v : Fin (k + 1) → R) (w : Fin (k + 1) → Fin m → R) :
    combAt v w = fig2Comb v w := by
  funext c
  simp only [combAt, fig2Comb, lagrAt_eq]

/-! ## `H(Y)`, the errors and the defect -/

section Symbolic

variable {n nM : ℕ} {σ : Type*}

/-- `(M z(Y))_i` for `z(Y) = ∑_j L_j(Y) ω_j`: the linear form `∑_j (M ω_j)_i L_j(Y)`. -/
def rowLin {k : ℕ} (M : List (Cell R n σ)) (ω : Fin (k + 1) → σ → R) (i : Fin n) :
    MPoly R (k + 1) :=
  MPoly.sum (List.ofFn fun j => CCS.mulVecAt M (ω j) i • lagrP k j)

/-- Row `i` of `f_u = f^h(u, ·)` at `z(Y)`: `∑_T c_T u^{d − |S_T|} ∏_{l ∈ S_T} (M_l z(Y))_i`. -/
def rowH {k : ℕ} (ccs : CCS R n nM σ) (d : ℕ) (u : R) (ω : Fin (k + 1) → σ → R) (i : Fin n) :
    MPoly R (k + 1) :=
  MPoly.sum (ccs.terms.map fun T =>
    (T.coeff * u ^ (d - T.S.length)) • MPoly.prod (T.S.map fun l => rowLin (ccs.M l) ω i))

/-- Figure 3's `H(Y) = ∑_i pow_i(β) f_{u,i}(∑_j L_j(Y) ω_j)`. -/
def execH {k t : ℕ} (ccs : CCS R n nM σ) (d : ℕ) (u : R) (β : Fin t → R)
    (ω : Fin (k + 1) → σ → R) : MPoly R (k + 1) :=
  MPoly.sum (List.ofFn fun i : Fin n => pow β i • rowH ccs d u ω i)

/-- `Φ(z) = ∑_i pow_i(β) f_i^h(u, z)`: Figure 3's `e_j = Φ(ω_j)`. -/
def execPhi {t : ℕ} (ccs : CCS R n nM σ) (d : ℕ) (u : R) (β : Fin t → R) (z : σ → R) : R :=
  ∑ i : Fin n, pow β i * ccs.evalH d u z i

/-- Theorem 1's defect `H(Y) − ∑_j L_j(Y) e_j`, with `e_j = Φ(ω_j)`. -/
def execDefect {k t : ℕ} (ccs : CCS R n nM σ) (d : ℕ) (u : R) (β : Fin t → R)
    (ω : Fin (k + 1) → σ → R) : MPoly R (k + 1) :=
  execH ccs d u β ω - MPoly.sum (List.ofFn fun j => execPhi ccs d u β (ω j) • lagrP k j)

/-- With every `|S_j| ≤ d`, `f_u = f^h(u, ·)` is `∑_T c_T u^{d − |S_T|} ∏_{l ∈ S_T} (M_l z)_i`. -/
theorem homogAt_toMvPoly (ccs : CCS R n nM σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R) (i : Fin n) :
    homogAt d u (ccs.toMvPoly i) = (ccs.terms.map fun T => MvPolynomial.C (T.coeff * u ^ (d - T.S.length)) *
      (T.S.map fun l => CCS.rowPoly (ccs.M l) i).prod).sum := by
  rw [homogAt, CCS.homogenize_toMvPoly ccs hd, map_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, map_mul, map_pow, aeval_C, algebraMap_eq, aeval_X,
    Option.elim'_none, map_list_prod, List.map_map]
  congr 2
  refine List.map_congr_left fun l _ => ?_
  rw [Function.comp_apply, aeval_rename]
  exact aeval_X_left_apply _

/-- `f_u(0) = 0`: a CCS has no constant term. -/
theorem eval_zero_homogAt_toMvPoly (ccs : CCS R n nM σ) (d : ℕ) (u : R) (i : Fin n) :
    eval 0 (homogAt d u (ccs.toMvPoly i)) = 0 :=
  eval_zero_homogAt (by rw [CCS.eval_toMvPoly]; exact ccs.eval_zero i) d u

variable {k : ℕ}

theorem toMv_rowLin (M : List (Cell R n σ)) (ω : Fin (k + 1) → σ → R) (i : Fin n) :
    (rowLin M ω i).toMv =
      ∑ j : Fin (k + 1), MvPolynomial.C (CCS.mulVecAt M (ω j) i) * lagrange R (k + 1) j.castSucc := by
  rw [rowLin, MPoly.toMv_sum, List.map_ofFn, List.sum_ofFn]
  simp only [Function.comp_apply, MPoly.toMv_smul, toMv_lagrP]

/-- Substituting `z(Y) = ∑_j L_j(Y) ω_j` into `(M z)_i` gives `∑_j (M ω_j)_i L_j(Y)`. -/
theorem aeval_rowPoly_lagrange (M : List (Cell R n σ)) (ω : Fin (k + 1) → σ → R) (i : Fin n) :
    aeval (fun c => ∑ j : Fin (k + 1), lagrange R (k + 1) j.castSucc * MvPolynomial.C (ω j c))
        (CCS.rowPoly M i) =
      ∑ j : Fin (k + 1), MvPolynomial.C (CCS.mulVecAt M (ω j) i) * lagrange R (k + 1) j.castSucc := by
  induction M with
  | nil => simp [CCS.rowPoly, CCS.mulVecAt]
  | cons e M ih =>
    simp only [CCS.rowPoly, CCS.mulVecAt, List.map_cons, List.sum_cons] at ih ⊢
    rw [map_add, ih]
    simp only [map_add, add_mul, sum_add_distrib]
    congr 1
    split_ifs
    · simp only [map_mul, aeval_C, algebraMap_eq, aeval_X, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      ring
    · simp

theorem toMv_rowH (ccs : CCS R n nM σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R)
    (ω : Fin (k + 1) → σ → R) (i : Fin n) :
    (rowH ccs d u ω i).toMv =
      aeval (fun c => ∑ j : Fin (k + 1), lagrange R (k + 1) j.castSucc * MvPolynomial.C (ω j c))
        (homogAt d u (ccs.toMvPoly i)) := by
  rw [homogAt_toMvPoly ccs hd, map_list_sum, rowH, MPoly.toMv_sum, List.map_map, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, MPoly.toMv_smul, MPoly.toMv_prod, map_mul, aeval_C,
    algebraMap_eq, map_list_prod, List.map_map]
  congr 2
  refine List.map_congr_left fun l _ => ?_
  rw [Function.comp_apply, Function.comp_apply, toMv_rowLin, aeval_rowPoly_lagrange]

/-- The executable `H` is Figure 3's `H = bootH Φ ω` with `Φ = ∑_i pow_i(β) f_{u,i}`, as an
`MvPolynomial` in `Y_0, …, Y_k`. -/
theorem toMv_execH {t : ℕ} (ccs : CCS R n nM σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R)
    (β : Fin t → R) (ω : Fin (k + 1) → σ → R) :
    (execH ccs d u β ω).toMv = bootH (bootPhi β fun i => homogAt d u (ccs.toMvPoly i)) ω := by
  rw [execH, MPoly.toMv_sum, List.map_ofFn, List.sum_ofFn, bootH, bootPhi, map_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [Function.comp_apply, MPoly.toMv_smul, toMv_rowH ccs hd, map_mul, aeval_C, algebraMap_eq]

/-- The executable error is `Φ(z) = ∑_i pow_i(β) f_i^h(u, z)`. -/
theorem execPhi_eq {t : ℕ} (ccs : CCS R n nM σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R)
    (β : Fin t → R) (z : σ → R) :
    execPhi ccs d u β z = eval z (bootPhi β fun i => homogAt d u (ccs.toMvPoly i)) := by
  rw [execPhi, eval_bootPhi]
  refine sum_congr rfl fun i _ => ?_
  rw [eval_homogAt, CCS.eval_homogenize_toMvPoly ccs hd]

/-- The executable defect is Theorem 1's, `bootDefect Φ ω`, as an `MvPolynomial`. -/
theorem toMv_execDefect {t : ℕ} (ccs : CCS R n nM σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R)
    (β : Fin t → R) (ω : Fin (k + 1) → σ → R) :
    (execDefect ccs d u β ω).toMv = bootDefect (bootPhi β fun i => homogAt d u (ccs.toMvPoly i)) ω := by
  have hΦ0 : eval 0 (bootPhi β fun i => homogAt d u (ccs.toMvPoly i)) = 0 := by
    rw [eval_bootPhi]
    exact sum_eq_zero fun i _ => by rw [eval_zero_homogAt_toMvPoly, mul_zero]
  have hsum : ((List.ofFn fun j => execPhi ccs d u β (ω j) • lagrP (R := R) k j).map
      MPoly.toMv).sum = ∑ j : Fin (k + 1), lagrange R (k + 1) j.castSucc *
        MvPolynomial.C (eval (ω j) (bootPhi β fun i => homogAt d u (ccs.toMvPoly i))) := by
    rw [List.map_ofFn, List.sum_ofFn]
    refine sum_congr rfl fun j _ => ?_
    rw [Function.comp_apply, MPoly.toMv_smul, toMv_lagrP, execPhi_eq ccs hd, mul_comm]
  rw [execDefect, MPoly.toMv_sub, toMv_execH ccs hd, MPoly.toMv_sum, hsum, bootH_eq hΦ0 ω,
    add_sub_cancel_left]

theorem degree_rowLin_le (M : List (Cell R n σ)) (ω : Fin (k + 1) → σ → R) (i : Fin n) :
    (rowLin M ω i).degree ≤ 1 :=
  MPoly.degree_sum_le fun p hp => by
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    exact MPoly.degree_smul_le _ (degree_lagrP_le k j)

theorem degree_rowH_le (ccs : CCS R n nM σ) (d : ℕ) (u : R) (ω : Fin (k + 1) → σ → R)
    (i : Fin n) : (rowH ccs d u ω i).degree ≤ ccs.degree :=
  MPoly.degree_sum_le fun p hp => by
    obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hp
    refine MPoly.degree_smul_le _ ((MPoly.degree_prod_le fun q hq => ?_).trans ?_)
    · obtain ⟨l, -, rfl⟩ := List.mem_map.mp hq
      exact degree_rowLin_le _ _ _
    · rw [List.length_map]
      exact CCS.length_le_degree ccs hT

theorem degree_execH_le {t : ℕ} (ccs : CCS R n nM σ) (d : ℕ) (u : R) (β : Fin t → R)
    (ω : Fin (k + 1) → σ → R) : (execH ccs d u β ω).degree ≤ ccs.degree :=
  MPoly.degree_sum_le fun p hp => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hp
    exact MPoly.degree_smul_le _ (degree_rowH_le ccs d u ω i)

/-- Every term of the defect has degree at most `max(deg f, 1)`. -/
theorem degree_execDefect_le {t : ℕ} (ccs : CCS R n nM σ) (d : ℕ) (u : R) (β : Fin t → R)
    (ω : Fin (k + 1) → σ → R) : (execDefect ccs d u β ω).degree ≤ max ccs.degree 1 :=
  MPoly.degree_sub_le ((degree_execH_le ccs d u β ω).trans (le_max_left _ _))
    (MPoly.degree_sum_le fun p hp => by
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
      exact MPoly.degree_smul_le _ ((degree_lagrP_le k j).trans (le_max_right _ _)))

/-- With `deg f ≤ d` and the defect in the ideal, `∑_{r ≤ s} Z_rs K_rs = H − ∑_j L_j e_j` for the
executable quotients, as `MvPolynomial`s in `Y_0, …, Y_k`. -/
theorem quotPart_execDefect {t : ℕ} (ccs : CCS R n nM σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R)
    (β : Fin t → R) (ω : Fin (k + 1) → σ → R) :
    quotPart (fun r s => (divQ (execDefect ccs d u β ω) r s).toMv) =
      bootDefect (bootPhi β fun i => homogAt d u (ccs.toMvPoly i)) ω := by
  rw [quotPart_divQ (by rw [toMv_execDefect ccs hd]; exact bootDefect_mem _ _),
    toMv_execDefect ccs hd]

/-- The executable quotients have degree at most `d − 2`, on the slice too. -/
theorem degree_slice0_divQ_le {t : ℕ} (ccs : CCS R n nM σ) {d : ℕ} (hd : ccs.degree ≤ d) (u : R)
    (β : Fin t → R) (ω : Fin (k + 1) → σ → R) (r s : Fin (k + 1)) :
    (divQ (execDefect ccs d u β ω) r s).slice0.degree ≤ d - 2 := by
  have h1 := MPoly.degree_slice0_le (divQ (execDefect ccs d u β ω) r s)
  have h2 := degree_divQ_le (execDefect ccs d u β ω) r s
  have h3 := degree_execDefect_le ccs d u β ω
  omega

end Symbolic

/-! ## The message and the verifier -/

/-- PGL-Boot's message in v1's format: the commitments `t_j`, the errors `e_j`, and the quotients
`K_rs` on the slice `Y_0 = 1`, each of degree at most `D` in `Y_1, …, Y_k` as a `DPoly`. Only the
entries with `r ≤ s` and `(r, s) ≠ (0, 0)` are read and sent. -/
structure ExecBootMsg (R : Type*) (κ k D : ℕ) where
  cms : Fin (k + 1) → Fin κ → R
  es : Fin (k + 1) → R
  K : Fin (k + 1) → Fin (k + 1) → DPoly R k D

variable {κ mRP t k D : ℕ}

/-- The message as Figure 3's `BootMsg`: a sent `K_rs(Y_1, …, Y_k)` read in `Y_0, …, Y_k`, and
`K_00 = 0`. -/
noncomputable def ExecBootMsg.toBootMsg (msg : ExecBootMsg R κ k D) : BootMsg R κ k where
  cms := msg.cms
  es := msg.es
  K r s := if r = 0 ∧ s = 0 then 0 else rename Fin.succ (msg.K r s).toMv

/-- `Q(v) = ∑_{r ≤ s, (r, s) ≠ (0, 0)} K_rs(v_1, …, v_k) Z_rs(v)`. -/
def execQuot (v : Fin (k + 1) → R) (K : Fin (k + 1) → Fin (k + 1) → DPoly R k D) : R :=
  ∑ r, ∑ s, if r ≤ s ∧ ¬(r = 0 ∧ s = 0) then (K r s).eval (Fin.tail v) * (v r * (v s - 1)) else 0

/-- `execQuot` evaluates the quotient part of the message read as Figure 3's, at every point. -/
theorem execQuot_eq (v : Fin (k + 1) → R) (msg : ExecBootMsg R κ k D) :
    execQuot v msg.K = eval v (quotPart msg.toBootMsg.K) := by
  rw [eval_quotPart, execQuot]
  refine sum_congr rfl fun r _ => sum_congr rfl fun s _ => ?_
  by_cases h0 : r = 0 ∧ s = 0
  · rw [ite_eq_right fun h => h.2 h0]
    split_ifs
    · simp [ExecBootMsg.toBootMsg, h0]
    · rfl
  · by_cases hrs : r ≤ s
    · rw [ite_eq_left ⟨hrs, h0⟩, ite_eq_left hrs]
      simp only [ExecBootMsg.toBootMsg, ite_eq_right h0, eval_rename, DPoly.eval_toMv]
      rfl
    · rw [ite_eq_right fun h => hrs h.1, ite_eq_right hrs]

/-- Every message passes the degree check: `deg K_rs ≤ D`. -/
theorem totalDegree_toBootMsg_le (msg : ExecBootMsg R κ k D) (r s : Fin (k + 1)) :
    (msg.toBootMsg.K r s).totalDegree ≤ D := by
  simp only [ExecBootMsg.toBootMsg]
  split_ifs
  · simp
  · exact (totalDegree_rename_le _ _).trans (msg.K r s).totalDegree_toMv_le

/-- Figure 3's checks on v1's message, decided: `∑_j b^j t_j = t` and the `D` check with
ERR-PGL-004's sign, `∑_j b^j e_j = e − Q(D)`. The degree check holds by the format. -/
def execBootChecks [DecidableEq R] (d : ℕ) (b : R) (inp : AccInst R κ mRP t)
    (msg : ExecBootMsg R κ k (d - 2)) : Bool :=
  decide (∑ j : Fin (k + 1), b ^ (j : ℕ) • msg.cms j = inp.cm) &&
    decide (∑ j : Fin (k + 1), b ^ (j : ℕ) * msg.es j =
      inp.e - execQuot (bootPoint b (k + 1)) msg.K)

/-- `execBootChecks` decides Figure 3's checks, for every message. -/
theorem execBootChecks_iff [DecidableEq R] (d : ℕ) (b : R) (inp : AccInst R κ mRP t)
    (msg : ExecBootMsg R κ k (d - 2)) :
    execBootChecks d b inp msg = true ↔ bootChecks d b inp msg.toBootMsg := by
  rw [execBootChecks, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq, execQuot_eq,
    bootChecks]
  exact ⟨fun h => ⟨fun r s _ => totalDegree_toBootMsg_le msg r s, h⟩, fun h => h.2⟩

/-- Figure 3's verifier output on DR-001's accumulator at the challenges `y = (y_1, …, y_k)`: with
`c_j = L_j(1, y)`, `t* = ∑_j c_j t_j`, `x* = ∑_j c_j x_j`, the same `β` and `u`, and
`e* = Q(1, y) + ∑_j c_j e_j`. -/
def execBootVerifier (inp : HAccInst R κ mRP t) (xs : Fin (k + 1) → Fin mRP → R)
    (msg : ExecBootMsg R κ k D) (y : Fin k → R) : HAccInst R κ mRP t where
  cm := combAt (fig2Point y) msg.cms
  x := combAt (fig2Point y) xs
  β := inp.β
  e := execQuot (fig2Point y) msg.K + ∑ j : Fin (k + 1), lagrAt (fig2Point y) j * msg.es j
  u := inp.u

/-- The executable verifier's output is `hbootVerifier`'s, for every message. -/
theorem execBootVerifier_eq (inp : HAccInst R κ mRP t) (xs : Fin (k + 1) → Fin mRP → R)
    (msg : ExecBootMsg R κ k D) (y : Fin k → R) :
    execBootVerifier inp xs msg y = hbootVerifier inp xs msg.toBootMsg y := by
  simp only [execBootVerifier, hbootVerifier, bootVerifier, combAt_eq, execQuot_eq, lagrAt_eq]
  rfl

/-! ## The honest prover -/

section Honest

variable {m n nM : ℕ}

/-- The digit witnesses `ω_j = (x_j, w_j)`. -/
def bootOmega (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) :
    Fin (k + 1) → Fin mRP ⊕ Fin m → R :=
  fun j => Sum.elim (xs j) (ws j)

/-- Figure 3's honest prover in v1's format, from the digits `xs` of `x_RP` and `ws` of the
witness: `t_j = A w_j`, `e_j = Φ(ω_j)`, and the slices of the executable quotients of the
defect. -/
def execBootHonest (A : Matrix (Fin κ) (Fin m) R) (ccs : CCS R n nM (Fin mRP ⊕ Fin m)) (d : ℕ)
    (inp : HAccInst R κ mRP t) (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) :
    ExecBootMsg R κ k (d - 2) where
  cms j := A *ᵥ ws j
  es j := execPhi ccs d inp.u inp.β (bootOmega xs ws j)
  K := let P := execDefect ccs d inp.u inp.β (bootOmega xs ws)
    fun r s => DPoly.ofMPoly (d - 2) (divQ P r s).slice0

theorem sliceOne_quotPart (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) :
    sliceOne R k (quotPart K) =
      ∑ r, ∑ s, if r ≤ s then sliceOne R k (zPoly R r s) * sliceOne R k (K r s) else 0 := by
  simp only [quotPart, map_sum, apply_ite (sliceOne R k), map_mul, map_zero]

theorem sliceOne_zPoly_zero : sliceOne R k (zPoly R (0 : Fin (k + 1)) 0) = 0 := by
  simp [sliceOne, zPoly]

/-- The honest message's quotient part on the slice is `bootHonest`'s, as `MvPolynomial`s in
`Y_1, …, Y_k`: both are the slice of Theorem 1's defect. -/
theorem sliceOne_quotPart_execBootHonest (A : Matrix (Fin κ) (Fin m) R)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} {d : ℕ} (hd : ccs.degree ≤ d) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) :
    sliceOne R k (quotPart (execBootHonest A ccs d inp xs ws).toBootMsg.K) =
      sliceOne R k (quotPart (bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i))
        xs ws).K) := by
  set P := execDefect ccs d inp.u inp.β (bootOmega xs ws)
  have hspec : quotPart (bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i))
      xs ws).K = quotPart fun r s => (divQ P r s).toMv := by
    rw [quotPart_execDefect ccs hd]
    exact quotPart_divQuot (bootDefect_mem _ _)
  rw [hspec, sliceOne_quotPart, sliceOne_quotPart]
  refine sum_congr rfl fun r _ => sum_congr rfl fun s _ => ?_
  by_cases h0 : r = 0 ∧ s = 0
  · obtain ⟨rfl, rfl⟩ := h0
    simp [sliceOne_zPoly_zero]
  · have h1 : (execBootHonest A ccs d inp xs ws).toBootMsg.K r s =
        rename Fin.succ (sliceOne R k (divQ P r s).toMv) := by
      simp only [ExecBootMsg.toBootMsg, ite_eq_right h0]
      congr 1
      show (DPoly.ofMPoly (d - 2) (divQ P r s).slice0).toMv = _
      rw [DPoly.toMv_ofMPoly (degree_slice0_divQ_le ccs hd _ _ _ r s), MPoly.toMv_slice0]
    rw [h1, sliceOne_rename_succ]

theorem execBootHonest_es {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} {d : ℕ} (hd : ccs.degree ≤ d)
    (A : Matrix (Fin κ) (Fin m) R) (inp : HAccInst R κ mRP t) (xs : Fin (k + 1) → Fin mRP → R)
    (ws : Fin (k + 1) → Fin m → R) :
    (execBootHonest A ccs d inp xs ws).toBootMsg.es =
      (bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i)) xs ws).es :=
  funext fun _ => execPhi_eq ccs hd inp.u inp.β _

theorem eval_fig2Point_quotPart_execBootHonest (A : Matrix (Fin κ) (Fin m) R)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} {d : ℕ} (hd : ccs.degree ≤ d) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) (y : Fin k → R) :
    eval (fig2Point y) (quotPart (execBootHonest A ccs d inp xs ws).toBootMsg.K) =
      eval (fig2Point y) (quotPart (bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i))
        xs ws).K) := by
  rw [eval_fig2Point, eval_fig2Point, sliceOne_quotPart_execBootHonest A hd]

/-- The honest message has `bootHonest`'s checks. -/
theorem bootChecks_execBootHonest_iff (A : Matrix (Fin κ) (Fin m) R)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} {d : ℕ} (hd : ccs.degree ≤ d) (b : R)
    (inp : HAccInst R κ mRP t) (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) :
    bootChecks d b inp.toAccInst (execBootHonest A ccs d inp xs ws).toBootMsg ↔
      bootChecks d b inp.toAccInst
        (bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i)) xs ws) := by
  have hdeg : ∀ r s : Fin (k + 1), ((bootHonest A inp.β
      (fun i => homogAt d inp.u (ccs.toMvPoly i)) xs ws).K r s).totalDegree ≤ d - 2 := fun r s => by
    have h1 := totalDegree_divQuot_le
      (bootDefect (bootPhi inp.β fun i => homogAt d inp.u (ccs.toMvPoly i))
        fun j => Sum.elim (xs j) (ws j)) r s
    have h2 := totalDegree_bootDefect_le (bootPhi inp.β fun i => homogAt d inp.u (ccs.toMvPoly i))
      fun j => Sum.elim (xs j) (ws j)
    have h3 := totalDegree_bootPhi_le (d := d) inp.β
      (f := fun i => homogAt d inp.u (ccs.toMvPoly i)) fun i => totalDegree_homogAt_le d _ _
    exact h1.trans (by omega)
  have hD : eval (bootPoint b (k + 1)) (quotPart (execBootHonest A ccs d inp xs ws).toBootMsg.K) =
      eval (bootPoint b (k + 1)) (quotPart (bootHonest A inp.β
        (fun i => homogAt d inp.u (ccs.toMvPoly i)) xs ws).K) := by
    rw [← fig2Point_bootSlicePoint b, eval_fig2Point_quotPart_execBootHonest A hd]
  simp only [bootChecks]
  rw [hD, execBootHonest_es hd]
  exact ⟨fun h => ⟨fun r s _ => hdeg r s, h.2⟩,
    fun h => ⟨fun r s _ => totalDegree_toBootMsg_le _ r s, h.2⟩⟩

/-- The honest message has `bootHonest`'s outputs. -/
theorem hbootVerifier_execBootHonest (A : Matrix (Fin κ) (Fin m) R)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} {d : ℕ} (hd : ccs.degree ≤ d) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) (y : Fin k → R) :
    hbootVerifier inp xs (execBootHonest A ccs d inp xs ws).toBootMsg y =
      hbootVerifier inp xs (bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i)) xs ws)
        y := by
  simp only [hbootVerifier, bootVerifier]
  rw [eval_fig2Point_quotPart_execBootHonest A hd, execBootHonest_es hd]
  rfl

/-- Completeness of the executable boot, by `hboot_complete`. From an accumulator in the
homogenized relation and a digit decomposition `w = ∑_j b^j w_j`, `x = ∑_j b^j x_j` with every
`‖w_j‖ ≤ b − 1`, the honest message passes `execBootChecks`, and at every `y_1, …, y_k ∈ C` the
output with the witness `∑_j L_j(1, y) w_j` lies in the homogenized relation with bound
`(2Tk + 1)(b − 1)`. -/
theorem exec_boot_complete [DecidableEq R] {d b γ' : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    (hT : 1 ≤ Ch.T) {A : Matrix (Fin κ) (Fin m) R} {ccs : CCS R n nM (Fin mRP ⊕ Fin m)}
    (hd : ccs.degree ≤ d) {inp : HAccInst R κ mRP t} {w : Fin m → R}
    (hacc : HAccRel N A ccs.toMvPoly d γ' 1 inp ⟨w, 1⟩) {xs : Fin (k + 1) → Fin mRP → R}
    {ws : Fin (k + 1) → Fin m → R} (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    (hws : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w)
    (hnorm : ∀ j, N.vecNorm (ws j) ≤ b - 1) :
    execBootChecks d (b : R) inp.toAccInst (execBootHonest A ccs d inp xs ws) = true ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        HAccRel N A ccs.toMvPoly d ((2 * Ch.T * k + 1) * (b - 1)) 1
          (execBootVerifier inp xs (execBootHonest A ccs d inp xs ws) y)
          ⟨combAt (fig2Point y) ws, 1⟩ := by
  obtain ⟨hchk, hout⟩ := hboot_complete Ch hT
    (fun i => by rw [CCS.eval_toMvPoly]; exact ccs.eval_zero i) hacc hxs hws hnorm
  refine ⟨(execBootChecks_iff _ _ _ _).mpr ((bootChecks_execBootHonest_iff A hd _ _ _ _).mpr hchk),
    fun y hy => ?_⟩
  rw [execBootVerifier_eq, hbootVerifier_execBootHonest A hd, combAt_eq]
  exact hout y hy

end Honest

/-! ## The boot step of a schedule -/

section Scheme

variable {m n nM : ℕ}

/-- The executable boot step of a schedule: the honest message from the digit maps, the output
accumulator at `y`, its witness `∑_j L_j(1, y) w_j`, and the bound `γ_boot = (2Tk + 1)(b − 1)`. -/
def execBootStep (A : Matrix (Fin κ) (Fin m) R) (ccs : CCS R n nM (Fin mRP ⊕ Fin m)) (d b T : ℕ)
    (wDigits : (Fin m → R) → Fin (k + 1) → Fin m → R)
    (xDigits : (Fin mRP → R) → Fin (k + 1) → Fin mRP → R) (st : AccState R κ m mRP t)
    (y : Fin k → R) : AccState R κ m mRP t :=
  ⟨execBootVerifier st.inst (xDigits st.inst.x)
      (execBootHonest A ccs d st.inst (xDigits st.inst.x) (wDigits st.w)) y,
    combAt (fig2Point y) (wDigits st.w), (2 * T * k + 1) * (b - 1)⟩

/-- `Scheme.checks` at a boot is `execBootChecks` on the honest message from the scheme's digit
maps, for a scheme whose constraints are a CCS of degree at most `d`. -/
theorem execBootChecks_scheme_iff [DecidableEq R] (S : Scheme R κ m mRP n k)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} (hf : S.f = ccs.toMvPoly) (hd : ccs.degree ≤ S.d)
    (st : AccState R κ m mRP t) (y : Fin k → R) :
    execBootChecks S.d (S.b : R) st.inst.toAccInst
        (execBootHonest S.A ccs S.d st.inst (S.xDigits st.inst.x) (S.wDigits st.w)) = true ↔
      S.checks st (.boot y) := by
  rw [execBootChecks_iff, bootChecks_execBootHonest_iff _ hd]
  show _ ↔ bootChecks S.d (S.b : R) st.inst.toAccInst (S.bootMsg st)
  rw [Scheme.bootMsg, hf]

/-- `Scheme.step` at a boot is `execBootStep`. -/
theorem execBootStep_eq (S : Scheme R κ m mRP n k) {ccs : CCS R n nM (Fin mRP ⊕ Fin m)}
    (hf : S.f = ccs.toMvPoly) (hd : ccs.degree ≤ S.d) (st : AccState R κ m mRP t) (y : Fin k → R) :
    execBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits st y = S.step st (.boot y) := by
  rw [execBootStep, execBootVerifier_eq, hbootVerifier_execBootHonest _ hd, combAt_eq]
  show _ = (⟨hbootVerifier st.inst (S.xDigits st.inst.x) (S.bootMsg st) y,
    fig2Comb (fig2Point y) (S.wDigits st.w), S.bootBound⟩ : AccState R κ m mRP t)
  rw [Scheme.bootMsg, hf]
  rfl

end Scheme

section Rq

variable {q N : ℕ} [Fact (1 < q)] [NeZero N] {m n : ℕ}

/-- Over `RqC q N`, the signed digits `RqC.vecDigits b (k + 1)` are correct digit maps up to `γ`
when `γ + 1 ≤ b^{k+1}` (ERR-PGL-011): they recompose every vector, and a witness of norm at most
`γ` has digits of norm at most `b − 1`. -/
theorem digitsCorrect_vecDigits (S : Scheme (RqC q N) κ m mRP n k)
    (hw : S.wDigits = RqC.vecDigits S.b (k + 1)) (hx : S.xDigits = RqC.vecDigits S.b (k + 1))
    {γ : ℕ} (hb : γ + 1 ≤ S.b ^ (k + 1)) : S.DigitsCorrect (rqcNorm q N) γ := by
  refine ⟨fun w hw' => ?_, fun x => ?_⟩
  · rw [hw]
    exact ⟨RqC.sum_vecDigits _ _ (Nat.succ_pos k) w, fun j => RqC.vecNorm_vecDigits_le hw' hb j⟩
  · rw [hx]
    exact RqC.sum_vecDigits _ _ (Nat.succ_pos k) x

end Rq

end ProtogaLattice.Exec
