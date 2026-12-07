import ProtogaLattice.Implementation.Folding.SlackFold.Computation.Rows
import ProtogaLattice.Spec.Folding.SlackFold.Basic

/-!
# DR-001's fold at `k = 1`, executable

DR-001 (`paper/decisions/DR-001-homogenized-fold.md`) with one fresh instance per fold, v1's
scope (`paper/decisions/DR-002-v1-scope.md`). The spec is `Spec.Folding.SlackFold.Basic`: `hfoldVerifier`,
`hfoldHonest` and `hfoldChecks`, over constraints given as `MvPolynomial`s. Here the constraints
are a row system `ev : RowEval` that computes `f` homogenized (`RowEval.Denotes ev d f`), such as a
`CCS` (`CCS.denotes`), and every function is computable.

Messages. The prover sends `F_1, …, F_t` after `δ` and `g_1, …, g_{d−1}` after `α`, the
coefficients of `G(c) = ∑_{a=1}^{d−1} g_a c^a` (`gPoly`). The constant term and the `c^d`
coefficient of `G` are zero by the checks, so the format leaves them out, and every message
passes `hfoldChecks` (`hfoldChecks_gPoly`).

* `execVerifier` outputs `t* = t_0 + c t_1`, `x* = x_0 + c x_1`, `u* = u_0 + c`,
  `β*_ℓ = β_ℓ + α δ^{2^ℓ}` and `e* = e + ∑_{i=1}^t F_i α^i + ∑_a g_a c^a`. It equals
  `hfoldVerifier` on `gPoly g` and `c` (`execVerifier_eq`).
* `execHonest` computes `F(X) = ∑_i pow_i(β + X δ⃗) f_i^h(ω̂_0)` and
  `G(c) = Φ*_h(ω̂_0 + c ω̂_1) − F(α)` as coefficient lists (`execF`, `execG`), from the rows'
  `evalH` and `lineH`. Every coefficient of `execG` is the spec's (`coeff_hfoldHonest_G`); `F`
  agrees pointwise (`execHonest_F`), the message `g` gives the spec's `G` whenever the fresh
  witness satisfies the constraints (`execHonest_G`), and the output witness is `w_0 + c w_1`
  (`execHonest_out`).
* `exec_complete` transfers `hfold_complete` at `k = 1` to the executable pair.
* `execAccepts` decides the opening and the homogenized equation of `HAccRel`
  (`execAccepts_iff`); the norm clause is not executable over an abstract `NormModel`.

The spec's honest `G` has `c^d` coefficient `Φ*(ω_1) = ∑_i pow_i(β*) f_i(ω_1)`, which v1's format
cannot carry. When the fresh witness violates a constraint and `n ≤ 2^t`, that coefficient is
nonzero at some `δ, α` of every large enough sampling set (`eq_zero_of_pow_seed`), and there
`gPoly g` differs from the spec's `G`; `coeff_hfoldHonest_G` holds regardless.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {R : Type*} [CommRing R] {κ m mRP n s t : ℕ}

/-- `G(c) = ∑_{a=1}^{d−1} g_a c^a`, the polynomial of v1's round-3 message `g_1, …, g_{d−1}`. -/
noncomputable def gPoly (d : ℕ) (g : Fin (d - 1) → R) : MvPolynomial (Fin 1) R :=
  ∑ a : Fin (d - 1), C (g a) * X 0 ^ ((a : ℕ) + 1)

theorem coeff_gPoly (d : ℕ) (g : Fin (d - 1) → R) (k : ℕ) :
    (gPoly d g).coeff (Finsupp.single 0 k) =
      ∑ a : Fin (d - 1), if (a : ℕ) + 1 = k then g a else 0 := by
  simp only [gPoly, coeff_sum, C_mul_X_pow_eq_monomial, coeff_monomial,
    (Finsupp.single_injective (0 : Fin 1)).eq_iff]

theorem eval_gPoly (d : ℕ) (g : Fin (d - 1) → R) (c : R) :
    MvPolynomial.eval (fun _ => c) (gPoly d g) = ∑ a : Fin (d - 1), g a * c ^ ((a : ℕ) + 1) := by
  simp [gPoly]

/-- Every message passes DR-001's checks: `deg G ≤ d`, no constant term, no `c^d`. -/
theorem hfoldChecks_gPoly (d : ℕ) (g : Fin (d - 1) → R) : hfoldChecks d (gPoly d g) := by
  refine ⟨totalDegree_finsetSum_le fun a _ =>
      (isHomogeneous_C_mul_X_pow (g a) 0 _).totalDegree_le.trans (by omega), ?_, fun j => ?_⟩
  · rw [← Finsupp.single_zero (0 : Fin 1), coeff_gPoly]
    exact sum_eq_zero fun a _ => ite_eq_right (by omega)
  · rw [Subsingleton.elim j 0, coeff_gPoly]
    exact sum_eq_zero fun a _ => ite_eq_right (by have := a.isLt; omega)

/-- DR-001's verifier at `k = 1` on v1's messages `F_1, …, F_t` and `g_1, …, g_{d−1}`. -/
def execVerifier (d : ℕ) (inp : HFoldInput R κ mRP t 1) (δ α : R) (F : Fin t → R)
    (g : Fin (d - 1) → R) (c : R) : HAccInst R κ mRP t where
  cm := inp.acc.cm + c • (inp.fresh 0).cm
  x := inp.acc.x + c • (inp.fresh 0).x
  β l := inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)
  e := inp.acc.e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1) +
    ∑ a : Fin (d - 1), g a * c ^ ((a : ℕ) + 1)
  u := inp.acc.u + c

/-- The executable verifier is the spec's on `G = gPoly g` and the challenge `c`. -/
theorem execVerifier_eq (d : ℕ) (inp : HFoldInput R κ mRP t 1) (δ α : R) (F : Fin t → R)
    (g : Fin (d - 1) → R) (c : R) :
    execVerifier d inp δ α F g c = hfoldVerifier inp δ α F (gPoly d g) (fun _ => c) := by
  simp only [execVerifier, hfoldVerifier, Fin.sum_univ_one, eval_gPoly]

/-- The executable part of `HAccRel`: the opening `A w = t` and the homogenized equation
`∑_i pow_i(β) f_i^h(u, x, w) = e`. The norm clause is not checked. -/
def execAccepts [DecidableEq R] (ev : RowEval R n (Fin mRP ⊕ Fin m))
    (A : Matrix (Fin κ) (Fin m) R) (inst : HAccInst R κ mRP t) (w : Fin m → R) : Bool :=
  decide (A *ᵥ w = inst.cm ∧
    ∑ i : Fin n, pow inst.β i * ev.evalH inst.u (Sum.elim inst.x w) i = inst.e)

theorem execAccepts_iff [DecidableEq R] {ev : RowEval R n (Fin mRP ⊕ Fin m)} {d : ℕ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (h : ev.Denotes d f)
    (A : Matrix (Fin κ) (Fin m) R) (inst : HAccInst R κ mRP t) (w : Fin m → R) :
    execAccepts ev A inst w = true ↔ A *ᵥ w = inst.cm ∧ HAccEq f d inst w := by
  simp only [execAccepts, decide_eq_true_eq, HAccEq, h.evalH_eq]

/-- A prover for DR-001 at `k = 1` in v1's format: `F_1, …, F_t` after `δ`, `g_1, …, g_{d−1}`
after `α`, and the output witness after `c`. `Fv` and `gv` are the same messages as vectors, for
compiled code: a prover that computes a message's entries together overrides them, so that a
caller reading every entry computes the message once. By default they tabulate `F` and `g`. -/
structure ExecProver (R : Type*) (m t d : ℕ) where
  F : R → Fin t → R
  g : R → R → Fin (d - 1) → R
  out : R → R → R → RelWit R m
  Fv : R → Vector R t := fun δ => Vector.ofFn (F δ)
  Fv_eq : ∀ δ, (Fv δ).get = F δ := by intro δ; funext i; simp [Vector.get] <;> rfl
  gv : R → R → Vector R (d - 1) := fun δ α => Vector.ofFn (g δ α)
  gv_eq : ∀ δ α, (gv δ α).get = g δ α := by intro δ α; funext a; simp [Vector.get] <;> rfl

/-- `pow_i(β + X δ⃗)` as a coefficient list, with `δ⃗_ℓ = δ^{2^ℓ}`. -/
def powSeed (β : Fin t → R) (δ : R) (i : ℕ) : UPoly R :=
  UPoly.prod (List.ofFn fun l : Fin t => if i.testBit l then ⟨[β l, δ ^ 2 ^ (l : ℕ)]⟩ else 1)

/-- `F(X) = ∑_i pow_i(β + X δ⃗) f_i^h(u_0, x_0, w_0)` as a coefficient list. -/
def execF (ev : RowEval R n (Fin mRP ⊕ Fin m)) (inp : HFoldInput R κ mRP t 1)
    (ws : Fin 2 → Fin m → R) (δ : R) : UPoly R :=
  UPoly.sum (List.ofFn fun i : Fin n =>
    ev.evalH inp.acc.u (Sum.elim inp.acc.x (ws 0)) i • powSeed inp.acc.β δ i)

/-- `G(c) = Φ*_h(ω̂_0 + c ω̂_1) − F(α)` as a coefficient list, with `ω̂_0 = (u_0, x_0, w_0)`,
`ω̂_1 = (1, x_1, w_1)` and `Φ*_h = ∑_i pow_i(β*) f_i^h`. -/
def execG (ev : RowEval R n (Fin mRP ⊕ Fin m)) (inp : HFoldInput R κ mRP t 1)
    (ws : Fin 2 → Fin m → R) (δ α : R) : UPoly R :=
  UPoly.sum (List.ofFn fun i : Fin n => pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i •
      ev.lineH inp.acc.u 1 (Sum.elim inp.acc.x (ws 0)) (Sum.elim (inp.fresh 0).x (ws 1)) i) +
    UPoly.C (-(execF ev inp ws δ).eval α)

/-- DR-001's honest prover at `k = 1`, from the rows, the input and the witnesses `w_0, w_1`. -/
def execHonest (ev : RowEval R n (Fin mRP ⊕ Fin m)) (d : ℕ) (inp : HFoldInput R κ mRP t 1)
    (ws : Fin 2 → Fin m → R) : ExecProver R m t d where
  F δ i := (execF ev inp ws δ).coeff ((i : ℕ) + 1)
  g δ α a := (execG ev inp ws δ α).coeff ((a : ℕ) + 1)
  out _ _ c := ⟨ws 0 + c • ws 1, 1⟩
  Fv δ := let p := execF ev inp ws δ; Vector.ofFn fun i => p.coeff ((i : ℕ) + 1)
  Fv_eq δ := by funext i; simp [Vector.get]; rfl
  gv δ α := let p := execG ev inp ws δ α; Vector.ofFn fun a => p.coeff ((a : ℕ) + 1)
  gv_eq δ α := by funext a; simp [Vector.get]; rfl

theorem toPoly_powSeed (β : Fin t → R) (δ : R) (i : ℕ) :
    (powSeed β δ i).toPoly = pow (foldSeed β δ) i := by
  rw [powSeed, UPoly.toPoly_prod, List.map_ofFn, List.prod_ofFn, pow]
  refine prod_congr rfl fun l _ => ?_
  simp only [Function.comp_apply]
  split_ifs
  · simp [foldSeed]
  · exact UPoly.toPoly_one

theorem toPoly_execF {ev : RowEval R n (Fin mRP ⊕ Fin m)} {d : ℕ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (h : ev.Denotes d f)
    (inp : HFoldInput R κ mRP t 1) (ws : Fin 2 → Fin m → R) (δ : R) :
    (execF ev inp ws δ).toPoly = foldF inp.acc.β (fun i => homogenize d (f i))
      (Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))) δ := by
  rw [execF, UPoly.toPoly_sum, List.map_ofFn, List.sum_ofFn, foldF]
  refine sum_congr rfl fun i _ => ?_
  rw [Function.comp_apply, UPoly.toPoly_smul, toPoly_powSeed, h.evalH_eq, mul_comm]

/-- The executable `F_1, …, F_t` are the spec's. -/
theorem execHonest_F {ev : RowEval R n (Fin mRP ⊕ Fin m)} {d : ℕ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (h : ev.Denotes d f)
    (inp : HFoldInput R κ mRP t 1) (ws : Fin 2 → Fin m → R) (δ : R) :
    (execHonest ev d inp ws).F δ = (hfoldHonest d f inp ws).F δ := by
  funext i
  simp only [execHonest, hfoldHonest]
  rw [← UPoly.coeff_toPoly, toPoly_execF h]

/-- `execG` is the spec's `G`, read as a polynomial in `c` by `c_0 ↦ X`. -/
theorem toPoly_execG {ev : RowEval R n (Fin mRP ⊕ Fin m)} {d : ℕ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (h : ev.Denotes d f)
    (inp : HFoldInput R κ mRP t 1) (ws : Fin 2 → Fin m → R) (δ α : R) :
    (execG ev inp ws δ α).toPoly =
      aeval (Pi.single 0 Polynomial.X) ((hfoldHonest d f inp ws).G δ α) := by
  set a := Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))
  set b : Fin 1 → Option (Fin mRP ⊕ Fin m) → R :=
    fun j => Option.elim' 1 (Sum.elim (inp.fresh j).x (ws j.succ))
  set fh := fun i => homogenize d (f i)
  have hG : (hfoldHonest d f inp ws).G δ α =
      affSubst a b (bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) fh) -
        C ((foldF inp.acc.β fh a δ).eval α) := rfl
  have hline : (fun o => aeval (Pi.single (0 : Fin 1) Polynomial.X)
      (C (a o) + ∑ j, X j * C (b j o))) =
      fun o => Polynomial.C (a o) + Polynomial.X * Polynomial.C (b 0 o) := by
    funext o
    simp
  rw [hG, map_sub, aeval_C, Polynomial.algebraMap_eq, affSubst, comp_aeval_apply, hline, bootPhi,
    map_sum, execG, UPoly.toPoly_add, UPoly.toPoly_sum, List.map_ofFn, List.sum_ofFn,
    UPoly.toPoly_C, map_neg, ← UPoly.eval_toPoly, toPoly_execF h, ← sub_eq_add_neg]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [Function.comp_apply, UPoly.toPoly_smul, h.lineH_eq, map_mul, aeval_C,
    Polynomial.algebraMap_eq]
  rfl

/-- Every coefficient of the executable `G` is the spec's: `G_{c^k} = (execG)_k`. -/
theorem coeff_hfoldHonest_G {ev : RowEval R n (Fin mRP ⊕ Fin m)} {d : ℕ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (h : ev.Denotes d f)
    (inp : HFoldInput R κ mRP t 1) (ws : Fin 2 → Fin m → R) (δ α : R) (k : ℕ) :
    ((hfoldHonest d f inp ws).G δ α).coeff (Finsupp.single 0 k) =
      (execG ev inp ws δ α).coeff k := by
  rw [← coeff_aeval_single_X, ← toPoly_execG h, UPoly.coeff_toPoly]

/-- The honest `G` passes the checks whenever the fresh witnesses satisfy `f`. The norms and the
accumulator equation are not needed. -/
theorem hfoldChecks_hfoldHonest {k d : ℕ} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : HFoldInput R κ mRP t k}
    {ws : Fin (k + 1) → Fin m → R}
    (hfresh : ∀ j i, MvPolynomial.eval (Sum.elim (inp.fresh j).x (ws j.succ)) (f i) = 0)
    (δ α : R) : hfoldChecks d ((hfoldHonest d f inp ws).G δ α) := by
  set fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i => homogenize d (f i)
  set a := Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))
  set b : Fin k → Option (Fin mRP ⊕ Fin m) → R :=
    fun j => Option.elim' 1 (Sum.elim (inp.fresh j).x (ws j.succ))
  set Φ := bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) fh
  set Fp := foldF inp.acc.β fh a δ
  have hG : (hfoldHonest d f inp ws).G δ α = affSubst a b Φ - C (Fp.eval α) := rfl
  have hΦ : Φ.IsHomogeneous d := isHomogeneous_bootPhi_homogenize _ d f
  have hc0 : ((hfoldHonest d f inp ws).G δ α).coeff 0 = 0 := by
    rw [hG, coeff_sub, coeff_zero_affSubst, coeff_zero_C, eval_foldF, eval_bootPhi, sub_self]
  refine ⟨?_, hc0, fun j => ?_⟩
  · rw [hG]
    exact (totalDegree_sub _ _).trans (max_le ((totalDegree_affSubst_le a b Φ).trans
      hΦ.totalDegree_le) (by simp))
  · rcases Nat.eq_zero_or_pos d with rfl | hd
    · rw [Finsupp.single_zero]
      exact hc0
    · rw [hG, coeff_sub, coeff_single_affSubst hΦ, coeff_C,
        ite_eq_right (Finsupp.single_ne_zero.mpr hd.ne').symm, sub_zero,
        eval_bootPhi_homogenize_one _ hdeg]
      exact sum_eq_zero fun i _ => by rw [hfresh j i, mul_zero]

/-- With a fresh witness that satisfies every row, the message `g` is the spec's `G`. -/
theorem execHonest_G {ev : RowEval R n (Fin mRP ⊕ Fin m)} {d : ℕ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (h : ev.Denotes d f)
    {inp : HFoldInput R κ mRP t 1} {ws : Fin 2 → Fin m → R}
    (hfresh : ∀ i, MvPolynomial.eval (Sum.elim (inp.fresh 0).x (ws 1)) (f i) = 0) (δ α : R) :
    gPoly d ((execHonest ev d inp ws).g δ α) = (hfoldHonest d f inp ws).G δ α := by
  obtain ⟨hGdeg, hG0, hGd⟩ := hfoldChecks_hfoldHonest h.degree_le (inp := inp) (ws := ws)
    (fun j i => by rw [Subsingleton.elim j 0]; exact hfresh i) δ α
  set E := execG ev inp ws δ α
  have hE : ∀ k, ((hfoldHonest d f inp ws).G δ α).coeff (Finsupp.single 0 k) =
      E.coeff k := coeff_hfoldHonest_G h inp ws δ α
  ext v
  obtain ⟨k, rfl⟩ : ∃ k, v = Finsupp.single 0 k :=
    ⟨v 0, Finsupp.ext fun j => by rw [Subsingleton.elim j 0, Finsupp.single_eq_same]⟩
  rw [coeff_gPoly, hE]
  show ∑ a : Fin (d - 1), (if (a : ℕ) + 1 = k then E.coeff ((a : ℕ) + 1) else 0) = E.coeff k
  by_cases hk : 0 < k ∧ k < d
  · rw [sum_eq_single ⟨k - 1, by omega⟩ (fun a _ ha => ite_eq_right fun h => ha (Fin.ext (by
      simp only; omega))) (fun h => absurd (mem_univ _) h), ite_eq_left (by simp only; omega)]
    congr 1
    simp only
    omega
  · rw [sum_eq_zero fun a _ => ite_eq_right (by have := a.isLt; omega)]
    rcases Nat.lt_or_ge d k with h | h
    · have hk0 : k ≠ 0 := by omega
      rw [← hE]
      refine (coeff_eq_zero_of_totalDegree_lt ?_).symm
      rw [Finsupp.support_single _ hk0, sum_singleton, Finsupp.single_eq_same]
      exact hGdeg.trans_lt h
    · obtain rfl | rfl : k = 0 ∨ k = d := by omega
      · rw [← hE, Finsupp.single_zero, hG0]
      · rw [← hE, hGd 0]

theorem execHonest_out (ev : RowEval R n (Fin mRP ⊕ Fin m)) (d : ℕ)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (inp : HFoldInput R κ mRP t 1)
    (ws : Fin 2 → Fin m → R) (δ α c : R) :
    (execHonest ev d inp ws).out δ α c = (hfoldHonest d f inp ws).out δ α fun _ => c := by
  simp [execHonest, hfoldHonest]

/-- Completeness of the executable pair, by `hfold_complete` at `k = 1`: from an accumulator in
the homogenized relation with bound `γ` and a fresh input in `Ξ^fold_{B,1}`, at every challenge
`c ∈ C` the executable verifier's output with the executable honest witness lies in the
homogenized relation with bound `γ + TB`. -/
theorem exec_complete {N : NormModel R} (Ch : ChallengeSet N) {d γ B : ℕ}
    {A : Matrix (Fin κ) (Fin m) R} {ev : RowEval R n (Fin mRP ⊕ Fin m)}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (h : ev.Denotes d f)
    {inp : HFoldInput R κ mRP t 1} {ws : Fin 2 → Fin m → R}
    (hacc : HAccRel N A f d γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : FoldRel N A f B 1 (inp.fresh 0) ⟨ws 1, 1⟩) (δ α c : R) (hc : c ∈ Ch.C) :
    HAccRel N A f d (γ + Ch.T * B) 1
      (execVerifier d inp δ α ((execHonest ev d inp ws).F δ) ((execHonest ev d inp ws).g δ α) c)
      ((execHonest ev d inp ws).out δ α c) := by
  have hz : ∀ i, MvPolynomial.eval (Sum.elim (inp.fresh 0).x (ws 1)) (f i) = 0 := fun i =>
    hfresh.2.2.2 i
  have hfr : ∀ j : Fin 1, FoldRel N A f B 1 (inp.fresh j) ⟨ws j.succ, 1⟩ := fun j => by
    rw [Subsingleton.elim j 0]
    exact hfresh
  rw [execVerifier_eq, execHonest_F h, execHonest_G h hz, execHonest_out ev d f]
  simpa using (hfold_complete Ch h.degree_le hacc hfr δ α).2 (fun _ => c) fun _ => hc

end ProtogaLattice.Exec
