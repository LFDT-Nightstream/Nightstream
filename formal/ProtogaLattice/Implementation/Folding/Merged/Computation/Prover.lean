import ProtogaLattice.Implementation.Folding.Merged.Computation.Verifier

/-!
# DR-015's merged front end: the executable prover

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, section 2. The spec is
`Spec.Folding.Merged.FrontEnd`'s `mergedHonestL`: the honest sum-check prover of
`Q(X) = eq(X, α)(NC(w̃_1(X)) + γ F(X_hi)) + γ² Acc(X)` and the exact claims at `r'_hi`, for a linear
accumulator equation `L = (r, ω, c_0, u)` (`AccLin`), at `E = Fq2 q r`, `R_q = RqC q μ`, the
position layout `binEquiv ℓ₁` and a layout `idx` of `M ≥ 2μ` coefficient slots. DR-015's
accumulator is the case `L = toLin`, with the weights `ω_i = pow_i(β)`.

* `MergedProverC` sends the sum-check's messages as coefficient lists after `(α, β_lo, γ)`, the
  claims `Y'_1` and `Y'_0` after the sum-check's point, and the fold's `F_1, …, F_t` after `σ` and
  `δ`. `toSpec` reads its front end as the spec's `MergedProver`.
* The tables. Each term of `Q` is a product of multilinear extensions of tables on
  `{0,1}^{ℓ₀+ℓ₁}`: `eq(·, α)`; the fresh witness's coefficients (`cfTab`); the rows `M_l z` of the
  CCS on the decoded witness, which read the position variables only; `K_i`, the vector of the
  weight `ω_i`, which reads the coefficient variables only (`kVecP`, `kVecP_eq`; DR-015's `kVecC`
  at `pow_i(β)`); `e_a`, which reads the position variables only; and the coefficients of
  `L_l(u_0, w_0)` (`claimLC`). A table that reads one part of the cube denotes the renamed
  multilinear extension of that part (`tabPoly_castAdd`, `tabPoly_natAdd`).
* `mergedVPoly` is `Q` on those tables. `toMv_mergedVPolyL`: on the honest tables it denotes
  `mergedQL`, when the decoded witness holds the public values at its public columns
  (`toMv_mergedVPoly` for DR-015's `mergedQ`).
* `mergedTExpr` is `Q` over the tables stored as vectors and named by index (`mergedTabs`, with a
  part's table read on the whole cube by `liftHi` and `liftLo`), so that each table is folded once
  per round however often `Q` reads it. `toV_mergedTExpr`: it denotes `mergedVPoly`.
* `mergedHonestLC` is the honest prover: the sum-check prover of `mergedTExpr`, the claims
  `∑_j coord_a(eq(r'_hi, j)) L_l(u, w)_j` (`claimsOfVec`) of the private CCS, and `F = 0`, since
  every claim row of the honest input vanishes. The tables that no challenge enters are computed
  once, before any challenge. `toSpec_mergedHonestLC`: it is `mergedHonestL`. DR-015's
  `mergedHonestC` is it at `toLin` (`mergedHonestC_eq_lin`); `toSpec_mergedHonestC`: it is
  `mergedHonest`.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

/-! ## Tables that read one part of the cube -/

section Lift

variable {R : Type*} [CommRing R]

theorem sum_prod_cube {A : Type*} [CommRing A] {b : ℕ} (p : Fin b → A) :
    ∑ z : Fin b → Bool, ∏ k, (if z k then p k else 1 - p k) = 1 := by
  rw [← Fintype.prod_sum fun k (c : Bool) => if c then p k else 1 - p k]
  simp

/-- A table that reads the first `a` variables denotes the renamed multilinear extension. -/
theorem tabPoly_castAdd {a b : ℕ} (f : (Fin a → Bool) → R) :
    VPoly.tabPoly (fun x : Fin (a + b) → Bool => f fun j => x (Fin.castAdd b j)) =
      rename (Fin.castAdd b) (VPoly.tabPoly f) := by
  simp only [VPoly.tabPoly, map_sum, map_mul, rename_C, map_prod, apply_ite (rename _), rename_X,
    map_sub, map_one]
  rw [← (Fin.appendEquiv a b).sum_comp, Fintype.sum_prod_type]
  refine sum_congr rfl fun y _ => ?_
  simp only [show ∀ z, (Fin.appendEquiv a b) (y, z) = Fin.append y z from fun _ => rfl,
    Fin.append_left, Fin.prod_univ_add, Fin.append_right, ← mul_assoc]
  rw [← Finset.mul_sum, sum_prod_cube, mul_one]

/-- A table that reads the last `b` variables denotes the renamed multilinear extension. -/
theorem tabPoly_natAdd {a b : ℕ} (f : (Fin b → Bool) → R) :
    VPoly.tabPoly (fun x : Fin (a + b) → Bool => f fun j => x (Fin.natAdd a j)) =
      rename (Fin.natAdd a) (VPoly.tabPoly f) := by
  simp only [VPoly.tabPoly, map_sum, map_mul, rename_C, map_prod, apply_ite (rename _), rename_X,
    map_sub, map_one]
  rw [← (Fin.appendEquiv a b).sum_comp, Fintype.sum_prod_type_right]
  refine sum_congr rfl fun z _ => ?_
  simp only [show ∀ y, (Fin.appendEquiv a b) (y, z) = Fin.append y z from fun _ => rfl,
    Fin.append_left, Fin.prod_univ_add, Fin.append_right, mul_left_comm (C (f z))]
  rw [← Finset.sum_mul, sum_prod_cube, one_mul]

theorem mle_self {E : Type*} [Field E] {ℓ : ℕ} (v : (Fin ℓ → Bool) → E) :
    mle (K := E) v = VPoly.tabPoly v := by
  rw [← tabPoly_algebraMap]
  rfl

end Lift

variable {q r μ M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero μ] {ℓ₀ ℓ₁ s κ n t : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q μ

/-- The constant-term identity of `X^μ + 1` over `E` (`Protocols.negaCtTwist`). -/
local notation "ctwT" => negaCtTwist (Fq2 q r) μ

/-! ## The prover's type -/

/-- A sum-check prover with the tables it reads, as data. Compiled code eta-expands a prover, so
a table bound before it and read only inside it is recomputed at every message (`Foundations.Polynomials.Computation.Tabulate`);
held in `tables`, it is computed once, when the box is built. -/
structure SumcheckBox (R : Type) (ℓ : ℕ) where
  tables : Array (Array R)
  run : SumcheckProverC R ℓ

/-- An executable prover for the merged step: the sum-check's messages after `(α, β_lo, γ)`, the
fresh input's claims `Y'_1` and the accumulator's `Y'_0` after the sum-check's point, and the
fold's `F_1, …, F_t` after the path, `σ` and `δ`. -/
structure MergedProverC (q r μ ℓ₀ ℓ n t : ℕ) where
  sc : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → SumcheckBox (Fq2 q r) ℓ
  fresh : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) → Fin n → RqC q μ
  acc : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → (Fin ℓ → Fq2 q r) → Fin n → RqC q μ
  F : MergedPath (Fq2 q r) ℓ₀ ℓ → RqC q μ → RqC q μ → Fin t → RqC q μ

/-- The spec's front-end prover that `P` denotes. -/
noncomputable def MergedProverC.toSpec {ℓ : ℕ} (P : MergedProverC q r μ ℓ₀ ℓ n t) :
    MergedProver (NegaQ q μ) (Fq2 q r) ℓ₀ ℓ n where
  sc α βlo γ := (P.sc α βlo γ).run.toSpec
  fresh α βlo γ ρ i := RqC.toRq (P.fresh α βlo γ ρ i)
  acc α βlo γ ρ i := RqC.toRq (P.acc α βlo γ ρ i)

/-! ## The tables -/

/-- Value `b` with the slack `u`: `u` for the constant column, `w_b` otherwise. -/
def ringValUC (u : RqC q μ) (w : Fin (2 ^ ℓ₁) → RqC q μ) (b : Fin (2 ^ ℓ₁)) : RqC q μ :=
  if b.val = 0 then u else w b

omit [Fact (NonSquare q r)] in
theorem toRq_ringValUC (u : RqC q μ) (w : Fin (2 ^ ℓ₁) → RqC q μ) (b : Fin ℓ₁ → Bool) :
    RqC.toRq (ringValUC u w (binEquiv ℓ₁ b)) =
      ringValAt (binEquiv ℓ₁) (RqC.toRq u) (fun i => RqC.toRq (w i)) b := by
  by_cases hb : b = fun _ => false
  · rw [ringValUC, ite_eq_left ((binEquiv_eq_zero_iff ℓ₁ b).mpr hb), ringValAt, ite_eq_left hb]
  · rw [ringValUC, ite_eq_right (fun h => hb ((binEquiv_eq_zero_iff ℓ₁ b).mp h)), ringValAt,
      ite_eq_right hb]

/-- `L_l(u, w)` at every position, for the private CCS: `w` for `l = 0`, and `M^priv_{l−1} w′`
with `w′_0 = u` for `l ≥ 1`. -/
def claimLC (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (u : RqC q μ) (w : Fin (2 ^ ℓ₁) → RqC q μ)
    (l : Fin (s + 1)) : Fin (2 ^ ℓ₁) → RqC q μ :=
  Fin.cases w (fun l' => mulVecRing (privCCS cs) l' (ringValUC u w)) l

omit [Fact (NonSquare q r)] in
theorem toRq_claimLC (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (u : RqC q μ)
    (w : Fin (2 ^ ℓ₁) → RqC q μ) (l : Fin (s + 1)) (j : Fin ℓ₁ → Bool) :
    RqC.toRq (claimLC cs u w l (binEquiv ℓ₁ j)) =
      claimLVal (binEquiv ℓ₁) (cs.toSpec.priv cs.pubSet) l (RqC.toRq u)
        (fun i => RqC.toRq (w i)) j := by
  refine Fin.cases rfl (fun l' => ?_) l
  show RqC.toRq (mulVecRing (privCCS cs) l' (ringValUC u w) (binEquiv ℓ₁ j)) = _
  rw [claimLVal_succ, ← toSpec_privCCS, mulVecRing, toRq_foldr_cells]
  refine sum_congr rfl fun b _ => ?_
  rw [toRq_ringValUC]
  rfl

/-- A claim from the stored values `v_j = L_l(u, w)_j` at the point `rh` is
`∑_j coord_a(eq(rh, j)) v_j`. -/
theorem toRq_claimsOfVec (v : Fin (2 ^ ℓ₁) → RqC q μ) (rh : Fin ℓ₁ → Fq2 q r) (a : Fin 2) :
    RqC.toRq (claimsOfVec (Vector.ofFn v) rh a) =
      ∑ j, algebraMap (ZMod q) (NegaQ q μ) (Fq2.basis.repr (eqVal (cube j) rh) a) *
        RqC.toRq (v (binEquiv ℓ₁ j)) := by
  rw [claimsOfVec, map_sumCube RqC.toRq RqC.toRq_add]
  exact sum_congr rfl fun j _ => by rw [RqC.toRq_scale, Fq2.basis_repr, Vector.getElem_ofFn]

/-- The element `X^k` of `R_q`. -/
def monoC (k : Fin μ) : RqC q μ :=
  RqC.ofFn fun t => if t = k then 1 else 0

omit [Fact (NonSquare q r)] in
theorem toRq_monoC (k : Fin μ) :
    RqC.toRq (monoC (q := q) k) = (negaCoeffRep q μ).basisElt k := by
  rw [monoC, toRq_ofFn, CoeffRep.basisElt]
  congr 1
  funext t
  rw [Pi.single_apply]
  split_ifs
  · exact toZ_one
  · exact toZ_zero

/-- The weight `p`'s vector in the layout `idx`, `K_i` for `p = ω_i`: at `x`, coefficient `idx(x)`
of the map `p' ↦ ct(ê(β_lo) · p · p')`, its value on `X^{idx(x)}`, and `0` on the padded slots. -/
def kVecP (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (p : RqC q μ) (βlo : Fin ℓ₀ → Fq2 q r)
    (x : Fin ℓ₀ → Bool) : Fq2 q r :=
  if h : (idx x : ℕ) < μ then ctAtC idx βlo (p * monoC ⟨idx x, h⟩) else 0

/-- `K_i` in the layout `idx`: `kVecP` at `p = pow_i(β)`. -/
def kVecC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ) (βlo : Fin ℓ₀ → Fq2 q r)
    (i : ℕ) (x : Fin ℓ₀ → Bool) : Fq2 q r :=
  kVecP idx (pow β i) βlo x

/-- The weight `c`'s vector `kVecP c` is `kVecL`. -/
theorem kVecP_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c : RqC q μ) (βlo : Fin ℓ₀ → Fq2 q r)
    (x : Fin ℓ₀ → Bool) :
    kVecP idx c βlo x = kVecL crT ctwT idx (RqC.toRq c) βlo x := by
  rw [kVecP, kVecL, kCoeffL]
  split_ifs with h
  · rw [ctAtC_eq, RqC.toRq_mul, toRq_monoC]
  · rfl

theorem kVecC_eq (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (β : Fin t → RqC q μ)
    (βlo : Fin ℓ₀ → Fq2 q r) (i : ℕ) (x : Fin ℓ₀ → Bool) :
    kVecC idx β βlo i x = kVec crT ctwT idx (fun l => RqC.toRq (β l)) βlo i x := by
  rw [kVecC, kVecP_eq, toRq_pow]
  rfl

/-- `e_a(j) = coord_a(eq(r_c, j))` from the table `eq(·, r_c)`. -/
def eCoordC (eqT : Vector (Fq2 q r) (2 ^ ℓ₁)) (a : Fin 2) (j : Fin ℓ₁ → Bool) : Fq2 q r :=
  Fq2.ofBase ((cubeGet eqT j).coord a)

theorem tabPoly_eCoordC (rc : Fin ℓ₁ → Fq2 q r) (a : Fin 2) :
    VPoly.tabPoly (eCoordC (eqVec rc) a) = mle (eCoord bF rc a) := by
  rw [← tabPoly_algebraMap]
  congr 1
  funext j
  rw [eCoordC, cubeGet_eqVec, eCoord, Fq2.basis_repr, ofBase_eq_algebraMap, eqVal_cube]

/-! ## The sum-check polynomial -/

/-- DR-015's `Q(X) = eq(X, α)(NC(w̃_1(X)) + γ F(X_hi)) + γ² Acc(X)` on tables: `cf` the fresh
witness's coefficients, `ccsT l` the rows `M_l z` over the positions, `kT i` the vector `K_i` over
the coefficient slots, `eT a` the vector `e_a` over the positions, and `LT l` the coefficients of
`L_l(u_0, w_0)`. -/
def mergedVPoly (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (cf : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (ccsT : Fin s → (Fin ℓ₁ → Bool) → Fq2 q r)
    (kT : Fin ((s + 1) * 2) → (Fin ℓ₀ → Bool) → Fq2 q r) (eT : Fin 2 → (Fin ℓ₁ → Bool) → Fq2 q r)
    (LT : Fin (s + 1) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (γ : Fq2 q r) : VPoly (Fq2 q r) (ℓ₀ + ℓ₁) :=
  .add (.add (ncVPoly b α 1 fun _ : Fin 1 => cf)
      (.mul (.const γ) (.mul (.tab (eqTab α)) (VPoly.sumList (cs.terms.map fun T =>
        .mul (.const (Fq2.ofBase T.1)) (VPoly.prodList (T.2.map fun l =>
          .tab fun x => ccsT l fun j => x (Fin.natAdd ℓ₀ j))))))))
    (.mul (.const (γ ^ 2)) (VPoly.sumList (List.ofFn fun i : Fin ((s + 1) * 2) =>
      .mul (.mul (.tab fun x => kT i fun j => x (Fin.castAdd ℓ₁ j))
          (.tab fun x => eT (finProdFinEquiv.symm i).2 fun j => x (Fin.natAdd ℓ₀ j)))
        (.tab (LT (finProdFinEquiv.symm i).1)))))

/-- With `z_0 = 1`, the CCS of the public values `x` has the polynomial of `z` with `z_P = x`. -/
theorem poly_inst_eq_pubSubst {K E : Type*} [Field K] [Field E] [Algebra K E] {ℓn ℓz s' : ℕ}
    (C : FieldCCS K ℓn ℓz s') (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → K)
    {z : (Fin ℓz → Bool) → K} (hz : z (fun _ => false) = 1) :
    (C.inst P x).poly (E := E) z = C.poly (pubSubst P x z) := by
  have h : ∀ l, (C.inst P x).mulVec l z = C.mulVec l (pubSubst P x z) := fun l =>
    funext (C.mulVec_inst P x hz l)
  simp only [FieldCCS.poly, FieldCCS.inst_terms, h]

/-- On the honest tables for the accumulator's linear equation `L`, `mergedVPoly` denotes
`mergedQL`, when the decoded witness holds the public values `x` at its public columns. -/
theorem toMv_mergedVPolyL {b : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) (hx : cs.pubOf (decodeC w1) = x)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    VPoly.toMv (mergedVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
      (fun l => mulVecTab cs l (decodeC w1)) (fun i => kVecP idx (L.ω i) βlo)
      (eCoordC (eqVec L.r)) (fun l => cfTab idx (binEquiv ℓ₁) (claimLC cs L.u w0 l)) α γ) =
      mergedQL crT ctwT idx bF (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x) (toRqLin L)
        α βlo γ (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i)) := by
  have hdec : (fun y => toZ (decodeC w1 (binEquiv ℓ₁ y))) =
      Protocols.decodeCoeff crT (binEquiv ℓ₁) fun i => RqC.toRq (w1 i) :=
    funext (toZ_decodeC w1)
  have hz := decodeCoeff_zero crT (binEquiv ℓ₁) fun i => RqC.toRq (w1 i)
  have hpoly : (cs.toSpec.inst cs.pubSet (cs.pubVals x)).poly (E := Fq2 q r)
      (Protocols.decodeCoeff crT (binEquiv ℓ₁) fun i => RqC.toRq (w1 i)) =
      cs.toSpec.poly (fun y => toZ (decodeC w1 (binEquiv ℓ₁ y))) := by
    rw [poly_inst_eq_pubSubst _ _ _ hz, ← hdec, cs.pubSubst_pubVals hx]
  have hnc : VPoly.toMv (ncVPoly b α 1 fun _ : Fin 1 => cfTab (r := r) idx (binEquiv ℓ₁) w1) =
      ncQ b α 1 fun _ : Fin 1 => freshCf crT idx (binEquiv ℓ₁) fun i => RqC.toRq (w1 i) := by
    rw [cfTab_eq]
    exact toMv_ncVPoly b α 1 _
  have hterms : cs.toSpec.terms = cs.terms.map fun T => (toZ T.1, T.2) := rfl
  have hccs : VPoly.toMv (VPoly.sumList (cs.terms.map fun T =>
      VPoly.mul (.const (Fq2.ofBase T.1)) (VPoly.prodList (T.2.map fun l =>
        .tab fun y => mulVecTab (r := r) cs l (decodeC w1) fun j => y (Fin.natAdd ℓ₀ j))))) =
      rename (Fin.natAdd ℓ₀) (cs.toSpec.poly (E := Fq2 q r)
        (fun y => toZ (decodeC w1 (binEquiv ℓ₁ y)))) := by
    rw [VPoly.toMv_sumList, FieldCCS.poly, hterms, map_list_sum, List.map_map, List.map_map,
      List.map_map]
    refine congrArg List.sum (List.map_congr_left fun T _ => ?_)
    simp only [Function.comp_apply, VPoly.toMv_mul, VPoly.toMv_const, VPoly.toMv_prodList,
      List.map_map, map_mul, rename_C, map_list_prod, ofBase_eq_algebraMap]
    refine congrArg _ (congrArg List.prod (List.map_congr_left fun l _ => ?_))
    rw [Function.comp_apply, Function.comp_apply, VPoly.toMv_tab, tabPoly_natAdd,
      ← VPoly.toMv_tab, toMv_mulVecTab]
  have hacc : VPoly.toMv (VPoly.sumList (List.ofFn fun i : Fin ((s + 1) * 2) =>
      VPoly.mul (.mul (.tab fun y => kVecP idx (L.ω i) βlo fun j => y (Fin.castAdd ℓ₁ j))
          (.tab fun y => eCoordC (eqVec L.r) (finProdFinEquiv.symm i).2
            fun j => y (Fin.natAdd ℓ₀ j)))
        (.tab (cfTab (r := r) idx (binEquiv ℓ₁)
          (claimLC cs L.u w0 (finProdFinEquiv.symm i).1))))) =
      accPolyL crT ctwT idx bF (binEquiv ℓ₁) (cs.toSpec.priv cs.pubSet) (toRqLin L).r
        (toRqLin L).ω βlo (toRqLin L).u fun i => RqC.toRq (w0 i) := by
    rw [VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn, accPolyL]
    refine sum_congr rfl fun i _ => ?_
    have hk : kVecP idx (L.ω i) βlo = kVecL crT ctwT idx ((toRqLin L).ω i) βlo :=
      funext (kVecP_eq idx (L.ω i) βlo)
    have hL : cfTab (r := r) idx (binEquiv ℓ₁) (claimLC cs L.u w0 (finProdFinEquiv.symm i).1) =
        fun y => algebraMap (ZMod q) (Fq2 q r) (cfVec idx (fun j => (negaCoeffRep q μ).rep
          (claimLVal (binEquiv ℓ₁) (cs.toSpec.priv cs.pubSet) (finProdFinEquiv.symm i).1
            (toRqLin L).u (fun i => RqC.toRq (w0 i)) j)) y) := by
      rw [cfTab_eq]
      simp only [toRq_claimLC]
      rfl
    simp only [Function.comp_apply, VPoly.toMv_mul, VPoly.toMv_tab]
    rw [tabPoly_castAdd, tabPoly_natAdd, hk, hL, tabPoly_algebraMap, mle_self, tabPoly_eCoordC]
    rfl
  simp only [mergedVPoly, VPoly.toMv_add, VPoly.toMv_mul, VPoly.toMv_const, VPoly.toMv_tab,
    tabPoly_eqTab, hnc, hccs, hacc, mergedQL, hpoly]

/-- On the honest tables, `mergedVPoly` denotes `mergedQ`, when the decoded witness holds the
public values `x` at its public columns. -/
theorem toMv_mergedVPoly {b : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) (hx : cs.pubOf (decodeC w1) = x)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    VPoly.toMv (mergedVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
      (fun l => mulVecTab cs l (decodeC w1)) (fun i => kVecC idx inst.β βlo i)
      (eCoordC (eqVec inst.r)) (fun l => cfTab idx (binEquiv ℓ₁) (claimLC cs inst.u w0 l)) α γ) =
      mergedQ crT ctwT idx bF (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x) (toRqAcc inst)
        α βlo γ (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i)) := by
  rw [mergedQ_eq_lin, ← toRqLin_toLin]
  exact toMv_mergedVPolyL idx cs x inst.toLin w0 w1 hx α βlo γ

/-! ## The polynomial on stored tables -/

section Tables

variable {E : Type*}

/-- A table on `{0,1}^{ℓ₁}` read on `{0,1}^{ℓ₀+ℓ₁}` through the position variables. -/
def liftHi {ℓ₀ ℓ₁ : ℕ} (v : Vector E (2 ^ ℓ₁)) : Vector E (2 ^ (ℓ₀ + ℓ₁)) :=
  Vector.ofFn fun j => cubeGet v fun s => (binEquiv (ℓ₀ + ℓ₁)).symm j (Fin.natAdd ℓ₀ s)

/-- A table on `{0,1}^{ℓ₀}` read on `{0,1}^{ℓ₀+ℓ₁}` through the coefficient variables. -/
def liftLo {ℓ₀ ℓ₁ : ℕ} (v : Vector E (2 ^ ℓ₀)) : Vector E (2 ^ (ℓ₀ + ℓ₁)) :=
  Vector.ofFn fun j => cubeGet v fun s => (binEquiv (ℓ₀ + ℓ₁)).symm j (Fin.castAdd ℓ₁ s)

theorem cubeGet_liftHi {ℓ₀ ℓ₁ : ℕ} (v : Vector E (2 ^ ℓ₁)) :
    cubeGet (liftHi (ℓ₀ := ℓ₀) v) = fun x => cubeGet v fun s => x (Fin.natAdd ℓ₀ s) := by
  rw [liftHi]
  exact cubeGet_ofFn fun x => cubeGet v fun s => x (Fin.natAdd ℓ₀ s)

theorem cubeGet_liftLo {ℓ₀ ℓ₁ : ℕ} (v : Vector E (2 ^ ℓ₀)) :
    cubeGet (liftLo (ℓ₁ := ℓ₁) v) = fun x => cubeGet v fun s => x (Fin.castAdd ℓ₁ s) := by
  rw [liftLo]
  exact cubeGet_ofFn fun x => cubeGet v fun s => x (Fin.castAdd ℓ₁ s)

/-- The stored tables of the merged sum-check, by index: `eq(·, α)`, the fresh witness's
coefficients, the `s` rows `M_l z`, the `n` vectors `K_i`, the `2` vectors `e_a` and the `s + 1`
coefficient tables of `L_l`. -/
def mergedTabs {N s n : ℕ} (eqT cf : Vector E N) (ccsT : Fin s → Vector E N)
    (kT : Fin n → Vector E N) (eT : Fin 2 → Vector E N) (LT : Fin (s + 1) → Vector E N) :
    Vector (Vector E N) (1 + 1 + s + n + 2 + (s + 1)) :=
  Vector.ofFn (Fin.append (Fin.append (Fin.append (Fin.append (Fin.append
    (fun _ : Fin 1 => eqT) fun _ : Fin 1 => cf) ccsT) kT) eT) LT)

variable {s n : ℕ}

/-- The index of `eq(·, α)`. -/
def iEq : Fin (1 + 1 + s + n + 2 + (s + 1)) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd 1 (0 : Fin 1)))))

/-- The index of the fresh witness's coefficients. -/
def iCf : Fin (1 + 1 + s + n + 2 + (s + 1)) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.natAdd 1 (0 : Fin 1)))))

/-- The index of `M_l z`. -/
def iCcs (l : Fin s) : Fin (1 + 1 + s + n + 2 + (s + 1)) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.natAdd (1 + 1) l)))

/-- The index of `K_i`. -/
def iK (i : Fin n) : Fin (1 + 1 + s + n + 2 + (s + 1)) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.natAdd (1 + 1 + s) i))

/-- The index of `e_a`. -/
def iE (a : Fin 2) : Fin (1 + 1 + s + n + 2 + (s + 1)) :=
  Fin.castAdd _ (Fin.natAdd (1 + 1 + s + n) a)

/-- The index of `L_l`'s coefficients. -/
def iL (l : Fin (s + 1)) : Fin (1 + 1 + s + n + 2 + (s + 1)) :=
  Fin.natAdd (1 + 1 + s + n + 2) l

variable {N : ℕ} (eqT cf : Vector E N) (ccsT : Fin s → Vector E N) (kT : Fin n → Vector E N)
  (eT : Fin 2 → Vector E N) (LT : Fin (s + 1) → Vector E N)

theorem getElem_mergedTabs_eq : (mergedTabs eqT cf ccsT kT eT LT)[iEq] = eqT := by
  simp only [mergedTabs, iEq, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left]

theorem getElem_mergedTabs_cf : (mergedTabs eqT cf ccsT kT eT LT)[iCf] = cf := by
  simp only [mergedTabs, iCf, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_mergedTabs_ccs (l : Fin s) :
    (mergedTabs eqT cf ccsT kT eT LT)[iCcs l] = ccsT l := by
  simp only [mergedTabs, iCcs, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_mergedTabs_k (i : Fin n) : (mergedTabs eqT cf ccsT kT eT LT)[iK i] = kT i := by
  simp only [mergedTabs, iK, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_mergedTabs_e (a : Fin 2) : (mergedTabs eqT cf ccsT kT eT LT)[iE a] = eT a := by
  simp only [mergedTabs, iE, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_mergedTabs_L (l : Fin (s + 1)) :
    (mergedTabs eqT cf ccsT kT eT LT)[iL l] = LT l := by
  simp only [mergedTabs, iL, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_right]

end Tables

/-- `mergedVPoly` over the stored tables `mergedTabs`, by index: each table is stored and folded
once, however often `Q` reads it. -/
def mergedTExpr (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (γ : Fq2 q r) :
    TExpr (Fq2 q r) (1 + 1 + s + (s + 1) * 2 + 2 + (s + 1)) :=
  .add (.add (.mul (.tab iEq) (TExpr.sumList (List.ofFn fun i : Fin 1 =>
      .mul (.const ((1 : Fq2 q r) ^ (i : ℕ))) (TExpr.prodList ((rangeList b).map fun a : ℤ =>
        .add (.tab iCf) (.const (-(a : Fq2 q r))))))))
      (.mul (.const γ) (.mul (.tab iEq) (TExpr.sumList (cs.terms.map fun T =>
        .mul (.const (Fq2.ofBase T.1)) (TExpr.prodList (T.2.map fun l => .tab (iCcs l))))))))
    (.mul (.const (γ ^ 2)) (TExpr.sumList (List.ofFn fun i : Fin ((s + 1) * 2) =>
      .mul (.mul (.tab (iK i)) (.tab (iE (finProdFinEquiv.symm i).2)))
        (.tab (iL (finProdFinEquiv.symm i).1)))))

/-- `mergedTExpr` on the stored tables denotes `mergedVPoly` on the tables they hold. -/
theorem toV_mergedTExpr (b : ℕ) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (γ : Fq2 q r) (cf : Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁))) (ccsT : Fin s → Vector (Fq2 q r) (2 ^ ℓ₁))
    (kT : Fin ((s + 1) * 2) → Vector (Fq2 q r) (2 ^ ℓ₀)) (eT : Fin 2 → Vector (Fq2 q r) (2 ^ ℓ₁))
    (LT : Fin (s + 1) → Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁))) :
    TExpr.toV (mergedTabs (eqVec α) cf (fun l => liftHi (ℓ₀ := ℓ₀) (ccsT l))
        (fun i => liftLo (ℓ₁ := ℓ₁) (kT i)) (fun a => liftHi (ℓ₀ := ℓ₀) (eT a)) LT)
        (mergedTExpr b cs γ) =
      mergedVPoly b cs (cubeGet cf) (fun l => cubeGet (ccsT l)) (fun i => cubeGet (kT i))
        (fun a => cubeGet (eT a)) (fun l => cubeGet (LT l)) α γ := by
  simp only [mergedTExpr, mergedVPoly, ncVPoly, TExpr.toV, TExpr.toV_sumList, TExpr.toV_prodList,
    List.map_ofFn, List.map_map, Function.comp_def, getElem_mergedTabs_eq, getElem_mergedTabs_cf,
    getElem_mergedTabs_ccs, getElem_mergedTabs_k, getElem_mergedTabs_e, getElem_mergedTabs_L,
    cubeGet_eqVec_eqTab, cubeGet_liftHi, cubeGet_liftLo]

/-! ## The honest prover -/

/-- DR-015's honest prover on the accumulator witness `w_0` and the fresh witness `w_1`: the
sum-check prover of `mergedTExpr` on the honest tables, the exact claims of the private CCS at
`r'_hi`, and `F = 0`. The tables that no challenge enters, and the values `L_l(u, w)`, are computed
once, before any challenge. -/
def mergedHonestC (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) : MergedProverC q r μ ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * 2) t :=
  let cf := cfTabVec (r := r) idx (binEquiv ℓ₁) w1
  let z := Vector.ofFn (decodeC w1)
  let CV := Vector.ofFn fun l => mulVecVec (r := r) cs l fun b => z[b]
  let L0 := Vector.ofFn fun l => Vector.ofFn (claimLC cs inst.u w0 l)
  let L1 := Vector.ofFn fun l => Vector.ofFn (claimLC cs 1 w1 l)
  let LV := Vector.ofFn fun l => cfTabVec (r := r) idx (binEquiv ℓ₁) fun b => L0[l][b]
  let EV := Vector.ofFn fun a : Fin 2 =>
    Vector.ofFn fun j => eCoordC (eqVec inst.r) a ((binEquiv ℓ₁).symm j)
  { sc := fun α βlo γ =>
      let KV := Vector.ofFn fun i : Fin ((s + 1) * 2) =>
        let p := pow inst.β i
        Vector.ofFn fun k => kVecP idx p βlo ((binEquiv ℓ₀).symm k)
      let T := mergedTabs (eqVec α) cf (fun l => liftHi (ℓ₀ := ℓ₀) CV[l])
        (fun i => liftLo (ℓ₁ := ℓ₁) KV[i]) (fun a => liftHi (ℓ₀ := ℓ₀) EV[a]) fun l => LV[l]
      ⟨T.toArray.map Vector.toArray, TExpr.prover T (mergedTExpr b cs γ)⟩
    fresh := fun _ _ _ ρ i => claimsOfVec L1[(finProdFinEquiv.symm i).1]
      (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2
    acc := fun _ _ _ ρ i => claimsOfVec L0[(finProdFinEquiv.symm i).1]
      (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2
    F := fun _ _ _ _ => 0 }

/-- The honest prover for the accumulator's linear equation `L`, on the accumulator witness `w_0`
and the fresh witness `w_1`: the sum-check prover of `mergedTExpr` on the honest tables, with `K_i`
the vector of the weight `ω_i`, the exact claims of the private CCS at `r'_hi`, and `F = 0`. The
tables that no challenge enters, and the values `L_l(u, w)`, are computed once, before any
challenge. -/
def mergedHonestLC (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) : MergedProverC q r μ ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * 2) t :=
  let cf := cfTabVec (r := r) idx (binEquiv ℓ₁) w1
  let z := Vector.ofFn (decodeC w1)
  let CV := Vector.ofFn fun l => mulVecVec (r := r) cs l fun b => z[b]
  let L0 := Vector.ofFn fun l => Vector.ofFn (claimLC cs L.u w0 l)
  let L1 := Vector.ofFn fun l => Vector.ofFn (claimLC cs 1 w1 l)
  let LV := Vector.ofFn fun l => cfTabVec (r := r) idx (binEquiv ℓ₁) fun b => L0[l][b]
  let EV := Vector.ofFn fun a : Fin 2 =>
    Vector.ofFn fun j => eCoordC (eqVec L.r) a ((binEquiv ℓ₁).symm j)
  { sc := fun α βlo γ =>
      let KV := Vector.ofFn fun i : Fin ((s + 1) * 2) =>
        let p := L.ω i
        Vector.ofFn fun k => kVecP idx p βlo ((binEquiv ℓ₀).symm k)
      let T := mergedTabs (eqVec α) cf (fun l => liftHi (ℓ₀ := ℓ₀) CV[l])
        (fun i => liftLo (ℓ₁ := ℓ₁) KV[i]) (fun a => liftHi (ℓ₀ := ℓ₀) EV[a]) fun l => LV[l]
      ⟨T.toArray.map Vector.toArray, TExpr.prover T (mergedTExpr b cs γ)⟩
    fresh := fun _ _ _ ρ i => claimsOfVec L1[(finProdFinEquiv.symm i).1]
      (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2
    acc := fun _ _ _ ρ i => claimsOfVec L0[(finProdFinEquiv.symm i).1]
      (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2
    F := fun _ _ _ _ => 0 }

/-- DR-015's honest prover is `mergedHonestLC` at `toLin`. -/
theorem mergedHonestC_eq_lin (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) :
    mergedHonestC b idx cs inst w0 w1 = mergedHonestLC b idx cs inst.toLin w0 w1 :=
  rfl

/-- The executable honest prover for `L` is the spec's `mergedHonestL` at the public values `x`,
when the decoded witness holds `x` at its public columns. -/
theorem toSpec_mergedHonestLC (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) (hx : cs.pubOf (decodeC w1) = x) :
    (mergedHonestLC (t := t) b idx cs L w0 w1).toSpec =
      mergedHonestL crT ctwT idx bF (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x)
        (toRqLin L) (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i)) := by
  have hsc : ∀ α βlo γ, ((mergedHonestLC (t := t) b idx cs L w0 w1).sc α βlo γ).run.toSpec =
      (mergedHonestL crT ctwT idx bF (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x)
        (toRqLin L) (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i))).sc α βlo γ :=
    fun α βlo γ => by
      have hT : (fun l => cubeGet (Vector.ofFn fun l => mulVecVec (r := r) cs l fun b =>
          (Vector.ofFn (decodeC w1))[b])[l]) = fun l => mulVecTab cs l (decodeC w1) := by
        funext l
        simp only [Fin.getElem_fin, Vector.getElem_ofFn, cubeGet_mulVecVec]
      have hK : (fun i : Fin ((s + 1) * 2) => cubeGet (Vector.ofFn fun i : Fin ((s + 1) * 2) =>
          Vector.ofFn fun k => kVecP idx (L.ω i) βlo ((binEquiv ℓ₀).symm k))[i]) =
          fun i : Fin ((s + 1) * 2) => kVecP idx (L.ω i) βlo := by
        funext i
        simp only [Fin.getElem_fin, Vector.getElem_ofFn, cubeGet_ofFn]
      have he : (fun a => cubeGet (Vector.ofFn fun a : Fin 2 => Vector.ofFn fun j =>
          eCoordC (eqVec L.r) a ((binEquiv ℓ₁).symm j))[a]) = eCoordC (eqVec L.r) := by
        funext a
        simp only [Fin.getElem_fin, Vector.getElem_ofFn, cubeGet_ofFn]
      have hL : (fun l => cubeGet (Vector.ofFn fun l => cfTabVec (r := r) idx (binEquiv ℓ₁)
          fun b => (Vector.ofFn fun l => Vector.ofFn (claimLC cs L.u w0 l))[l][b])[l]) =
          fun l => cfTab idx (binEquiv ℓ₁) (claimLC cs L.u w0 l) := by
        funext l
        simp only [Fin.getElem_fin, Vector.getElem_ofFn, cfTabVec, cubeGet_ofFn]
      show SumcheckProverC.toSpec (TExpr.prover (mergedTabs (eqVec α)
        (cfTabVec idx (binEquiv ℓ₁) w1) _ _ _ _) (mergedTExpr b cs γ)) = _
      rw [TExpr.toSpec_prover, toV_mergedTExpr, hT, hK, he, hL, cfTabVec, cubeGet_ofFn,
        toSpec_prover, toMv_mergedVPolyL idx cs x L w0 w1 hx]
      rfl
  have hfr : ∀ α βlo γ ρ i,
      RqC.toRq ((mergedHonestLC (t := t) b idx cs L w0 w1).fresh α βlo γ ρ i) =
        (mergedHonestL crT ctwT idx bF (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x)
          (toRqLin L) (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i))).fresh α βlo γ ρ i :=
    fun _ _ _ ρ i => by
      show RqC.toRq (claimsOfVec (Vector.ofFn fun l => Vector.ofFn (claimLC cs 1 w1 l))[
        (finProdFinEquiv.symm i).1] _ _) = _
      rw [Fin.getElem_fin, Vector.getElem_ofFn, toRq_claimsOfVec]
      simp only [toRq_claimLC, RqC.toRq_one]
      rfl
  have hac : ∀ α βlo γ ρ i,
      RqC.toRq ((mergedHonestLC (t := t) b idx cs L w0 w1).acc α βlo γ ρ i) =
        (mergedHonestL crT ctwT idx bF (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x)
          (toRqLin L) (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i))).acc α βlo γ ρ i :=
    fun _ _ _ ρ i => by
      show RqC.toRq (claimsOfVec (Vector.ofFn fun l => Vector.ofFn (claimLC cs L.u w0 l))[
        (finProdFinEquiv.symm i).1] _ _) = _
      rw [Fin.getElem_fin, Vector.getElem_ofFn, toRq_claimsOfVec]
      simp only [toRq_claimLC]
      rfl
  simp only [MergedProverC.toSpec, hsc, hfr, hac]

/-- The executable honest prover is the spec's `mergedHonest` at the public values `x`, when the
decoded witness holds `x` at its public columns. -/
theorem toSpec_mergedHonestC (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (x : Fin (cs.w + cs.w) → Fin q)
    (inst : PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) (hx : cs.pubOf (decodeC w1) = x) :
    (mergedHonestC b idx cs inst w0 w1).toSpec =
      mergedHonest crT ctwT idx bF (binEquiv ℓ₁) b cs.toSpec cs.pubSet (cs.pubVals x)
        (toRqAcc inst) (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i)) := by
  rw [mergedHonestC_eq_lin, toSpec_mergedHonestLC b idx cs x inst.toLin w0 w1 hx, toRqLin_toLin]
  rfl

end ProtogaLattice.Exec
