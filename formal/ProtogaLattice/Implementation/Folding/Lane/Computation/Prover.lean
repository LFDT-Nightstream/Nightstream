import ProtogaLattice.Implementation.Folding.Lane.Computation.RadixLayout
import ProtogaLattice.Implementation.Folding.Lane.Computation.Verifier
import ProtogaLattice.Implementation.Folding.Stack.Computation.Prover

/-!
# DR-030: the honest prover on the lane cube, executable

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, section 3. The spec is
`Spec.Folding.Lane.FrontEnd`'s `laneHonest`: the honest sum-check prover of
`Q(X) = eq(X, α)(NC(w̃_1(X)) + γ F(X)) + γ² Acc(X)`, the true readings at `r'`, and the true
claims stacked, at `E = Fq2 q r`, `R_q = RqC q N`, the elements `binEquiv ℓ₁`, a layout
`LaneLayoutC`, and a coefficient layout `idx` of `M ≥ N` slots.

* `laneValC` are the claims of an opening at `ρ`: the witness claim at `ρ_hi` and each matrix
  claim over the lane cube's rows (`toRq_laneValC`).
* `laneVPoly` is `Q` on tables: `cf` the fresh witness's coefficients, `ccsT l` the rows `M_l z`
  on the lane cube at the decoding with its public columns set to `x` (`pubZC`), `kT`, `eTh` and
  `cf0` for the witness claim's accumulator term, and `eT`, `VT` for the matrix claims'. On the
  honest tables it denotes `laneQ` (`toMv_laneVPoly`).
* `laneTExpr` is `Q` over the tables stored as vectors and named by index (`laneTabs`), so that
  each is folded once a round. It denotes `laneVPoly` (`toV_laneTExpr`).
* `laneHonestC` is the honest prover, and it is the spec's `laneHonest` (`toSpec_laneHonestC`).
-/

namespace ProtogaLattice.Exec

variable (radix : ℕ)

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q N

/-- The constant-term identity of `X^N + 1` over `E` (`Protocols.negaCtTwist`). -/
local notation "ctwT" => negaCtTwist (Fq2 q r) N

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

/-! ## The claims -/

/-- A claim from stored values and the stored `eq` table `ev`: `∑_j coord_a(ev_j) v_j` over the
tables' indices, with no point of the cube built (`claimsOfTab_eq`). -/
def claimsOfTab {n : ℕ} (v : Vector (RqC q N) (2 ^ n)) (ev : Vector (Fq2 q r) (2 ^ n))
    (a : Fin 2) : RqC q N :=
  ∑ j : Fin (2 ^ n), RqC.scale ((ev[j.val]).coord a) v[j.val]

theorem claimsOfTab_eq {n : ℕ} (v : Vector (RqC q N) (2 ^ n)) (u : Fin n → Fq2 q r) (a : Fin 2) :
    claimsOfTab v (eqVec u) a = claimsOfVec v u a := by
  rw [claimsOfVec, sumCube_eq, claimsOfTab, ← Equiv.sum_comp (binEquiv n)]
  refine Finset.sum_congr rfl fun x _ => ?_
  have h := congrFun (cubeGet_eqVec_eqTab u) x
  simp only [cubeGet, eqTab] at h
  rw [h]

def laneValCBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (i : Fin ((s + 1) * 2)) : RqC q N :=
  Fin.cases (motive := fun _ => RqC q N)
    (claimsOfVec (Vector.ofFn w) (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2)
    (fun l => withTab (L.colDigCBase radix u w) fun col =>
      claimsOfTab (Vector.ofFn (mulVecRing (privCCS cs) l col)) (eqVec ρ)
        (finProdFinEquiv.symm i).2)
    (finProdFinEquiv.symm i).1

/-- Claim coordinate `i = 2l + a` of the opening `w` with the slack `u` at `ρ`, for the private
CCS: the witness claim `∑_j coord_a(eq(ρ_hi, j)) w_j`, and matrix claim `l + 1`
`∑_y coord_a(eq(ρ, y)) ρ_l(u, w, y)` over the lane cube, with the rows of matrix `l` only, each its
cells applied to the columns' values from their digits (`colDigC`, `rowValC_eq_mulVecRing`). A
coordinate is computed on its own: compiled code calls a function-valued definition once a
coordinate. -/
def laneValC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (i : Fin ((s + 1) * 2)) : RqC q N :=
  Fin.cases (motive := fun _ => RqC q N)
    (claimsOfVec (Vector.ofFn w) (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2)
    (fun l => withTab (L.colDigC u w) fun col =>
      claimsOfTab (Vector.ofFn (mulVecRing (privCCS cs) l col)) (eqVec ρ)
        (finProdFinEquiv.symm i).2)
    (finProdFinEquiv.symm i).1

theorem laneValCBase_three :
    laneValCBase (q := q) (r := r) (N := N) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz)
      (s := s) 3 = laneValC := rfl

theorem toRq_laneValCBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (i : Fin ((s + 1) * 2)) :
    RqC.toRq (laneValCBase radix L cs ρ u w i) =
      laneVal bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) (cs.toSpec.priv cs.pubSet) ρ i
        (RqC.toRq u) (fun k => RqC.toRq (w k)) := by
  unfold laneValCBase laneVal
  simp only [withTab, LaneLayoutC.colDigC_eqBase, claimsOfTab_eq]
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero]
    rw [toRq_claimsOfVec]
    rfl
  · simp only [Fin.cases_succ]
    rw [toRq_claimsOfVec]
    refine sum_congr rfl fun y _ => ?_
    rw [← L.rowValC_eq_mulVecRingBase, L.toRq_rowValCBase, toSpec_privCCS]
    rfl

theorem toRq_laneValC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (i : Fin ((s + 1) * 2)) :
    RqC.toRq (laneValC L cs ρ u w i) =
      laneVal bF rtT (binEquiv ℓ₁) (L.span.toLayout q) (cs.toSpec.priv cs.pubSet) ρ i
        (RqC.toRq u) (fun k => RqC.toRq (w k)) :=
  toRq_laneValCBase 3 L cs ρ u w i

/-! ## The sum-check polynomial -/

def pubZCBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) (c : Fin (2 ^ ℓz)) : Fin q :=
  if cs.isPub c then cs.pubAt x c else L.decodeLaneCBase radix w c

/-- The decoding with its public columns set to `x`: the assignment whose rows `F` reads. -/
def pubZC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) (c : Fin (2 ^ ℓz)) : Fin q :=
  if cs.isPub c then cs.pubAt x c else L.decodeLaneC w c

omit [NeZero N] [Fact (NonSquare q r)] in
theorem pubZCBase_three :
    pubZCBase (q := q) (N := N) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) 3 = pubZC := rfl

omit [Fact (NonSquare q r)] in
theorem toZ_pubZCBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    (fun b => toZ (pubZCBase radix L cs x w (binEquiv ℓz b))) =
      pubSubst cs.pubSet (cs.pubVals x) (decodeLane crT (L.span.toLayoutBase radix q)
        fun k => RqC.toRq (w k)) := by
  funext b
  unfold pubZCBase pubSubst
  by_cases h : cs.isPub (binEquiv ℓz b) = true
  · rw [ite_eq_left h, ite_eq_left (by rw [FqCCS.pubSet, mem_filter]; exact ⟨mem_univ _, h⟩)]
    rfl
  · rw [ite_eq_right h, ite_eq_right (by rw [FqCCS.pubSet, mem_filter]; exact fun h' => h h'.2),
      L.toZ_decodeLaneCBase]

omit [Fact (NonSquare q r)] in
theorem toZ_pubZC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    (fun b => toZ (pubZC L cs x w (binEquiv ℓz b))) =
      pubSubst cs.pubSet (cs.pubVals x) (decodeLane crT (L.span.toLayout q)
        fun k => RqC.toRq (w k)) :=
  toZ_pubZCBase 3 L cs x w

/-- DR-030's `Q` on tables: `cf` the fresh witness's coefficients, `ccsT l` the rows `M_l z` on the
lane cube, `kT a`, `eTh a` and `cf0` the witness claim's accumulator term, and `eT a` and `VT i`
the matrix claims'. -/
def laneVPoly (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (cf : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (ccsT : Fin s → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (kT : Fin 2 → (Fin ℓ₀ → Bool) → Fq2 q r) (eTh : Fin 2 → (Fin ℓ₁ → Bool) → Fq2 q r)
    (cf0 : (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (eT : Fin 2 → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r)
    (VT : Fin (s * 2) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (γ : Fq2 q r) : VPoly (Fq2 q r) (ℓ₀ + ℓ₁) :=
  .add (.add (ncVPoly b α 1 fun _ : Fin 1 => cf)
      (.mul (.const γ) (.mul (.tab (eqTab α)) (VPoly.sumList (cs.terms.map fun T =>
        .mul (.const (Fq2.ofBase T.1)) (VPoly.prodList (T.2.map fun l => .tab (ccsT l))))))))
    (.mul (.const (γ ^ 2)) (.add
      (VPoly.sumList (List.ofFn fun a : Fin 2 =>
        .mul (.mul (.tab fun x => kT a fun j => x (Fin.castAdd ℓ₁ j))
          (.tab fun x => eTh a fun j => x (Fin.natAdd ℓ₀ j))) (.tab cf0)))
      (VPoly.sumList (List.ofFn fun i : Fin (s * 2) =>
        .mul (.tab (eT (finProdFinEquiv.symm i).2)) (.tab (VT i))))))

/-- The multipliers of the accumulator's matrix claims, `kCoeffLC(ω_{l+1,a})` for `i = 2l + a`. -/
def laneVK (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (i : Fin (s * 2)) (t : Fin N) : Fq2 q r :=
  kCoeffLC idx (Lin.ω (finProdFinEquiv ((finProdFinEquiv.symm i).1.succ,
    (finProdFinEquiv.symm i).2))) βlo t

/-- The accumulator's table `V_{l,a}` of the matrix claims, `ct(ê(β_lo) · ω_{l+1,a} · ρ_l(u, w, y))`
for `i = 2l + a`, from the rows `ρ_l(u, w, ·)` and the multipliers `Kt = laneVK`:
`∑_t Kt_{i,t} cf(ρ_l(y))_t` (`ctAtC_mul_eq_sum`). -/
def laneVTab (Kt : Fin (s * 2) → Fin N → Fq2 q r) (rows : Fin s → Fin (2 ^ (ℓ₀ + ℓ₁)) → RqC q N)
    (i : Fin (s * 2)) (y : Fin (ℓ₀ + ℓ₁) → Bool) : Fq2 q r :=
  ∑ t : Fin N, Kt i t * Fq2.ofBase ((rows (finProdFinEquiv.symm i).1 (binEquiv _ y)).coeff t)

theorem toMv_laneVPolyBase {b : ℕ} (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r)
    (γ : Fq2 q r) :
    VPoly.toMv (laneVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
      (fun l => mulVecTab cs l (pubZCBase radix L cs x w1))
      (fun a => kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo)
      (eCoordC (eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k))) (cfTab idx (binEquiv ℓ₁) w0)
      (eCoordC (eqVec Lin.r))
      (laneVTab (laneVK idx Lin βlo) fun l => L.rowValCBase radix (privCCS cs) l Lin.u w0) α γ) =
      laneQ crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) b cs.toSpec cs.pubSet
        (cs.pubVals x) (toRqLin Lin) α βlo γ (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i)) := by
  have hz := decodeLane_zero crT (L.span.toLayoutBase radix q) fun k => RqC.toRq (w1 k)
  have hpoly : (cs.toSpec.inst cs.pubSet (cs.pubVals x)).poly (E := Fq2 q r)
      (decodeLane crT (L.span.toLayoutBase radix q) fun k => RqC.toRq (w1 k)) =
      cs.toSpec.poly (fun b => toZ (pubZCBase radix L cs x w1 (binEquiv ℓz b))) := by
    rw [poly_inst_eq_pubSubst _ _ _ hz, toZ_pubZCBase]
  have hnc : VPoly.toMv (ncVPoly b α 1 fun _ : Fin 1 => cfTab (r := r) idx (binEquiv ℓ₁) w1) =
      ncQ b α 1 fun _ : Fin 1 => freshCf crT idx (binEquiv ℓ₁) fun i => RqC.toRq (w1 i) := by
    rw [cfTab_eq]
    exact toMv_ncVPoly b α 1 _
  have hterms : cs.toSpec.terms = cs.terms.map fun T => (toZ T.1, T.2) := rfl
  have hccs : VPoly.toMv (VPoly.sumList (cs.terms.map fun T =>
      VPoly.mul (.const (Fq2.ofBase T.1)) (VPoly.prodList (T.2.map fun l =>
        .tab (mulVecTab (r := r) cs l (pubZCBase radix L cs x w1)))))) =
      cs.toSpec.poly (E := Fq2 q r) (fun b => toZ (pubZCBase radix L cs x w1 (binEquiv ℓz b))) := by
    rw [VPoly.toMv_sumList, FieldCCS.poly, hterms, List.map_map, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun T _ => ?_)
    simp only [Function.comp_apply, VPoly.toMv_mul, VPoly.toMv_const, VPoly.toMv_prodList,
      List.map_map, ofBase_eq_algebraMap]
    refine congrArg _ (congrArg List.prod (List.map_congr_left fun l _ => ?_))
    rw [Function.comp_apply, toMv_mulVecTab]
  have hacc0 : VPoly.toMv (VPoly.sumList (List.ofFn fun a : Fin 2 =>
      VPoly.mul (.mul (.tab fun y => kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo
          fun j => y (Fin.castAdd ℓ₁ j))
        (.tab fun y => eCoordC (eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k)) a
          fun j => y (Fin.natAdd ℓ₀ j))) (.tab (cfTab (r := r) idx (binEquiv ℓ₁) w0)))) =
      ∑ a : Fin 2, rename (Fin.castAdd ℓ₁) (mle (K := Fq2 q r)
          (kVecL crT ctwT idx ((toRqLin Lin).ω (finProdFinEquiv (0, a))) βlo)) *
        rename (Fin.natAdd ℓ₀) (mle (eCoord bF (fun k => (toRqLin Lin).r (Fin.natAdd ℓ₀ k)) a)) *
        mle (cfVec idx fun j => (negaCoeffRep q N).rep (RqC.toRq (w0 (binEquiv ℓ₁ j)))) := by
    rw [VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn]
    refine sum_congr rfl fun a _ => ?_
    have hk : kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo =
        kVecL crT ctwT idx ((toRqLin Lin).ω (finProdFinEquiv (0, a))) βlo :=
      funext (kVecP_eq idx _ βlo)
    simp only [Function.comp_apply, VPoly.toMv_mul, VPoly.toMv_tab]
    rw [tabPoly_castAdd, tabPoly_natAdd, hk, cfTab_eq, tabPoly_algebraMap, mle_self,
      tabPoly_eCoordC]
    rfl
  have hacc1 : VPoly.toMv (VPoly.sumList (List.ofFn fun i : Fin (s * 2) =>
      VPoly.mul (.tab (eCoordC (eqVec Lin.r) (finProdFinEquiv.symm i).2))
        (.tab (laneVTab (laneVK idx Lin βlo) (fun l => L.rowValCBase radix (privCCS cs) l Lin.u w0) i)))) =
      ∑ l : Fin s, ∑ a : Fin 2, mle (eCoord bF (toRqLin Lin).r a) *
        mle (K := Fq2 q r) (laneAccV rtT (L.span.toLayoutBase radix q) ctwT idx
          (cs.toSpec.priv cs.pubSet) ((toRqLin Lin).ω (finProdFinEquiv (l.succ, a))) βlo l
          (toRqLin Lin).u fun i => RqC.toRq (w0 i)) := by
    rw [VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn, ← finProdFinEquiv.sum_comp,
      Fintype.sum_prod_type]
    refine sum_congr rfl fun l _ => sum_congr rfl fun a _ => ?_
    have hV : laneVTab (laneVK idx Lin βlo) (fun l => L.rowValCBase radix (privCCS cs) l Lin.u w0)
        (finProdFinEquiv (l, a)) =
        laneAccV rtT (L.span.toLayoutBase radix q) ctwT idx (cs.toSpec.priv cs.pubSet)
          ((toRqLin Lin).ω (finProdFinEquiv (l.succ, a))) βlo l (toRqLin Lin).u
          fun i => RqC.toRq (w0 i) := by
      funext y
      rw [laneVTab]
      simp only [laneVK]
      rw [← ctAtC_mul_eq_sum, Equiv.symm_apply_apply, ctAtC_eq, RqC.toRq_mul, L.toRq_rowValCBase,
        toSpec_privCCS]
      rfl
    simp only [Function.comp_apply, VPoly.toMv_mul, VPoly.toMv_tab, Equiv.symm_apply_apply]
    rw [tabPoly_eCoordC, hV, ← mle_self]
    rfl
  simp only [laneVPoly, VPoly.toMv_add, VPoly.toMv_mul, VPoly.toMv_const, VPoly.toMv_tab,
    tabPoly_eqTab, hnc, hccs, hacc0, hacc1, laneQ, laneAccPoly, hpoly]

/-- On the honest tables, `laneVPoly` denotes `laneQ` at the public values `x`. -/
theorem toMv_laneVPoly {b : ℕ} (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r)
    (γ : Fq2 q r) :
    VPoly.toMv (laneVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
      (fun l => mulVecTab cs l (pubZC L cs x w1))
      (fun a => kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo)
      (eCoordC (eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k))) (cfTab idx (binEquiv ℓ₁) w0)
      (eCoordC (eqVec Lin.r))
      (laneVTab (laneVK idx Lin βlo) fun l => L.rowValC (privCCS cs) l Lin.u w0) α γ) =
      laneQ crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayout q) b cs.toSpec cs.pubSet
        (cs.pubVals x) (toRqLin Lin) α βlo γ (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i)) :=
  toMv_laneVPolyBase 3 (b := b) L idx cs x Lin w0 w1 α βlo γ

/-! ## The polynomial on stored tables -/

section Tables

variable {E : Type*}

/-- The stored tables of the sum-check on the lane cube, by index: `eq(·, α)`, the fresh witness's
coefficients, the `s` rows `M_l z`, the witness claim's `2` vectors `K_{0,a}`, `2` tables
`e_a` at `r_hi` and the accumulator witness's coefficients, then the matrix claims' `2` tables
`e_a` at `r` and their `2s` tables `V_{l,a}`. -/
def laneTabs {n' s : ℕ} (eqT cf : Vector E n') (ccsT : Fin s → Vector E n') (kT eTh : Fin 2 → Vector E n')
    (cf0 : Vector E n') (eT : Fin 2 → Vector E n') (VT : Fin (s * 2) → Vector E n') :
    Vector (Vector E n') (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Vector.ofFn (Fin.append (Fin.append (Fin.append (Fin.append (Fin.append (Fin.append
    (Fin.append (fun _ : Fin 1 => eqT) fun _ : Fin 1 => cf) ccsT) kT) eTh)
    (fun _ : Fin 1 => cf0)) eT) VT)

variable {s : ℕ}

/-- The index of `eq(·, α)`. -/
def jEq : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _
    (Fin.castAdd 1 (0 : Fin 1)))))))

/-- The index of the fresh witness's coefficients. -/
def jCf : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _
    (Fin.natAdd 1 (0 : Fin 1)))))))

/-- The index of `M_l z`. -/
def jCcs (l : Fin s) : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _
    (Fin.natAdd (1 + 1) l)))))

/-- The index of `K_{0,a}`. -/
def jK (a : Fin 2) : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.natAdd (1 + 1 + s) a))))

/-- The index of `e_a` at `r_hi`. -/
def jEh (a : Fin 2) : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.castAdd _ (Fin.natAdd (1 + 1 + s + 2) a)))

/-- The index of the accumulator witness's coefficients. -/
def jCf0 : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.castAdd _ (Fin.castAdd _ (Fin.natAdd (1 + 1 + s + 2 + 2) (0 : Fin 1)))

/-- The index of `e_a` at `r`. -/
def jE (a : Fin 2) : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.castAdd _ (Fin.natAdd (1 + 1 + s + 2 + 2 + 1) a)

/-- The index of `V_i`. -/
def jV (i : Fin (s * 2)) : Fin (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  Fin.natAdd (1 + 1 + s + 2 + 2 + 1 + 2) i

variable {n' : ℕ} (eqT cf : Vector E n') (ccsT : Fin s → Vector E n') (kT eTh : Fin 2 → Vector E n')
  (cf0 : Vector E n') (eT : Fin 2 → Vector E n') (VT : Fin (s * 2) → Vector E n')

theorem getElem_laneTabs_eq : (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jEq] = eqT := by
  simp only [laneTabs, jEq, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left]

theorem getElem_laneTabs_cf : (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jCf] = cf := by
  simp only [laneTabs, jCf, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_laneTabs_ccs (l : Fin s) :
    (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jCcs l] = ccsT l := by
  simp only [laneTabs, jCcs, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_laneTabs_k (a : Fin 2) : (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jK (s := s) a] = kT a := by
  simp only [laneTabs, jK, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_laneTabs_eh (a : Fin 2) :
    (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jEh (s := s) a] = eTh a := by
  simp only [laneTabs, jEh, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_laneTabs_cf0 : (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jCf0 (s := s)] = cf0 := by
  simp only [laneTabs, jCf0, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_laneTabs_e (a : Fin 2) :
    (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jE (s := s) a] = eT a := by
  simp only [laneTabs, jE, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_left,
    Fin.append_right]

theorem getElem_laneTabs_v (i : Fin (s * 2)) :
    (laneTabs eqT cf ccsT kT eTh cf0 eT VT)[jV i] = VT i := by
  simp only [laneTabs, jV, Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Fin.append_right]

end Tables

/-- `laneVPoly` over the stored tables `laneTabs`, by index. -/
def laneTExpr (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (γ : Fq2 q r) :
    TExpr (Fq2 q r) (1 + 1 + s + 2 + 2 + 1 + 2 + s * 2) :=
  .add (.add (.mul (.tab jEq) (TExpr.sumList (List.ofFn fun i : Fin 1 =>
      .mul (.const ((1 : Fq2 q r) ^ (i : ℕ))) (TExpr.prodList ((rangeList b).map fun a : ℤ =>
        .add (.tab jCf) (.const (-(a : Fq2 q r))))))))
      (.mul (.const γ) (.mul (.tab jEq) (TExpr.sumList (cs.terms.map fun T =>
        .mul (.const (Fq2.ofBase T.1)) (TExpr.prodList (T.2.map fun l => .tab (jCcs l))))))))
    (.mul (.const (γ ^ 2)) (.add
      (TExpr.sumList (List.ofFn fun a : Fin 2 =>
        .mul (.mul (.tab (jK a)) (.tab (jEh a))) (.tab jCf0)))
      (TExpr.sumList (List.ofFn fun i : Fin (s * 2) =>
        .mul (.tab (jE (finProdFinEquiv.symm i).2)) (.tab (jV i))))))

/-- `laneTExpr` on the stored tables denotes `laneVPoly` on the tables they hold. -/
theorem toV_laneTExpr (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (γ : Fq2 q r) (cf : Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁)))
    (ccsT : Fin s → Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁))) (kT : Fin 2 → Vector (Fq2 q r) (2 ^ ℓ₀))
    (eTh : Fin 2 → Vector (Fq2 q r) (2 ^ ℓ₁)) (cf0 : Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁)))
    (eT : Fin 2 → Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁)))
    (VT : Fin (s * 2) → Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁))) :
    TExpr.toV (laneTabs (eqVec α) cf ccsT (fun a => liftLo (ℓ₁ := ℓ₁) (kT a))
        (fun a => liftHi (ℓ₀ := ℓ₀) (eTh a)) cf0 eT VT) (laneTExpr b cs γ) =
      laneVPoly b cs (cubeGet cf) (fun l => cubeGet (ccsT l)) (fun a => cubeGet (kT a))
        (fun a => cubeGet (eTh a)) (cubeGet cf0) (fun a => cubeGet (eT a))
        (fun i => cubeGet (VT i)) α γ := by
  simp only [laneTExpr, laneVPoly, ncVPoly, TExpr.toV, TExpr.toV_sumList, TExpr.toV_prodList,
    List.map_ofFn, List.map_map, Function.comp_def, getElem_laneTabs_eq, getElem_laneTabs_cf,
    getElem_laneTabs_ccs, getElem_laneTabs_k, getElem_laneTabs_eh, getElem_laneTabs_cf0,
    getElem_laneTabs_e, getElem_laneTabs_v, cubeGet_eqVec_eqTab, cubeGet_liftHi, cubeGet_liftLo]

/-! ## The honest prover -/

def laneScCBase (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    SumcheckBox (Fq2 q r) (ℓ₀ + ℓ₁) :=
  withTab (L.colDigCBase radix Lin.u w0) fun col =>
  withTab₂ (fun l => mulVecRing (privCCS cs) l col) fun rows =>
  withTab₂ (laneVK idx Lin βlo) fun Kt =>
  let eR := eqVec Lin.r
  let eRh := eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k)
  let T := laneTabs (eqVec α) (cfTabVec (r := r) idx (binEquiv ℓ₁) w1)
    (fun l => Vector.ofFn fun j => mulVecTab (r := r) cs l (pubZCBase radix L cs x w1) ((binEquiv _).symm j))
    (fun a => liftLo (ℓ₁ := ℓ₁) (Vector.ofFn fun k =>
      kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo ((binEquiv ℓ₀).symm k)))
    (fun a => liftHi (ℓ₀ := ℓ₀) (Vector.ofFn fun j => eCoordC eRh a ((binEquiv ℓ₁).symm j)))
    (cfTabVec (r := r) idx (binEquiv ℓ₁) w0)
    (fun a => Vector.ofFn fun j => eCoordC eR a ((binEquiv (ℓ₀ + ℓ₁)).symm j))
    (fun i => Vector.ofFn fun j => laneVTab Kt rows i ((binEquiv _).symm j))
  ⟨T.toArray.map Vector.toArray, TExpr.prover T (laneTExpr b cs γ)⟩

/-- The honest sum-check prover of `laneTExpr` on the honest tables, for the accumulator's linear
equation `Lin`, the witnesses `w_0`, `w_1` and the public values `x`. -/
def laneScC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    SumcheckBox (Fq2 q r) (ℓ₀ + ℓ₁) :=
  withTab (L.colDigC Lin.u w0) fun col =>
  withTab₂ (fun l => mulVecRing (privCCS cs) l col) fun rows =>
  withTab₂ (laneVK idx Lin βlo) fun Kt =>
  let eR := eqVec Lin.r
  let eRh := eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k)
  let T := laneTabs (eqVec α) (cfTabVec (r := r) idx (binEquiv ℓ₁) w1)
    (fun l => Vector.ofFn fun j => mulVecTab (r := r) cs l (pubZC L cs x w1) ((binEquiv _).symm j))
    (fun a => liftLo (ℓ₁ := ℓ₁) (Vector.ofFn fun k =>
      kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo ((binEquiv ℓ₀).symm k)))
    (fun a => liftHi (ℓ₀ := ℓ₀) (Vector.ofFn fun j => eCoordC eRh a ((binEquiv ℓ₁).symm j)))
    (cfTabVec (r := r) idx (binEquiv ℓ₁) w0)
    (fun a => Vector.ofFn fun j => eCoordC eR a ((binEquiv (ℓ₀ + ℓ₁)).symm j))
    (fun i => Vector.ofFn fun j => laneVTab Kt rows i ((binEquiv _).symm j))
  ⟨T.toArray.map Vector.toArray, TExpr.prover T (laneTExpr b cs γ)⟩

theorem laneScCBase_three :
    laneScCBase (q := q) (r := r) (N := N) (M := M) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁)
      (ℓz := ℓz) (s := s) 3 = laneScC := rfl

theorem toSpec_laneScCBase (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    (laneScCBase radix b L idx cs x Lin w0 w1 α βlo γ).run.toSpec =
      honest (laneQ crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) b cs.toSpec cs.pubSet
        (cs.pubVals x) (toRqLin Lin) α βlo γ (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i))) := by
  have hrows : (fun l => mulVecRing (privCCS cs) l (L.colDigCBase radix Lin.u w0)) =
      fun l => L.rowValCBase radix (privCCS cs) l Lin.u w0 :=
    funext fun l => funext fun y => by
      rw [L.colDigC_eqBase, ← L.rowValC_eq_mulVecRingBase]
  rw [laneScCBase]
  simp only [withTab, withTab₂]
  rw [hrows, TExpr.toSpec_prover, toV_laneTExpr, toSpec_prover]
  simp only [cfTabVec, cubeGet_ofFn]
  rw [← toMv_laneVPolyBase radix L idx cs x Lin w0 w1 α βlo γ]

theorem toSpec_laneScC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    (laneScC b L idx cs x Lin w0 w1 α βlo γ).run.toSpec =
      honest (laneQ crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayout q) b cs.toSpec cs.pubSet
        (cs.pubVals x) (toRqLin Lin) α βlo γ (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i))) :=
  toSpec_laneScCBase 3 b L idx cs x Lin w0 w1 α βlo γ

/-- The readings' vectors of the honest prover at `ρ`, for the linear equation `Lin`. -/
def laneCfC (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) : Fin (s + 2) → Fin (s + 1) → Fin N → Fq2 q r :=
  laneCfOfC idx (fun j => ρ (Fin.castAdd ℓ₁ j)) (laneWt0C idx Lin βlo ρ) (laneWtKC idx Lin βlo ρ)

theorem laneCfC_eq (hM : N ≤ M) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) :
    laneCfC idx Lin βlo ρ = laneCf crT ctwT idx bF (toRqLin Lin) βlo ρ := by
  rw [laneCfC, laneCfOfC_eq, laneWt0C_eq hM, laneWtKC_eq]
  rfl

/-- The honest prover on the accumulator witness `w_0` and the fresh witness `w_1` with the public
values `x`: the sum-check prover `laneScC` for the input's linear equation `laneToLinC`, the
readings of the true claims with the vectors `laneCfC`, the true claims stacked with those
vectors, and `F = 0`. -/
def laneHonestC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) : StackProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t :=
  let Lin := laneToLinC idx bits a
  { sc := laneScC b L idx cs x Lin w0 w1
    v1 := fun _ βlo _ ρ k => readCfC (laneCfC idx Lin βlo ρ k)
      (claimOf (laneValC L cs ρ 1 w1))
    v0 := fun _ βlo _ ρ k => readCfC (laneCfC idx Lin βlo ρ k)
      (claimOf (laneValC L cs ρ Lin.u w0))
    Y1 := fun _ βlo _ ρ lam => stackClaimC bits (laneCfC idx Lin βlo ρ) lam
      (claimOf (laneValC L cs ρ 1 w1))
    Y0 := fun _ βlo _ ρ lam => stackClaimC bits (laneCfC idx Lin βlo ρ) lam
      (claimOf (laneValC L cs ρ Lin.u w0))
    F := fun _ _ _ _ => 0 }

/-- Two front-end provers are equal when their five parts are. -/
theorem stackProver_ext {R E : Type*} [CommRing E] {ℓ₀' ℓ ℓ₂' J ν : ℕ}
    {P Q : StackProver R E ℓ₀' ℓ ℓ₂' J ν} (h1 : P.sc = Q.sc) (h2 : P.v1 = Q.v1) (h3 : P.v0 = Q.v0)
    (h4 : P.Y1 = Q.Y1) (h5 : P.Y0 = Q.Y0) : P = Q := by
  cases P
  cases Q
  cases h1
  cases h2
  cases h3
  cases h4
  cases h5
  rfl

end ProtogaLattice.Exec
