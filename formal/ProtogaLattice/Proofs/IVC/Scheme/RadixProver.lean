import ProtogaLattice.Implementation.Folding.Lane.Computation.RadixLayout
import ProtogaLattice.Implementation.Folding.Lane.Computation.RunSpec

/-! # Radix-7 lane claims, sum-check prover and final decider -/

namespace ProtogaLattice.Exec

open scoped Matrix

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

local notation "crT" => negaCoeffRep q N

local notation "ctwT" => negaCtTwist (Fq2 q r) N

local notation "rtT" => negaRingTwist q N

namespace LaneLayoutC
variable {m ℓn : ℕ} (L : LaneLayoutC ℓz m N)

def entrySeven (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (y : Fin (2 ^ ℓn)) (k : Fin m) :
    RqC q N :=
  negaTwRC fun t => cs.mulVecC l (fun c => if c.val = 0 then 0 else L.weightCBase 7 c k t) y

theorem toRq_entrySeven (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (y : Fin ℓn → Bool)
    (k : Fin m) :
    RqC.toRq (L.entrySeven cs l (binEquiv ℓn y) k) =
      laneEntry rtT (L.span.toLayoutBase 7 q) cs.toSpec l y k := by
  rw [entrySeven, negaTwRC_eq, laneEntry, show (negaRingTwist q N).tw = negaTwR from rfl]
  congr 1
  funext t
  rw [FqCCS.toZ_mulVecC, FieldCCS.mulVec]
  refine sum_congr rfl fun c _ => ?_
  by_cases hc : c = fun _ => false
  · rw [ite_eq_left ((binEquiv_eq_zero_iff ℓz c).mpr hc), ite_eq_left hc, toZ_zero, mul_zero,
      zero_mul]
  · rw [ite_eq_right (fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)), ite_eq_right hc,
      L.toZ_weightCBase]

def rowSeven (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N) (w : Fin m → RqC q N)
    (y : Fin (2 ^ ℓn)) : RqC q N :=
  RqC.scale (cs.mulVecC l (fun c => if c.val = 0 then 1 else 0) y) u +
    ∑ k, L.entrySeven cs l y k * w k

theorem toRq_rowSeven (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N)
    (w : Fin m → RqC q N) (y : Fin ℓn → Bool) :
    RqC.toRq (L.rowSeven cs l u w (binEquiv ℓn y)) =
      laneRowVal rtT (L.span.toLayoutBase 7 q) cs.toSpec l (RqC.toRq u) (fun k => RqC.toRq (w k)) y := by
  have h0 : toZ (cs.mulVecC l (fun c => if c.val = 0 then 1 else 0) (binEquiv ℓn y)) =
      cs.toSpec.M l y fun _ => false := by
    rw [FqCCS.toZ_mulVecC, FieldCCS.mulVec, sum_eq_single (fun _ => false)
      (fun c _ hc => by rw [ite_eq_right (fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)),
        toZ_zero, mul_zero]) (fun h => absurd (mem_univ _) h),
      ite_eq_left ((binEquiv_eq_zero_iff ℓz _).mpr rfl), toZ_one, mul_one]
  rw [rowSeven, RqC.toRq_add, RqC.toRq_scale, h0, laneRowVal]
  congr 1
  rw [← RqC.equivRq_apply, map_sum]
  refine sum_congr rfl fun k _ => ?_
  rw [map_mul, RqC.equivRq_apply, RqC.equivRq_apply, toRq_entrySeven]

end LaneLayoutC

namespace RadixSeven
def laneValC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (i : Fin ((s + 1) * 2)) : RqC q N :=
  Fin.cases (motive := fun _ => RqC q N)
    (claimsOfVec (Vector.ofFn w) (fun j => ρ (Fin.natAdd ℓ₀ j)) (finProdFinEquiv.symm i).2)
    (fun l => claimsOfTab (Vector.ofFn (L.rowSeven (privCCS cs) l u w)) (eqVec ρ)
        (finProdFinEquiv.symm i).2)
    (finProdFinEquiv.symm i).1

theorem toRq_laneValC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (u : RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (i : Fin ((s + 1) * 2)) :
    RqC.toRq (laneValC L cs ρ u w i) =
      laneVal bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) (cs.toSpec.priv cs.pubSet) ρ i
        (RqC.toRq u) (fun k => RqC.toRq (w k)) := by
  unfold laneValC laneVal
  simp only [claimsOfTab_eq]
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero]
    rw [toRq_claimsOfVec]
    rfl
  · simp only [Fin.cases_succ]
    rw [toRq_claimsOfVec]
    refine sum_congr rfl fun y _ => ?_
    rw [L.toRq_rowSeven, toSpec_privCCS]
    rfl

/-! ## The sum-check polynomial -/

def pubZC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) (c : Fin (2 ^ ℓz)) : Fin q :=
  if cs.isPub c then cs.pubAt x c else L.decodeLaneCBase 7 w c

omit [Fact (NonSquare q r)] in
theorem toZ_pubZC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    (fun b => toZ (pubZC L cs x w (binEquiv ℓz b))) =
      pubSubst cs.pubSet (cs.pubVals x) (decodeLane crT (L.span.toLayoutBase 7 q)
        fun k => RqC.toRq (w k)) := by
  funext b
  unfold pubZC pubSubst
  by_cases h : cs.isPub (binEquiv ℓz b) = true
  · rw [ite_eq_left h, ite_eq_left (by rw [FqCCS.pubSet, mem_filter]; exact ⟨mem_univ _, h⟩)]
    rfl
  · rw [ite_eq_right h, ite_eq_right (by rw [FqCCS.pubSet, mem_filter]; exact fun h' => h h'.2),
      L.toZ_decodeLaneCBase]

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
      (laneVTab (laneVK idx Lin βlo) fun l => L.rowSeven (privCCS cs) l Lin.u w0) α γ) =
      laneQ crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) b cs.toSpec cs.pubSet
        (cs.pubVals x) (toRqLin Lin) α βlo γ (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i)) := by
  have hz := decodeLane_zero crT (L.span.toLayoutBase 7 q) fun k => RqC.toRq (w1 k)
  have hpoly : (cs.toSpec.inst cs.pubSet (cs.pubVals x)).poly (E := Fq2 q r)
      (decodeLane crT (L.span.toLayoutBase 7 q) fun k => RqC.toRq (w1 k)) =
      cs.toSpec.poly (fun b => toZ (pubZC L cs x w1 (binEquiv ℓz b))) := by
    rw [poly_inst_eq_pubSubst _ _ _ hz, toZ_pubZC]
  have hnc : VPoly.toMv (ncVPoly b α 1 fun _ : Fin 1 => cfTab (r := r) idx (binEquiv ℓ₁) w1) =
      ncQ b α 1 fun _ : Fin 1 => freshCf crT idx (binEquiv ℓ₁) fun i => RqC.toRq (w1 i) := by
    rw [cfTab_eq]
    exact toMv_ncVPoly b α 1 _
  have hterms : cs.toSpec.terms = cs.terms.map fun T => (toZ T.1, T.2) := rfl
  have hccs : VPoly.toMv (VPoly.sumList (cs.terms.map fun T =>
      VPoly.mul (.const (Fq2.ofBase T.1)) (VPoly.prodList (T.2.map fun l =>
        .tab (mulVecTab (r := r) cs l (pubZC L cs x w1)))))) =
      cs.toSpec.poly (E := Fq2 q r) (fun b => toZ (pubZC L cs x w1 (binEquiv ℓz b))) := by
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
        (.tab (laneVTab (laneVK idx Lin βlo) (fun l => L.rowSeven (privCCS cs) l Lin.u w0) i)))) =
      ∑ l : Fin s, ∑ a : Fin 2, mle (eCoord bF (toRqLin Lin).r a) *
        mle (K := Fq2 q r) (laneAccV rtT (L.span.toLayoutBase 7 q) ctwT idx
          (cs.toSpec.priv cs.pubSet) ((toRqLin Lin).ω (finProdFinEquiv (l.succ, a))) βlo l
          (toRqLin Lin).u fun i => RqC.toRq (w0 i)) := by
    rw [VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn, ← finProdFinEquiv.sum_comp,
      Fintype.sum_prod_type]
    refine sum_congr rfl fun l _ => sum_congr rfl fun a _ => ?_
    have hV : laneVTab (laneVK idx Lin βlo) (fun l => L.rowSeven (privCCS cs) l Lin.u w0)
        (finProdFinEquiv (l, a)) =
        laneAccV rtT (L.span.toLayoutBase 7 q) ctwT idx (cs.toSpec.priv cs.pubSet)
          ((toRqLin Lin).ω (finProdFinEquiv (l.succ, a))) βlo l (toRqLin Lin).u
          fun i => RqC.toRq (w0 i) := by
      funext y
      rw [laneVTab]
      simp only [laneVK]
      rw [← ctAtC_mul_eq_sum, Equiv.symm_apply_apply, ctAtC_eq, RqC.toRq_mul, L.toRq_rowSeven,
        toSpec_privCCS]
      rfl
    simp only [Function.comp_apply, VPoly.toMv_mul, VPoly.toMv_tab, Equiv.symm_apply_apply]
    rw [tabPoly_eCoordC, hV, ← mle_self]
    rfl
  simp only [laneVPoly, VPoly.toMv_add, VPoly.toMv_mul, VPoly.toMv_const, VPoly.toMv_tab,
    tabPoly_eqTab, hnc, hccs, hacc0, hacc1, laneQ, laneAccPoly, hpoly]

def laneScC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    SumcheckBox (Fq2 q r) (ℓ₀ + ℓ₁) :=
  withTab₂ (fun l => L.rowSeven (privCCS cs) l Lin.u w0) fun rows =>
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

theorem toSpec_laneScC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    (laneScC b L idx cs x Lin w0 w1 α βlo γ).run.toSpec =
      honest (laneQ crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) b cs.toSpec cs.pubSet
        (cs.pubVals x) (toRqLin Lin) α βlo γ (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i))) := by
  rw [laneScC]
  simp only [withTab₂]
  rw [TExpr.toSpec_prover, toV_laneTExpr, toSpec_prover]
  simp only [cfTabVec, cubeGet_ofFn]
  rw [← toMv_laneVPoly L idx cs x Lin w0 w1 α βlo γ]

def laneHonestClaimsC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t :=
  let Lin := laneToLinC idx bits a
  withTab w0 fun w0 => withTab w1 fun w1 =>
  ⟨laneScC b L idx cs x Lin w0 w1, fun _ _ _ ρ => laneValC L cs ρ 1 w1,
    fun _ _ _ ρ => laneValC L cs ρ Lin.u w0, fun _ _ _ _ => 0⟩

theorem toSpec_laneHonestC (hM : N ≤ M) (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    ((laneHonestClaimsC b L idx bits cs x a w0 w1).toLaneC idx bits a).toSpec =
      laneHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) bits b cs.toSpec
        cs.pubSet (cs.pubVals x) (toLaneAcc idx bits a) (fun i => RqC.toRq (w0 i))
        (fun i => RqC.toRq (w1 i)) := by
  have hLin := toRqLin_laneToLinC idx bits a
  have hC : ∀ βlo ρ, laneCfC idx (laneToLinC idx bits a) βlo ρ =
      laneCf crT ctwT idx bF ((toLaneAcc idx bits a).toLin bF rtT) βlo ρ := fun βlo ρ => by
    rw [laneCfC_eq hM, hLin]
  simp only [laneHonestClaimsC, withTab]
  refine stackProver_ext ?_ ?_ ?_ ?_ ?_
  · funext α βlo γ
    show (laneScC b L idx cs x (laneToLinC idx bits a) w0 w1 α βlo γ).run.toSpec = _
    rw [toSpec_laneScC, hLin]
    rfl
  · funext α βlo γ ρ k
    show readCfC (laneCfC idx (laneToLinC idx bits a) βlo ρ k)
      (claimOf (laneValC L cs ρ 1 w1)) = _
    rw [readCfC_eq, hC]
    simp only [claimOf, toRq_laneValC, RqC.toRq_one]
    rfl
  · funext α βlo γ ρ k
    show readCfC (laneCfC idx (laneToLinC idx bits a) βlo ρ k)
      (claimOf (laneValC L cs ρ (laneToLinC idx bits a).u w0)) = _
    rw [readCfC_eq, hC]
    simp only [claimOf, toRq_laneValC]
    rfl
  · funext α βlo γ ρ lam
    show (fun c => RqC.toRq (stackClaimC bits (laneCfC idx (laneToLinC idx bits a) βlo ρ) lam
      (claimOf (laneValC L cs ρ 1 w1)) c)) = _
    rw [stackClaimC_eq, hC]
    simp only [claimOf, toRq_laneValC, RqC.toRq_one]
    rfl
  · funext α βlo γ ρ lam
    show (fun c => RqC.toRq (stackClaimC bits (laneCfC idx (laneToLinC idx bits a) βlo ρ) lam
      (claimOf (laneValC L cs ρ (laneToLinC idx bits a).u w0)) c)) = _
    rw [stackClaimC_eq, hC]
    simp only [claimOf, toRq_laneValC]
    rfl

def laneRowsC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    Fin 2 → RqC q N :=
  withTab (laneValC L cs a.r a.u w) fun X =>
  stackClaimC bits (laneCfOfC idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K) a.lam
    (claimOf X) - a.Y

theorem toRq_laneRowsC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (c : Fin 2) :
    RqC.toRq (laneRowsC L idx bits cs a w c) =
      laneStackRow bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) (cs.toSpec.priv cs.pubSet)
        (toLaneAcc idx bits a).r (toLaneAcc idx bits a).G c (toLaneAcc idx bits a).u
        (toLaneAcc idx bits a).Y fun j => RqC.toRq (w j) := by
  have h := congrFun (stackClaimC_eq bits (laneCfOfC idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K)
    a.lam (claimOf (laneValC L cs a.r a.u w))) c
  beta_reduce at h
  rw [laneRowsC, withTab, Pi.sub_apply, RqC.toRq_sub, h, laneCfOfC_eq, stackClaim,
    Finset.sum_apply, laneStackRow]
  simp only [claimOf, toRq_laneValC]
  rfl

def laneDecide (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) : Bool :=
  decide (A *ᵥ w = a.cm) &&
    (withTab (laneRowsC L idx bits cs a w) fun rows =>
      decide (∑ c : Fin 2, pow a.β c * rows c = a.e)) &&
    (List.finRange (2 ^ ℓ₁)).all fun j => decide (RqC.infNorm (w j) ≤ bound)

theorem laneDecide_iff (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    laneDecide L idx bits cs A bound a w = true ↔
      LaneAccRel bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) (negaNorm q N) (A.map RqC.toRq)
        (cs.toSpec.priv cs.pubSet) bound (toLaneAcc idx bits a) fun j => RqC.toRq (w j) := by
  have hA : A *ᵥ w = a.cm ↔
      A.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) = (toLaneAcc idx bits a).cm := by
    refine ⟨fun h => funext fun i => ?_, fun h => funext fun i => RqC.toRq_injective ?_⟩
    · rw [← RqC.toRq_commit, RqC.commit_eq_mulVec, h]
      rfl
    · rw [← RqC.commit_eq_mulVec, RqC.toRq_commit, h]
      rfl
  have he : ∑ c : Fin 2, pow a.β c * laneRowsC L idx bits cs a w c = a.e ↔
      ∑ c : Fin 2, pow (toLaneAcc idx bits a).β c *
        laneStackRow bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) (cs.toSpec.priv cs.pubSet)
          (toLaneAcc idx bits a).r (toLaneAcc idx bits a).G c (toLaneAcc idx bits a).u
          (toLaneAcc idx bits a).Y (fun j => RqC.toRq (w j)) = (toLaneAcc idx bits a).e := by
    rw [← RqC.toRq_injective.eq_iff, ← RqC.equivRq_apply, map_sum]
    simp only [map_mul, RqC.equivRq_apply, toRq_pow, toRq_laneRowsC]
    rfl
  have hn : ((List.finRange (2 ^ ℓ₁)).all fun j => decide (RqC.infNorm (w j) ≤ bound)) = true ↔
      (negaNorm q N).vecNorm (fun j => RqC.toRq (w j)) ≤ bound := by
    rw [List.all_eq_true, (negaNorm q N).vecNorm_le_iff]
    simp only [List.mem_finRange, true_implies, decide_eq_true_eq, negaNorm_norm,
      RqC.infNorm_eq_negaInfNorm]
  rw [laneDecide, withTab, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff,
    decide_eq_true_iff, hA, he, hn, LaneAccRel]
  tauto

end RadixSeven
end ProtogaLattice.Exec
