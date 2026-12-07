import ProtogaLattice.Implementation.Folding.Boot.Computation.Basic
import ProtogaLattice.Implementation.Folding.SlackFold.Computation.Basic
import ProtogaLattice.Implementation.Folding.V1.RepairedSchedule
import ProtogaLattice.Proofs.Security.Oracle.Gated

/-!
# DR-004's repaired boot, executable

Decision record: `paper/decisions/DR-004-boot-composition.md`, items 1–5. The spec is
`Implementation.Folding.V1.RepairedSchedule` (`RScheme.step`, `RScheme.checks`, `recombine`) and
`Math.Rq.SubDigits`.

Sub-digits. `RqC.subDigits` splits each centred coefficient into the balanced digits `balDigit`
of `Foundations.Ring.Rq.Digits` (`RqC.sum_subDigits`, `RqC.infNorm_subDigits_le`), at `Params.v1Boot` of base
`B_s = 39 = 2 · 19 + 1`, and `RqC.vecSubDigits` a vector entry by entry, which makes it a correct
sub-digit map for `RScheme` (`subDigitsCorrect_vecSubDigits`).

The repaired boot. `execSubPend` lists the sub-digits `(t_{j,i}, w_{j,i})` with
`t_{j,i} = A w_{j,i}` digit by digit, entry `j s + i`, the order of `RScheme.step`
(`execSubPend_eq`); `execSubCms` lists the commitments. `execRecombineCheck` decides that there
are `(k + 1)s` of them and that `∑_{i<s} B_s^i t_{j,i} = t_j` (`execRecombineCheck_iff`, against
`recombine`). `execRBootChecks` is Figure 3's checks and the recombination check, and it decides
`RScheme.checks` at a boot (`execRBootChecks_iff`); `execRBootStep` is `RScheme.step` at a boot
(`execRBootStep_eq`). Completeness transfers from `RScheme.step_boot_complete`
(`exec_rboot_complete`).

The sub-digit folds. A sub-digit claim enters DR-001's fold as the fresh instance
`(t_{j,i}, (x_RP, 0))` (`dclaim`): the range proof's output with the selector `0` appended, which
is `RangeVerifier.withSel 0` (`dfoldInput_withSel`). The range proof is not executed here: its
output `x_RP` is a parameter, and its acceptance and completeness are `RScheme`'s hypotheses. The
fold itself is E2's executable fold (`Implementation.Folding.SlackFold.Computation.Basic`) on the CCS of the scheme's fold
system: `execDFold` runs `execHonest` and `execVerifier` on the claim, and equals
`RScheme.dfoldAcc` when the sub-digit's witness satisfies the rows (`execDFold_eq`). On the gated
system those rows are the range proof's alone, since the selector `0` cancels the rows of `f`
(`eval_gated_dclaim_iff`). `exec_dfold_complete` transfers `RScheme.dfoldAcc_complete`.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.RoK
open scoped Matrix

/-! ## Balanced sub-digits of the executable ring -/

namespace RqC

variable {q μ : ℕ}

section

variable [NeZero q]

/-- The `s` balanced base-`B_s` sub-digits of `x`, coefficient-wise on the centred coefficients. -/
def subDigits (Bs Bd s : ℕ) (x : RqC q μ) (i : Fin s) : RqC q μ :=
  ofFn fun c => ofInt (balDigit Bs Bd s (centre (x.coeff c)) i)

/-- The sub-digits of a vector: sub-digit `i` of entry `c` is `subDigits Bs Bd s (w c) i`. -/
def vecSubDigits {m : ℕ} (Bs Bd s : ℕ) (w : Fin m → RqC q μ) (i : Fin s) (c : Fin m) : RqC q μ :=
  subDigits Bs Bd s (w c) i

theorem zcoeff_subDigits (Bs Bd s : ℕ) (x : RqC q μ) (i : Fin s) (c : Fin μ) :
    zcoeff (subDigits Bs Bd s x i) c = (balDigit Bs Bd s (zcoeff x c).valMinAbs i : ZMod q) := by
  rw [subDigits, zcoeff_ofFn]
  beta_reduce
  rw [toZ_ofInt, centre_eq_valMinAbs]
  rfl

/-- If `‖x‖_∞ ≤ B_d ∑_{i<s} B_s^i` and `0 < B_s ≤ 2B_d + 1`, every sub-digit has
`‖x_i‖_∞ ≤ B_d`. -/
theorem infNorm_subDigits_le {Bs Bd s : ℕ} (hBs0 : 0 < Bs) (hBs : Bs ≤ 2 * Bd + 1)
    {x : RqC q μ} (hx : infNorm x ≤ Bd * ∑ i ∈ range s, Bs ^ i) (i : Fin s) :
    infNorm (subDigits Bs Bd s x i) ≤ Bd := by
  rw [infNorm_eq]
  refine Finset.sup_le fun c _ => ?_
  rw [zcoeff_subDigits]
  refine (cabs_intCast_le _).trans ?_
  have h1 := (cabs_zcoeff_le_infNorm x c).trans hx
  have h2 : |(zcoeff x c).valMinAbs| ≤ balReach Bs Bd s := by
    have hcast : ((Bd * ∑ i ∈ range s, Bs ^ i : ℕ) : ℤ) = balReach Bs Bd s := by
      push_cast [balReach]
      rfl
    rw [← hcast, Int.abs_eq_natAbs]
    unfold cabs at h1
    omega
  have h3 := abs_balDigit_le hBs0 hBs h2 i
  rw [Int.abs_eq_natAbs] at h3
  omega

end

variable [Fact (1 < q)] [NeZero μ]

/-- For `s > 0` the sub-digits of `x` recompose `x`: `∑_{i<s} B_s^i x_i = x`. -/
theorem sum_subDigits (Bs Bd s : ℕ) (x : RqC q μ) :
    ∑ i : Fin (s + 1), (Bs : RqC q μ) ^ (i : ℕ) * subDigits Bs Bd (s + 1) x i = x := by
  apply equivRq.injective
  apply (Nega.cf (ZMod q) μ).injective
  funext c
  simp only [map_sum, map_mul, map_pow, map_natCast, Finset.sum_apply, cf_natCast_pow_mul,
    Pi.smul_apply, smul_eq_mul, equivRq_apply, cf_toRq, zcoeff_subDigits]
  rw [← ZMod.coe_valMinAbs (zcoeff x c)]
  conv_rhs => rw [← sum_balDigit Bs Bd s (zcoeff x c).valMinAbs]
  push_cast
  rfl

theorem sum_vecSubDigits {m : ℕ} (Bs Bd s : ℕ) (w : Fin m → RqC q μ) :
    ∑ i : Fin (s + 1), (Bs : RqC q μ) ^ (i : ℕ) • vecSubDigits Bs Bd (s + 1) w i = w := by
  funext c
  rw [Finset.sum_apply]
  exact sum_subDigits Bs Bd s (w c)

theorem vecNorm_vecSubDigits_le {m Bs Bd s γ : ℕ} (hBs0 : 0 < Bs) (hBs : Bs ≤ 2 * Bd + 1)
    {w : Fin m → RqC q μ} (hw : (rqcNorm q μ).vecNorm w ≤ γ)
    (hγ : γ ≤ Bd * ∑ i ∈ range s, Bs ^ i) (i : Fin s) :
    (rqcNorm q μ).vecNorm (vecSubDigits Bs Bd s w i) ≤ Bd :=
  (rqcNorm q μ).vecNorm_le_iff.mpr fun c =>
    infNorm_subDigits_le hBs0 hBs ((((rqcNorm q μ).norm_le_vecNorm w c).trans hw).trans hγ) i

end RqC

/-! ## The repaired boot -/

variable {R : Type*} [CommRing R] {κ m mRP n nM t k s : ℕ}

/-- DR-004's pending sub-digits `(t_{j,i}, w_{j,i})` with `t_{j,i} = A w_{j,i}`, digit by digit:
entry `j s + i` is sub-digit `i` of digit `j`. -/
def execSubPend (A : Matrix (Fin κ) (Fin m) R) (sd : Fin (k + 1) → Fin s → Fin m → R) :
    List ((Fin κ → R) × (Fin m → R)) :=
  subDigitList s fun j i => (A *ᵥ sd j i, sd j i)

/-- DR-004's sub-digit commitments `t_{j,i} = A w_{j,i}`, digit by digit. -/
def execSubCms (A : Matrix (Fin κ) (Fin m) R) (sd : Fin (k + 1) → Fin s → Fin m → R) :
    List (Fin κ → R) :=
  subDigitList s fun j i => A *ᵥ sd j i

/-- `∑_{i<s} B_s^i D_{j s + i}`, digit `j` recombined from the sub-digit commitments. -/
def execRecombine (Bs s : ℕ) (D : List (Fin κ → R)) (j : ℕ) : Fin κ → R :=
  ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • D.getD (j * s + i) 0

theorem execRecombine_eq (Bs s : ℕ) (D : List (Fin κ → R)) (j : ℕ) :
    execRecombine Bs s D j = recombine (R := R) Bs s D j :=
  rfl

/-- DR-004's recombination check: `(k + 1)s` sub-digit commitments with
`∑_{i<s} B_s^i t_{j,i} = t_j` for every digit `j`. -/
def execRecombineCheck [DecidableEq R] (Bs s : ℕ) (sub : List (Fin κ → R))
    (cms : Fin (k + 1) → Fin κ → R) : Bool :=
  decide (sub.length = (k + 1) * s) && decide (∀ j : Fin (k + 1), execRecombine Bs s sub j = cms j)

/-- `execRecombineCheck` decides the check of `RScheme.checks` and `Chain.Accepts`. -/
theorem execRecombineCheck_iff [DecidableEq R] (Bs s : ℕ) (sub : List (Fin κ → R))
    (cms : Fin (k + 1) → Fin κ → R) :
    execRecombineCheck Bs s sub cms = true ↔
      sub.length = (k + 1) * s ∧ ∀ j : Fin (k + 1), recombine (R := R) Bs s sub j = cms j := by
  rw [execRecombineCheck, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]
  rfl

/-- DR-004's repaired boot check: Figure 3's checks and the recombination check. -/
def execRBootChecks [DecidableEq R] (d b Bs s : ℕ) (inp : AccInst R κ mRP t)
    (msg : ExecBootMsg R κ k (d - 2)) (sub : List (Fin κ → R)) : Bool :=
  execBootChecks d (b : R) inp msg && execRecombineCheck Bs s sub msg.cms

/-- DR-004's repaired boot step: `execBootStep`, then the sub-digits of the witness's digits left
pending. -/
def execRBootStep (A : Matrix (Fin κ) (Fin m) R) (ccs : CCS R n nM (Fin mRP ⊕ Fin m)) (d b T : ℕ)
    (wDigits : (Fin m → R) → Fin (k + 1) → Fin m → R)
    (xDigits : (Fin mRP → R) → Fin (k + 1) → Fin mRP → R)
    (sDigits : (Fin m → R) → Fin s → Fin m → R) (st : RState R κ m mRP t) (y : Fin k → R) :
    RState R κ m mRP t :=
  ⟨execBootStep A ccs d b T wDigits xDigits st.toAccState y,
    execSubPend A fun j i => sDigits (wDigits st.w j) i⟩

section RScheme

universe v

variable {Path Prover : Type v} {nD : ℕ}

theorem execSubPend_eq (S : RScheme R κ m mRP n k Path Prover nD) (w : Fin m → R) :
    execSubPend S.A (S.subDigits w) = S.subPend w :=
  rfl

theorem execSubCms_eq (S : RScheme R κ m mRP n k Path Prover nD) (w : Fin m → R) :
    execSubCms S.A (S.subDigits w) = (S.subPend w).map Prod.fst := by
  rw [RScheme.subPend, map_subDigitList]
  rfl

/-- `RScheme.checks` at a boot is `execRBootChecks` on the honest message and the sub-digit
commitments, for a scheme whose constraints are a CCS of degree at most `d`. -/
theorem execRBootChecks_iff [DecidableEq R] (S : RScheme R κ m mRP n k Path Prover nD)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} (hf : S.f = ccs.toMvPoly) (hd : ccs.degree ≤ S.d)
    (st : RState R κ m mRP t) (y : Fin k → R) :
    execRBootChecks S.d S.b S.Bs S.s st.inst.toAccInst
        (execBootHonest S.A ccs S.d st.inst (S.xDigits st.inst.x) (S.wDigits st.w))
        (execSubCms S.A (S.subDigits st.w)) = true ↔ S.checks st (.boot y) := by
  rw [execRBootChecks, Bool.and_eq_true, execBootChecks_scheme_iff S.toScheme hf hd st.toAccState y,
    execRecombineCheck_iff, execSubCms_eq]
  rfl

/-- `RScheme.step` at a boot is `execRBootStep`. -/
theorem execRBootStep_eq (S : RScheme R κ m mRP n k Path Prover nD)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} (hf : S.f = ccs.toMvPoly) (hd : ccs.degree ≤ S.d)
    (st : RState R κ m mRP t) (y : Fin k → R) :
    execRBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits S.sDigits st y = S.step st (.boot y) := by
  rw [execRBootStep, execBootStep_eq S.toScheme hf hd]
  rfl

/-- Completeness of the executable repaired boot, by `RScheme.step_boot_complete`: from a valid
accumulator with bound at most `γ`, digit maps correct up to `γ`, a correct sub-digit map and
challenges from `C`, the checks pass, the output is valid with bound `γ_boot`, and the `(k + 1)s`
pending sub-digits open their commitments with norm at most `B_d`. -/
theorem exec_rboot_complete [DecidableEq R] (S : RScheme R κ m mRP n k Path Prover nD)
    {ccs : CCS R n nM (Fin mRP ⊕ Fin m)} (hf : S.f = ccs.toMvPoly) (hd : ccs.degree ≤ S.d)
    {N : NormModel R} (Ch : ChallengeSet N) (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ S.T) {γ : ℕ}
    (hdig : S.DigitsCorrect N γ) (hsub : S.SubDigitsCorrect N) {st : RState R κ m mRP t}
    (hs : S.toScheme.Valid N st.toAccState) (hb : st.bound ≤ γ) {y : Fin k → R}
    (hy : ∀ j, y j ∈ Ch.C) :
    execRBootChecks S.d S.b S.Bs S.s st.inst.toAccInst
        (execBootHonest S.A ccs S.d st.inst (S.xDigits st.inst.x) (S.wDigits st.w))
        (execSubCms S.A (S.subDigits st.w)) = true ∧
      S.Valid N (execRBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits S.sDigits st y) ∧
      (execRBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits S.sDigits st y).pend.length =
        (k + 1) * S.s ∧
      (execRBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits S.sDigits st y).bound =
        S.bootBound := by
  have hf0 : ∀ i, eval 0 (S.f i) = 0 := fun i => by
    rw [hf, CCS.eval_toMvPoly]
    exact ccs.eval_zero i
  rw [execRBootChecks_iff S hf hd st y, execRBootStep_eq S hf hd]
  exact S.step_boot_complete Ch hT1 hT hf0 hdig hsub hs hb hy

end RScheme

section Rq

universe v

variable {q μ : ℕ} [Fact (1 < q)] [NeZero μ] {Path Prover : Type v} {nD : ℕ}

/-- Over `RqC q μ`, the balanced sub-digits `RqC.vecSubDigits B_s B_d s` are a correct sub-digit
map when `s > 0`, `0 < B_s ≤ 2B_d + 1` and `b − 1 ≤ B_d ∑_{i<s} B_s^i`: at the deferred boot's
profile, `735 ≤ 19 · 40`. -/
theorem subDigitsCorrect_vecSubDigits (S : RScheme (RqC q μ) κ m mRP n k Path Prover nD)
    (hsd : S.sDigits = RqC.vecSubDigits S.Bs S.Bd S.s) (hs : 0 < S.s) (hBs0 : 0 < S.Bs)
    (hBs : S.Bs ≤ 2 * S.Bd + 1) (hBd : S.b - 1 ≤ S.Bd * ∑ i ∈ range S.s, S.Bs ^ i) :
    S.SubDigitsCorrect (rqcNorm q μ) := fun w hw => by
  obtain ⟨s', hs'⟩ : ∃ s', S.s = s' + 1 := ⟨S.s - 1, by omega⟩
  rw [hsd]
  refine ⟨?_, fun i => RqC.vecNorm_vecSubDigits_le hBs0 hBs hw hBd i⟩
  rw [hs']
  exact RqC.sum_vecSubDigits S.Bs S.Bd s' w

end Rq

/-! ## The sub-digit folds -/

/-- DR-004's sub-digit claim as DR-001's fresh instance: the commitment `t_{j,i}` and the range
proof's output `x_RP` with the selector `0` appended. -/
def dclaim (cm : Fin κ → R) (xRP : Fin mRP → R) : FoldInst R κ (mRP + 1) :=
  ⟨cm, Fin.snoc (α := fun _ => R) xRP 0⟩

/-- E2's executable fold of the sub-digit claim `(t_{j,i}, (x_RP, 0))` with the witness
`w_{j,i}` into the accumulator `a`, at the challenges `δ, α, c`, with tracked bound
`γ + T B_d`. -/
def execDFold (ccs : CCS R n nM (Fin (mRP + 1) ⊕ Fin m)) (d T Bd : ℕ)
    (a : AccState R κ m (mRP + 1) t) (cm : Fin κ → R) (wd : Fin m → R) (xRP : Fin mRP → R)
    (δ α c : R) : AccState R κ m (mRP + 1) t :=
  let inp : HFoldInput R κ (mRP + 1) t 1 := ⟨a.inst, fun _ => dclaim cm xRP⟩
  let P := execHonest (ccs.rowEval d) d inp (Fin.cons a.w fun _ => wd)
  ⟨execVerifier d inp δ α (P.F δ) (P.g δ α) c, (P.out δ α c).w, a.bound + T * Bd⟩

/-- On a sub-digit claim the selector is `0`, so the gated rows of `f` vanish and only the range
proof's rows remain. -/
theorem eval_gated_dclaim_iff {nF nRP : ℕ} {Path Prover : Type*}
    (V : RangeVerifier R κ m mRP nRP Path Prover) (f : Fin nF → MvPolynomial (Fin m) R)
    {ccs : CCS R (nF + nRP) nM (Fin (mRP + 1) ⊕ Fin m)} (hG : ccs.toMvPoly = V.gated f)
    (cm : Fin κ → R) (xRP : Fin mRP → R) (wd : Fin m → R) :
    (∀ i, ccs.eval (Sum.elim (dclaim cm xRP).x wd) i = 0) ↔
      ∀ i, eval (Sum.elim xRP wd) (V.fRP i) = 0 := by
  simp only [← CCS.eval_toMvPoly, hG]
  exact V.eval_gated_zero_iff xRP wd

section RScheme

universe v

variable {Path Prover : Type v} {nD : ℕ}

/-- With `V_d = V.withSel 0`, `RScheme`'s fold input for a sub-digit is the accumulator and
`dclaim` of the range proof's output. -/
theorem dfoldInput_withSel (S : RScheme R κ m (mRP + 1) n k Path Prover nD)
    {V : RangeVerifier R κ m mRP nD Path Prover} (hV : S.Vd = V.withSel 0)
    (a : AccState R κ m (mRP + 1) t) (cm : Fin κ → R) (wd : Fin m → R) (ρ : Path) :
    S.dfoldInput a cm wd ρ = ⟨a.inst, fun _ => dclaim cm (V.xRP cm (S.hd cm wd) ρ)⟩ := by
  rw [RScheme.dfoldInput, hV]
  rfl

/-- The executable sub-digit fold is `RScheme.dfoldAcc`, when the scheme's constraints are a CCS of
degree at most `d` whose rows the sub-digit's witness satisfies on its claim. -/
theorem execDFold_eq (S : RScheme R κ m (mRP + 1) n k Path Prover nD)
    {V : RangeVerifier R κ m mRP nD Path Prover} (hV : S.Vd = V.withSel 0)
    {ccs : CCS R n nM (Fin (mRP + 1) ⊕ Fin m)} (hf : S.f = ccs.toMvPoly) (hd : ccs.degree ≤ S.d)
    (a : AccState R κ m (mRP + 1) t) (cm : Fin κ → R) (wd : Fin m → R) (ρ : Path) (δ α c : R)
    (hz : ∀ i, ccs.eval (Sum.elim (dclaim cm (V.xRP cm (S.hd cm wd) ρ)).x wd) i = 0) :
    execDFold ccs S.d S.T S.Bd a cm wd (V.xRP cm (S.hd cm wd) ρ) δ α c =
      S.dfoldAcc a cm wd ρ δ α c := by
  simp only [execDFold, RScheme.dfoldAcc, RScheme.dfoldProver, dfoldInput_withSel S hV, hf]
  rw [execVerifier_eq, execHonest_F (CCS.denotes hd), execHonest_G (inp := ⟨a.inst, fun _ =>
    dclaim cm (V.xRP cm (S.hd cm wd) ρ)⟩) (ws := Fin.cons a.w fun _ => wd) (CCS.denotes hd)
    (fun i => by rw [CCS.eval_toMvPoly]; exact hz i), execHonest_out _ _ ccs.toMvPoly]

/-- Completeness of the executable sub-digit fold, by `RScheme.dfoldAcc_complete`: from a valid
accumulator and a sub-digit that opens its commitment with norm at most `B_d`, with `V_d` complete
for sub-digit claims, at a challenge `c ∈ C` the range proof accepts, the executable output is
valid with bound `γ + T B_d`, and E2's `execAccepts` accepts it. -/
theorem exec_dfold_complete [DecidableEq R] (S : RScheme R κ m (mRP + 1) n k Path Prover nD)
    {V : RangeVerifier R κ m mRP nD Path Prover} (hV : S.Vd = V.withSel 0)
    {ccs : CCS R n nM (Fin (mRP + 1) ⊕ Fin m)} (hf : S.f = ccs.toMvPoly) (hd : ccs.degree ≤ S.d)
    {N : NormModel R} (Ch : ChallengeSet N) (hT : Ch.T ≤ S.T)
    (hVd : S.Vd.CompleteFor S.hd N S.A ![] S.f S.Bd) {a : AccState R κ m (mRP + 1) t}
    (ha : S.toScheme.Valid N a) {cm : Fin κ → R} {wd : Fin m → R}
    (hwd : S.A *ᵥ wd = cm ∧ N.vecNorm wd ≤ S.Bd) (ρ : Path) (δ α : R) {c : R} (hc : c ∈ Ch.C) :
    S.Vd.accepts cm (S.hd cm wd) ρ ∧
      S.toScheme.Valid N (execDFold ccs S.d S.T S.Bd a cm wd (V.xRP cm (S.hd cm wd) ρ) δ α c) ∧
      execAccepts (ccs.rowEval S.d) S.A
        (execDFold ccs S.d S.T S.Bd a cm wd (V.xRP cm (S.hd cm wd) ρ) δ α c).inst
        (execDFold ccs S.d S.T S.Bd a cm wd (V.xRP cm (S.hd cm wd) ρ) δ α c).w = true := by
  have hdeg : ∀ i, (S.f i).totalDegree ≤ S.d := fun i => by
    rw [hf]
    exact (ccs.totalDegree_toMvPoly_le i).trans hd
  have hz : ∀ i, ccs.eval (Sum.elim (dclaim cm (V.xRP cm (S.hd cm wd) ρ)).x wd) i = 0 := by
    have h := (hVd cm wd ⟨hwd.1, hwd.2, fun i => i.elim0⟩ ρ).2.2.2.2
    intro i
    rw [← CCS.eval_toMvPoly, ← hf]
    have h' := h i
    rw [hV] at h'
    exact h'
  obtain ⟨hacc, -, hval⟩ := S.dfoldAcc_complete Ch hT hdeg hVd ha hwd ρ δ α hc
  rw [execDFold_eq S hV hf hd a cm wd ρ δ α c hz]
  have hval' : HAccRel N S.A ccs.toMvPoly S.d (S.dfoldAcc a cm wd ρ δ α c).bound 1
      (S.dfoldAcc a cm wd ρ δ α c).inst ⟨(S.dfoldAcc a cm wd ρ δ α c).w, 1⟩ := by
    rw [← hf]
    exact hval
  exact ⟨hacc, hval, (execAccepts_iff (CCS.denotes hd) _ _ _).mpr ⟨hval'.2.1, hval'.2.2.2⟩⟩

end RScheme

end ProtogaLattice.Exec
