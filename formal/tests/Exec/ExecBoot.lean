import ProtogaLattice
import tests.Meta.AxiomAudit
import tests.Exec.ExecFold

/-!
# PGL-Boot and DR-004's repaired boot as an executable reference

v1 has no boot (DR-002, 2026-10-21); the boot is deferred, and its profile is `Params.v1Boot`.
Below, "at v1" and "v1's boot" mean at that profile: v1's ring and fold with the boot's parameters.

The spec is PGL-Boot on DR-001's homogenized accumulator (`Proofs.Folding.Boot.Homog`: Figure 3 with
ERR-PGL-001, 004 and 011) and DR-004's repaired boot (`Implementation.Folding.V1.RepairedSchedule`), with the
constraints of a CCS: `f_i = ccs.toMvPoly i`. The executable side is `Exec.MPoly` and
`Implementation/Folding/Boot/Computation/` (`Divide`, `Basic`, `Repair`).

Each `def … : Prop` states one claim and the `theorem` after it proves it. The targets name the
spec (`bootChecks`, `hbootVerifier`, `bootHonest`, `bootH`, `bootDefect`, `divQuot`, `quotPart`,
`vanishingIdeal`, `RScheme`, stated in Mathlib terms by `tests/Paper/Claims.lean` and
`tests/V1/Repaired.lean`) and the executable definitions they are about. The maps between the two
are written out: a term list as `∑ c Y^e`, and v1's boot message, whose quotients live on the
slice `Y_0 = 1` without `K_00`, as Figure 3's `BootMsg` with `K_rs(Y_1, …, Y_k)` read in
`Y_0, …, Y_k` and `K_00 = 0`.

The spec's `divQuot` is a choice, so the executable quotients are not equal to it entry by entry.
What the verifier reads is equal as `MvPolynomial`s: `∑_{r ≤ s} Z_rs K_rs` is Theorem 1's defect
(`ExecQuotients`), and on the slice it is `bootHonest`'s.

The concrete runs are over `ZMod 11`, and the kernel checks them with `decide`: the toy
`f(w) = w² − w` of `tests/Paper/Counterexamples.lean` (h), booted at `b = 3`, `k' = 2` and
`d = 2, 3`, with `A = I` and `C = {−1, 0, 1}`. A prover that follows the printed sign of the `D`
check is rejected (ERR-PGL-004). `#guard` runs a boot at the deferred boot's profile over v1's
ring (`Params.v1Boot`: `q = 2^64 − 59`, `N = 64`, `b = 304`, `d = 25`, `s = 2`, `B_s = 25`,
`B_d = 12`) with a two-entry witness.
-/

namespace ProtogaLattice.Tests.ExecBoot

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.RoK ProtogaLattice.Exec
open scoped Matrix

universe u v

/-! ## Polynomials in few variables -/

/-- A term list `(e, c)` denotes `∑ c Y^e`. That map carries `+`, `*`, scalar multiplication,
constants and variables to Mathlib's; `MPoly.eval` and `MPoly.coeff` compute Mathlib's evaluation
and coefficients; the largest `|e| = ∑_i e_i` over the terms bounds the total degree; and
`slice0`, which drops `e_0`, is the substitution `Y_0 ↦ 1`. -/
def MPolyToMv : Prop :=
  ∀ (R : Type u) [CommRing R] (n : ℕ),
    let toMv : ∀ {n : ℕ}, MPoly R n → MvPolynomial (Fin n) R := fun p =>
      (p.terms.map fun t => monomial (Finsupp.equivFunOnFinite.symm t.1) t.2).sum
    (∀ (p q : MPoly R n) (a : R) (x : Fin n → R) (s : Fin n →₀ ℕ),
      toMv (p + q) = toMv p + toMv q ∧ toMv (p * q) = toMv p * toMv q ∧
        toMv (a • p) = C a * toMv p ∧ toMv (MPoly.C a : MPoly R n) = C a ∧
        (∀ i, toMv (MPoly.X i : MPoly R n) = X i) ∧
        eval x (toMv p) = (p.terms.map fun t => t.2 * ∏ i, x i ^ t.1 i).sum ∧
        (toMv p).coeff s = (p.terms.map fun t => if t.1 = ⇑s then t.2 else 0).sum ∧
        (toMv p).totalDegree ≤ (p.terms.map fun t => ∑ i, t.1 i).foldr max 0) ∧
      ∀ p : MPoly R (n + 1),
        toMv p.slice0 = aeval (Fin.cons 1 X : Fin (n + 1) → MvPolynomial (Fin n) R) (toMv p)

theorem mPolyToMv : MPolyToMv.{u} := fun _ _ _ =>
  ⟨fun p q a x s => ⟨MPoly.toMv_add p q, MPoly.toMv_mul p q, MPoly.toMv_smul a p,
    MPoly.toMv_C a, MPoly.toMv_X, MPoly.eval_toMv x p, MPoly.coeff_toMv s p,
    MPoly.totalDegree_toMv_le p⟩, MPoly.toMv_slice0⟩

/-- The dense format: `monos n D` lists every exponent of total degree at most `D` exactly once,
`binom(n + D, n)` of them; a dense polynomial has total degree at most `D`; and the dense
coefficients of a polynomial, one per entry of `monos n D`, lose nothing when its degree is at
most `D`. -/
def DenseFormat : Prop :=
  ∀ (R : Type u) [CommRing R] (n D : ℕ),
    (∀ e : Fin n → ℕ, e ∈ monos n D ↔ ∑ i, e i ≤ D) ∧ (monos n D).Nodup ∧
      (monos n D).length = (n + D).choose n ∧
      (∀ p : DPoly R n D, p.toMv.totalDegree ≤ D) ∧
      ∀ p : MPoly R n, (DPoly.ofMPoly D p).coeffs.length = (monos n D).length ∧
        ((∀ t ∈ p.terms, ∑ i, t.1 i ≤ D) → (DPoly.ofMPoly D p).toMv = p.toMv)

theorem denseFormat : DenseFormat.{u} := fun _ _ n D =>
  ⟨fun _ => mem_monos, nodup_monos n D, length_monos n D, DPoly.totalDegree_toMv_le,
    fun p => ⟨DPoly.length_coeffs_ofMPoly p,
      fun hp => DPoly.toMv_ofMPoly (MPoly.degree_le_iff.mpr hp)⟩⟩

/-! ## Division by the generators `Z_rs` -/

/-- The executable division by `Z_rs = Y_r (Y_s − 1)`, `r ≤ s`. Every `P` is
`∑_{r ≤ s} Z_rs K_rs + ∑_i c_i Y_i` with `Y_n = 1`, for `K = divQ P` and `c = remCoeff P`; if `P`
lies in the vanishing ideal, `P = ∑_{r ≤ s} Z_rs K_rs`; and every `K_rs` has total degree at most
`deg P − 2`, with `deg P` the largest `|e|` over the terms of `P`. -/
def DivisionByZ : Prop :=
  ∀ (R : Type u) [CommRing R] (n : ℕ) (P : MPoly R n),
    let Q : MvPolynomial (Fin n) R :=
      ∑ r, ∑ s, if r ≤ s then X r * (X s - 1) * (divQ P r s).toMv else 0
    Q + ∑ i, C (remCoeff P i) * Fin.lastCases 1 X i = P.toMv ∧
      (P.toMv ∈ vanishingIdeal R n → Q = P.toMv) ∧
      ∀ r s, (divQ P r s).toMv.totalDegree ≤ (P.terms.map fun t => ∑ i, t.1 i).foldr max 0 - 2

theorem divisionByZ : DivisionByZ.{u} := fun _ _ _ P =>
  ⟨quotPart_divQ_add P, quotPart_divQ,
    fun r s => (MPoly.totalDegree_toMv_le _).trans (degree_divQ_le P r s)⟩

/-! ## `H(Y)`, the errors, the defect and the quotients -/

/-- The executable `H`, errors and defect are Figure 3's, for a CCS with every `|S_j| ≤ d`, with
`Φ = ∑_i pow_i(β) f_{u,i}` and `f_u = homogAt d u f`: as `MvPolynomial`s in `Y_0, …, Y_k`,
`execH = H = Φ(∑_j L_j(Y) ω_j)` and `execDefect = H − ∑_j L_j e_j`, Theorem 1's defect; and
`execPhi` is `Φ`. -/
def ExecHIsBootH : Prop :=
  ∀ (R : Type u) [CommRing R] (n nM mRP m t k d : ℕ) (ccs : CCS R n nM (Fin mRP ⊕ Fin m)),
    (∀ T ∈ ccs.terms, T.S.length ≤ d) →
    ∀ (u : R) (β : Fin t → R) (ω : Fin (k + 1) → Fin mRP ⊕ Fin m → R),
      let Φ := bootPhi β fun i => homogAt d u (ccs.toMvPoly i)
      (execH ccs d u β ω).toMv = bootH Φ ω ∧ (∀ z, execPhi ccs d u β z = eval z Φ) ∧
        (execDefect ccs d u β ω).toMv = bootDefect Φ ω

theorem execHIsBootH : ExecHIsBootH.{u} := by
  intro R _ n nM mRP m t k d ccs hd u β ω Φ
  have hd' := (ccs.degree_le_iff d).mpr hd
  exact ⟨toMv_execH ccs hd' u β ω, fun z => execPhi_eq ccs hd' u β z,
    toMv_execDefect ccs hd' u β ω⟩

/-- The honest prover's quotients. Divided by the executable algorithm, the defect
`P = H − ∑_j L_j e_j` of the digits `ω_j = (x_j, w_j)` has quotients `K_rs` with
`∑_{r ≤ s} Z_rs K_rs = bootDefect Φ ω = ∑_{r ≤ s} Z_rs divQuot_rs`, as `MvPolynomial`s, and
`deg K_rs ≤ d − 2`. The message sends their slices; the slice of its quotient part is that of
`bootHonest`'s. -/
def ExecQuotients : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n nM t k d : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (ccs : CCS R n nM (Fin mRP ⊕ Fin m)) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R),
    (∀ T ∈ ccs.terms, T.S.length ≤ d) →
    let Φ := bootPhi inp.β fun i => homogAt d inp.u (ccs.toMvPoly i)
    let ω : Fin (k + 1) → Fin mRP ⊕ Fin m → R := fun j => Sum.elim (xs j) (ws j)
    let K := fun r s => (divQ (execDefect ccs d inp.u inp.β ω) r s).toMv
    quotPart K = bootDefect Φ ω ∧ quotPart K = quotPart (divQuot (bootDefect Φ ω)) ∧
      (∀ r s, (K r s).totalDegree ≤ d - 2) ∧
      aeval (Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R)
          (quotPart (execBootHonest A ccs d inp xs ws).toBootMsg.K) =
        aeval (Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R)
          (quotPart (bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i)) xs ws).K)

theorem execQuotients : ExecQuotients.{u} := by
  intro R _ κ m mRP n nM t k d A ccs inp xs ws hd Φ ω K
  have hd' := (ccs.degree_le_iff d).mpr hd
  have hK : quotPart K = bootDefect Φ ω := quotPart_execDefect ccs hd' inp.u inp.β ω
  refine ⟨hK, hK.trans (quotPart_divQuot (bootDefect_mem _ _)).symm, fun r s => ?_,
    sliceOne_quotPart_execBootHonest A hd' inp xs ws⟩
  have h1 := MPoly.totalDegree_toMv_le (divQ (execDefect ccs d inp.u inp.β ω) r s)
  have h2 := degree_divQ_le (execDefect ccs d inp.u inp.β ω) r s
  have h3 := degree_execDefect_le ccs d inp.u inp.β ω
  show (divQ (execDefect ccs d inp.u inp.β ω) r s).toMv.totalDegree ≤ d - 2
  omega

/-! ## The verifier and the honest prover -/

/-- The executable verifier is Figure 3's on DR-001's accumulator, for every message in v1's
format. Read as `BootMsg` `M` (the quotients `K_rs(Y_1, …, Y_k)` in `Y_0, …, Y_k`, and
`K_00 = 0`), the message passes the degree check `deg K_rs ≤ d − 2`; `execBootChecks` decides
`bootChecks`, whose `D` check has ERR-PGL-004's sign; and `execBootVerifier` is
`hbootVerifier`. -/
def ExecBootVerifierAgrees : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (κ mRP t k d : ℕ) (b : R) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : ExecBootMsg R κ k (d - 2)) (y : Fin k → R),
    let K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R := fun r s =>
      if r = 0 ∧ s = 0 then 0 else rename Fin.succ (msg.K r s).toMv
    let M : BootMsg R κ k := ⟨msg.cms, msg.es, K⟩
    (∀ r s, (K r s).totalDegree ≤ d - 2) ∧
      (execBootChecks d b inp.toAccInst msg = true ↔ bootChecks d b inp.toAccInst M) ∧
      execBootVerifier inp xs msg y = hbootVerifier inp xs M y

theorem execBootVerifierAgrees : ExecBootVerifierAgrees.{u} :=
  fun _ _ _ _ _ _ _ d b inp xs msg y =>
    ⟨totalDegree_toBootMsg_le msg, execBootChecks_iff d b inp.toAccInst msg,
      execBootVerifier_eq inp xs msg y⟩

/-- The executable honest prover is Figure 3's, for a CCS with every `|S_j| ≤ d`: its
commitments and errors are `bootHonest`'s, and its message has `bootHonest`'s checks and
outputs. -/
def ExecBootHonestAgrees : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n nM t k d : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (ccs : CCS R n nM (Fin mRP ⊕ Fin m)) (b : R) (inp : HAccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R) (y : Fin k → R),
    (∀ T ∈ ccs.terms, T.S.length ≤ d) →
    let H := bootHonest A inp.β (fun i => homogAt d inp.u (ccs.toMvPoly i)) xs ws
    let E := (execBootHonest A ccs d inp xs ws).toBootMsg
    E.cms = H.cms ∧ E.es = H.es ∧
      (bootChecks d b inp.toAccInst E ↔ bootChecks d b inp.toAccInst H) ∧
      hbootVerifier inp xs E y = hbootVerifier inp xs H y

theorem execBootHonestAgrees : ExecBootHonestAgrees.{u} := by
  intro R _ κ m mRP n nM t k d A ccs b inp xs ws y hd H E
  have hd' := (ccs.degree_le_iff d).mpr hd
  exact ⟨rfl, execBootHonest_es hd' A inp xs ws, bootChecks_execBootHonest_iff A hd' b inp xs ws,
    hbootVerifier_execBootHonest A hd' inp xs ws y⟩

/-- Completeness of the executable boot (`hboot_complete`). Take a norm model, a challenge set `C`
with `T ≥ 1`, a key `A` and a CCS with every `|S_j| ≤ d`. From an accumulator in the homogenized
relation and digits `x = ∑_j b^j x_j`, `w = ∑_j b^j w_j` with every `‖w_j‖ ≤ b − 1`, the honest
message passes `execBootChecks`, and at every `y_1, …, y_k ∈ C` the output with the witness
`∑_j L_j(1, y) w_j` lies in the homogenized relation with bound `(2Tk + 1)(b − 1)`. -/
def ExecBootComplete : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n nM t k d b γ' : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (ccs : CCS R n nM (Fin mRP ⊕ Fin m)) (inp : HAccInst R κ mRP t) (w : Fin m → R)
    (xs : Fin (k + 1) → Fin mRP → R) (ws : Fin (k + 1) → Fin m → R),
    1 ≤ Ch.T → (∀ T ∈ ccs.terms, T.S.length ≤ d) →
    HAccRel N A ccs.toMvPoly d γ' 1 inp ⟨w, 1⟩ →
    ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x →
    ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w → (∀ j, N.vecNorm (ws j) ≤ b - 1) →
    execBootChecks d (b : R) inp.toAccInst (execBootHonest A ccs d inp xs ws) = true ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        HAccRel N A ccs.toMvPoly d ((2 * Ch.T * k + 1) * (b - 1)) 1
          (execBootVerifier inp xs (execBootHonest A ccs d inp xs ws) y)
          ⟨fun c => ∑ j : Fin (k + 1), lagrAt (fig2Point y) j * ws j c, 1⟩

theorem execBootComplete : ExecBootComplete.{u} := by
  intro R _ _ N Ch κ m mRP n nM t k d b γ' A ccs inp w xs ws hT hd hacc hxs hws hnorm
  exact exec_boot_complete Ch hT ((ccs.degree_le_iff _).mpr hd) hacc hxs hws hnorm

/-- The boot step of a schedule. For a scheme whose constraints are a CCS with every `|S_j| ≤ d`,
`Scheme.checks` at a boot is `execBootChecks` on the honest message from the scheme's digit maps,
and `Scheme.step` is `execBootStep`. Over `RqC q μ`, the signed digits `RqC.vecDigits b (k + 1)`
are correct digit maps up to every `γ` with `γ + 1 ≤ b^{k+1}` (ERR-PGL-011). -/
def ExecBootSchedule : Prop :=
  (∀ (R : Type u) [CommRing R] [DecidableEq R] (κ m mRP n nM t k : ℕ)
    (S : Scheme R κ m mRP n k) (ccs : CCS R n nM (Fin mRP ⊕ Fin m)) (st : AccState R κ m mRP t)
    (y : Fin k → R), S.f = ccs.toMvPoly → (∀ T ∈ ccs.terms, T.S.length ≤ S.d) →
      (execBootChecks S.d (S.b : R) st.inst.toAccInst
          (execBootHonest S.A ccs S.d st.inst (S.xDigits st.inst.x) (S.wDigits st.w)) = true ↔
        S.checks st (.boot y)) ∧
      execBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits st y = S.step st (.boot y)) ∧
    ∀ (q μ : ℕ) [Fact (1 < q)] [NeZero μ] (κ m mRP n k γ : ℕ) (S : Scheme (RqC q μ) κ m mRP n k),
      S.wDigits = RqC.vecDigits S.b (k + 1) → S.xDigits = RqC.vecDigits S.b (k + 1) →
      γ + 1 ≤ S.b ^ (k + 1) → S.DigitsCorrect (rqcNorm q μ) γ

theorem execBootSchedule : ExecBootSchedule.{u} := by
  refine ⟨fun R _ _ κ m mRP n nM t k S ccs st y hf hd => ?_,
    fun q μ _ _ κ m mRP n k γ S hw hx hb => digitsCorrect_vecDigits S hw hx hb⟩
  exact ⟨execBootChecks_scheme_iff S hf ((ccs.degree_le_iff _).mpr hd) st y,
    execBootStep_eq S hf ((ccs.degree_le_iff _).mpr hd) st y⟩

/-! ## DR-004: sub-digits, their commitments and the recombination check -/

/-- Balanced sub-digits. For `s > 0`, `s` balanced base-`B_s` digits of an integer recompose it;
with `0 < B_s ≤ 2B_d + 1` and `|x| ≤ B_d ∑_{i<s} B_s^i`, each lies in `[−B_d, B_d]`. In `RqC q N`
the coefficient-wise sub-digits recompose every element and, for `‖x‖_∞ ≤ B_d ∑_{i<s} B_s^i`,
have `‖x_i‖_∞ ≤ B_d`. So `RqC.vecSubDigits` is a correct sub-digit map of `RScheme` when
`b − 1 ≤ B_d ∑_{i<s} B_s^i`, which holds at `Params.v1Boot`: `303 ≤ 12 · 26`. -/
def BalancedSubDigits : Prop :=
  (∀ (Bs Bd s : ℕ) (x : ℤ),
    ∑ i : Fin (s + 1), (Bs : ℤ) ^ (i : ℕ) * balDigit Bs Bd (s + 1) x i = x) ∧
  (∀ (Bs Bd s : ℕ) (x : ℤ), 0 < Bs → Bs ≤ 2 * Bd + 1 →
    |x| ≤ Bd * ∑ i ∈ range s, (Bs : ℤ) ^ i → ∀ i, |balDigit Bs Bd s x i| ≤ Bd) ∧
  (∀ (q μ : ℕ) [Fact (1 < q)] [NeZero μ] (Bs Bd s : ℕ) (x : RqC q μ),
    ∑ i : Fin (s + 1), (Bs : RqC q μ) ^ (i : ℕ) * RqC.subDigits Bs Bd (s + 1) x i = x) ∧
  (∀ (q μ : ℕ) [NeZero q] (Bs Bd s : ℕ) (x : RqC q μ), 0 < Bs → Bs ≤ 2 * Bd + 1 →
    RqC.infNorm x ≤ Bd * ∑ i ∈ range s, Bs ^ i →
    ∀ i, RqC.infNorm (RqC.subDigits Bs Bd s x i) ≤ Bd) ∧
  (∀ (q μ : ℕ) [Fact (1 < q)] [NeZero μ] (κ m mRP n k : ℕ) (Path Prover : Type v) (nD : ℕ)
    (S : RScheme (RqC q μ) κ m mRP n k Path Prover nD),
    S.sDigits = RqC.vecSubDigits S.Bs S.Bd S.s → 0 < S.s → 0 < S.Bs → S.Bs ≤ 2 * S.Bd + 1 →
    S.b - 1 ≤ S.Bd * ∑ i ∈ range S.s, S.Bs ^ i → S.SubDigitsCorrect (rqcNorm q μ)) ∧
  Params.v1Boot.b - 1 ≤ Params.v1Boot.Bd * ∑ i ∈ range Params.v1Boot.s, Params.v1Boot.Bs ^ i

theorem balancedSubDigits : BalancedSubDigits.{v} :=
  ⟨sum_balDigit, fun _ _ _ _ hBs0 hBs hx i => abs_balDigit_le hBs0 hBs hx i,
    fun _ _ _ _ Bs Bd s x => RqC.sum_subDigits Bs Bd s x,
    fun _ _ _ _ _ _ _ hBs0 hBs hx i => RqC.infNorm_subDigits_le hBs0 hBs hx i,
    fun _ _ _ _ _ _ _ _ _ _ _ _ S hsd hs hBs0 hBs hBd =>
      subDigitsCorrect_vecSubDigits S hsd hs hBs0 hBs hBd, by decide⟩

/-- DR-004's repaired boot, for a scheme whose constraints are a CCS with every `|S_j| ≤ d`. The
pending sub-digits `(A w_{j,i}, w_{j,i})`, digit by digit, are `RScheme.subPend`'s; the
recombination check decides that there are `(k + 1)s` commitments with
`∑_{i<s} B_s^i t_{j,i} = t_j` (`recombine`); `execRBootChecks` decides `RScheme.checks` at a boot,
and `execRBootStep` is `RScheme.step` there. -/
def RepairedBootAgrees : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (κ m mRP n nM t k : ℕ) (Path Prover : Type v)
    (nD : ℕ) (S : RScheme R κ m mRP n k Path Prover nD) (ccs : CCS R n nM (Fin mRP ⊕ Fin m))
    (st : RState R κ m mRP t) (y : Fin k → R),
    (∀ (sub : List (Fin κ → R)) (cms : Fin (k + 1) → Fin κ → R),
      execRecombineCheck S.Bs S.s sub cms = true ↔ sub.length = (k + 1) * S.s ∧
        ∀ j : Fin (k + 1), ∑ i : Fin S.s, (S.Bs : R) ^ (i : ℕ) • sub.getD (j * S.s + i) 0 = cms j) ∧
    execSubPend S.A (S.subDigits st.w) = S.subPend st.w ∧
    (S.f = ccs.toMvPoly → (∀ T ∈ ccs.terms, T.S.length ≤ S.d) →
      (execRBootChecks S.d S.b S.Bs S.s st.inst.toAccInst
          (execBootHonest S.A ccs S.d st.inst (S.xDigits st.inst.x) (S.wDigits st.w))
          (execSubCms S.A (S.subDigits st.w)) = true ↔ S.checks st (.boot y)) ∧
        execRBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits S.sDigits st y = S.step st (.boot y))

theorem repairedBootAgrees : RepairedBootAgrees.{u, v} := by
  intro R _ _ κ m mRP n nM t k Path Prover nD S ccs st y
  exact ⟨fun sub cms => execRecombineCheck_iff S.Bs S.s sub cms, execSubPend_eq S st.w,
    fun hf hd => ⟨execRBootChecks_iff S hf ((ccs.degree_le_iff _).mpr hd) st y,
      execRBootStep_eq S hf ((ccs.degree_le_iff _).mpr hd) st y⟩⟩

/-- Completeness of the executable repaired boot (`RScheme.step_boot_complete`): from a valid
accumulator with bound at most `γ`, digit maps correct up to `γ`, a correct sub-digit map and
challenges from `C` with `1 ≤ T_C ≤ T`, `execRBootChecks` accepts, the output is valid with bound
`γ_boot`, and `(k + 1)s` sub-digits are left pending, each opening its commitment with norm at most
`B_d`. -/
def RepairedBootComplete : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n nM t k γ : ℕ) (Path Prover : Type v) (nD : ℕ)
    (S : RScheme R κ m mRP n k Path Prover nD) (ccs : CCS R n nM (Fin mRP ⊕ Fin m))
    (st : RState R κ m mRP t) (y : Fin k → R),
    S.f = ccs.toMvPoly → (∀ T ∈ ccs.terms, T.S.length ≤ S.d) → 1 ≤ Ch.T → Ch.T ≤ S.T →
    S.DigitsCorrect N γ → S.SubDigitsCorrect N → S.toScheme.Valid N st.toAccState →
    st.bound ≤ γ → (∀ j, y j ∈ Ch.C) →
    execRBootChecks S.d S.b S.Bs S.s st.inst.toAccInst
        (execBootHonest S.A ccs S.d st.inst (S.xDigits st.inst.x) (S.wDigits st.w))
        (execSubCms S.A (S.subDigits st.w)) = true ∧
      S.Valid N (execRBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits S.sDigits st y) ∧
      (execRBootStep S.A ccs S.d S.b S.T S.wDigits S.xDigits S.sDigits st y).pend.length =
        (k + 1) * S.s

theorem repairedBootComplete : RepairedBootComplete.{u, v} := by
  intro R _ _ N Ch κ m mRP n nM t k γ Path Prover nD S ccs st y hf hd hT1 hT hdig hsub hs hb hy
  obtain ⟨h1, h2, h3, -⟩ := exec_rboot_complete S hf ((ccs.degree_le_iff _).mpr hd) Ch hT1 hT
    hdig hsub hs hb hy
  exact ⟨h1, h2, h3⟩

/-- The sub-digit claims and E2's fold. A claim enters DR-001's fold as `(t_{j,i}, (x_RP, 0))`:
the range proof's output `x_RP` with the selector `0` appended, which is `V.withSel 0`'s output.
On the gated system the selector `0` cancels the rows of `f`, so only the range proof's rows must
vanish. E2's executable fold of a claim is `RScheme.dfoldAcc` when the sub-digit's witness
satisfies the rows, and from a valid accumulator, a sub-digit that opens its commitment with norm
at most `B_d` and `V_d` complete for sub-digit claims, at `c ∈ C` it is valid with bound
`γ + T B_d` and passes E2's `execAccepts`. -/
def SubDigitClaims : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (κ m mRP n nM t k : ℕ) (Path Prover : Type v)
    (nD : ℕ) (S : RScheme R κ m (mRP + 1) n k Path Prover nD)
    (V : RangeVerifier R κ m mRP nD Path Prover) (ccs : CCS R n nM (Fin (mRP + 1) ⊕ Fin m)),
    S.Vd = V.withSel 0 → S.f = ccs.toMvPoly → (∀ T ∈ ccs.terms, T.S.length ≤ S.d) →
    ∀ (a : AccState R κ m (mRP + 1) t) (cm : Fin κ → R) (wd : Fin m → R) (ρ : Path) (δ α c : R),
      let xRP := V.xRP cm (S.hd cm wd) ρ
      (dclaim cm xRP).x (Fin.last mRP) = 0 ∧ (∀ i, (dclaim cm xRP).x i.castSucc = xRP i) ∧
        S.dfoldInput a cm wd ρ = ⟨a.inst, fun _ => dclaim cm xRP⟩ ∧
        ((∀ i, ccs.eval (Sum.elim (dclaim cm xRP).x wd) i = 0) →
          execDFold ccs S.d S.T S.Bd a cm wd xRP δ α c = S.dfoldAcc a cm wd ρ δ α c) ∧
        ∀ (N : NormModel R) (Ch : ChallengeSet N), Ch.T ≤ S.T →
          S.Vd.CompleteFor S.hd N S.A ![] S.f S.Bd → S.toScheme.Valid N a →
          S.A *ᵥ wd = cm → N.vecNorm wd ≤ S.Bd → c ∈ Ch.C →
          S.Vd.accepts cm (S.hd cm wd) ρ ∧
            S.toScheme.Valid N (execDFold ccs S.d S.T S.Bd a cm wd xRP δ α c) ∧
            execAccepts (ccs.rowEval S.d) S.A (execDFold ccs S.d S.T S.Bd a cm wd xRP δ α c).inst
              (execDFold ccs S.d S.T S.Bd a cm wd xRP δ α c).w = true

theorem subDigitClaims : SubDigitClaims.{u, v} := by
  intro R _ _ κ m mRP n nM t k Path Prover nD S V ccs hV hf hd a cm wd ρ δ α c xRP
  have hd' := (ccs.degree_le_iff _).mpr hd
  refine ⟨Fin.snoc_last (α := fun _ => R) _ _, fun i => Fin.snoc_castSucc (α := fun _ => R) _ _ _,
    dfoldInput_withSel S hV a cm wd ρ, fun hz => execDFold_eq S hV hf hd' a cm wd ρ δ α c hz,
    fun N Ch hT hVd ha hA hn hc => exec_dfold_complete S hV hf hd' Ch hT hVd ha ⟨hA, hn⟩ ρ δ α hc⟩

/-- On the gated system of `f` and a range proof's rows, a sub-digit claim's rows vanish exactly
when the range proof's rows do: the selector `0` cancels the rows of `f`. -/
def GatedClaimRows : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP nF nRP nM : ℕ) (Path Prover : Type v)
    (V : RangeVerifier R κ m mRP nRP Path Prover) (f : Fin nF → MvPolynomial (Fin m) R)
    (ccs : CCS R (nF + nRP) nM (Fin (mRP + 1) ⊕ Fin m)), ccs.toMvPoly = V.gated f →
    ∀ (cm : Fin κ → R) (xRP : Fin mRP → R) (wd : Fin m → R),
      (∀ i, ccs.eval (Sum.elim (dclaim cm xRP).x wd) i = 0) ↔
        ∀ i, eval (Sum.elim xRP wd) (V.fRP i) = 0

theorem gatedClaimRows : GatedClaimRows.{u, v} :=
  fun _ _ _ _ _ _ _ _ _ _ V f _ hG cm xRP wd => eval_gated_dclaim_iff V f hG cm xRP wd

/-! ## The deferred boot's constants and helpers at v1's ring -/

instance : Fact (1 < Export.q) := ⟨by decide⟩

/-- The deferred boot's homogenization degree, `Params.v1Boot.foldDegree`. -/
def bootD : ℕ := 25

/-- The deferred boot's signed-digit base `b = 304`, `Params.v1Boot.b`. -/
def bootB : ℕ := 304

/-- DR-004 at the deferred boot's profile: `s = 2` sub-digits per digit. -/
def subS : ℕ := 2

/-- DR-004 at the deferred boot's profile: sub-digit base `B_s = 25`. -/
def subBs : ℕ := 25

/-- DR-004 at the deferred boot's profile: sub-digit norm bound `B_d = 12`. -/
def subBd : ℕ := 12

theorem bootParams_eq_v1 :
    bootD = Params.v1Boot.foldDegree ∧ 1 + 1 = Params.v1Boot.k' ∧ subS = Params.v1Boot.s ∧
      subBs = Params.v1Boot.Bs ∧ subBd = Params.v1Boot.Bd ∧ bootB = Params.v1Boot.b := by
  refine ⟨?_, rfl, rfl, rfl, rfl, rfl⟩
  exact Params.v1Boot_shape.2.2.2.2.2.1.symm

/-- ExecFold's R1CS over `(x_0, x_1; w_0, w_1)`: `w_0 · w_0 = w_1` and
`(w_1 + x_0) · w_0 = x_1`. -/
def bootR1CS : CCS Export.R 2 3 (Fin 2 ⊕ Fin 2) :=
  CCS.r1cs [⟨0, .inr 0, 1⟩, ⟨1, .inr 1, 1⟩, ⟨1, .inl 0, 1⟩] [⟨0, .inr 0, 1⟩, ⟨1, .inr 0, 1⟩]
    [⟨0, .inr 1, 1⟩, ⟨1, .inl 1, 1⟩]

/-- The quotients the format sends, `r ≤ s` and `(r, s) ≠ (0, 0)`, in lexicographic order. -/
def quotPairs (k : ℕ) : List (Fin (k + 1) × Fin (k + 1)) :=
  (List.finRange (k + 1)).flatMap fun r =>
    ((List.finRange (k + 1)).filter fun s => decide (r ≤ s ∧ ¬(r = 0 ∧ s = 0))).map fun s => (r, s)

/-- `max_c ‖v_c‖_∞`. -/
def vecInfNorm {m : ℕ} (v : Fin m → Export.R) : ℕ :=
  (List.ofFn fun c => RqC.infNorm (v c)).foldr max 0

/-- Figure 3's `D` check with the printed sign, `∑_j b^j e_j = e + Q(D)` (ERR-PGL-004). -/
def printedDCheck {κ mRP t k D : ℕ} (bb : Export.R) (inp : AccInst Export.R κ mRP t)
    (msg : ExecBootMsg Export.R κ k D) : Bool :=
  decide (∑ j : Fin (k + 1), bb ^ (j : ℕ) * msg.es j =
    inp.e + execQuot (bootPoint bb (k + 1)) msg.K)

/-- The message with every quotient negated: what a prover that follows the printed `D` check
sends. -/
def negQuot {κ k D : ℕ} (msg : ExecBootMsg Export.R κ k D) : ExecBootMsg Export.R κ k D :=
  { msg with K := fun r s => ⟨(msg.K r s).coeffs.map fun a => -a⟩ }

/-! ## v1's message format -/

/-- v1's boot message, besides its commitments, has `Params.v1Boot.bootMsgs = 50` ring elements: the
`Params.v1Boot.bootQuotients = 2` quotients `(r, s) = (0, 1), (1, 1)`, each of
`Params.v1Boot.bootQuotCoeffs = binom(k' − 1 + d − 2, k' − 1) = 24` coefficients on `monos 1 23`, and
the `k' = 2` errors. The constants the `#guard` runs below use are the deferred boot's profile's. -/
def V1BootFormat : Prop :=
  (monos (Params.v1Boot.k' - 1) (Params.v1Boot.foldDegree - 2)).length = Params.v1Boot.bootQuotCoeffs ∧
    quotPairs 1 = [(0, 1), (1, 1)] ∧
    (quotPairs 1).length = Params.v1Boot.bootQuotients ∧
    (quotPairs 1).length * (monos 1 23).length + 2 = Params.v1Boot.bootMsgs ∧
    bootD = Params.v1Boot.foldDegree ∧ subS = Params.v1Boot.s ∧
    subBs = Params.v1Boot.Bs ∧ subBd = Params.v1Boot.Bd

theorem v1BootFormat : V1BootFormat := by
  obtain ⟨hD, -, hS, hBs, hBd, -⟩ := bootParams_eq_v1
  refine ⟨length_monos _ _, by decide, by decide, ?_, hD, hS, hBs, hBd⟩
  rw [length_monos]
  decide

/-! ## The toy `f(w) = w² − w` over `ZMod 11` -/

/-- The toy accumulator at `d = 2`: `t = A w` with `w = 5`, no `x_RP`, no `β`, slack `u = 3`, and
`e = f^h(3, 5) = 5² − 3 · 5 = 10`. -/
def toyAcc : HAccInst (ZMod 11) 1 0 0 := ⟨⟨![5], ![], ![], 10⟩, 3⟩

/-- The same at `d = 3`: `e = f^h(3, 5) = 3 · 5² − 3² · 5 = 8`. -/
def toyAcc3 : HAccInst (ZMod 11) 1 0 0 := ⟨⟨![5], ![], ![], 8⟩, 3⟩

def toyW : Fin 1 → ZMod 11 := ![5]

def toyXs : Fin 2 → Fin 0 → ZMod 11 := fun _ => ![]

/-- The digits `5 = 2 + 3 · 1` in base `b = 3`. -/
def toyWs : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]

def toyMsg : ExecBootMsg (ZMod 11) 1 1 (2 - 2) :=
  execBootHonest Counterexamples.toyA ExecFold.toyCCS 2 toyAcc toyXs toyWs

def toyMsg3 : ExecBootMsg (ZMod 11) 1 1 (3 - 2) :=
  execBootHonest Counterexamples.toyA ExecFold.toyCCS 3 toyAcc3 toyXs toyWs

/-- PGL-Boot on the toy of `tests/Paper/Counterexamples.lean` (h), `f(w) = w² − w` over `ZMod 11`
with `A = I`, `C = {−1, 0, 1}` (`T = 1`), `b = 3` and `k' = 2`. At `d = 2` the honest message is
`t = (2, 1)`, `e_j = f^h(3, w_j) = (9, 9)`, and on the slice `y_0 = 1` the quotients
`K_01 = 2 w_0 w_1 − 2 w_1² = 2` and `K_11 = w_1² = 1`, constants since `d − 2 = 0`. `execBootChecks`
accepts it, and at every `y_1 ∈ C` the output passes `execAccepts` with the witness
`w_0 + (y_1 − 1) w_1`, and lies in the homogenized relation with bound `(2Tk + 1)(b − 1) = 6`. At
`d = 3` the quotients are `u K` on `1, Y_1`, `(6, 0)` and `(3, 0)`, and `execBootChecks` accepts. -/
def ToyBoot : Prop :=
  toyMsg.cms = ![![2], ![1]] ∧ toyMsg.es = ![9, 9] ∧ (toyMsg.K 0 1).coeffs = [2] ∧
    (toyMsg.K 1 1).coeffs = [1] ∧ execBootChecks 2 3 toyAcc.toAccInst toyMsg = true ∧
    (∀ y : Fin 1 → ZMod 11, y 0 ∈ Counterexamples.toyC.C →
      execAccepts (ExecFold.toyCCS.rowEval 2) Counterexamples.toyA (execBootVerifier toyAcc toyXs toyMsg y)
          (combAt (fig2Point y) toyWs) = true ∧
        HAccRel Counterexamples.toyNorm Counterexamples.toyA ExecFold.toyCCS.toMvPoly 2
          ((2 * Counterexamples.toyC.T * 1 + 1) * (3 - 1)) 1
          (execBootVerifier toyAcc toyXs toyMsg y) ⟨combAt (fig2Point y) toyWs, 1⟩) ∧
    (toyMsg3.K 0 1).coeffs = [6, 0] ∧ (toyMsg3.K 1 1).coeffs = [3, 0] ∧
    execBootChecks 3 3 toyAcc3.toAccInst toyMsg3 = true

theorem toyBoot : ToyBoot := by
  have hd : ExecFold.toyCCS.degree ≤ 2 := by decide
  have hacc : HAccRel Counterexamples.toyNorm Counterexamples.toyA ExecFold.toyCCS.toMvPoly 2 5 1
      toyAcc ⟨toyW, 1⟩ := by
    obtain ⟨hA, he⟩ := (execAccepts_iff (CCS.denotes hd) Counterexamples.toyA toyAcc toyW).mp (by decide)
    exact ⟨by decide, hA, Counterexamples.toyNorm.vecNorm_le_iff.mpr (by decide), he⟩
  have hws : ∑ j : Fin 2, ((3 : ℕ) : ZMod 11) ^ (j : ℕ) • toyWs j = toyW := by decide
  have hxs : ∑ j : Fin 2, ((3 : ℕ) : ZMod 11) ^ (j : ℕ) • toyXs j = toyAcc.x := by decide
  have hnorm : ∀ j, Counterexamples.toyNorm.vecNorm (toyWs j) ≤ 3 - 1 := fun j =>
    Counterexamples.toyNorm.vecNorm_le_iff.mpr (by revert j; decide)
  obtain ⟨-, hout⟩ := exec_boot_complete (b := 3) Counterexamples.toyC (by decide) hd hacc hxs hws
    hnorm
  have hy : ∀ c ∈ Counterexamples.toyC.C, execAccepts (ExecFold.toyCCS.rowEval 2) Counterexamples.toyA
      (execBootVerifier toyAcc toyXs toyMsg fun _ => c) (combAt (fig2Point fun _ => c) toyWs) =
        true := by decide
  refine ⟨by decide, by decide, by decide, by decide, by decide, fun y hy0 => ⟨?_, ?_⟩, by decide,
    by decide, by decide⟩
  · have hy' : y = fun _ => y 0 := funext fun i => by rw [Subsingleton.elim i 0]
    rw [hy']
    exact hy _ hy0
  · exact hout y fun j => by rw [Subsingleton.elim j 0]; exact hy0

/-- ERR-PGL-004 on the toy. A prover that follows the printed `D` check
`∑_j b^j e_j = e + Q(D)` sends the quotients negated, `K_01 = −2` and `K_11 = −1`. Its message
passes the printed check and `execBootChecks` rejects it. The honest message fails the printed
check, since `Q(D) = K_01 · Z_01(D) + K_11 · Z_11(D) = 2 · 3 + 1 · 12 = 7 ≠ 0` at `D = (1, 4)`. -/
def ToyRejectsPrintedSign : Prop :=
  let neg : ExecBootMsg (ZMod 11) 1 1 0 :=
    { toyMsg with K := fun r s => ⟨(toyMsg.K r s).coeffs.map fun a => -a⟩ }
  let Q : ExecBootMsg (ZMod 11) 1 1 0 → ZMod 11 := fun msg =>
    eval (bootPoint 3 2) (quotPart msg.toBootMsg.K)
  (∑ j : Fin 2, (3 : ZMod 11) ^ (j : ℕ) * neg.es j = toyAcc.e + Q neg) ∧
    execBootChecks 2 3 toyAcc.toAccInst neg = false ∧
    (∑ j : Fin 2, (3 : ZMod 11) ^ (j : ℕ) * toyMsg.es j ≠ toyAcc.e + Q toyMsg) ∧ Q toyMsg = 7

theorem toyRejectsPrintedSign : ToyRejectsPrintedSign := by
  unfold ToyRejectsPrintedSign
  intro neg Q
  have hQ : ∀ msg : ExecBootMsg (ZMod 11) 1 1 0, Q msg = execQuot (bootPoint 3 2) msg.K :=
    fun msg => (execQuot_eq _ msg).symm
  rw [hQ, hQ]
  decide

/-- The toy's sub-digits of base `B_s = 3` with `B_d = 1` and `s = 2`, from the centred value. -/
def toySDigits : (Fin 1 → ZMod 11) → Fin 2 → Fin 1 → ZMod 11 :=
  fun w i c => (balDigit 3 1 2 (w c).valMinAbs i : ZMod 11)

def toySub : List (Fin 1 → ZMod 11) :=
  execSubCms Counterexamples.toyA fun j i => toySDigits (toyWs j) i

/-- DR-004 on the toy, with `B_s = 3`, `B_d = 1` and `s = 2`: the digits split as
`2 = −1 + 3 · 1` and `1 = 1 + 3 · 0`, so the sub-digit commitments are `(−1, 1, 1, 0)`, digit by
digit. The repaired check accepts them and rejects them with the first two swapped or with one
missing. -/
def ToyRepairedBoot : Prop :=
  toySub = [![-1], ![1], ![1], ![0]] ∧
    execRBootChecks 2 3 3 2 toyAcc.toAccInst toyMsg toySub = true ∧
    execRBootChecks 2 3 3 2 toyAcc.toAccInst toyMsg [![1], ![-1], ![1], ![0]] = false ∧
    execRBootChecks 2 3 3 2 toyAcc.toAccInst toyMsg toySub.dropLast = false

theorem toyRepairedBoot : ToyRepairedBoot := by
  unfold ToyRepairedBoot
  decide

/-! ## A boot at the deferred boot's profile -/

/-- v1's ring `RqC (2^64 − 59) 64`. -/
abbrev Rv := Export.R

def v1A : Matrix (Fin 2) (Fin 2) Rv :=
  RqC.ofRowMajor 2 2 [Export.mono 0 3, Export.mono 1 5, Export.const 7, Export.mono 31 (-2)]

/-- A witness with both digits nonzero: `90000 = 16 + 304 · 296` and `−91000`. -/
def v1W : Fin 2 → Rv := ![Export.const 90000, Export.mono 5 (-91000)]

def v1X : Fin 2 → Rv := ![1, Export.mono 2 9]

def v1Beta : Fin 1 → Rv := ![Export.mono 1 1]

def v1U : Rv := Export.const 2

def v1Acc : HAccInst Rv 2 2 1 :=
  ⟨⟨v1A *ᵥ v1W, v1X, v1Beta, execPhi bootR1CS bootD v1U v1Beta (Sum.elim v1X v1W)⟩, v1U⟩

def v1Xs : Fin 2 → Fin 2 → Rv := RqC.vecDigits bootB 2 v1X

def v1Ws : Fin 2 → Fin 2 → Rv := RqC.vecDigits bootB 2 v1W

def v1Msg : ExecBootMsg Rv 2 1 (bootD - 2) :=
  execBootHonest v1A bootR1CS bootD v1Acc v1Xs v1Ws

def v1Sub : List (Fin 2 → Rv) :=
  execSubCms v1A fun j i => RqC.vecSubDigits subBs subBd subS (v1Ws j) i

/-- A challenge of v1's set `[−2, 2]^64`: coefficient `t` is `(17 t mod 5) − 2`. -/
def v1Y : Fin 1 → Rv := ![RqC.ofFn fun t : Fin 64 => ofInt (((17 * t.val % 5 : ℕ) : ℤ) - 2)]

#guard execRBootChecks bootD bootB subBs subS v1Acc.toAccInst v1Msg v1Sub
#guard execAccepts (bootR1CS.rowEval bootD) v1A (execBootVerifier v1Acc v1Xs v1Msg v1Y)
  (combAt (fig2Point v1Y) v1Ws)
#guard !execBootChecks bootD (bootB : Rv) v1Acc.toAccInst (negQuot v1Msg)
#guard printedDCheck (bootB : Rv) v1Acc.toAccInst (negQuot v1Msg)
#guard !execRBootChecks bootD bootB subBs subS v1Acc.toAccInst v1Msg v1Sub.reverse
#guard RqC.isChallenge (v1Y 0)
#guard (List.finRange 2).all fun j => vecInfNorm (v1Ws j) ≤ bootB - 1
#guard (List.finRange 2).all fun j => (List.finRange 2).all fun i =>
  vecInfNorm (RqC.vecSubDigits subBs subBd subS (v1Ws j) i) ≤ subBd
#guard (v1Msg.K 0 1).coeffs.length == 24
#guard v1Sub.length == 4

/-! ## Axiom audit: targets and every theorem in `Foundations/Polynomials/Computation/MPoly.lean` and `Implementation/Folding/Boot/Computation/` -/

#audit_axioms ProtogaLattice.Tests.ExecBoot.mPolyToMv
#audit_axioms ProtogaLattice.Tests.ExecBoot.denseFormat
#audit_axioms ProtogaLattice.Tests.ExecBoot.divisionByZ
#audit_axioms ProtogaLattice.Tests.ExecBoot.execHIsBootH
#audit_axioms ProtogaLattice.Tests.ExecBoot.execQuotients
#audit_axioms ProtogaLattice.Tests.ExecBoot.execBootVerifierAgrees
#audit_axioms ProtogaLattice.Tests.ExecBoot.execBootHonestAgrees
#audit_axioms ProtogaLattice.Tests.ExecBoot.execBootComplete
#audit_axioms ProtogaLattice.Tests.ExecBoot.execBootSchedule
#audit_axioms ProtogaLattice.Tests.ExecBoot.balancedSubDigits
#audit_axioms ProtogaLattice.Tests.ExecBoot.repairedBootAgrees
#audit_axioms ProtogaLattice.Tests.ExecBoot.repairedBootComplete
#audit_axioms ProtogaLattice.Tests.ExecBoot.subDigitClaims
#audit_axioms ProtogaLattice.Tests.ExecBoot.gatedClaimRows
#audit_axioms ProtogaLattice.Tests.ExecBoot.v1BootFormat
#audit_axioms ProtogaLattice.Tests.ExecBoot.toyBoot
#audit_axioms ProtogaLattice.Tests.ExecBoot.toyRejectsPrintedSign
#audit_axioms ProtogaLattice.Tests.ExecBoot.toyRepairedBoot

-- Foundations.Polynomials.Computation.MPoly
#audit_axioms ProtogaLattice.Exec.Mono.coe_toFs
#audit_axioms ProtogaLattice.Exec.Mono.toFs_add
#audit_axioms ProtogaLattice.Exec.Mono.toFs_zero
#audit_axioms ProtogaLattice.Exec.Mono.toFs_single
#audit_axioms ProtogaLattice.Exec.Mono.sum_toFs
#audit_axioms ProtogaLattice.Exec.MPoly.foldr_max_le_iff
#audit_axioms ProtogaLattice.Exec.MPoly.degree_le_iff
#audit_axioms ProtogaLattice.Exec.MPoly.degree_add_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_C
#audit_axioms ProtogaLattice.Exec.MPoly.degree_sum_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_slice0_le
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_cons
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_zero
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_add
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_neg
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_sub
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_smul
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_C
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_one
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_X
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_map_mul
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_mul
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_sum
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_prod
#audit_axioms ProtogaLattice.Exec.MPoly.eval_toMv
#audit_axioms ProtogaLattice.Exec.MPoly.coeff_toMv
#audit_axioms ProtogaLattice.Exec.MPoly.totalDegree_toMv_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_neg_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_sub_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_smul_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_mul_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_X_le
#audit_axioms ProtogaLattice.Exec.MPoly.degree_prod_le
#audit_axioms ProtogaLattice.Exec.MPoly.toMv_slice0
#audit_axioms ProtogaLattice.Exec.mem_monos
#audit_axioms ProtogaLattice.Exec.nodup_monos
#audit_axioms ProtogaLattice.Exec.length_monos
#audit_axioms ProtogaLattice.Exec.DPoly.length_coeffs_ofMPoly
#audit_axioms ProtogaLattice.Exec.DPoly.eval_toMv
#audit_axioms ProtogaLattice.Exec.DPoly.degree_toMPoly_le
#audit_axioms ProtogaLattice.Exec.DPoly.totalDegree_toMv_le
#audit_axioms ProtogaLattice.Exec.DPoly.zip_map_self
#audit_axioms ProtogaLattice.Exec.DPoly.toMv_ofMPoly

-- Implementation.Folding.Boot.Computation.Divide
#audit_axioms ProtogaLattice.Exec.prod_map_flatMap
#audit_axioms ProtogaLattice.Exec.prod_monoVars
#audit_axioms ProtogaLattice.Exec.length_monoVars
#audit_axioms ProtogaLattice.Exec.pairwise_monoVars
#audit_axioms ProtogaLattice.Exec.sum_telescope
#audit_axioms ProtogaLattice.Exec.mem_telescope
#audit_axioms ProtogaLattice.Exec.sum_divMono
#audit_axioms ProtogaLattice.Exec.le_of_mem_divMono
#audit_axioms ProtogaLattice.Exec.quotPart_filterMap
#audit_axioms ProtogaLattice.Exec.ofCoeff_add
#audit_axioms ProtogaLattice.Exec.ofCoeff_ite
#audit_axioms ProtogaLattice.Exec.quotPart_divQ_add
#audit_axioms ProtogaLattice.Exec.quotPart_divQ
#audit_axioms ProtogaLattice.Exec.degree_divQ_le

-- Implementation.Folding.Boot.Computation.Basic
#audit_axioms ProtogaLattice.Exec.toMv_lagrP
#audit_axioms ProtogaLattice.Exec.degree_lagrP_le
#audit_axioms ProtogaLattice.Exec.lagrAt_eq
#audit_axioms ProtogaLattice.Exec.combAt_eq
#audit_axioms ProtogaLattice.Exec.homogAt_toMvPoly
#audit_axioms ProtogaLattice.Exec.eval_zero_homogAt_toMvPoly
#audit_axioms ProtogaLattice.Exec.toMv_rowLin
#audit_axioms ProtogaLattice.Exec.aeval_rowPoly_lagrange
#audit_axioms ProtogaLattice.Exec.toMv_rowH
#audit_axioms ProtogaLattice.Exec.toMv_execH
#audit_axioms ProtogaLattice.Exec.execPhi_eq
#audit_axioms ProtogaLattice.Exec.toMv_execDefect
#audit_axioms ProtogaLattice.Exec.degree_rowLin_le
#audit_axioms ProtogaLattice.Exec.degree_rowH_le
#audit_axioms ProtogaLattice.Exec.degree_execH_le
#audit_axioms ProtogaLattice.Exec.degree_execDefect_le
#audit_axioms ProtogaLattice.Exec.quotPart_execDefect
#audit_axioms ProtogaLattice.Exec.degree_slice0_divQ_le
#audit_axioms ProtogaLattice.Exec.execQuot_eq
#audit_axioms ProtogaLattice.Exec.totalDegree_toBootMsg_le
#audit_axioms ProtogaLattice.Exec.execBootChecks_iff
#audit_axioms ProtogaLattice.Exec.execBootVerifier_eq
#audit_axioms ProtogaLattice.Exec.sliceOne_quotPart
#audit_axioms ProtogaLattice.Exec.sliceOne_zPoly_zero
#audit_axioms ProtogaLattice.Exec.sliceOne_quotPart_execBootHonest
#audit_axioms ProtogaLattice.Exec.execBootHonest_es
#audit_axioms ProtogaLattice.Exec.eval_fig2Point_quotPart_execBootHonest
#audit_axioms ProtogaLattice.Exec.bootChecks_execBootHonest_iff
#audit_axioms ProtogaLattice.Exec.hbootVerifier_execBootHonest
#audit_axioms ProtogaLattice.Exec.exec_boot_complete
#audit_axioms ProtogaLattice.Exec.execBootChecks_scheme_iff
#audit_axioms ProtogaLattice.Exec.execBootStep_eq
#audit_axioms ProtogaLattice.Exec.digitsCorrect_vecDigits

-- Implementation.Folding.Boot.Computation.Repair
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_subDigits
#audit_axioms ProtogaLattice.Exec.RqC.infNorm_subDigits_le
#audit_axioms ProtogaLattice.Exec.RqC.sum_subDigits
#audit_axioms ProtogaLattice.Exec.RqC.sum_vecSubDigits
#audit_axioms ProtogaLattice.Exec.RqC.vecNorm_vecSubDigits_le
#audit_axioms ProtogaLattice.Exec.execRecombine_eq
#audit_axioms ProtogaLattice.Exec.execRecombineCheck_iff
#audit_axioms ProtogaLattice.Exec.execSubPend_eq
#audit_axioms ProtogaLattice.Exec.execSubCms_eq
#audit_axioms ProtogaLattice.Exec.execRBootChecks_iff
#audit_axioms ProtogaLattice.Exec.execRBootStep_eq
#audit_axioms ProtogaLattice.Exec.exec_rboot_complete
#audit_axioms ProtogaLattice.Exec.subDigitsCorrect_vecSubDigits
#audit_axioms ProtogaLattice.Exec.eval_gated_dclaim_iff
#audit_axioms ProtogaLattice.Exec.dfoldInput_withSel
#audit_axioms ProtogaLattice.Exec.execDFold_eq
#audit_axioms ProtogaLattice.Exec.exec_dfold_complete

#audit_axioms ProtogaLattice.Tests.ExecBoot.bootParams_eq_v1

end ProtogaLattice.Tests.ExecBoot
