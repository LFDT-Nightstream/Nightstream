import ProtogaLattice
import tests.Meta.AxiomAudit
import tests.Paper.Counterexamples

/-!
# DR-001's fold at `k = 1` as an executable reference

DR-002 item 5 (`paper/decisions/DR-002-v1-scope.md`) asks for an executable reference with proofs
that it computes the specified verifier and honest prover. The spec is DR-001's fold
(`Spec.Folding.SlackFold.Basic`) at `k = 1`, with the constraints of a CCS: `f_i = ccs.toMvPoly i`. The
executable side is the `Exec` layer (`UPoly`, `CCS`, `HFold`, `Transcript`).

Each `def … : Prop` states one claim and the `theorem` after it proves it. The targets name the
spec (`hfoldVerifier`, `hfoldHonest`, `HAccRel`, `FoldRel`, `HAccEq`, stated in Mathlib terms by
`tests/Paper/Claims.lean`) and the executable definitions they are about. The maps between the two are
written out: a CCS row as its polynomial, DR-001's homogenization as `∑_{l ≤ d} u^{d − l} f_l(z)`
over `Option σ` (whose variable `none` is `u`), and the round-3 message `g_1, …, g_{d−1}` as
`G(c) = ∑_a g_a c^a`.

The concrete runs are over `ZMod 11`, and the kernel checks them with `decide`:

* the toy of `tests/Paper/Counterexamples.lean`, section (h): one row `f(w) = w² − w`, `A = I`,
  `C = {−1, 0, 1}` with `T = 1`. An honest run passes, and the input that fools Figure 2
  (`HFoldRejectsCheat` in `tests/Paper/Claims.lean`) is rejected for every prover message;
* a two-row R1CS, `w_0 · w_0 = w_1` and `(w_1 + x_0) · w_0 = x_1`, where the public input
  `x_0 = 1` plays the constant. It is folded twice, at `d = 2` and `d = 3`.

`#guard` runs the same folds over v1's modulus `q = 2^64 − 59`.
-/

namespace ProtogaLattice.Tests.ExecFold

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Exec
open scoped Matrix

universe u v

/-! ## Polynomials, constraint systems, the fold and its transcript -/

/-- `UPoly`, a constant-first coefficient list, denotes the Mathlib polynomial with those
coefficients. That map carries `+`, `*` and scalar multiplication to Mathlib's, and Horner's rule
to `Polynomial.eval`. -/
def UPolyToPoly : Prop :=
  ∀ (R : Type u) [CommSemiring R] (p q : UPoly R) (a x : R),
    (∀ k, (UPoly.toPoly p).coeff k = p.coeffs.getD k 0) ∧
      UPoly.toPoly (p + q) = UPoly.toPoly p + UPoly.toPoly q ∧
      UPoly.toPoly (p * q) = UPoly.toPoly p * UPoly.toPoly q ∧
      UPoly.toPoly (a • p) = Polynomial.C a * UPoly.toPoly p ∧
      (UPoly.toPoly p).eval x = p.coeffs.foldr (fun b acc => b + x * acc) 0

theorem uPolyToPoly : UPolyToPoly.{u} := fun _ _ p q a x =>
  ⟨UPoly.coeff_toPoly p, UPoly.toPoly_add p q, UPoly.toPoly_mul p q, UPoly.toPoly_smul a p,
    UPoly.eval_toPoly x p⟩

/-- A CCS row and its executable evaluations, over any commutative ring. Row `i` is the
polynomial `f = ∑_j c_j ∏_{l ∈ S_j} (∑_{(i, col, v) ∈ M_l} v X_col)`. Then:
1. `toMvPoly` is that polynomial, `eval` computes `f(z)`, and `f(0) = 0`;
2. `deg f ≤ max_j |S_j|`;
3. if every `|S_j| ≤ d`, `evalH d u z i` computes `f^h(u, z)`, and `lineH d u₀ u₁ z₀ z₁ i` is the
   coefficient list of `c ↦ f^h(u₀ + c u₁, z₀ + c z₁)`. -/
def CCSSemantics : Prop :=
  ∀ (R : Type u) [CommRing R] (σ : Type v) (n s d : ℕ) (ccs : CCS R n s σ) (i : Fin n),
    let f : MvPolynomial σ R := (ccs.terms.map fun T => C T.coeff * (T.S.map fun l =>
      ((ccs.M l).map fun e => if e.row = i then C e.val * X e.col else 0).sum).prod).sum
    let fh : MvPolynomial (Option σ) R :=
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l f)
    ccs.toMvPoly i = f ∧ (∀ z : σ → R, ccs.eval z i = MvPolynomial.eval z f) ∧
      ccs.eval 0 i = 0 ∧ f.totalDegree ≤ (ccs.terms.map fun T => T.S.length).foldr max 0 ∧
      ((∀ T ∈ ccs.terms, T.S.length ≤ d) →
        (∀ (u : R) (z : σ → R), ccs.evalH d u z i = MvPolynomial.eval (Option.elim' u z) fh) ∧
        ∀ (u₀ u₁ : R) (z₀ z₁ : σ → R), UPoly.toPoly (ccs.lineH d u₀ u₁ z₀ z₁ i) =
          aeval (fun o => Polynomial.C (Option.elim' u₀ z₀ o) +
            Polynomial.X * Polynomial.C (Option.elim' u₁ z₁ o)) fh)

theorem ccsSemantics : CCSSemantics.{u, v} := by
  intro R _ σ n s d ccs i f fh
  refine ⟨rfl, fun z => (ccs.eval_toMvPoly z i).symm, ccs.eval_zero i,
    ccs.totalDegree_toMvPoly_le i, fun hd => ?_⟩
  have hd' := (ccs.degree_le_iff d).mpr hd
  exact ⟨fun u z => (ccs.eval_homogenize_toMvPoly hd' u z i).symm,
    fun u₀ u₁ z₀ z₁ => ccs.toPoly_lineH hd' u₀ u₁ z₀ z₁ i⟩

/-- R1CS as a CCS: `r1cs A B C` has row polynomial `(A z)_i (B z)_i − (C z)_i`, evaluates to it,
and has degree 2. -/
def R1CSAsCCS : Prop :=
  ∀ (R : Type u) [CommRing R] (σ : Type v) (n : ℕ) (Ma Mb Mc : List (Cell R n σ)) (i : Fin n),
    let row : List (Cell R n σ) → MvPolynomial σ R := fun M =>
      (M.map fun e => if e.row = i then C e.val * X e.col else 0).sum
    let rowAt : List (Cell R n σ) → (σ → R) → R := fun M z =>
      (M.map fun e => if e.row = i then e.val * z e.col else 0).sum
    (CCS.r1cs Ma Mb Mc).toMvPoly i = row Ma * row Mb - row Mc ∧
      (∀ z, (CCS.r1cs Ma Mb Mc).eval z i = rowAt Ma z * rowAt Mb z - rowAt Mc z) ∧
      (CCS.r1cs Ma Mb Mc).degree = 2

theorem r1csAsCCS : R1CSAsCCS.{u, v} := fun _ _ _ _ Ma Mb Mc i =>
  ⟨CCS.toMvPoly_r1cs Ma Mb Mc i, fun z => CCS.eval_r1cs Ma Mb Mc z i, CCS.degree_r1cs Ma Mb Mc⟩

/-- The executable verifier is DR-001's at `k = 1`. For every message `g_1, …, g_{d−1}`, the
polynomial `G(c) = ∑_a g_a c^a` passes DR-001's checks (degree at most `d`, no constant term, no
`c^d`), and the executable output is `hfoldVerifier` on `G` and the challenge `c`. -/
def ExecVerifierAgrees : Prop :=
  ∀ (R : Type u) [CommRing R] (κ mRP t d : ℕ) (inp : HFoldInput R κ mRP t 1) (δ α : R)
    (F : Fin t → R) (g : Fin (d - 1) → R) (c : R),
    let G : MvPolynomial (Fin 1) R := ∑ a : Fin (d - 1), C (g a) * X 0 ^ ((a : ℕ) + 1)
    (G.totalDegree ≤ d ∧ G.coeff 0 = 0 ∧ G.coeff (Finsupp.single 0 d) = 0) ∧
      execVerifier d inp δ α F g c = hfoldVerifier inp δ α F G fun _ => c

theorem execVerifierAgrees : ExecVerifierAgrees.{u} := fun _ _ _ _ _ d inp δ α F g c =>
  ⟨⟨(hfoldChecks_gPoly d g).1, (hfoldChecks_gPoly d g).2.1, (hfoldChecks_gPoly d g).2.2 0⟩,
    execVerifier_eq d inp δ α F g c⟩

/-- The executable honest prover is DR-001's at `k = 1`, for a CCS with every `|S_j| ≤ d`:
1. its `F_1, …, F_t` are `hfoldHonest`'s;
2. every coefficient of the spec's `G` is the matching entry of `execG`;
3. when the fresh witness satisfies every row, its message `g` gives the spec's `G`;
4. its output witness is `(w_0 + c w_1, 1)`, the spec's. -/
def ExecHonestAgrees : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n s t d : ℕ) (ccs : CCS R n s (Fin mRP ⊕ Fin m))
    (inp : HFoldInput R κ mRP t 1) (ws : Fin 2 → Fin m → R),
    (∀ T ∈ ccs.terms, T.S.length ≤ d) → ∀ δ α c : R,
      (execHonest (ccs.rowEval d) d inp ws).F δ = (hfoldHonest d ccs.toMvPoly inp ws).F δ ∧
      (∀ k, ((hfoldHonest d ccs.toMvPoly inp ws).G δ α).coeff (Finsupp.single 0 k) =
        (execG (ccs.rowEval d) inp ws δ α).coeffs.getD k 0) ∧
      ((∀ i, ccs.eval (Sum.elim (inp.fresh 0).x (ws 1)) i = 0) →
        ∑ a : Fin (d - 1), C ((execHonest (ccs.rowEval d) d inp ws).g δ α a) * X 0 ^ ((a : ℕ) + 1) =
          (hfoldHonest d ccs.toMvPoly inp ws).G δ α) ∧
      (execHonest (ccs.rowEval d) d inp ws).out δ α c = ⟨ws 0 + c • ws 1, 1⟩ ∧
      (execHonest (ccs.rowEval d) d inp ws).out δ α c = (hfoldHonest d ccs.toMvPoly inp ws).out δ α fun _ => c

theorem execHonestAgrees : ExecHonestAgrees.{u} := by
  intro R _ κ m mRP n s t d ccs inp ws hd δ α c
  have hd' := (ccs.degree_le_iff d).mpr hd
  exact ⟨execHonest_F (CCS.denotes hd') inp ws δ, coeff_hfoldHonest_G (CCS.denotes hd') inp ws δ α,
    fun hz => execHonest_G (CCS.denotes hd') (fun i => (CCS.eval_toMvPoly ccs _ i).trans (hz i)) δ α,
    rfl, execHonest_out (ccs.rowEval d) d ccs.toMvPoly inp ws δ α c⟩

/-- Completeness of the executable pair (`hfold_complete` at `k = 1`). Take a norm model, a
challenge set `C` with expansion factor `T`, a key `A` and a CCS with every `|S_j| ≤ d`. From an
accumulator in the homogenized relation with bound `γ` and a fresh input in `Ξ^fold_{B,1}`, at
every `δ`, `α` and `c ∈ C` the executable verifier's output with the executable honest witness lies
in the homogenized relation with bound `γ + TB`, and `execAccepts` accepts it. -/
def ExecComplete : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n s t d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R) (ccs : CCS R n s (Fin mRP ⊕ Fin m))
    (inp : HFoldInput R κ mRP t 1) (ws : Fin 2 → Fin m → R),
    (∀ T ∈ ccs.terms, T.S.length ≤ d) →
    HAccRel N A ccs.toMvPoly d γ 1 inp.acc ⟨ws 0, 1⟩ →
    FoldRel N A ccs.toMvPoly B 1 (inp.fresh 0) ⟨ws 1, 1⟩ →
    ∀ δ α c : R, c ∈ Ch.C →
      let P := execHonest (ccs.rowEval d) d inp ws
      let out := execVerifier d inp δ α (P.F δ) (P.g δ α) c
      HAccRel N A ccs.toMvPoly d (γ + Ch.T * B) 1 out (P.out δ α c) ∧
        execAccepts (ccs.rowEval d) A out (P.out δ α c).w = true

theorem execComplete : ExecComplete.{u} := by
  intro R _ _ N Ch κ m mRP n s t d γ B A ccs inp ws hd hacc hfresh δ α c hc P out
  have hd' := (ccs.degree_le_iff d).mpr hd
  have h := exec_complete Ch (CCS.denotes hd') hacc hfresh δ α c hc
  exact ⟨h, (execAccepts_iff (CCS.denotes hd') A _ _).mpr ⟨h.2.1, h.2.2.2⟩⟩

/-- `execAccepts` decides the opening and the homogenized equation of `HAccRel`, for a CCS with
every `|S_j| ≤ d`. -/
def ExecAcceptsDecides : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (κ m mRP n s t d : ℕ)
    (ccs : CCS R n s (Fin mRP ⊕ Fin m)) (A : Matrix (Fin κ) (Fin m) R) (inst : HAccInst R κ mRP t)
    (w : Fin m → R), (∀ T ∈ ccs.terms, T.S.length ≤ d) →
    (execAccepts (ccs.rowEval d) A inst w = true ↔ A *ᵥ w = inst.cm ∧ HAccEq ccs.toMvPoly d inst w)

theorem execAcceptsDecides : ExecAcceptsDecides.{u} := fun _ _ _ _ _ _ _ _ _ d ccs A inst w hd =>
  execAccepts_iff (CCS.denotes ((ccs.degree_le_iff d).mpr hd)) A inst w

/-- The transcript of one fold is `δ`, `F_1, …, F_t`, `α`, `g_1, …, g_{d−1}`, `c`, tagged `chal`,
`msg`, `chal`, `msg`, `chal`. It holds `k + 2 = 3` challenges and, for `d ≥ 1`, `t + d − 1`
messages: DR-001's count `t + binom(k + d, d) − 1 − k` at `k = 1`. -/
def TranscriptOrder : Prop :=
  ∀ (R : Type u) (t d : ℕ) (δ α c : R) (F : Fin t → R) (g : Fin (d - 1) → R),
    let tags := (transcript δ F α g c).map Tagged.tag
    tags = Tag.chal :: List.replicate t Tag.msg ++ Tag.chal :: List.replicate (d - 1) Tag.msg ++
        [Tag.chal] ∧
      (transcript δ F α g c).map Tagged.val = δ :: List.ofFn F ++ α :: List.ofFn g ++ [c] ∧
      tags.count Tag.chal = 1 + 2 ∧
      (1 ≤ d → tags.count Tag.msg = t + Nat.choose (1 + d) d - 1 - 1)

theorem transcriptOrder : TranscriptOrder.{u} := by
  intro R t d δ α c F g tags
  have ht : tags = schedule t d := tags_transcript δ F α g c
  refine ⟨ht, by simp [transcript, msgs, List.map_ofFn, Function.comp_def], ?_,
    fun hd => ?_⟩
  · rw [ht]
    exact count_chal_schedule t d
  · rw [ht]
    exact count_msg_schedule t hd

/-- Fiat–Shamir order. Let the challenges come from any function `H` of the transcript before
them: `δ = H []`, `α = H (δ, F_1, …, F_t)` and `c = H (δ, F, α, g_1, …, g_{d−1})`. Then every
entry tagged `chal` in the transcript is `H` of exactly the entries before it, so `α` is read only
after `F_1, …, F_t` and `c` only after `g_1, …, g_{d−1}`. The Fiat–Shamir verifier, which
derives the challenges that way, is `hfoldVerifier` on them. -/
def FSChallengesFollowMessages : Prop :=
  ∀ (R : Type u) [CommRing R] (κ mRP t d : ℕ) (H : List (Tagged R) → R)
    (inp : HFoldInput R κ mRP t 1) (F : Fin t → R) (g : Fin (d - 1) → R),
    let mF : List (Tagged R) := List.ofFn fun i => ⟨Tag.msg, F i⟩
    let mg : List (Tagged R) := List.ofFn fun a => ⟨Tag.msg, g a⟩
    let δ := H []
    let α := H (⟨Tag.chal, δ⟩ :: mF)
    let c := H (⟨Tag.chal, δ⟩ :: mF ++ ⟨Tag.chal, α⟩ :: mg)
    transcript δ F α g c = ⟨Tag.chal, δ⟩ :: mF ++ ⟨Tag.chal, α⟩ :: mg ++ [⟨Tag.chal, c⟩] ∧
      (∀ pre e post, transcript δ F α g c = pre ++ e :: post → e.tag = Tag.chal →
        e.val = H pre) ∧
      fsVerifier H d inp F g =
        hfoldVerifier inp δ α F (∑ a : Fin (d - 1), C (g a) * X 0 ^ ((a : ℕ) + 1)) fun _ => c

theorem fsChallengesFollowMessages : FSChallengesFollowMessages.{u} :=
  fun _ _ _ _ _ d H inp F g => ⟨rfl, fs_chal_eq_prefix H F g, fsVerifier_eq H d inp F g⟩

/-! ## The toy of `tests/Paper/Counterexamples.lean` (h): `f(w) = w² − w` over `ZMod 11` -/

/-- `f(w) = w² − w` as a CCS: one matrix `M_0 = (1)` that reads `w_0`, and the terms `(1, {0, 0})`
and `(−1, {0})`. -/
def toyCCS : CCS (ZMod 11) 1 1 (Fin 0 ⊕ Fin 1) where
  M := ![[⟨0, .inr 0, 1⟩]]
  terms := [⟨1, [0, 0], List.cons_ne_nil _ _⟩, ⟨-1, [0], List.cons_ne_nil _ _⟩]

/-- The accumulator `t_0 = 2` with `u = 1`, no `β` and `e = f(2) = 2` (witness `w_0 = 2`), and the
fresh commitment `t_1 = 1` to `w_1 = 1`, which satisfies `f`. -/
def honestInput : HFoldInput (ZMod 11) 1 0 0 1 where
  acc := ⟨⟨![2], ![], ![], 2⟩, 1⟩
  fresh := fun _ => ⟨![1], ![]⟩

def honestWs : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]

/-- `HFoldRejectsCheat`'s input: the same accumulator, and the fresh commitment `t_1 = −1`, which
opens only to `w_1 = −1`, with `f(−1) = 2 ≠ 0`. -/
def cheatInput : HFoldInput (ZMod 11) 1 0 0 1 where
  acc := ⟨⟨![2], ![], ![], 2⟩, 1⟩
  fresh := fun _ => ⟨![-1], ![]⟩

/-- `toyCCS` is the constraint of `HFoldRejectsCheat`, `w² − w`. -/
def ToyCCSIsToyF : Prop :=
  ∀ i, toyCCS.toMvPoly i = X (Sum.inr 0) ^ 2 - X (Sum.inr 0)

theorem toyCCSIsToyF : ToyCCSIsToyF := fun i => by
  simp [toyCCS, CCS.toMvPoly, CCS.rowPoly, Subsingleton.elim i 0]
  ring

/-- An honest run on the toy. The executable prover sends `g_1 = 1` at every `δ, α` (so
`G(c) = c` and `e* = 2 + c`). At every `δ, α ∈ C` and every `c ∈ ZMod 11` the executable checks
accept the output with the witness `w_0 + c w_1`. With the toy's norm model, at every `c ∈ C` the
output lies in the homogenized relation with bound `γ + TB = 2 + 1 · 1`, by `exec_complete`. -/
def ToyHonestRun : Prop :=
  let P := execHonest (toyCCS.rowEval 2) 2 honestInput honestWs
  (∀ δ α, P.g δ α = ![1]) ∧
    (∀ δ ∈ Counterexamples.toyC.C, ∀ α ∈ Counterexamples.toyC.C, ∀ c : ZMod 11,
      execAccepts (toyCCS.rowEval 2) Counterexamples.toyA
        (execVerifier 2 honestInput δ α (P.F δ) (P.g δ α) c) (P.out δ α c).w = true) ∧
    ∀ δ α c, c ∈ Counterexamples.toyC.C →
      HAccRel Counterexamples.toyNorm Counterexamples.toyA toyCCS.toMvPoly 2
        (2 + Counterexamples.toyC.T * 1) 1 (execVerifier 2 honestInput δ α (P.F δ) (P.g δ α) c)
        (P.out δ α c)

theorem toyHonestRun : ToyHonestRun := by
  have hd : toyCCS.degree ≤ 2 := by decide
  refine ⟨by decide, by decide, fun δ α c hc => ?_⟩
  obtain ⟨hA, he⟩ := (execAccepts_iff (CCS.denotes hd) Counterexamples.toyA honestInput.acc
    (honestWs 0)).mp
    (by decide)
  have hacc : HAccRel Counterexamples.toyNorm Counterexamples.toyA toyCCS.toMvPoly 2 2 1
      honestInput.acc ⟨honestWs 0, 1⟩ :=
    ⟨by decide, hA, Counterexamples.toyNorm.vecNorm_le_iff.mpr (by decide), he⟩
  have hfresh : FoldRel Counterexamples.toyNorm Counterexamples.toyA toyCCS.toMvPoly 1 1
      (honestInput.fresh 0) ⟨honestWs 1, 1⟩ :=
    ⟨by decide, by decide, Counterexamples.toyNorm.vecNorm_le_iff.mpr (by decide), fun i => by
      rw [CCS.eval_toMvPoly]
      revert i
      decide⟩
  exact exec_complete Counterexamples.toyC (CCS.denotes hd) hacc hfresh δ α c hc

/-- `HFoldRejectsCheat` for the executable pair. On the input that fools Figure 2, no prover in
v1's format passes the executable checks at every `δ, α, c ∈ C`. Its `F` is empty (`t = 0`), and
whatever message `g_1` and output witness it sends, at some challenge the output fails the
opening or the homogenized equation. The spec's honest `G` on this input has `c²` coefficient
`f(w_1) = 2`, which v1's format cannot carry, so it fails DR-001's checks. -/
def ToyRejectsCheat : Prop :=
  (∀ P : ExecProver (ZMod 11) 1 0 2,
    ¬ ∀ δ ∈ Counterexamples.toyC.C, ∀ α ∈ Counterexamples.toyC.C, ∀ c ∈ Counterexamples.toyC.C,
      execAccepts (toyCCS.rowEval 2) Counterexamples.toyA
        (execVerifier 2 cheatInput δ α (P.F δ) (P.g δ α) c) (P.out δ α c).w = true) ∧
    ∀ δ α : ZMod 11,
      ((hfoldHonest 2 toyCCS.toMvPoly cheatInput ![![2], ![-1]]).G δ α).coeff
        (Finsupp.single 0 2) = 2

theorem toyRejectsCheat : ToyRejectsCheat := by
  have hd : toyCCS.degree ≤ 2 := by decide
  refine ⟨fun P hP => ?_, fun δ α => ?_⟩
  · have core : ∀ g₁ : ZMod 11, ∃ c ∈ Counterexamples.toyC.C, ∀ w₀ : ZMod 11,
        execAccepts (toyCCS.rowEval 2) Counterexamples.toyA (execVerifier 2 cheatInput 0 0 ![] ![g₁] c)
          ![w₀] = false := by
      decide
    obtain ⟨c, hc, hrej⟩ := core (P.g 0 0 0)
    have h := hP 0 (by decide) 0 (by decide) c hc
    have hF : P.F 0 = ![] := funext fun i => i.elim0
    have hg : P.g 0 0 = ![P.g 0 0 0] := funext fun a => by
      obtain ⟨_ | k, hk⟩ := a
      · rfl
      · omega
    have hw : (P.out 0 0 c).w = ![(P.out 0 0 c).w 0] := funext fun a => by
      rw [Subsingleton.elim a 0]
      rfl
    rw [hF, hg, hw, hrej] at h
    exact Bool.false_ne_true h
  · rw [coeff_hfoldHonest_G (CCS.denotes hd)]
    revert δ α
    decide

/-! ## A two-row R1CS, folded twice

`z = (x_0, x_1; w_0, w_1)`. Row 0 is `w_0 · w_0 = w_1`, row 1 is `(w_1 + x_0) · w_0 = x_1`, and the
public input `x_0 = 1` plays the constant. The data is generic in the ring, so the same folds run
over `ZMod 11` (kernel `decide`) and over `ZMod q` with `q = 2^64 − 2^32 + 1` (`#guard`). The first
fold's accumulator is a fresh instance, whose rows are all zero, so its `F` vanishes; the
`#guard`s check that the second fold's `F_1` does not, and they count the prover's messages. -/

section R1CS

variable (R : Type u) [CommRing R]

def r1csA : List (Cell R 2 (Fin 2 ⊕ Fin 2)) := [⟨0, .inr 0, 1⟩, ⟨1, .inr 1, 1⟩, ⟨1, .inl 0, 1⟩]
def r1csB : List (Cell R 2 (Fin 2 ⊕ Fin 2)) := [⟨0, .inr 0, 1⟩, ⟨1, .inr 0, 1⟩]
def r1csC : List (Cell R 2 (Fin 2 ⊕ Fin 2)) := [⟨0, .inr 1, 1⟩, ⟨1, .inl 1, 1⟩]

def r1cs2 : CCS R 2 3 (Fin 2 ⊕ Fin 2) := CCS.r1cs (r1csA R) (r1csB R) (r1csC R)

def r1csKey : Matrix (Fin 2) (Fin 2) R := Matrix.of ![![1, 2], ![3, 4]]

/-- The satisfying assignment with `w_0 = a`: `w = (a, a²)` and `x = (1, (a² + 1) a)`. -/
def r1csW (a : R) : Fin 2 → R := ![a, a ^ 2]

def r1csX (a : R) : Fin 2 → R := ![1, (a ^ 2 + 1) * a]

/-- The fresh instance `w_0 = a` as an accumulator: `u = 1`, `β = (b)` and `e = 0`. -/
def r1csAcc (a b : R) : HAccInst R 2 2 1 := ⟨⟨r1csKey R *ᵥ r1csW R a, r1csX R a, ![b], 0⟩, 1⟩

/-- A fold's input: an accumulator and the fresh instance `(A w, x)`. -/
def r1csInput (acc : HAccInst R 2 2 1) (w x : Fin 2 → R) : HFoldInput R 2 2 1 1 :=
  ⟨acc, fun _ => ⟨r1csKey R *ᵥ w, x⟩⟩

/-- The executable honest prover on `r1csInput acc w x`, with the accumulator witness `w₀`. -/
def r1csProver (d : ℕ) (acc : HAccInst R 2 2 1) (w₀ w x : Fin 2 → R) : ExecProver R 2 1 d :=
  execHonest ((r1cs2 R).rowEval d) d (r1csInput R acc w x) ![w₀, w]

/-- One honest fold: the executable verifier's output and the executable prover's witness. -/
def r1csFold (d : ℕ) (acc : HAccInst R 2 2 1) (w₀ w x : Fin 2 → R) (δ α c : R) :
    HAccInst R 2 2 1 × (Fin 2 → R) :=
  (execVerifier d (r1csInput R acc w x) δ α ((r1csProver R d acc w₀ w x).F δ)
    ((r1csProver R d acc w₀ w x).g δ α) c, ((r1csProver R d acc w₀ w x).out δ α c).w)

/-- Fold the accumulator `w_0 = 2` with the fresh `w_0 = 3` at `(δ, α, c) = (3, 4, c₁)`. -/
def r1csFirst (d : ℕ) (c₁ : R) : HAccInst R 2 2 1 × (Fin 2 → R) :=
  r1csFold R d (r1csAcc R 2 5) (r1csW R 2) (r1csW R 3) (r1csX R 3) 3 4 c₁

/-- Fold the first output with the fresh `w_0 = 5` at `(δ, α, c) = (2, 7, c₂)`. -/
def r1csSecond (d : ℕ) (c₁ c₂ : R) : HAccInst R 2 2 1 × (Fin 2 → R) :=
  r1csFold R d (r1csFirst R d c₁).1 (r1csFirst R d c₁).2 (r1csW R 5) (r1csX R 5) 2 7 c₂

variable [DecidableEq R]

/-- Whether both outputs pass the executable checks. -/
def r1csBothAccepted (d : ℕ) (c₁ c₂ : R) : Bool :=
  execAccepts ((r1cs2 R).rowEval d) (r1csKey R) (r1csFirst R d c₁).1 (r1csFirst R d c₁).2 &&
    execAccepts ((r1cs2 R).rowEval d) (r1csKey R) (r1csSecond R d c₁ c₂).1 (r1csSecond R d c₁ c₂).2

/-- Whether the first fold with the fresh `w = (3, 10)`, which violates both rows, passes the
checks at `c`. -/
def r1csViolationAccepted (c : R) : Bool :=
  execAccepts ((r1cs2 R).rowEval 2) (r1csKey R)
    (r1csFold R 2 (r1csAcc R 2 5) (r1csW R 2) ![3, 10] (r1csX R 3) 3 4 c).1
    (r1csFold R 2 (r1csAcc R 2 5) (r1csW R 2) ![3, 10] (r1csX R 3) 3 4 c).2

end R1CS

/-- Two honest folds of the R1CS over `ZMod 11`, at `d = 2` (the CCS degree) and `d = 3`. At every
`c₁, c₂ ∈ ZMod 11` both outputs pass the executable checks. -/
def R1CSTwoFolds : Prop :=
  ∀ d ∈ [2, 3], ∀ c₁ c₂ : ZMod 11, r1csBothAccepted (ZMod 11) d c₁ c₂ = true

theorem r1csTwoFolds : R1CSTwoFolds := by
  unfold R1CSTwoFolds
  decide

/-- A fresh witness that violates the constraints. The honest prover's `g` drops the nonzero `c²`
coefficient of the spec's `G`, so the output passes the checks only at `c = 0`, where
`G(0) = 0` for every message. -/
def R1CSRejectsViolation : Prop :=
  (List.finRange 11).filter (fun c : Fin 11 => r1csViolationAccepted (ZMod 11) (c : ZMod 11)) = [0]

theorem r1csRejectsViolation : R1CSRejectsViolation := by
  unfold R1CSRejectsViolation
  decide

#guard (List.ofFn ((execHonest (toyCCS.rowEval 2) 2 honestInput honestWs).g 0 0)) == [1]
#guard (execG (toyCCS.rowEval 2) cheatInput ![![2], ![-1]] 0 0).coeffs == [0, 6, 2]
#guard ((transcript 0 ((execHonest (toyCCS.rowEval 2) 2 honestInput honestWs).F 0) 0
  ((execHonest (toyCCS.rowEval 2) 2 honestInput honestWs).g 0 0) 1).map Tagged.tag) ==
    [Tag.chal, Tag.chal, Tag.msg, Tag.chal]
#guard (r1csProver (ZMod 11) 2 (r1csFirst (ZMod 11) 2 1).1 (r1csFirst (ZMod 11) 2 1).2
  (r1csW (ZMod 11) 5) (r1csX (ZMod 11) 5)).F 2 0 != 0
#guard [2, 3, 4].all fun d =>
  ((transcript 3 ((r1csProver (ZMod 11) d (r1csAcc _ 2 5) (r1csW _ 2) (r1csW _ 3) (r1csX _ 3)).F 3)
    4 ((r1csProver (ZMod 11) d (r1csAcc _ 2 5) (r1csW _ 2) (r1csW _ 3) (r1csX _ 3)).g 3 4)
    1).filter (·.tag == Tag.msg)).length == 1 + Nat.choose (1 + d) d - 1 - 1

/-! ## v1's modulus `q = 2^64 − 59` -/

/-- `ZMod q` for v1's `q`. -/
abbrev Zq := ZMod Params.v1Modulus

#guard [2, 3].all fun d => r1csBothAccepted Zq d (2 ^ 63 + 12345) (2 ^ 62 + 777)
#guard !r1csViolationAccepted Zq (2 ^ 61 + 7)
#guard r1csViolationAccepted Zq 0

/-! ## Axiom audit: targets and every theorem of the `Exec` layer -/

#audit_axioms ProtogaLattice.Tests.ExecFold.uPolyToPoly
#audit_axioms ProtogaLattice.Tests.ExecFold.ccsSemantics
#audit_axioms ProtogaLattice.Tests.ExecFold.r1csAsCCS
#audit_axioms ProtogaLattice.Tests.ExecFold.execVerifierAgrees
#audit_axioms ProtogaLattice.Tests.ExecFold.execHonestAgrees
#audit_axioms ProtogaLattice.Tests.ExecFold.execComplete
#audit_axioms ProtogaLattice.Tests.ExecFold.execAcceptsDecides
#audit_axioms ProtogaLattice.Tests.ExecFold.transcriptOrder
#audit_axioms ProtogaLattice.Tests.ExecFold.fsChallengesFollowMessages
#audit_axioms ProtogaLattice.Tests.ExecFold.toyCCSIsToyF
#audit_axioms ProtogaLattice.Tests.ExecFold.toyHonestRun
#audit_axioms ProtogaLattice.Tests.ExecFold.toyRejectsCheat
#audit_axioms ProtogaLattice.Tests.ExecFold.r1csTwoFolds
#audit_axioms ProtogaLattice.Tests.ExecFold.r1csRejectsViolation

-- Foundations.Polynomials.Computation.UPoly
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_nil
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_cons
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_zero
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_addCoeffs
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_add
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_map_mul
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_smul
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_mulCoeffs
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_mul
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_C
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_one
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_sum
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_prod
#audit_axioms ProtogaLattice.Exec.UPoly.toPoly_pow
#audit_axioms ProtogaLattice.Exec.UPoly.eval_toPoly
#audit_axioms ProtogaLattice.Exec.UPoly.coeff_toPoly

-- Implementation.Folding.SlackFold.Computation.CCS
#audit_axioms ProtogaLattice.Exec.totalDegree_list_sum_le
#audit_axioms ProtogaLattice.Math.homogenize_add
#audit_axioms ProtogaLattice.Math.homogenize_list_sum
#audit_axioms ProtogaLattice.Math.homogenize_of_isHomogeneous
#audit_axioms ProtogaLattice.Math.eval_homogenize_zero_zero
#audit_axioms ProtogaLattice.Math.homogenize_sub
#audit_axioms ProtogaLattice.Math.homogenize_sum
#audit_axioms ProtogaLattice.Math.homogenize_C_mul_prod_affine_mul
#audit_axioms ProtogaLattice.Math.homogenize_rename
#audit_axioms ProtogaLattice.Math.homogenize_X
#audit_axioms ProtogaLattice.Exec.CCS.eval_rowPoly
#audit_axioms ProtogaLattice.Exec.CCS.eval_toMvPoly
#audit_axioms ProtogaLattice.Exec.CCS.mulVecAt_zero
#audit_axioms ProtogaLattice.Exec.CCS.eval_zero
#audit_axioms ProtogaLattice.Exec.CCS.isHomogeneous_rowPoly
#audit_axioms ProtogaLattice.Exec.CCS.isHomogeneous_prod_rowPoly
#audit_axioms ProtogaLattice.Exec.CCS.isHomogeneous_term
#audit_axioms ProtogaLattice.Exec.CCS.length_le_degree
#audit_axioms ProtogaLattice.Exec.CCS.degree_le_iff
#audit_axioms ProtogaLattice.Exec.CCS.totalDegree_toMvPoly_le
#audit_axioms ProtogaLattice.Exec.CCS.homogenize_toMvPoly
#audit_axioms ProtogaLattice.Exec.CCS.eval_homogenize_toMvPoly
#audit_axioms ProtogaLattice.Exec.CCS.aeval_rowPoly
#audit_axioms ProtogaLattice.Exec.CCS.toPoly_lineH
#audit_axioms ProtogaLattice.Exec.CCS.eval_r1cs
#audit_axioms ProtogaLattice.Exec.CCS.toMvPoly_r1cs
#audit_axioms ProtogaLattice.Exec.CCS.degree_r1cs
#audit_axioms ProtogaLattice.Exec.CCS.denotes

-- Implementation.Folding.SlackFold.Computation.Basic
#audit_axioms ProtogaLattice.Exec.coeff_gPoly
#audit_axioms ProtogaLattice.Exec.eval_gPoly
#audit_axioms ProtogaLattice.Exec.hfoldChecks_gPoly
#audit_axioms ProtogaLattice.Exec.execVerifier_eq
#audit_axioms ProtogaLattice.Exec.execAccepts_iff
#audit_axioms ProtogaLattice.Exec.toPoly_powSeed
#audit_axioms ProtogaLattice.Exec.toPoly_execF
#audit_axioms ProtogaLattice.Exec.execHonest_F
#audit_axioms ProtogaLattice.Exec.toPoly_execG
#audit_axioms ProtogaLattice.Exec.coeff_hfoldHonest_G
#audit_axioms ProtogaLattice.Exec.hfoldChecks_hfoldHonest
#audit_axioms ProtogaLattice.Exec.execHonest_G
#audit_axioms ProtogaLattice.Exec.execHonest_out
#audit_axioms ProtogaLattice.Exec.exec_complete

-- Implementation.Folding.SlackFold.Computation.Transcript
#audit_axioms ProtogaLattice.Exec.tags_msgs
#audit_axioms ProtogaLattice.Exec.tags_transcript
#audit_axioms ProtogaLattice.Exec.count_msg_schedule
#audit_axioms ProtogaLattice.Exec.count_chal_schedule
#audit_axioms ProtogaLattice.Exec.chalsFromPrefix_nil
#audit_axioms ProtogaLattice.Exec.ChalsFromPrefix.append_msgs
#audit_axioms ProtogaLattice.Exec.ChalsFromPrefix.snoc_chal
#audit_axioms ProtogaLattice.Exec.fs_chal_eq_prefix
#audit_axioms ProtogaLattice.Exec.fsVerifier_eq

end ProtogaLattice.Tests.ExecFold
