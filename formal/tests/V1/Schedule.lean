import ProtogaLattice.Spec.Folding.V1.Schedule
import tests.Meta.AxiomAudit
import tests.V1.Nega64

/-!
# Schedules of folds and boots: completeness and the norm budget

DR-002 (`paper/decisions/DR-002-v1-scope.md`) makes v1 a folding library whose driver runs a
schedule: each step folds one fresh instance into the accumulator (DR-001's fold with `k = 1`) or
bootstraps it (PGL-Boot on the homogenized relation). Folding adds `T B` to the accumulator's norm
bound and bootstrapping resets it (Section 1.2, lines 106–107). These targets state that the whole
run stays complete when the parameters satisfy the budget, and that the budget is satisfiable at
Table 3's parameters (lines 731–751). v1's own run, of DR-027's stacked light folds without a
boot, is complete in `tests/Exec/ExecLane.lean` (`LaneRunDecides`) and extracted in
`tests/V1/LaneRun.lean` (`V1LaneFoldChain`). Paper line numbers refer to
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Conventions. Unlike `tests/Paper/Claims.lean`, these targets name the library's state machine:
`Scheme` (the fixed parameters, with fields `A`, `f`, `d`, `b`, `wDigits`, `xDigits`, `T`, `B`),
`AccState` (fields `inst`, `w`, `bound`), the two-constructor `Step`, `Scheme.step`,
`Scheme.checks`, `Scheme.run` (`List.scanl` of `step`) and `Scheme.Accepts` (`checks` holds at
every step of the run). A target with an existential prover message instead would let the message
depend on later challenges, and PGL-Boot's honest quotients `K_rs` have no short closed form.
`ScheduleFoldStep` and `ScheduleBootStep` pin `step` and `checks` to the verifier's formulas in
Mathlib notions, so the honest prover is the only library object the run targets trust: its fold
messages are written out, and of its boot message only the quotients `K_rs` are left named. The
accumulator relation (`AccValid`), the honest inputs and the schedule condition are written out.
The norm model enters through `NormModel` and `ChallengeSet`, as in `tests/Paper/Claims.lean`.

Shared notation: `pw β i = pow_i(β)`, `f_i^h = ∑_{l ≤ d} u^{d − l} f_{i,l}` over `Option σ`, whose
variable `none` is `u`, and `γ_boot = (2Tk + 1)(b − 1)`, PGL-Boot's output bound with `k' = k + 1`
digits. Each `theorem` proves its target from `Spec.Folding.V1.Schedule`.
-/

namespace ProtogaLattice.Tests.Schedule

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Params ProtogaLattice.Tests.Nega64 ProtogaLattice.Tests.Notation
  ProtogaLattice.Tests.SlackFold
open scoped Matrix

universe u

/-- `a` is a valid accumulator of `S` with norm bound `γ`: `A w = t`, every `‖w_i‖ ≤ γ`, and
`∑_i pow_i(β) f_i^h(u, x, w) = e`. With slack `1`, this is DR-001's homogenized relation. -/
abbrev AccValid {R : Type u} [CommRing R] (N : NormModel R) {κ m mRP n t k : ℕ}
    (S : Scheme R κ m mRP n k) (γ : ℕ) (a : AccState R κ m mRP t) : Prop :=
  let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
  let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
    ∑ l ∈ range (S.d + 1), X none ^ (S.d - l) * rename some (homogeneousComponent l (S.f i))
  S.A *ᵥ a.w = a.inst.cm ∧ (∀ i, N.norm (a.w i) ≤ γ) ∧
    ∑ i : Fin n, pw a.inst.β i * eval (Option.elim' a.inst.u (Sum.elim a.inst.x a.w)) (fh i) =
      a.inst.e

/-- The run claim for one scheme `S`, run length `L` and ceiling `γ_max`. Start from an accumulator
`a₀` that is valid with its tracked bound, at most `γ_boot`. Run a schedule `l` in which every
`L + 1` consecutive steps contain a boot, whose fresh inputs `((t, x); w)` satisfy `A w = t`,
`‖w_i‖ ≤ B` and `f(x, w) = 0`, and whose challenges `c` and `y_j` lie in `C`. Then every
accumulator of the run, `a₀` and the output of each step, is valid with its tracked bound, that
bound is at most `γ_max`, and every check of the run passes. -/
def ScheduleRun {R : Type u} [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    {κ m mRP n k : ℕ} (S : Scheme R κ m mRP n k) (t L γmax : ℕ) : Prop :=
  ∀ (a₀ : AccState R κ m mRP t) (l : List (Step R κ m mRP k)),
    a₀.bound ≤ (2 * S.T * k + 1) * (S.b - 1) → AccValid N S a₀.bound a₀ →
    (∀ l' : List (Step R κ m mRP k), l' <:+: l → L < l'.length → ∃ y, Step.boot y ∈ l') →
    (∀ st ∈ l, match st with
      | .fold fresh w _ _ c => S.A *ᵥ w = fresh.cm ∧ (∀ i, N.norm (w i) ≤ S.B) ∧
          (∀ i, eval (Sum.elim fresh.x w) (S.f i) = 0) ∧ c ∈ Ch.C
      | .boot y => ∀ j, y j ∈ Ch.C) →
    (∀ a ∈ S.run a₀ l, a.bound ≤ γmax ∧ AccValid N S a.bound a) ∧ S.Accepts a₀ l

/-- Completeness of every schedule for one ring, norm model and challenge set `C` with expansion
factor `T_C`. Let `1 ≤ T_C ≤ T`, `deg f_i ≤ d`, `f(0) = 0` and `γ_boot + L T B ≤ γ_max`. Let the
prover's digit map give digits `w = ∑_j b^j w_j` with every `‖w_j‖ ≤ b − 1` for every witness of
norm at most `γ_max`, and let the verifier's digit map reassemble every `x_RP`. Then `ScheduleRun`
holds. -/
def ScheduleCompleteAt (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) :
    Prop :=
  ∀ (κ m mRP n t k : ℕ) (S : Scheme R κ m mRP n k) (L γmax : ℕ),
    1 ≤ Ch.T → Ch.T ≤ S.T → (∀ i, (S.f i).totalDegree ≤ S.d) → (∀ i, eval 0 (S.f i) = 0) →
    (2 * S.T * k + 1) * (S.b - 1) + L * S.T * S.B ≤ γmax →
    (∀ w : Fin m → R, (∀ i, N.norm (w i) ≤ γmax) →
      ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) • S.wDigits w j = w ∧
        ∀ j i, N.norm (S.wDigits w j i) ≤ S.b - 1) →
    (∀ x : Fin mRP → R, ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) • S.xDigits x j = x) →
    ScheduleRun N Ch S t L γmax

/-- Completeness of the whole run of folds and boots (DR-002 item 1), over every commutative ring
with a norm model and a challenge set. -/
def ScheduleComplete : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N), ScheduleCompleteAt R N Ch

/-- The digit hypotheses can be met over every ring: some map finds signed digits whenever they
exist (by choice), and the map `x ↦ (x, 0, …, 0)` reassembles every `x`. -/
def DigitMapsExist : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (b k m : ℕ),
    (∃ wd : (Fin m → R) → Fin (k + 1) → Fin m → R,
      ∀ (w : Fin m → R) (ws : Fin (k + 1) → Fin m → R),
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w → (∀ j i, N.norm (ws j i) ≤ b - 1) →
        ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wd w j = w ∧ ∀ j i, N.norm (wd w j i) ≤ b - 1) ∧
    ∃ xd : (Fin m → R) → Fin (k + 1) → Fin m → R,
      ∀ x, ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xd x j = x

/-- One fold step of a run, written out: DR-001's rounds with `k = 1` (items 3–4) on the
accumulator `a = ((t_0, x_0, u, β, e); w_0)` and the fresh input `((t_1, x_1); w_1)`, at
challenges `δ, α, c`. The prover's `F(X) = ∑_i pow_i(β + X δ⃗) f_i^h(u, x_0, w_0)` gives
`F_1, …, F_t` as its coefficients, and
`G(c) = ∑_i pow_i(β*) f_i^h(u + c, ω_0 + c ω_1) − F(α)` with `β* = β + α δ⃗` and
`ω_j = (x_j, w_j)`. The step's check is DR-001's three checks on `G`. The step outputs the instance
`(t_0 + c t_1, x_0 + c x_1, β*, e + ∑_i F_i α^i + G(c), u + c)`, the witness `w_0 + c w_1`, and the
bound `γ + T B`. -/
def ScheduleFoldStep : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k : ℕ) (S : Scheme R κ m mRP n k)
    (a : AccState R κ m mRP t) (fresh : FoldInst R κ mRP) (w : Fin m → R) (δ α c : R),
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (S.d + 1), X none ^ (S.d - l) * rename some (homogeneousComponent l (S.f i))
    let F : Polynomial R := ∑ i : Fin n,
      (∏ l : Fin t, if (i : ℕ).testBit l then
        Polynomial.C (a.inst.β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ)) else 1) *
      Polynomial.C (eval (Option.elim' a.inst.u (Sum.elim a.inst.x a.w)) (fh i))
    let βs : Fin t → R := fun l => a.inst.β l + α * δ ^ 2 ^ (l : ℕ)
    let G : MvPolynomial (Fin 1) R :=
      aeval (Option.elim' (C a.inst.u + X 0) fun v =>
          C (Sum.elim a.inst.x a.w v) + X 0 * C (Sum.elim fresh.x w v))
        (∑ i : Fin n, C (pw βs i) * fh i) - C (F.eval α)
    (S.checks a (.fold fresh w δ α c) ↔
      G.totalDegree ≤ S.d ∧ G.coeff 0 = 0 ∧ G.coeff (Finsupp.single 0 S.d) = 0) ∧
    S.step a (.fold fresh w δ α c) =
      ⟨⟨⟨a.inst.cm + c • fresh.cm, a.inst.x + c • fresh.x, βs,
          a.inst.e + ∑ i : Fin t, F.coeff ((i : ℕ) + 1) * α ^ ((i : ℕ) + 1) + eval (fun _ => c) G⟩,
        a.inst.u + c⟩, a.w + c • w, a.bound + S.T * S.B⟩

/-- One boot step of a run, written out: Figure 3 with ERR-PGL-001 and ERR-PGL-004 applied, on the
homogenized accumulator `a = ((t, x, u, β, e); w)` with the slack `u` kept (DR-001 item 8), at
challenges `y = (1, y_1, …, y_k)`. With the verifier's digits `x_j` of `x`, the prover's digits
`w_j` of `w` and `e_j = ∑_i pow_i(β) f_i^h(u, x_j, w_j)`, the prover sends `t_j = A w_j`, `e_j` and
quotients `K_rs` (the library's honest `K`). The step's check is Figure 3's three checks, and the
step outputs `(∑_j c_j t_j, ∑_j c_j x_j, β, ∑_{r ≤ s} K_rs(y) Z_rs(y) + ∑_j c_j e_j, u)` with
`c_j = L_j(y)`, the witness `∑_j c_j w_j`, and the bound `γ_boot`. -/
def ScheduleBootStep : Prop :=
  ∀ (R : Type u) [CommRing R] (κ m mRP n t k : ℕ) (S : Scheme R κ m mRP n k)
    (a : AccState R κ m mRP t) (y : Fin k → R),
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (S.d + 1), X none ^ (S.d - l) * rename some (homogeneousComponent l (S.f i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (S.b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K v => ∑ r, ∑ s, if r ≤ s then eval v (K r s) * (v r * (v s - 1)) else 0
    let xs : Fin (k + 1) → Fin mRP → R := S.xDigits a.inst.x
    let ws : Fin (k + 1) → Fin m → R := S.wDigits a.w
    let es : Fin (k + 1) → R := fun j =>
      ∑ i : Fin n, pw a.inst.β i * eval (Option.elim' a.inst.u (Sum.elim (xs j) (ws j))) (fh i)
    let K := (S.bootMsg a).K
    let c : Fin (k + 1) → R := fun j => eval (Fin.cons 1 y) (L j)
    (S.checks a (.boot y) ↔
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ S.d - 2) ∧
        ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) • (S.A *ᵥ ws j) = a.inst.cm ∧
        ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) * es j = a.inst.e - Q K D) ∧
    S.step a (.boot y) =
      ⟨⟨⟨∑ j, c j • (S.A *ᵥ ws j), ∑ j, c j • xs j, a.inst.β, Q K (Fin.cons 1 y) + ∑ j, c j * es j⟩,
        a.inst.u⟩, ∑ j, c j • ws j, (2 * S.T * k + 1) * (S.b - 1)⟩

/-- Feasibility of the budget (Table 3, lines 731–751) with ternary fresh witnesses (`B = 1`).
`budget T b k L γ_max` is `γ_boot + L T ≤ γ_max ∧ γ_max + 1 ≤ b^{k+1}` with `k' = k + 1` digits.
`largest T b k L` says that `L` is the longest run of folds the base allows: the budget holds at
`L` with `γ_max = b^{k'} − 1`, and at `L + 1` it fails for every `γ_max`. `smallest T k L b` says
that `b` is the smallest base for `L`.
1. v1's `T = 64 · 2 = 128`, the bound `negaOpNorm_le_of_mem` proves for `C = [−2, 2]^64`:
   `(b, k') = (64, 3)` allows `L = 1795`, `(128, 3)` allows `15875`, `(1024, 2)` allows `6138`,
   `(16, 4)` allows `421` and `(32, 4)` allows `8005`.
2. Table 3's `L = 64` fits at `T = 128`, and the smallest bases for it are `285`, `29` and `12` for
   `k' = 2, 3, 4` (`285` is `Params.v1NoRepair`'s base).
3. At Table 3's `T = 15N = 480`, `(64, 3)` allows `L = 294`, and the smallest base for `L = 64`
   with `k' = 3` is `50`. -/
def ScheduleFeasible : Prop :=
  let budget : ℕ → ℕ → ℕ → ℕ → ℕ → Prop := fun T b k L γmax =>
    (2 * T * k + 1) * (b - 1) + L * T * 1 ≤ γmax ∧ γmax + 1 ≤ b ^ (k + 1)
  let largest : ℕ → ℕ → ℕ → ℕ → Prop := fun T b k L =>
    budget T b k L (b ^ (k + 1) - 1) ∧ ∀ γmax, ¬ budget T b k (L + 1) γmax
  let smallest : ℕ → ℕ → ℕ → ℕ → Prop := fun T k L b =>
    budget T b k L (b ^ (k + 1) - 1) ∧ ∀ b' < b, ∀ γmax, ¬ budget T b' k L γmax
  (largest 128 64 2 1795 ∧ largest 128 128 2 15875 ∧ largest 128 1024 1 6138 ∧
    largest 128 16 3 421 ∧ largest 128 32 3 8005) ∧
  (smallest 128 1 64 285 ∧ smallest 128 2 64 29 ∧ smallest 128 3 64 12) ∧
  (largest 480 64 2 294 ∧ smallest 480 2 64 50)

/-! ## Proofs -/

theorem accValid_iff {R : Type u} [CommRing R] {N : NormModel R} {κ m mRP n t k : ℕ}
    {S : Scheme R κ m mRP n k} {γ : ℕ} {a : AccState R κ m mRP t} :
    AccValid N S γ a ↔ HAccRel N S.A S.f S.d γ 1 a.inst ⟨a.w, 1⟩ := by
  constructor
  · rintro ⟨hA, hn, he⟩
    exact ⟨N.opNorm_one_le, hA, by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn, he⟩
  · rintro ⟨-, hA, hn, he⟩
    have h : N.vecNorm ((1 : R) • a.w) ≤ γ := hn
    rw [one_smul] at h
    exact ⟨hA, N.vecNorm_le_iff.mp h, he⟩

/-- `ScheduleRun` from the library's hypotheses. -/
theorem scheduleRun_of {R : Type u} [CommRing R] {N : NormModel R} {Ch : ChallengeSet N}
    {κ m mRP n t k : ℕ} {S : Scheme R κ m mRP n k} {L γmax : ℕ} (hT1 : 1 ≤ Ch.T)
    (hT : Ch.T ≤ S.T) (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d) (hf0 : ∀ i, eval 0 (S.f i) = 0)
    (hbudget : S.bootBound + L * S.T * S.B ≤ γmax) (hdig : S.DigitsCorrect N γmax) :
    ScheduleRun N Ch S t L γmax := by
  intro a₀ l hb₀ h₀ hwin hhon
  have hh : ∀ st ∈ l, S.Honest N Ch st := fun st hst => by
    have h := hhon st hst
    cases st with
    | fold fresh w δ α c =>
      obtain ⟨hA, hn, hf, hc⟩ := h
      exact ⟨⟨N.opNorm_one_le, hA, by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn, hf⟩, hc⟩
    | boot y => exact h
  obtain ⟨hall, hacc⟩ := S.run_complete Ch hT1 hT hdeg hf0 hbudget hdig (accValid_iff.mp h₀) hb₀
    (foldsWithin_of_window hwin) hh
  exact ⟨fun a ha => ⟨(hall a ha).2, accValid_iff.mpr (hall a ha).1⟩, hacc⟩

theorem scheduleComplete : ScheduleComplete.{u} := by
  intro R _ N Ch κ m mRP n t k S L γmax hT1 hT hdeg hf0 hbud hwd hxd
  refine scheduleRun_of hT1 hT hdeg hf0 hbud ⟨fun w hw => ?_, hxd⟩
  obtain ⟨hs, hn⟩ := hwd w (N.vecNorm_le_iff.mp hw)
  exact ⟨hs, fun j => N.vecNorm_le_iff.mpr (hn j)⟩

theorem digitMapsExist : DigitMapsExist.{u} := by
  intro R _ N b k m
  refine ⟨⟨signedDigitsOf N b, fun w ws hs hn => ?_⟩, headDigits, sum_headDigits b⟩
  obtain ⟨h1, h2⟩ := isDigits_signedDigitsOf ⟨ws, hs, fun j => N.vecNorm_le_iff.mpr (hn j)⟩
  exact ⟨h1, fun j => N.vecNorm_le_iff.mp (h2 j)⟩

theorem scheduleFoldStep : ScheduleFoldStep.{u} := by
  intro R _ κ m mRP n t k S a fresh w δ α c pw fh F βs G
  have hG : G = (S.foldProver a fresh w).G δ α := by
    have h1 : (Option.elim' (C a.inst.u + X 0) fun v =>
          C (Sum.elim a.inst.x a.w v) + X 0 * C (Sum.elim fresh.x w v) :
          Option (Fin mRP ⊕ Fin m) → MvPolynomial (Fin 1) R) =
        Option.elim' (C a.inst.u + ∑ j : Fin 1, X j) fun v =>
          C ((Fin.cons (Sum.elim a.inst.x a.w) fun _ => Sum.elim fresh.x w :
              Fin 2 → Fin mRP ⊕ Fin m → R) 0 v) +
            ∑ j : Fin 1, X j * C ((Fin.cons (Sum.elim a.inst.x a.w) fun _ => Sum.elim fresh.x w :
              Fin 2 → Fin mRP ⊕ Fin m → R) j.succ v) := by
      funext o
      cases o <;> simp
    show aeval _ _ - _ = _
    rw [h1, aeval_elim_eq_affSubst a.inst.u]
    rfl
  refine ⟨?_, ?_⟩
  · show hfoldChecks S.d ((S.foldProver a fresh w).G δ α) ↔ _
    rw [← hG, hfoldChecks, Fin.forall_fin_one]
  · rw [hG]
    have hw : ((S.foldProver a fresh w).out δ α fun _ => c).w = a.w + c • w := by
      simp [Scheme.foldProver, hfoldHonest]
    simp only [Scheme.step, hfoldVerifier, AccState.foldInput, Fin.sum_univ_one, hw]
    rfl

theorem scheduleBootStep : ScheduleBootStep.{u} := by
  intro R _ κ m mRP n t k S a y pw fh L D Q xs ws es K c
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hQ : ∀ K v, Q K v = eval v (quotPart K) := fun K v => (eval_quotPart v K).symm
  have hes : ∀ j, es j = (S.bootMsg a).es j := fun j => by
    show es j =
      eval (Sum.elim (xs j) (ws j)) (bootPhi a.inst.β fun i => homogAt S.d a.inst.u (S.f i))
    rw [eval_bootPhi]
    simp only [eval_homogAt]
    rfl
  have hcj : ∀ j, c j = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) := fun j => by
    show eval (Fin.cons 1 y) (L j) = _
    rw [hL]
    rfl
  have hc : ∀ (M : ℕ) (v : Fin (k + 1) → Fin M → R),
      ∑ j : Fin (k + 1), c j • v j = fig2Comb (fig2Point y) v := fun M v => by
    rw [fig2Comb_eq_sum]
    exact sum_congr rfl fun j _ => by rw [hcj]
  refine ⟨?_, ?_⟩
  · have hsum : ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) * es j =
        ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) * (S.bootMsg a).es j :=
      sum_congr rfl fun j _ => by rw [hes]
    rw [hsum, hQ]
    rfl
  · have he : Q K (Fin.cons 1 y) + ∑ j, c j * es j = eval (fig2Point y) (quotPart K) +
        ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) *
          (S.bootMsg a).es j := by
      rw [hQ]
      exact congrArg _ (sum_congr rfl fun j _ => by rw [hcj, hes])
    rw [hc, hc, hc, he]
    rfl

/-- `L` is the longest run the base `b` allows: `γ_boot + L T B < b^{k+1}` and
`b^{k+1} ≤ γ_boot + (L + 1) T B`. -/
theorem largest_of {T B b k L : ℕ} (h1 : (2 * T * k + 1) * (b - 1) + L * T * B < b ^ (k + 1))
    (h2 : b ^ (k + 1) ≤ (2 * T * k + 1) * (b - 1) + (L + 1) * T * B) :
    ((2 * T * k + 1) * (b - 1) + L * T * B ≤ b ^ (k + 1) - 1 ∧
        b ^ (k + 1) - 1 + 1 ≤ b ^ (k + 1)) ∧
      ∀ γmax, ¬ ((2 * T * k + 1) * (b - 1) + (L + 1) * T * B ≤ γmax ∧ γmax + 1 ≤ b ^ (k + 1)) :=
  ⟨⟨by omega, by omega⟩, fun _ h => by omega⟩

/-- `b` is the smallest base for `L`: the budget holds at `b`, and every smaller base `b'` has
`b'^{k+1} ≤ γ_boot(b') + L T B`. -/
theorem smallest_of {T B b k L : ℕ} (h1 : (2 * T * k + 1) * (b - 1) + L * T * B < b ^ (k + 1))
    (h2 : ∀ b' < b, b' ^ (k + 1) ≤ (2 * T * k + 1) * (b' - 1) + L * T * B) :
    ((2 * T * k + 1) * (b - 1) + L * T * B ≤ b ^ (k + 1) - 1 ∧
        b ^ (k + 1) - 1 + 1 ≤ b ^ (k + 1)) ∧
      ∀ b' < b, ∀ γmax,
        ¬ ((2 * T * k + 1) * (b' - 1) + L * T * B ≤ γmax ∧ γmax + 1 ≤ b' ^ (k + 1)) :=
  ⟨⟨by omega, by omega⟩, fun b' hb' _ h => by have := h2 b' hb'; omega⟩

theorem scheduleFeasible : ScheduleFeasible := by
  unfold ScheduleFeasible
  intro budget largest smallest
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ?_, ?_⟩
  · exact largest_of (by norm_num) (by norm_num)
  · exact largest_of (by norm_num) (by norm_num)
  · exact largest_of (by norm_num) (by norm_num)
  · exact largest_of (by norm_num) (by norm_num)
  · exact largest_of (by norm_num) (by norm_num)
  · exact smallest_of (by norm_num) (by decide +kernel)
  · exact smallest_of (by norm_num) (by decide +kernel)
  · exact smallest_of (by norm_num) (by decide)
  · exact largest_of (by norm_num) (by norm_num)
  · exact smallest_of (by norm_num) (by decide)

/-! ## Axiom audit: targets, helpers, and every library theorem of `Spec.Folding.V1.Schedule` -/

#audit_axioms ProtogaLattice.Tests.Schedule.accValid_iff
#audit_axioms ProtogaLattice.Tests.Schedule.scheduleRun_of
#audit_axioms ProtogaLattice.Tests.Schedule.scheduleComplete
#audit_axioms ProtogaLattice.Tests.Schedule.digitMapsExist
#audit_axioms ProtogaLattice.Tests.Schedule.scheduleFoldStep
#audit_axioms ProtogaLattice.Tests.Schedule.scheduleBootStep
#audit_axioms ProtogaLattice.Tests.Schedule.largest_of
#audit_axioms ProtogaLattice.Tests.Schedule.smallest_of
#audit_axioms ProtogaLattice.Tests.Schedule.scheduleFeasible

#audit_axioms ProtogaLattice.Protocols.isDigits_signedDigitsOf
#audit_axioms ProtogaLattice.Protocols.sum_headDigits
#audit_axioms ProtogaLattice.Protocols.hAccRel_mono
#audit_axioms ProtogaLattice.Protocols.foldsWithin_of_window
#audit_axioms ProtogaLattice.Protocols.Scheme.step_fold_complete
#audit_axioms ProtogaLattice.Protocols.Scheme.step_boot_complete
#audit_axioms ProtogaLattice.Protocols.Scheme.run_complete_from
#audit_axioms ProtogaLattice.Protocols.Scheme.run_complete
#audit_axioms ProtogaLattice.Protocols.Scheme.digitsCorrect_nega
#audit_axioms ProtogaLattice.Protocols.Scheme.run_complete_nega

end ProtogaLattice.Tests.Schedule
