import ProtogaLattice.Proofs.Folding.Boot.Homog
import ProtogaLattice.Foundations.Ring.Nega.Challenges
import ProtogaLattice.Spec.Folding.SlackFold.Basic
import ProtogaLattice.Foundations.Norms.BasisDigits

/-!
# Schedules of folds and boots

DR-002 (`paper/decisions/DR-002-v1-scope.md`), item 1 of what Lean proves before Rust: v1 is a
folding library whose driver runs a schedule of folds and boots. Paper: Section 1.2's paragraph
on bootstrapping (lines 106–107), Theorem 3 (line 719) and Table 3 (lines 731–751) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

The model:

* `Scheme` holds what a run fixes up front: the key `A`, the constraints `f`, the degree `d` of
  the homogenization, PGL-Boot's base `b` with `k + 1` digits, the prover's digit map for
  witnesses and the verifier's digit map for `x_RP`, and the norm bounds `T` of the challenges
  and `B` of the fresh witnesses. `d` is a parameter, so DR-003's degree `max(deg f, log m + 1)`
  fits.
* `AccState` is an accumulator: a homogenized instance, its witness (with slack `1`), and the norm
  bound the run tracks for it.
* `Step` is one step of a schedule. `fold` carries a fresh instance, its witness and the challenges
  `δ, α, c` of DR-001's fold with `k = 1`. `boot` carries PGL-Boot's challenges `y_1, …, y_k`.
* `Scheme.step` runs the honest prover and the verifier for one step. A fold adds `T B` to the
  bound (`hfold_complete` with `k = 1`). A boot resets it to `γ_boot = (2Tk + 1)(b − 1)`
  (`hboot_complete`), Theorem 3's `(2T(k' − 1) + 1)(b − 1)` with `k' = k + 1`.
  `Scheme.checks` is the verifier's check at one step, `Scheme.run` lists the accumulators of a
  schedule, and `Scheme.Accepts` says that every check of the run passes.

The parameter condition is `Budget`: `γ_boot + L T B ≤ γ_max` and `γ_max + 1 ≤ b^{k+1}`. A schedule
that never folds more than `L` times in a row (`FoldsWithin`) then keeps every tracked bound at most
`γ_max`, and every accumulator it reaches has digits. `Scheme.run_complete` proves, by induction on
the schedule, that every accumulator of the run lies in the homogenized relation with slack `1`
and its tracked bound, that bound is at most `γ_max`, and every check passes. Over a generic ring
the digits are a hypothesis (`Scheme.DigitsCorrect`). Over v1's ring `ℤ_q[X]/(X^N + 1)` they
exist when `γ_max + 1 ≤ b^{k+1}` (`Foundations.Norms.BasisDigits`), and `Scheme.run_complete_nega` discharges
them.
`foldsWithin_of_window` turns "every `L + 1` consecutive steps contain a boot" into `FoldsWithin`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

universe u

/-- The parameter condition for schedules that boot at least every `L` folds, with `k + 1` digits:
`(2Tk + 1)(b − 1) + L T B ≤ γ_max`, so `L` folds after a boot stay within `γ_max`, and
`γ_max + 1 ≤ b^{k+1}`, so digits of every witness of norm at most `γ_max` exist in `R_q`. -/
def Budget (T B b k L γmax : ℕ) : Prop :=
  (2 * T * k + 1) * (b - 1) + L * T * B ≤ γmax ∧ γmax + 1 ≤ b ^ (k + 1)

/-- What a run fixes up front: the key, the constraints, the degree of the homogenization,
PGL-Boot's base `b` with `k + 1` digits and its two digit maps, and the norm bounds `T` and `B`
that the tracked bound uses. -/
structure Scheme (R : Type u) [CommRing R] (κ m mRP n k : ℕ) where
  A : Matrix (Fin κ) (Fin m) R
  f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R
  d : ℕ
  b : ℕ
  wDigits : (Fin m → R) → Fin (k + 1) → Fin m → R
  xDigits : (Fin mRP → R) → Fin (k + 1) → Fin mRP → R
  T : ℕ
  B : ℕ

/-- An accumulator of a run: a homogenized instance, its witness with slack `1`, and its tracked
norm bound. -/
structure AccState (R : Type u) (κ m mRP t : ℕ) where
  inst : HAccInst R κ mRP t
  w : Fin m → R
  bound : ℕ

/-- One step of a schedule: fold a fresh instance with its witness at challenges `δ, α, c`, or
bootstrap at challenges `y_1, …, y_k`. -/
inductive Step (R : Type u) (κ m mRP k : ℕ) : Type u
  | fold (fresh : FoldInst R κ mRP) (w : Fin m → R) (δ α c : R)
  | boot (y : Fin k → R)

variable {R : Type u} [CommRing R] {κ m mRP n t k : ℕ}

/-- `ws` are signed base-`b` digits of `w`: `w = ∑_j b^j w_j` with every `‖w_j‖ ≤ b − 1`. -/
def IsDigits (N : NormModel R) (b : ℕ) (w : Fin m → R) (ws : Fin k → Fin m → R) : Prop :=
  ∑ j : Fin k, (b : R) ^ (j : ℕ) • ws j = w ∧ ∀ j, N.vecNorm (ws j) ≤ b - 1

/-- A digit map that finds signed digits whenever they exist, by choice. -/
noncomputable def signedDigitsOf (N : NormModel R) (b : ℕ) (w : Fin m → R) :
    Fin k → Fin m → R := by
  classical
  exact if h : ∃ ws : Fin k → Fin m → R, IsDigits N b w ws then h.choose else 0

theorem isDigits_signedDigitsOf {N : NormModel R} {b : ℕ} {w : Fin m → R}
    (h : ∃ ws : Fin k → Fin m → R, IsDigits N b w ws) :
    IsDigits N b w (signedDigitsOf N b w : Fin k → Fin m → R) := by
  unfold signedDigitsOf
  split
  · rename_i h'
    exact h'.choose_spec
  · contradiction

/-- The digits `(x, 0, …, 0)`. They reassemble every `x`, since `b^0 = 1`. -/
def headDigits (x : Fin mRP → R) : Fin (k + 1) → Fin mRP → R :=
  fun j => if j = 0 then x else 0

theorem sum_headDigits (b : ℕ) (x : Fin mRP → R) :
    ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • headDigits x j = x := by
  rw [Fin.sum_univ_succ]
  simp [headDigits, Fin.succ_ne_zero]

/-- DR-001's input for folding `fresh` into the accumulator `s`, with `k = 1`. -/
def AccState.foldInput (s : AccState R κ m mRP t) (fresh : FoldInst R κ mRP) :
    HFoldInput R κ mRP t 1 :=
  ⟨s.inst, fun _ => fresh⟩

/-- `FoldsWithin L j l`: starting `j` folds after the last boot, the schedule `l` never runs more
than `L` folds in a row. -/
def FoldsWithin (L : ℕ) : ℕ → List (Step R κ m mRP k) → Prop
  | _, [] => True
  | j, .fold .. :: l => j + 1 ≤ L ∧ FoldsWithin L (j + 1) l
  | _, .boot _ :: l => FoldsWithin L 0 l

namespace Scheme

variable (S : Scheme R κ m mRP n k)

/-- PGL-Boot's output bound `γ_boot = (2Tk + 1)(b − 1)`. -/
def bootBound : ℕ := (2 * S.T * k + 1) * (S.b - 1)

/-- DR-001's honest prover folding `fresh` with witness `w` into `s`. -/
noncomputable def foldProver (s : AccState R κ m mRP t) (fresh : FoldInst R κ mRP)
    (w : Fin m → R) : HFoldProver R m t 1 :=
  hfoldHonest S.d S.f (s.foldInput fresh) (Fin.cons s.w fun _ => w)

/-- PGL-Boot's honest message on `s`, from the prover's digits of `w` and the verifier's digits
of `x_RP`. -/
noncomputable def bootMsg (s : AccState R κ m mRP t) : BootMsg R κ k :=
  bootHonest S.A s.inst.β (fun i => homogAt S.d s.inst.u (S.f i)) (S.xDigits s.inst.x)
    (S.wDigits s.w)

/-- One step of the run: the verifier's output instance, the honest prover's output witness, and
the tracked bound. -/
noncomputable def step (s : AccState R κ m mRP t) : Step R κ m mRP k → AccState R κ m mRP t
  | .fold fresh w δ α c =>
    ⟨hfoldVerifier (s.foldInput fresh) δ α ((S.foldProver s fresh w).F δ)
        ((S.foldProver s fresh w).G δ α) fun _ => c,
      ((S.foldProver s fresh w).out δ α fun _ => c).w, s.bound + S.T * S.B⟩
  | .boot y =>
    ⟨hbootVerifier s.inst (S.xDigits s.inst.x) (S.bootMsg s) y,
      fig2Comb (fig2Point y) (S.wDigits s.w), S.bootBound⟩

/-- The verifier's check at one step: DR-001's checks on `G`, or Figure 3's three checks. -/
def checks (s : AccState R κ m mRP t) : Step R κ m mRP k → Prop
  | .fold fresh w δ α _ => hfoldChecks S.d ((S.foldProver s fresh w).G δ α)
  | .boot _ => bootChecks S.d (S.b : R) s.inst.toAccInst (S.bootMsg s)

/-- The accumulators of a run, the initial one first. -/
noncomputable def run (s : AccState R κ m mRP t) (l : List (Step R κ m mRP k)) :
    List (AccState R κ m mRP t) :=
  l.scanl S.step s

/-- Every check of the run passes. -/
def Accepts : AccState R κ m mRP t → List (Step R κ m mRP k) → Prop
  | _, [] => True
  | s, st :: l => S.checks s st ∧ Accepts (S.step s st) l

/-- `s` lies in the homogenized relation with slack `1` and its tracked bound. -/
def Valid (N : NormModel R) (s : AccState R κ m mRP t) : Prop :=
  HAccRel N S.A S.f S.d s.bound 1 s.inst ⟨s.w, 1⟩

/-- A step's inputs are honest: a fresh input in `Ξ^fold_{B,1}` and challenges from `C`. -/
def Honest (N : NormModel R) (Ch : ChallengeSet N) : Step R κ m mRP k → Prop
  | .fold fresh w _ _ c => FoldRel N S.A S.f S.B 1 fresh ⟨w, 1⟩ ∧ c ∈ Ch.C
  | .boot y => ∀ j, y j ∈ Ch.C

/-- The digit maps are correct up to `γ`: the prover's map gives signed digits of every witness of
norm at most `γ`, and the verifier's map reassembles every `x_RP`. -/
def DigitsCorrect (N : NormModel R) (γ : ℕ) : Prop :=
  (∀ w, N.vecNorm w ≤ γ → IsDigits N S.b w (S.wDigits w)) ∧
    ∀ x, ∑ j : Fin (k + 1), (S.b : R) ^ (j : ℕ) • S.xDigits x j = x

end Scheme

theorem hAccRel_mono {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {d B B' ϱ : ℕ} {inst : HAccInst R κ mRP t}
    {wit : RelWit R m} (hB : B ≤ B') (h : HAccRel N A f d B ϱ inst wit) :
    HAccRel N A f d B' ϱ inst wit :=
  ⟨h.1, h.2.1, h.2.2.1.trans hB, h.2.2.2⟩

omit [CommRing R] in
/-- If every `L + 1` consecutive steps of `l` contain a boot, then `l` never folds more than `L`
times in a row. -/
theorem foldsWithin_of_window {L : ℕ} {l : List (Step R κ m mRP k)}
    (h : ∀ l' : List (Step R κ m mRP k), l' <:+: l → L < l'.length → ∃ y, Step.boot y ∈ l') :
    FoldsWithin L 0 l := by
  suffices key : ∀ (l : List (Step R κ m mRP k)) (j : ℕ),
      (∀ l' : List (Step R κ m mRP k), l' <:+: l → L < l'.length → ∃ y, Step.boot y ∈ l') →
      (∀ p : List (Step R κ m mRP k), p <+: l → L < j + p.length → ∃ y, Step.boot y ∈ p) →
      FoldsWithin L j l from
    key l 0 h fun p hp hlen => h p hp.isInfix (by omega)
  intro l
  induction l with
  | nil => intro _ _ _; trivial
  | cons st l ih =>
    intro j hinf hpre
    have hinf' : ∀ l' : List (Step R κ m mRP k), l' <:+: l → L < l'.length →
        ∃ y, Step.boot y ∈ l' := fun l' hl' => hinf l' (hl'.trans (List.suffix_cons st l).isInfix)
    cases st with
    | fold fresh w δ α c =>
      refine ⟨?_, ih (j + 1) hinf' fun p hp hlen => ?_⟩
      · by_contra hlt
        obtain ⟨y, hy⟩ := hpre [Step.fold fresh w δ α c]
          (List.cons_prefix_cons.mpr ⟨rfl, List.nil_prefix⟩)
          (by simp only [List.length_singleton]; omega)
        simp at hy
      · obtain ⟨y, hy⟩ := hpre (Step.fold fresh w δ α c :: p)
          (List.cons_prefix_cons.mpr ⟨rfl, hp⟩) (by simp only [List.length_cons]; omega)
        rcases List.mem_cons.mp hy with h | h
        · cases h
        · exact ⟨y, h⟩
    | boot y => exact ih 0 hinf' fun p hp hlen => hinf' p hp.isInfix (by omega)

namespace Scheme

section Generic

variable {N : NormModel R} (Ch : ChallengeSet N) (S : Scheme R κ m mRP n k)

/-- A fold step from a valid accumulator with an honest fresh input: the check passes and the
output is valid with bound `γ + T B`. -/
theorem step_fold_complete (hT : Ch.T ≤ S.T) (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d)
    {s : AccState R κ m mRP t} (hs : S.Valid N s) {fresh : FoldInst R κ mRP} {w : Fin m → R}
    {δ α c : R} (hst : S.Honest N Ch (.fold fresh w δ α c)) :
    S.checks s (.fold fresh w δ α c) ∧ S.Valid N (S.step s (.fold fresh w δ α c)) := by
  obtain ⟨hfr, hc⟩ := hst
  obtain ⟨hchk, hout⟩ := hfold_complete Ch hdeg (inp := s.foldInput fresh)
    (ws := Fin.cons s.w fun _ => w) hs (fun _ => hfr) δ α
  refine ⟨hchk, hAccRel_mono ?_ (hout _ fun _ => hc)⟩
  show s.bound + 1 * Ch.T * S.B ≤ s.bound + S.T * S.B
  rw [one_mul]
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ hT) _

/-- A boot step from a valid accumulator whose bound is at most `γ`, with digit maps correct up to
`γ` and challenges from `C`: the checks pass and the output is valid with bound `γ_boot`. -/
theorem step_boot_complete (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ S.T) (hf0 : ∀ i, eval 0 (S.f i) = 0)
    {γ : ℕ} (hdig : S.DigitsCorrect N γ) {s : AccState R κ m mRP t} (hs : S.Valid N s)
    (hb : s.bound ≤ γ) {y : Fin k → R} (hy : S.Honest N Ch (.boot y)) :
    S.checks s (.boot y) ∧ S.Valid N (S.step s (.boot y)) := by
  have hw : N.vecNorm s.w ≤ γ := by
    have h : N.vecNorm ((1 : R) • s.w) ≤ s.bound := hs.2.2.1
    rw [one_smul] at h
    exact h.trans hb
  obtain ⟨hws, hnorm⟩ := hdig.1 s.w hw
  obtain ⟨hchk, hout⟩ := hboot_complete Ch hT1 hf0 hs (hdig.2 s.inst.x) hws hnorm
  refine ⟨hchk, hAccRel_mono ?_ (hout y hy)⟩
  exact Nat.mul_le_mul_right _
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ hT)) _)

/-- The induction behind `run_complete`, from an accumulator `j` folds after the last boot. -/
theorem run_complete_from (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ S.T)
    (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d) (hf0 : ∀ i, eval 0 (S.f i) = 0) {L γmax : ℕ}
    (hbudget : S.bootBound + L * S.T * S.B ≤ γmax) (hdig : S.DigitsCorrect N γmax) :
    ∀ (l : List (Step R κ m mRP k)) (s : AccState R κ m mRP t) (j : ℕ), FoldsWithin L j l →
      (∀ st ∈ l, S.Honest N Ch st) → j ≤ L → S.Valid N s →
      s.bound ≤ S.bootBound + j * S.T * S.B →
      (∀ s' ∈ S.run s l, S.Valid N s' ∧ s'.bound ≤ γmax) ∧ S.Accepts s l := by
  have hmax : ∀ (s : AccState R κ m mRP t) (j : ℕ), j ≤ L →
      s.bound ≤ S.bootBound + j * S.T * S.B → s.bound ≤ γmax := fun s j hj hb =>
    hb.trans ((Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hj)) _).trans
      hbudget)
  intro l
  induction l with
  | nil =>
    intro s j _ _ hj hs hb
    refine ⟨fun s' hs' => ?_, trivial⟩
    rw [run, List.scanl_nil, List.mem_singleton] at hs'
    rw [hs']
    exact ⟨hs, hmax s j hj hb⟩
  | cons st l ih =>
    intro s j hl hh hj hs hb
    have hst : S.Honest N Ch st := hh st (List.mem_cons.mpr (Or.inl rfl))
    have key : ∃ j', S.checks s st ∧ S.Valid N (S.step s st) ∧ FoldsWithin L j' l ∧ j' ≤ L ∧
        (S.step s st).bound ≤ S.bootBound + j' * S.T * S.B := by
      cases st with
      | fold fresh w δ α c =>
        obtain ⟨hj', hl'⟩ := hl
        obtain ⟨hchk, hval⟩ := S.step_fold_complete Ch hT hdeg hs hst
        refine ⟨j + 1, hchk, hval, hl', hj', ?_⟩
        calc s.bound + S.T * S.B ≤ S.bootBound + j * S.T * S.B + S.T * S.B :=
              Nat.add_le_add_right hb _
          _ = S.bootBound + (j + 1) * S.T * S.B := by ring
      | boot y =>
        obtain ⟨hchk, hval⟩ := S.step_boot_complete Ch hT1 hT hf0 hdig hs (hmax s j hj hb) hst
        exact ⟨0, hchk, hval, hl, Nat.zero_le _, Nat.le_add_right _ _⟩
    obtain ⟨j', hchk, hval, hl', hj', hb'⟩ := key
    obtain ⟨hall, hacc⟩ := ih (S.step s st) j' hl'
      (fun st' h => hh st' (List.mem_cons_of_mem _ h)) hj' hval hb'
    refine ⟨fun s' hs' => ?_, hchk, hacc⟩
    rw [run, List.scanl_cons, List.mem_cons] at hs'
    rcases hs' with h | hs'
    · rw [h]
      exact ⟨hs, hmax s j hj hb⟩
    · exact hall s' hs'

/-- Completeness of a run of folds and boots. Let `1 ≤ T_C ≤ T`, `deg f_i ≤ d`, `f(0) = 0`,
`γ_boot + L T B ≤ γ_max`, and digit maps correct up to `γ_max`. Start from a valid accumulator with
bound at most `γ_boot`, and run a schedule that never folds more than `L` times in a row, with
honest fresh inputs and challenges from `C`. Then every accumulator of the run is valid, with
tracked bound at most `γ_max`, and every check passes. -/
theorem run_complete (hT1 : 1 ≤ Ch.T) (hT : Ch.T ≤ S.T)
    (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d) (hf0 : ∀ i, eval 0 (S.f i) = 0) {L γmax : ℕ}
    (hbudget : S.bootBound + L * S.T * S.B ≤ γmax) (hdig : S.DigitsCorrect N γmax)
    {s₀ : AccState R κ m mRP t} (h₀ : S.Valid N s₀) (hb₀ : s₀.bound ≤ S.bootBound)
    {l : List (Step R κ m mRP k)} (hl : FoldsWithin L 0 l) (hh : ∀ st ∈ l, S.Honest N Ch st) :
    (∀ s ∈ S.run s₀ l, S.Valid N s ∧ s.bound ≤ γmax) ∧ S.Accepts s₀ l :=
  S.run_complete_from Ch hT1 hT hdeg hf0 hbudget hdig l s₀ 0 hl hh (Nat.zero_le L) h₀
    (by rw [zero_mul, zero_mul, add_zero]; exact hb₀)

end Generic

section Nega

variable {q N : ℕ} [Fact (1 < q)] [NeZero N]

/-- Over `ℤ_q[X]/(X^N + 1)`, a digit map that finds signed digits whenever they exist is correct
up to `γ` when `γ + 1 ≤ b^{k+1}` (ERR-PGL-011, `exists_vec_signedDigits_basis`). -/
theorem digitsCorrect_nega (S : Scheme (NegaQ q N) κ m mRP n k) {γ : ℕ}
    (hb : γ + 1 ≤ S.b ^ (k + 1))
    (hw : ∀ (w : Fin m → NegaQ q N) (ws : Fin (k + 1) → Fin m → NegaQ q N),
      IsDigits (negaNorm q N) S.b w ws → IsDigits (negaNorm q N) S.b w (S.wDigits w))
    (hx : ∀ x, ∑ j : Fin (k + 1), (S.b : NegaQ q N) ^ (j : ℕ) • S.xDigits x j = x) :
    S.DigitsCorrect (negaNorm q N) γ := by
  refine ⟨fun w hwn => ?_, hx⟩
  obtain ⟨ws, hws, hn⟩ := exists_vec_signedDigits_basis (b := Nega.basis (ZMod q) N) hwn hb
  exact hw w ws ⟨hws, hn⟩

/-- Completeness of a run over `ℤ_q[X]/(X^N + 1)` with the challenges `[−a, a]^N` (`T_C = Na`),
under `Budget T B b k L γ_max` for the scheme's `T ≥ Na`, given that every nonzero element with
`‖·‖_∞ ≤ 2a` is a unit and `a ≥ 1`. The digit hypotheses are those of `digitsCorrect_nega`. -/
theorem run_complete_nega (a : ℕ) (ha : 1 ≤ a)
    (hunit : ∀ y : NegaQ q N, y ≠ 0 → negaInfNorm y ≤ 2 * a → IsUnit y)
    (S : Scheme (NegaQ q N) κ m mRP n k)
    (hT : N * a ≤ S.T) (hdeg : ∀ i, (S.f i).totalDegree ≤ S.d) (hf0 : ∀ i, eval 0 (S.f i) = 0)
    {L γmax : ℕ} (hbud : Budget S.T S.B S.b k L γmax)
    (hw : ∀ (w : Fin m → NegaQ q N) (ws : Fin (k + 1) → Fin m → NegaQ q N),
      IsDigits (negaNorm q N) S.b w ws → IsDigits (negaNorm q N) S.b w (S.wDigits w))
    (hx : ∀ x, ∑ j : Fin (k + 1), (S.b : NegaQ q N) ^ (j : ℕ) • S.xDigits x j = x)
    {s₀ : AccState (NegaQ q N) κ m mRP t} (h₀ : S.Valid (negaNorm q N) s₀)
    (hb₀ : s₀.bound ≤ S.bootBound) {l : List (Step (NegaQ q N) κ m mRP k)}
    (hl : FoldsWithin L 0 l)
    (hh : ∀ st ∈ l, S.Honest (negaNorm q N) (negaChallengeSet a hunit) st) :
    (∀ s ∈ S.run s₀ l, S.Valid (negaNorm q N) s ∧ s.bound ≤ γmax) ∧ S.Accepts s₀ l := by
  have hN : 1 ≤ (negaChallengeSet a hunit).T := by
    show 1 ≤ N * a
    have := NeZero.pos N
    nlinarith
  exact S.run_complete (negaChallengeSet a hunit) hN hT hdeg hf0 hbud.1
    (S.digitsCorrect_nega hbud.2 hw hx) h₀ hb₀ hl hh

end Nega

end Scheme

end ProtogaLattice.Protocols
