import ProtogaLattice.Proofs.Security.Oracle.RangeProof
import ProtogaLattice.Proofs.Folding.SlackFold.Extract

/-!
# Corollary 1: a range proof on each fresh input, then DR-001's fold

Paper: Corollary 1 (lines 366–378) and Figure 1 of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-001 items 4–7
(`paper/decisions/DR-001-homogenized-fold.md`) and DR-002's scope. v1's step is DR-027's stacked
light step (`Spec.Folding.Stack.Step`); DR-004's parked boot still composes with this one.

The step takes an accumulator instance and `k` fresh commitments `t_j` (Definition 5). A range
proof's verifier `V` (`RoK.RangeVerifier`) runs on each fresh input, on its own path `ρ_j`, and
outputs `x_RP(ρ_j)`. DR-001's fold then runs on the fresh instances `(t_j, x_RP(ρ_j))` with the
constraints `(f, f_RP)` (`withRP`). A prover (`StepProver`) is one range-proof prover per fresh
input and a fold prover that sees the paths `ρ = (ρ_1, …, ρ_k)`. Each range-proof prover sees only
its own path, as when the `k` range proofs run with independent challenges.

* `step_complete`: from an accumulator in the homogenized relation for `(f, f_RP)` with bound `γ`
  and fresh witnesses in `Ξ_{f,n,B}`, the honest prover is accepted at every `ρ`, `δ`, `α` and
  `c ∈ C^k`, with output bound `γ + kTB` and slack `1`.
* `step_sound`: suppose the step is accepted on the product grid (every `ρ` in the range proof's
  grid, every `δ, α ∈ S` and `c ∈ S^k`), with outputs of slack `1` in the homogenized relation
  with bound `γ`. Rewind at `ρ_0, δ_0, α_0` and `c, c'` as in `Proofs.Folding.SlackFold.Extract`. At every
  transcript `(ρ, δ, α, c'')` of the grid, the collision `stepCollision` is `0` or a solution of
  `MSIS_{2(k+1)(2T)^k γ}`. If every collision is `0`, every fresh input has the tight witness
  `w̄_j` in `Ξ_{f,n,B}`, and the accumulator has the witness `w̄_0 = w*(c) − ∑_j c_j w̄_j` with
  slack `1` and bound `γ + kTB`. Corollary 1 states `γ_acc = γ' + 2kTB`.

One family of collisions covers every range-proof path, because the fold's output commitment
`t_0 + ∑_j c_j t_j` does not depend on `ρ`. Binding makes the openings extracted at `ρ_0` serve
every `ρ`, so one opening of each `t_j` satisfies `f_RP` on every path, which is what the range
proof's soundness needs.

`StepAcceptsFor`, `stepHonestFor`, `step_complete_for` and `step_sound_for` are the same for any
fold system `g` and a range proof complete and sound for `Ξ^fold_g` (`RangeVerifier.CompleteFor`,
`RangeVerifier.SoundFor`). `StepAccepts`, `stepHonest`, `step_complete` and `step_sound` are the
case `g = (f, f_RP)`. DR-004's selector-gated system is another (`Proofs.Folding.V1.Gated`).
`step_complete_from` and `step_sound_to` also take any input and target relation in place of
`Ξ_{f,n,B}` (`RangeVerifier.CompleteFrom`, `RangeVerifier.SoundTo`), as DR-010's step needs.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

variable {R : Type*} [CommRing R]

/-- The step's input: an accumulator instance and `k` fresh commitments. -/
structure StepInput (R : Type*) (κ mRP t k : ℕ) where
  acc : HAccInst R κ mRP t
  fresh : Fin k → Fin κ → R

/-- A deterministic prover for the step that has fixed its input: a range-proof prover for each
fresh input, and DR-001's prover as a function of the range-proof paths. -/
structure StepProver (R : Type*) [CommRing R] (m t k : ℕ) (Path Prover : Type*) where
  rp : Fin k → Prover
  fold : (Fin k → Path) → HFoldProver R m t k

variable {N : NormModel R} {κ m n mRP nRP nG t k : ℕ} {A : Matrix (Fin κ) (Fin m) R}
  {f : Fin n → MvPolynomial (Fin m) R} {B Bext ϱ : ℕ} {Path Prover : Type*}

/-- The fold's input after the range proofs ran on the paths `ρ`: fresh instance `j` is
`(t_j, x_RP(ρ_j))`. -/
def stepFoldInput (V : RangeVerifier R κ m mRP nRP Path Prover) (inp : StepInput R κ mRP t k)
    (rp : Fin k → Prover) (ρ : Fin k → Path) : HFoldInput R κ mRP t k :=
  ⟨inp.acc, fun j => ⟨inp.fresh j, V.xRP (inp.fresh j) (rp j) (ρ j)⟩⟩

/-- The step's verifier accepts at `(ρ, δ, α, c)` with output bound `γ`, for the fold system `g`:
every range proof accepts its path, and DR-001's verifier accepts the fold of `g`. -/
def StepAcceptsFor (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (V : RangeVerifier R κ m mRP nRP Path Prover)
    (d γ : ℕ) (inp : StepInput R κ mRP t k) (P : StepProver R m t k Path Prover)
    (ρ : Fin k → Path) (δ α : R) (c : Fin k → R) : Prop :=
  (∀ j, V.accepts (inp.fresh j) (P.rp j) (ρ j)) ∧
    HFoldAccepts N A g d γ (stepFoldInput V inp P.rp ρ) (P.fold ρ) δ α c

/-- The step's verifier accepts at `(ρ, δ, α, c)` with output bound `γ`: every range proof
accepts its path, and DR-001's verifier accepts the fold of `(f, f_RP)`. -/
def StepAccepts (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin m) R) (V : RangeVerifier R κ m mRP nRP Path Prover)
    (d γ : ℕ) (inp : StepInput R κ mRP t k) (P : StepProver R m t k Path Prover)
    (ρ : Fin k → Path) (δ α : R) (c : Fin k → R) : Prop :=
  StepAcceptsFor N A (withRP f V.fRP) V d γ inp P ρ δ α c

/-- The honest step prover for the fold system `g` from the witnesses `ws`, accumulator first: the
range proof's honest prover on each fresh witness, then DR-001's honest prover. -/
noncomputable def stepHonestFor (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (V : RangeVerifier R κ m mRP nRP Path Prover) (honest : (Fin κ → R) → (Fin m → R) → Prover)
    (d : ℕ) (inp : StepInput R κ mRP t k) (ws : Fin (k + 1) → Fin m → R) :
    StepProver R m t k Path Prover where
  rp j := honest (inp.fresh j) (ws j.succ)
  fold ρ := hfoldHonest d g (stepFoldInput V inp (fun j => honest (inp.fresh j) (ws j.succ)) ρ) ws

/-- The honest step prover from the witnesses `ws`, accumulator first: the range proof's honest
prover on each fresh witness, then DR-001's honest prover. -/
noncomputable def stepHonest (f : Fin n → MvPolynomial (Fin m) R)
    (V : RangeVerifier R κ m mRP nRP Path Prover) (honest : (Fin κ → R) → (Fin m → R) → Prover)
    (d : ℕ) (inp : StepInput R κ mRP t k) (ws : Fin (k + 1) → Fin m → R) :
    StepProver R m t k Path Prover :=
  stepHonestFor (withRP f V.fRP) V honest d inp ws

/-- Corollary 1, completeness, for a fold system `g`. Take a range proof complete for `Ξ_{f,n,B}`
into `Ξ^fold_g`, an accumulator in the homogenized relation for `g` with bound `γ` and slack `1`,
fresh witnesses in `Ξ_{f,n,B}`, and `deg g_i ≤ d`. At every `ρ`, `δ`, `α` and `c ∈ C^k` the honest
step prover is accepted with output bound `γ + kTB`, and its output witness is
`(w_0 + ∑_j c_j w_j, 1)`. -/
theorem step_complete_from (Ch : ChallengeSet N) (V : RangeVerifier R κ m mRP nRP Path Prover)
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} {Src : (Fin κ → R) → (Fin m → R) → Prop}
    {honest : (Fin κ → R) → (Fin m → R) → Prover} (hV : V.CompleteFrom honest N A Src g B)
    {d γ : ℕ} (hdeg : ∀ i, (g i).totalDegree ≤ d) {inp : StepInput R κ mRP t k}
    {ws : Fin (k + 1) → Fin m → R} (hacc : HAccRel N A g d γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : ∀ j, Src (inp.fresh j) (ws j.succ)) (ρ : Fin k → Path) (δ α : R)
    {c : Fin k → R} (hc : ∀ j, c j ∈ Ch.C) :
    StepAcceptsFor N A g V d (γ + k * Ch.T * B) inp (stepHonestFor g V honest d inp ws) ρ δ α c ∧
      ((stepHonestFor g V honest d inp ws).fold ρ).out δ α c =
        ⟨ws 0 + ∑ j, c j • ws j.succ, 1⟩ := by
  have hfr := fun j => hV _ _ (hfresh j) (ρ j)
  obtain ⟨hchk, hout⟩ := hfold_complete
    (inp := stepFoldInput V inp (fun j => honest (inp.fresh j) (ws j.succ)) ρ) Ch hdeg hacc
    (fun j => (hfr j).2) δ α
  exact ⟨⟨fun j => (hfr j).1, hchk, rfl, hout c hc⟩, rfl⟩

/-- `step_complete_from` for fresh inputs in `Ξ_{f,n,B}`. -/
theorem step_complete_for (Ch : ChallengeSet N) (V : RangeVerifier R κ m mRP nRP Path Prover)
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {honest : (Fin κ → R) → (Fin m → R) → Prover} (hV : V.CompleteFor honest N A f g B) {d γ : ℕ}
    (hdeg : ∀ i, (g i).totalDegree ≤ d) {inp : StepInput R κ mRP t k}
    {ws : Fin (k + 1) → Fin m → R} (hacc : HAccRel N A g d γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : ∀ j, FreshRel N A f B (inp.fresh j) (ws j.succ)) (ρ : Fin k → Path) (δ α : R)
    {c : Fin k → R} (hc : ∀ j, c j ∈ Ch.C) :
    StepAcceptsFor N A g V d (γ + k * Ch.T * B) inp (stepHonestFor g V honest d inp ws) ρ δ α c ∧
      ((stepHonestFor g V honest d inp ws).fold ρ).out δ α c =
        ⟨ws 0 + ∑ j, c j • ws j.succ, 1⟩ :=
  step_complete_from Ch V hV hdeg hacc hfresh ρ δ α hc

/-- Corollary 1, completeness. Take a range proof complete for `Ξ_{f,n,B}`, an accumulator in the
homogenized relation for `(f, f_RP)` with bound `γ` and slack `1`, fresh witnesses in
`Ξ_{f,n,B}`, and `deg f_i, deg f_RP,i ≤ d`. At every `ρ`, `δ`, `α` and `c ∈ C^k` the honest step
prover is accepted with output bound `γ + kTB`, and its output witness is
`(w_0 + ∑_j c_j w_j, 1)`. -/
theorem step_complete (Ch : ChallengeSet N) (V : RangeVerifier R κ m mRP nRP Path Prover)
    {honest : (Fin κ → R) → (Fin m → R) → Prover} (hV : V.Complete honest N A f B) {d γ : ℕ}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) (hdegRP : ∀ i, (V.fRP i).totalDegree ≤ d)
    {inp : StepInput R κ mRP t k} {ws : Fin (k + 1) → Fin m → R}
    (hacc : HAccRel N A (withRP f V.fRP) d γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : ∀ j, FreshRel N A f B (inp.fresh j) (ws j.succ)) (ρ : Fin k → Path) (δ α : R)
    {c : Fin k → R} (hc : ∀ j, c j ∈ Ch.C) :
    StepAccepts N A f V d (γ + k * Ch.T * B) inp (stepHonest f V honest d inp ws) ρ δ α c ∧
      ((stepHonest f V honest d inp ws).fold ρ).out δ α c =
        ⟨ws 0 + ∑ j, c j • ws j.succ, 1⟩ :=
  step_complete_for Ch V hV (totalDegree_withRP_le hdeg hdegRP) hacc hfresh ρ δ α hc

/-- The candidate collision at the transcript `(ρ, δ, α, c'')`, against the openings extracted at
`(ρ_0, δ_0, α_0)`: `s (w*(ρ, δ, α, c'') − w̄_0 − ∑_j c''_j w̄_j)` with `s = ∏_j (c_j − c'_j)`. -/
noncomputable def stepCollision (P : StepProver R m t k Path Prover) (ρ₀ : Fin k → Path)
    (δ₀ α₀ : R) (c c' : Fin k → R) (ρ : Fin k → Path) (δ α : R) (c'' : Fin k → R) :
    Fin m → R :=
  rewindCollision (fun c => ((P.fold ρ₀).out δ₀ α₀ c).w) c c' c'' ((P.fold ρ).out δ α c'').w

theorem update_mem_set {α : Type*} {s : Set α} {ρ : Fin k → α} (hρ : ∀ j, ρ j ∈ s) {j : Fin k}
    {a : α} (ha : a ∈ s) (i : Fin k) : Function.update ρ j a i ∈ s := by
  rcases eq_or_ne i j with rfl | h
  · rw [Function.update_self]
    exact ha
  · rw [Function.update_of_ne h]
    exact hρ i

/-- `‖w − ∑_j c_j w̄_j‖ ≤ γ + kTB` from `‖w‖ ≤ γ`, `‖c_j‖_op ≤ T` and `‖w̄_j‖ ≤ B`. -/
theorem vecNorm_sub_sum_smul_le {T γ : ℕ} {c : Fin k → R} (hc : ∀ j, N.opNorm (c j) ≤ T)
    {w : Fin m → R} {wbar : Fin k → Fin m → R} (hw : N.vecNorm w ≤ γ)
    (hwbar : ∀ j, N.vecNorm (wbar j) ≤ B) :
    N.vecNorm (w - ∑ j, c j • wbar j) ≤ γ + k * T * B := by
  refine (N.vecNorm_sub_le _ _).trans (Nat.add_le_add hw ((vecNorm_sum_le _ _).trans ?_))
  calc ∑ j, N.vecNorm (c j • wbar j) ≤ ∑ _j : Fin k, T * B := sum_le_sum fun j _ =>
        (N.vecNorm_smul_le _ _).trans (Nat.mul_le_mul (hc j) (hwbar j))
    _ = k * T * B := by simp [mul_assoc]

/-- Corollary 1, special soundness, for a fold system `g` and any target relation `Tgt` whose
witnesses have norm at most `B`. Let `S` be a subset of the challenge set `C` with `d < |S|` and
`2^t − 1 < |S|`, let `1 ≤ d`, `n_g ≤ 2^t`, `deg g_i ≤ d`, `2γ ≤ B_ext` and `2T ≤ ϱ`, and let the
range proof be sound into `Tgt` from `Ξ^fold_{g,B_ext,ϱ}`. Suppose
the step is accepted at every `ρ` in the grid, `δ, α ∈ S` and `c ∈ S^k`, with output bound `γ`.
Rewind at `ρ_0` in the grid, `δ_0, α_0 ∈ S` and `c, c' ∈ S^k` with `c_j ≠ c'_j`, and let
`w̄ = hfoldExtract (P.fold ρ_0) δ_0 α_0 c c'`. Then:

* at every transcript `(ρ, δ, α, c'')` of the grid, `stepCollision` is `0` or a solution of
  `MSIS_{2(k+1)(2T)^k γ}`;
* if every collision is `0`, each fresh input has the tight witness `w̄_j` in `Tgt`, and
  the accumulator has the witness `(w̄_0, 1)` in the homogenized relation for `g` with bound
  `γ + kTB`. -/
theorem step_sound_to (Ch : ChallengeSet N) (V : RangeVerifier R κ m mRP nRP Path Prover)
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} {Tgt : (Fin κ → R) → (Fin m → R) → Prop}
    (hV : V.SoundTo N A Tgt g Bext ϱ) (hTgt : ∀ cm w, Tgt cm w → N.vecNorm w ≤ B)
    {S : Finset R} (hSC : S ⊆ Ch.C) {d γ : ℕ} (hd : 1 ≤ d) (hcard : d < S.card)
    (hcardt : 2 ^ t - 1 < S.card) (hn : nG ≤ 2 ^ t) (hdeg : ∀ i, (g i).totalDegree ≤ d)
    (hBext : 2 * γ ≤ Bext) (hϱ : 2 * Ch.T ≤ ϱ) {inp : StepInput R κ mRP t k}
    {P : StepProver R m t k Path Prover}
    (hacc : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
      (∀ j, c j ∈ S) → StepAcceptsFor N A g V d γ inp P ρ δ α c)
    {ρ₀ : Fin k → Path} (hρ₀ : ∀ j, ρ₀ j ∈ V.grid) {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S)
    {c c' : Fin k → R} (hc : ∀ j, c j ∈ S) (hc' : ∀ j, c' j ∈ S) (hne : ∀ j, c j ≠ c' j) :
    (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
        (∀ j, c'' j ∈ S) →
        stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'')) ∧
      ((∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
          (∀ j, c'' j ∈ S) → stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'' = 0) →
        (∀ j, Tgt (inp.fresh j) (hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' j.succ)) ∧
          HAccRel N A g d (γ + k * Ch.T * B) 1 inp.acc
            ⟨hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' 0, 1⟩) := by
  set w : (Fin k → R) → Fin m → R := fun c => ((P.fold ρ₀).out δ₀ α₀ c).w
  have hCc : ∀ j, c j ∈ Ch.C := fun j => hSC (hc j)
  have hCc' : ∀ j, c' j ∈ Ch.C := fun j => hSC (hc' j)
  have hz : ∀ j, IsUnit (c j - c' j) := fun j => Ch.isUnit_sub _ (hCc j) _ (hCc' j) (hne j)
  have haff : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
      (∀ j, c'' j ∈ S) →
      IsAffOpening N A γ (stepFoldInput V inp P.rp ρ₀).cms c'' ((P.fold ρ).out δ α c'').w :=
    fun ρ hρ δ hδ α hα c'' hc'' => (hacc ρ hρ δ hδ α hα c'' hc'').2.isAffOpening
  have hw : IsAffOpening N A γ (stepFoldInput V inp P.rp ρ₀).cms c (w c) :=
    haff ρ₀ hρ₀ δ₀ hδ₀ α₀ hα₀ c hc
  have hwj : ∀ j, IsAffOpening N A γ (stepFoldInput V inp P.rp ρ₀).cms
      (Function.update c j (c' j)) (w (Function.update c j (c' j))) :=
    fun j => haff ρ₀ hρ₀ δ₀ hδ₀ α₀ hα₀ _ (update_mem hc hc' j)
  have hopen : ∀ j, A *ᵥ hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' j =
      (stepFoldInput V inp P.rp ρ₀).cms j :=
    mulVec_rewindExtract (w := w) hz hw hwj
  refine ⟨fun ρ hρ δ hδ α hα c'' hc'' => rewindCollision_spec (w := w) Ch hCc hCc' hne hw hwj
    (fun j => hSC (hc'' j)) (haff ρ hρ δ hδ α hα c'' hc''), fun hzero => ?_⟩
  have hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a (hSC ha) b (hSC hb) hab).mem_nonZeroDivisors
  have hsound := fun (ρ : Fin k → Path) (hρ : ∀ j, ρ j ∈ V.grid) =>
    hfold_sound (inp := stepFoldInput V inp P.rp ρ) hS hd hcard hcardt hn hdeg (P.fold ρ)
      (fun δ hδ α hα => (hacc ρ hρ δ hδ α hα c hc).2.1)
      (ws := hfoldExtract (P.fold ρ₀) δ₀ α₀ c c') ⟨hopen 0, fun j => hopen j.succ⟩
      fun δ hδ α hα c'' hc'' => by
        have h := (hacc ρ hρ δ hδ α hα c'' hc'').2.2.2.2.2.2
        rwa [(rewindCollision_eq_zero_iff (w := w) hz).mp (hzero ρ hρ δ hδ α hα c'' hc'')] at h
  have hfr : ∀ j, Tgt (inp.fresh j) (hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' j.succ) :=
    fun j => hV (inp.fresh j) (P.rp j) _ (c j - c' j) fun ρj hρj => by
      have hρ := update_mem_set hρ₀ (j := j) hρj
      have h1 := (hacc _ hρ δ₀ hδ₀ α₀ hα₀ c hc).1 j
      have h2 := ((hsound _ hρ).2 j).2
      rw [Function.update_self] at h1
      refine ⟨h1, (Ch.opNorm_sub_le (hCc j) (hCc' j)).trans hϱ, hopen j.succ,
        (vecNorm_smul_rewindExtract_succ_le (w := w) (hz j) hw (hwj j)).trans hBext, ?_⟩
      simpa only [stepFoldInput, Function.update_self] using h2
  refine ⟨hfr, N.opNorm_one_le, hopen 0, ?_, (hsound ρ₀ hρ₀).1.2⟩
  rw [one_smul]
  exact vecNorm_sub_sum_smul_le (fun j => Ch.opNorm_le _ (hCc j)) hw.2 fun j => hTgt _ _ (hfr j)

/-- `step_sound_to` for the target `Ξ_{f,n,B}`. -/
theorem step_sound_for (Ch : ChallengeSet N) (V : RangeVerifier R κ m mRP nRP Path Prover)
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} (hV : V.SoundFor N A f g B Bext ϱ)
    {S : Finset R} (hSC : S ⊆ Ch.C) {d γ : ℕ} (hd : 1 ≤ d) (hcard : d < S.card)
    (hcardt : 2 ^ t - 1 < S.card) (hn : nG ≤ 2 ^ t) (hdeg : ∀ i, (g i).totalDegree ≤ d)
    (hBext : 2 * γ ≤ Bext) (hϱ : 2 * Ch.T ≤ ϱ) {inp : StepInput R κ mRP t k}
    {P : StepProver R m t k Path Prover}
    (hacc : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
      (∀ j, c j ∈ S) → StepAcceptsFor N A g V d γ inp P ρ δ α c)
    {ρ₀ : Fin k → Path} (hρ₀ : ∀ j, ρ₀ j ∈ V.grid) {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S)
    {c c' : Fin k → R} (hc : ∀ j, c j ∈ S) (hc' : ∀ j, c' j ∈ S) (hne : ∀ j, c j ≠ c' j) :
    (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
        (∀ j, c'' j ∈ S) →
        stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'')) ∧
      ((∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
          (∀ j, c'' j ∈ S) → stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'' = 0) →
        (∀ j, FreshRel N A f B (inp.fresh j) (hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' j.succ)) ∧
          HAccRel N A g d (γ + k * Ch.T * B) 1 inp.acc
            ⟨hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' 0, 1⟩) :=
  step_sound_to Ch V hV (fun _ _ h => h.2.1) hSC hd hcard hcardt hn hdeg hBext hϱ hacc hρ₀ hδ₀ hα₀
    hc hc' hne

/-- Corollary 1, special soundness. Let `S` be a subset of the challenge set `C` with
`d < |S|` and `2^t − 1 < |S|`, let `1 ≤ d`, `n + n_RP ≤ 2^t`, `deg f_i, deg f_RP,i ≤ d`,
`2γ ≤ B_ext` and `2T ≤ ϱ`, and let the range proof be sound from `Ξ^fold_{B_ext,ϱ}`. This is
`step_sound_for` with `g = (f, f_RP)`; its conclusions follow. -/
theorem step_sound (Ch : ChallengeSet N) (V : RangeVerifier R κ m mRP nRP Path Prover)
    (hV : V.Sound N A f B Bext ϱ) {S : Finset R} (hSC : S ⊆ Ch.C) {d γ : ℕ} (hd : 1 ≤ d)
    (hcard : d < S.card) (hcardt : 2 ^ t - 1 < S.card) (hn : n + nRP ≤ 2 ^ t)
    (hdeg : ∀ i, (f i).totalDegree ≤ d) (hdegRP : ∀ i, (V.fRP i).totalDegree ≤ d)
    (hBext : 2 * γ ≤ Bext) (hϱ : 2 * Ch.T ≤ ϱ) {inp : StepInput R κ mRP t k}
    {P : StepProver R m t k Path Prover}
    (hacc : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
      (∀ j, c j ∈ S) → StepAccepts N A f V d γ inp P ρ δ α c)
    {ρ₀ : Fin k → Path} (hρ₀ : ∀ j, ρ₀ j ∈ V.grid) {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S)
    {c c' : Fin k → R} (hc : ∀ j, c j ∈ S) (hc' : ∀ j, c' j ∈ S) (hne : ∀ j, c j ≠ c' j) :
    (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
        (∀ j, c'' j ∈ S) →
        stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'')) ∧
      ((∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
          (∀ j, c'' j ∈ S) → stepCollision P ρ₀ δ₀ α₀ c c' ρ δ α c'' = 0) →
        (∀ j, FreshRel N A f B (inp.fresh j) (hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' j.succ)) ∧
          HAccRel N A (withRP f V.fRP) d (γ + k * Ch.T * B) 1 inp.acc
            ⟨hfoldExtract (P.fold ρ₀) δ₀ α₀ c c' 0, 1⟩) :=
  step_sound_for Ch V hV hSC hd hcard hcardt hn (totalDegree_withRP_le hdeg hdegRP) hBext hϱ hacc
    hρ₀ hδ₀ hα₀ hc hc' hne

end ProtogaLattice.Protocols
