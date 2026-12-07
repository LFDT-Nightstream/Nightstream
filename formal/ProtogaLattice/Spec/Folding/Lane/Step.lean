import ProtogaLattice.Spec.Folding.Lane.FrontEnd
import ProtogaLattice.Spec.Folding.Stack.Step

/-!
# DR-030: the stacked step on the lane cube

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, section 2 ("What the extractor
gives"), and `paper/decisions/DR-027-stacked-claims.md`, sections 4 and 5. It is DR-027's stacked
step (`Spec.Folding.Stack.Step`) with the front end on the lane cube (`Spec.Folding.Lane.FrontEnd`) and
DR-001's fold at degree `1` on its `ν` stacked rows (`Spec.Folding.Lane.Acc`). The carried point is
the whole sum-check point `r'`.

A step reads an accumulator `StackAccInst` whose carried point has `ℓ₀ + ℓ₁` coordinates and a
fresh commitment `cm_1` with public values `x`. Its prover is DR-027's `StackStepProver`, a
`StepProver` whose path is `(π, σ)`, so `bindExtract`, `bindCollision`, `OnLine` and `stepOut1` of
`Proofs.Folding.Merged.Extractor` apply as they are.

* `laneAccRel_stackInst_iff`: for the stacked rows at `r` with the multipliers `G` and slack `1`,
  DR-001's relation is `LaneAccRel`.
* `LaneStepAccepts`: the front end accepts `π`, and DR-001's verifier accepts the fold at
  `(δ, α_f, c)` on the rows `laneStackRowPoly r' G'` with output bound `γ`, where `G' = laneMult`
  of `π` (`laneFoldInput`). The output accumulator is `laneStepOut`, at `r'` with `G'`, in
  `LaneAccRel` (`laneStepAccepts_out`).
* `LaneBindValid`: the fresh opening is in `CCSFreshRelLane` with bound `b − 1`, and the
  accumulator's opening is in `LaneAccRel` with bound `γ + T(b − 1)`.
* `lane_step_complete`: from a fresh witness in `CCSFreshRelLane` and an accumulator witness in
  `LaneAccRel`, the honest prover is accepted at every tuple with `c ∈ C`, its output witness is
  `w_0 + c w_1`, its output is in `LaneAccRel` with bound `γ + T(b − 1)`, and every stacked row of
  the output vanishes, so `e* = 0`.
* `laneCollision_spec`, `mulVec_laneExtract`, `lane_bind_compare`: DR-027's binding by comparing
  outputs, on this step.
* `lane_step_tree_extract`: special soundness on trees. If the step accepts at every leaf of a tree
  of the front end (`stackTree`, with `max(2b, deg + 1) + 1` children in every round) with, below
  every `π`, `ν` values of `σ`, `ν` of `δ`, `t + 1` of `α_f` and `2` of `c` for `ν ≤ 2^t`, then the
  collision at every leaf is `0` or a solution of `MSIS_{6Tγ}`, and if every collision is `0` the
  extracted openings are valid (`LaneBindValid`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Inst

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} {cr : CoeffRep q R D}
  {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₀ ℓ₁ ℓz m s κ t : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) [Fact q.Prime]

/-- For the stacked rows at `r` with the multipliers `G` and slack `1`, DR-001's homogenized
relation is `LaneAccRel`. -/
theorem laneAccRel_stackInst_iff (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (γ : ℕ) (o : HAccInst R κ ν t)
    (r : Fin (ℓ₀ + ℓ₁) → E) (G : Fin (s + 1) → Fin D → E) (w : Fin m → R) :
    LaneAccRel bE rt pos lay N A cs γ (stackInst o r G) w ↔
      HAccRel N A (laneStackRowPoly bE rt pos lay cs r G) 1 γ 1 o ⟨w, 1⟩ := by
  have he : (∑ a : Fin ν, pow o.β a * laneStackRow bE rt pos lay cs r G a o.u o.x w = o.e) ↔
      HAccEq (laneStackRowPoly bE rt pos lay cs r G) 1 o w := by
    simp only [HAccEq, eval_homogenize_laneStackRowPoly]
  constructor
  · rintro ⟨hA, hn, heq⟩
    exact ⟨N.opNorm_one_le, hA, by rw [one_smul]; exact hn, he.mp heq⟩
  · rintro ⟨-, hA, hn, heq⟩
    rw [one_smul] at hn
    exact ⟨hA, hn, he.mpr heq⟩

end Inst

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

section Accept

/-- The fold's input on the path `(π, σ)`: the accumulator `(cm_0, Ŷ_0, σ⃗, 0, u_0)` and the
fresh input `(cm_1, Ŷ_1)`, with the front end's claims on `π`. -/
def laneFoldInput (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) :
    HFoldInput R κ ν t 1 :=
  pointFoldInput t inst.cm cm1 inst.u (fe.Y0 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2)
    (fe.Y1 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2) τ.2

/-- The step accepts at the tuple `y = ((π, σ), δ, α_f, c)` with output bound `γ`: the front end
accepts `π`, and DR-001's verifier accepts the fold at `d = 1` of the `ν` stacked rows at `r'`
with the multipliers `laneMult` of `π`. -/
def LaneStepAccepts (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (b γ : ℕ)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cm1 : Fin κ → R) (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t)
    (y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R) : Prop :=
  (pr.rp 0).LaneAccepts cr ctw idx bE rt bits b cs P x inst y.1.1 ∧
    HFoldAccepts N A (laneStackRowPoly bE rt pos lay (cs.priv P) y.1.1.1.2.2.2
        (laneMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2 y.1.1.2)) 1 γ
      (laneFoldInput inst cm1 (pr.rp 0) y.1) (pr.fold fun _ => y.1) y.2.1 y.2.2.1
      fun _ => y.2.2.2

/-- The output accumulator at `y = ((π, σ), δ, α_f, c)`: `(cm_0 + c cm_1, r', G', Ŷ_0 + c Ŷ_1,
σ⃗ + α_f δ⃗, ∑_i F_i α_f^i + G(c), u_0 + c)`, with the multipliers `G' = laneMult` of `π`. -/
noncomputable def laneStepOut (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t)
    (y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R) :
    StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t :=
  stackInst (hfoldVerifier (laneFoldInput inst cm1 (pr.rp 0) y.1) y.2.1 y.2.2.1
      ((pr.fold fun _ => y.1).F y.2.1) ((pr.fold fun _ => y.1).G y.2.1 y.2.2.1) fun _ => y.2.2.2)
    y.1.1.1.2.2.2
    (laneMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2 y.1.1.2)

variable {cr ctw idx bE rt pos lay bits}

/-- An accepted output opens `cm_0 + c cm_1` with norm at most `γ`, whatever the path. -/
theorem LaneStepAccepts.isAffOpening {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {b γ : ℕ} {cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s} {P : Finset (Fin ℓz → Bool)}
    {x : (Fin ℓz → Bool) → ZMod q} {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t}
    {cm1 : Fin κ → R} {pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t}
    {y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R}
    (h : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y) :
    IsAffOpening N A γ (Fin.cons inst.cm fun _ => cm1 : Fin (1 + 1) → Fin κ → R)
      (fun _ => y.2.2.2) (stepOut1 pr y) :=
  h.2.isAffOpening

/-- The output accumulator is in `LaneAccRel` with bound `γ`, with the output witness. -/
theorem laneStepAccepts_out {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {b γ : ℕ}
    {cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s} {P : Finset (Fin ℓz → Bool)}
    {x : (Fin ℓz → Bool) → ZMod q} {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t}
    {cm1 : Fin κ → R} {pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t}
    {y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R}
    (h : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y) :
    LaneAccRel bE rt pos lay N A (cs.priv P) γ (laneStepOut cr ctw idx bE rt bits inst cm1 pr y)
      (stepOut1 pr y) :=
  (laneAccRel_stackInst_iff bE rt pos lay N A (cs.priv P) γ _ _ _ _).mpr (rowFold_out h.2)

end Accept

section Valid

/-- The openings `o = (w̄_0, w̄_1)` are valid: `w̄_1` is a fresh witness of `cm_1` in
`CCSFreshRelLane` with bound `b − 1`, and `w̄_0` is in `LaneAccRel` with bound `γ + T(b − 1)`. -/
def LaneBindValid (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (b γ T : ℕ) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cm1 : Fin κ → R) (o : Fin (1 + 1) → Fin m → R) : Prop :=
  CCSFreshRelLane cr N A lay cs P x (b - 1) cm1 (o 1) ∧
    LaneAccRel bE rt pos lay N A (cs.priv P) (γ + T * (b - 1)) inst (o 0)

end Valid

section Complete

/-- The honest step prover from the openings `w_0` of `cm_0` and `w_1` of `cm_1`: the front end's
honest prover, and DR-001's honest fold on every path. -/
noncomputable def laneStepHonest (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R) (w0 w1 : Fin m → R) :
    StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t where
  rp _ := laneHonest cr ctw idx bE rt pos lay bits b cs P x inst w0 w1
  fold τ := hfoldHonest 1 (laneStackRowPoly bE rt pos lay (cs.priv P) (τ 0).1.1.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) (τ 0).1.1.2.1 (τ 0).1.1.2.2.2 (τ 0).1.2))
    (laneFoldInput inst cm1 (laneHonest cr ctw idx bE rt pos lay bits b cs P x inst w0 w1) (τ 0))
    (Fin.cons w0 fun _ => w1)

/-- Completeness of the step. For a norm that is the largest centred coefficient, a fresh witness
`w_1` of `cm_1` in `CCSFreshRelLane` with bound `b − 1` and an accumulator witness `w_0` in
`LaneAccRel` with bound `γ`, the honest prover is accepted at every tuple `((π, σ), δ, α_f, c)`
with `c ∈ C`, with output bound `γ + T(b − 1)`; its output witness is `w_0 + c w_1`; the output
accumulator, at the carried point `r'` with the multipliers `laneMult` of `π`, is in `LaneAccRel`
with that bound; and every stacked row of the output vanishes, so its `e*` is `0`. -/
theorem lane_step_complete {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    {cm1 : Fin κ → R} {w0 w1 : Fin m → R} {γ : ℕ}
    (hfresh : CCSFreshRelLane cr N A lay cs P x (b - 1) cm1 w1)
    (hacc : LaneAccRel bE rt pos lay N A (cs.priv P) γ inst w0)
    (y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R) (hy : y.2.2.2 ∈ Ch.C) :
    LaneStepAccepts cr ctw idx bE rt pos lay bits N A b (γ + Ch.T * (b - 1)) cs P x inst cm1
        (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y ∧
      stepOut1 (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y =
        w0 + y.2.2.2 • w1 ∧
      LaneAccRel bE rt pos lay N A (cs.priv P) (γ + Ch.T * (b - 1))
        (laneStepOut cr ctw idx bE rt bits inst cm1
          (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y)
        (w0 + y.2.2.2 • w1) ∧
      (∀ a, laneStackRow bE rt pos lay (cs.priv P)
        (laneStepOut cr ctw idx bE rt bits inst cm1
          (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).r
        (laneStepOut cr ctw idx bE rt bits inst cm1
          (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).G a
        (laneStepOut cr ctw idx bE rt bits inst cm1
          (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).u
        (laneStepOut cr ctw idx bE rt bits inst cm1
          (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).Y
        (w0 + y.2.2.2 • w1) = 0) ∧
      (laneStepOut cr ctw idx bE rt bits inst cm1
        (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).e = 0 := by
  set fe := laneHonest cr ctw idx bE rt pos lay bits b cs P x inst w0 w1
  set G := laneMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2 y.1.1.2
  set Y1 := fe.Y1 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2
  set Y0 := fe.Y0 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2
  have hv := laneValid_of_rel cr idx bE rt pos lay hN hb hDM A cs P x inst hfresh hacc
  obtain ⟨hfe, hex⟩ := lane_complete cr ctw idx bE rt pos lay bits hb hDM cs P x inst hv y.1.1
  have hex' : ∀ a, laneStackRow bE rt pos lay (cs.priv P) y.1.1.1.2.2.2 G a 1 Y1 w1 = 0 ∧
      laneStackRow bE rt pos lay (cs.priv P) y.1.1.1.2.2.2 G a inst.u Y0 w0 = 0 := hex
  obtain ⟨hfold, hw⟩ := rowFold_complete Ch
    (totalDegree_laneStackRowPoly_le bE rt pos lay (cs.priv P) y.1.1.1.2.2.2 G) hacc.1 hacc.2.1
    hfresh.1 hfresh.2.1 (u0 := inst.u) (Y0 := Y0) (Y1 := Y1)
    (fun a => by rw [eval_laneStackRowPoly, eval_homogenize_laneStackRowPoly]; exact hex' a)
    y.1.2 y.2.1 y.2.2.1 hy
  have h : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b (γ + Ch.T * (b - 1)) cs P x inst
      cm1 (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y := ⟨hfe, hfold⟩
  have hrel : LaneAccRel bE rt pos lay N A (cs.priv P) (γ + Ch.T * (b - 1))
      (laneStepOut cr ctw idx bE rt bits inst cm1
        (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y)
      (w0 + y.2.2.2 • w1) := by
    rw [← hw]
    exact laneStepAccepts_out h
  have hrow : ∀ a, laneStackRow bE rt pos lay (cs.priv P) y.1.1.1.2.2.2 G a
      (inst.u + ∑ _j : Fin 1, y.2.2.2) (Y0 + ∑ _j : Fin 1, y.2.2.2 • Y1)
      (w0 + y.2.2.2 • w1) = 0 := fun a => by
    rw [Fin.sum_univ_one, Fin.sum_univ_one, show inst.u + y.2.2.2 = inst.u + y.2.2.2 * 1 by ring,
      laneStackRow_add_smul, (hex' a).2, (hex' a).1, mul_zero, add_zero]
  have hrow' : ∀ a, laneStackRow bE rt pos lay (cs.priv P)
      (laneStepOut cr ctw idx bE rt bits inst cm1
        (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).r
      (laneStepOut cr ctw idx bE rt bits inst cm1
        (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).G a
      (laneStepOut cr ctw idx bE rt bits inst cm1
        (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).u
      (laneStepOut cr ctw idx bE rt bits inst cm1
        (laneStepHonest cr ctw idx bE rt pos lay bits b cs P x inst cm1 w0 w1) y).Y
      (w0 + y.2.2.2 • w1) = 0 := hrow
  refine ⟨h, hw, hrel, hrow', ?_⟩
  have he := hrel.2.2
  simp only [hrow', mul_zero, sum_const_zero] at he
  exact he.symm

end Complete

section Bind

variable {cr ctw idx bE rt pos lay bits} {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
  {b γ : ℕ} {cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s} {P : Finset (Fin ℓz → Bool)}
  {x : (Fin ℓz → Bool) → ZMod q} {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t}
  {cm1 : Fin κ → R} {pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t}

/-- Binding by comparing outputs: the collision of an accepted tuple against the openings
extracted from two accepted values `c ≠ c'` of `C` at one `((π, σ), δ, α_f)` is `0` or a solution
of `MSIS_{6Tγ}`, for every path of the tuple. -/
theorem laneCollision_spec (Ch : ChallengeSet N) {τ₀ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R}
    {δ₀ α₀ c c' : R} (hc : c ∈ Ch.C) (hc' : c' ∈ Ch.C) (hne : c ≠ c')
    (h₁ : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
      (τ₀, δ₀, α₀, c))
    (h₂ : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
      (τ₀, δ₀, α₀, c'))
    {y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R} (hy : y.2.2.2 ∈ Ch.C)
    (hyacc : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y) :
    bindCollision pr τ₀ δ₀ α₀ c c' y = 0 ∨
      IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₀ δ₀ α₀ c c' y) :=
  rewindCollision_one_spec (w := fun c => ((pr.fold fun _ => τ₀).out δ₀ α₀ c).w)
    (c := fun _ => c) (c' := fun _ => c') (c'' := fun _ => y.2.2.2) Ch hc hc' hy hne
    h₁.isAffOpening h₂.isAffOpening hyacc.isAffOpening

/-- The extracted openings open the commitments: `A w̄_0 = cm_0` and `A w̄_1 = cm_1`. -/
theorem mulVec_laneExtract {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R} {δ α c c' : R}
    (hz : IsUnit (c - c'))
    (h₁ : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr (τ, δ, α, c))
    (h₂ : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
      (τ, δ, α, c')) :
    A *ᵥ bindExtract pr τ δ α c c' 0 = inst.cm ∧ A *ᵥ bindExtract pr τ δ α c c' 1 = cm1 := by
  have hwj : ∀ j, IsAffOpening N A γ (Fin.cons inst.cm fun _ => cm1 : Fin (1 + 1) → Fin κ → R)
      (Function.update (fun _ => c) j ((fun _ => c') j))
      ((pr.fold fun _ => τ).out δ α (Function.update (fun _ => c) j ((fun _ => c') j))).w :=
    fun j => by
      simp only [update_const_fin_one]
      exact h₂.isAffOpening
  have h := mulVec_rewindExtract (w := fun c => ((pr.fold fun _ => τ).out δ α c).w)
    (fun _ => hz) h₁.isAffOpening hwj
  exact ⟨h 0, h 1⟩

/-- Path independence. Rewind at `(τ_1, δ_1, α_1)` with `c_1 ≠ c_1'` and at `(τ_2, δ_2, α_2)` with
`c_2 ≠ c_2'`, all accepted and in `C`. The two collisions of the second pair's outputs against the
first openings are `0` or solutions of `MSIS_{6Tγ}`, and if both are `0` the two extractions
agree. -/
theorem lane_bind_compare (Ch : ChallengeSet N) {τ₁ τ₂ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R}
    {δ₁ α₁ c₁ c₁' δ₂ α₂ c₂ c₂' : R} (hc₁ : c₁ ∈ Ch.C) (hc₁' : c₁' ∈ Ch.C) (hne₁ : c₁ ≠ c₁')
    (hc₂ : c₂ ∈ Ch.C) (hc₂' : c₂' ∈ Ch.C) (hne₂ : c₂ ≠ c₂')
    (h₁ : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
      (τ₁, δ₁, α₁, c₁))
    (h₁' : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
      (τ₁, δ₁, α₁, c₁'))
    (h₂ : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
      (τ₂, δ₂, α₂, c₂))
    (h₂' : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
      (τ₂, δ₂, α₂, c₂')) :
    (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂) = 0 ∨
        IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂))) ∧
      (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂') = 0 ∨
        IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂'))) ∧
      (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂) = 0 →
        bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂') = 0 →
        bindExtract pr τ₂ δ₂ α₂ c₂ c₂' = bindExtract pr τ₁ δ₁ α₁ c₁ c₁') :=
  ⟨laneCollision_spec Ch hc₁ hc₁' hne₁ h₁ h₁' hc₂ h₂,
    laneCollision_spec Ch hc₁ hc₁' hne₁ h₁ h₁' hc₂' h₂', fun e₁ e₂ =>
      rewindExtract_one_of_collision (w := fun c => ((pr.fold fun _ => τ₁).out δ₁ α₁ c).w)
        (w₂ := fun c => ((pr.fold fun _ => τ₂).out δ₂ α₂ c).w) (c := fun _ => c₁)
        (c' := fun _ => c₁') (c₂ := fun _ => c₂) (c₂' := fun _ => c₂')
        (Ch.isUnit_sub _ hc₁ _ hc₁' hne₁) (Ch.isUnit_sub _ hc₂ _ hc₂' hne₂) e₁ e₂⟩

end Bind

section Tree

variable {cr ctw idx bE rt pos lay bits}

/-- Special soundness of the step on trees. For a norm that is the largest centred coefficient,
`1 ≤ b`, `D ≤ M` and `ν ≤ 2^t` stacked rows, take a tree of the front end (`stackTree`: at least
`2` children per coordinate of `α` and of `β_lo`, `3` values of `γ`, more than `max(2b, deg + 1)`
children in every round, and at least `2` children per coordinate of `λ⃗`), and below every path
`π` of it a set `Sσ π ⊆ C` of at least `ν` values of `σ`, below every `(π, σ)` a set `Sδ ⊆ C` of
at least `ν` values of `δ`, below each a set `Sα ⊆ C` of at least `t + 1` values of `α_f`, and
below each a set `Sc ⊆ C` of at least `2` values of `c`. Suppose the step accepts at every leaf,
and extract `w̄ = bindExtract P τ_0 δ_0 α_0 c c'` from two leaves with `c ≠ c'`. Then the collision
at every leaf is `0` or a solution of `MSIS_{6Tγ}`, and if all are `0`, `w̄` is valid: `w̄_1` is a
fresh witness of `cm_1` in `CCSFreshRelLane` with bound `b − 1`, so its decoding with `z_P = x`
satisfies the CCS, and `w̄_0` is in `LaneAccRel` with the input's carried point and multipliers and
bound `γ + T(b − 1)`. -/
theorem lane_step_tree_extract {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cm1 : Fin κ → R) (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t) {γ : ℕ}
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, laneDeg (ℓ₀ + ℓ₁) b cs.degree i < (Tr α βlo γ i pre).card)
    {Tlam : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂}
    (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    {Sσ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Finset R}
    (hSσ : ∀ π ∈ stackTree Tα Tβ Sγ Tr Tlam, Sσ π ⊆ Ch.C ∧ ν ≤ #(Sσ π))
    {Sδ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → Finset R}
    {Sα : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Finset R}
    {Sc : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → Finset R}
    (hSδ : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, Sδ τ ⊆ Ch.C ∧ ν ≤ #(Sδ τ))
    (hSα : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, ∀ δ ∈ Sδ τ,
      Sα τ δ ⊆ Ch.C ∧ t + 1 ≤ #(Sα τ δ))
    (hSc : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, ∀ δ ∈ Sδ τ, ∀ α ∈ Sα τ δ,
      Sc τ δ α ⊆ Ch.C ∧ 2 ≤ #(Sc τ δ α))
    (hacc : ∀ y, StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc y →
      LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y)
    {τ₀ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R} {δ₀ α₀ c c' : R}
    (h₀ : StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc (τ₀, δ₀, α₀, c))
    (h₀' : StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc (τ₀, δ₀, α₀, c'))
    (hne : c ≠ c') :
    (∀ y, StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc y →
        bindCollision pr τ₀ δ₀ α₀ c c' y = 0 ∨
          IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₀ δ₀ α₀ c c' y)) ∧
      ((∀ y, StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc y →
          bindCollision pr τ₀ δ₀ α₀ c c' y = 0) →
        LaneBindValid cr bE rt pos lay N A cs P x b γ Ch.T inst cm1
          (bindExtract pr τ₀ δ₀ α₀ c c')) := by
  classical
  set Γ := stackTree Tα Tβ Sγ Tr Tlam
  set Γ' := stackSTree Γ Sσ
  have hleafC : ∀ y, StepTreeLeaf Γ' Sδ Sα Sc y → y.2.2.2 ∈ Ch.C := fun y hy =>
    (hSc y.1 hy.1 _ hy.2.1 _ hy.2.2.1).1 hy.2.2.2
  have h₁ := hacc _ h₀
  have h₂ := hacc _ h₀'
  have hz : IsUnit (c - c') := Ch.isUnit_sub _ (hleafC _ h₀) _ (hleafC _ h₀') hne
  refine ⟨fun y hy => laneCollision_spec Ch (hleafC _ h₀) (hleafC _ h₀') hne h₁ h₂ (hleafC y hy)
    (hacc y hy), fun hzero => ?_⟩
  set o := bindExtract pr τ₀ δ₀ α₀ c c'
  obtain ⟨ho0, ho1⟩ := mulVec_laneExtract hz h₁ h₂
  have hC : ∀ a ∈ Ch.C, ∀ b ∈ Ch.C, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a ha b hb hab).mem_nonZeroDivisors
  have hout : ∀ τ ∈ Γ', ∀ δ ∈ Sδ τ, ∀ α ∈ Sα τ δ, ∀ c'' ∈ Sc τ δ α,
      LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr (τ, δ, α, c'') ∧
        OnLine pr o (τ, δ, α, c'') := fun τ hτ δ hδ α hα c'' hc'' =>
    ⟨hacc _ ⟨hτ, hδ, hα, hc''⟩, (bindCollision_eq_zero_iff hz _).mp (hzero _ ⟨hτ, hδ, hα, hc''⟩)⟩
  have hex : ∀ π ∈ Γ, (pr.rp 0).LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
      (pr.rp 0).LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (o 1) π := by
    intro π hπ
    obtain ⟨σ, hσ⟩ : (Sσ π).Nonempty := card_pos.mp (by
      have := (hSσ π hπ).2
      have hν : 0 < ν := Fin.pos_iff_nonempty.mpr bE.index_nonempty
      omega)
    have hτ : (π, σ) ∈ Γ' := ⟨hπ, hσ⟩
    obtain ⟨δ, hδ⟩ : (Sδ (π, σ)).Nonempty := card_pos.mp (by
      have := (hSδ _ hτ).2
      have hν : 0 < ν := Fin.pos_iff_nonempty.mpr bE.index_nonempty
      omega)
    obtain ⟨α, hα⟩ : (Sα (π, σ) δ).Nonempty := card_pos.mp (by have := (hSα _ hτ δ hδ).2; omega)
    obtain ⟨c'', hc''⟩ : (Sc (π, σ) δ α).Nonempty :=
      card_pos.mp (by have := (hSc _ hτ δ hδ α hα).2; omega)
    refine ⟨(hout _ hτ δ hδ α hα c'' hc'').1.1, fun a => ?_⟩
    have hcl := rowFold_sound_tree hC hn
      (totalDegree_laneStackRowPoly_le bE rt pos lay (cs.priv P) π.1.2.2.2
        (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2 π.2))
      inst.cm cm1 inst.u ((pr.rp 0).Y0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2)
      ((pr.rp 0).Y1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) (hSσ π hπ).1 (hSσ π hπ).2
      (Sδ := fun σ => Sδ (π, σ)) (Sα := fun σ => Sα (π, σ)) (Sc := fun σ => Sc (π, σ))
      (fun σ hσ' => hSδ _ ⟨hπ, hσ'⟩)
      (fun σ hσ' δ hδ => ⟨(hSα _ ⟨hπ, hσ'⟩ δ hδ).1, by have := (hSα _ ⟨hπ, hσ'⟩ δ hδ).2; omega⟩)
      (fun σ hσ' δ hδ α hα => ⟨(hSc _ ⟨hπ, hσ'⟩ δ hδ α hα).1,
        by have := (hSc _ ⟨hπ, hσ'⟩ δ hδ α hα).2; omega⟩)
      (fun σ => pr.fold fun _ => (π, σ))
      (fun σ hσ' δ hδ α hα => by
        obtain ⟨c'', hc''⟩ : (Sc (π, σ) δ α).Nonempty :=
          card_pos.mp (by have := (hSc _ ⟨hπ, hσ'⟩ δ hδ α hα).2; omega)
        exact (hout _ ⟨hπ, hσ'⟩ δ hδ α hα c'' hc'').1.2.1) (w0 := o 0) (w1 := o 1)
      fun σ hσ' δ hδ α hα c'' hc'' => by
        obtain ⟨hy, hline⟩ := hout _ ⟨hπ, hσ'⟩ δ hδ α hα c'' hc''
        have h := hy.2.2.2.2.2.2
        have e : ((pr.fold fun _ => (π, σ)).out δ α fun _ => c'').w = o 0 + c'' • o 1 := hline
        rwa [e] at h
    have h := hcl a
    rw [eval_laneStackRowPoly, eval_homogenize_laneStackRowPoly] at h
    exact h
  obtain ⟨hfr, heq⟩ := lane_sound_tree_fresh cr ctw idx bE rt pos lay bits hN hb hDM A cs P x
    inst (pr.rp 0) ho1 hα hβ hγ hr hlam hex
  have hnorm : N.vecNorm (o 0) ≤ γ + Ch.T * (b - 1) := by
    have hxl : OnLine pr o (τ₀, δ₀, α₀, c) := (bindCollision_eq_zero_iff hz _).mp (hzero _ h₀)
    have h0 : o 0 = stepOut1 pr (τ₀, δ₀, α₀, c) - ∑ _j : Fin 1, c • o 1 := by
      rw [Fin.sum_univ_one, hxl, add_sub_cancel_right]
    rw [h0]
    have h := vecNorm_sub_sum_smul_le (k := 1) (N := N) (T := Ch.T) (B := b - 1)
      (c := fun _ => c) (wbar := fun _ => o 1) (fun _ => Ch.opNorm_le _ (hleafC _ h₀))
      h₁.isAffOpening.2 fun _ => hfr.2.1
    rwa [one_mul] at h
  exact ⟨hfr, ho0, hnorm, heq⟩

end Tree

end ProtogaLattice.Protocols
