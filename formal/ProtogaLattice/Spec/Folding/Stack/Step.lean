import ProtogaLattice.Proofs.Folding.Merged.Count
import ProtogaLattice.Proofs.Folding.Merged.Fold
import ProtogaLattice.Proofs.Folding.Merged.Extractor
import ProtogaLattice.Spec.Folding.Stack.FrontEnd

/-!
# The stacked step: the stacked front end, then DR-001's fold at degree `1` on the stacked rows

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 4 and 5. DR-015's step with
the stacked front end (`Spec.Folding.Stack.FrontEnd`) in place of the merged one, and the fold on the
`ν` stacked claim rows (`Spec.Folding.Stack.Acc`) in place of the `(s + 1)ν` claim rows at a point.

A step reads a stacked accumulator instance `(cm_0, r, G, Ŷ, β, e, u_0)` and a fresh commitment
`cm_1` with public values `x`. Its challenges are the stacked front end's path
`π = (α, β_lo, γ, r', λ⃗)`, then `σ`, `δ`, `α_f` and `c` of the challenge set; a tuple is
`((π, σ), δ, α_f, c)`. The prover (`StackStepProver`) is a `StepProver` whose path is `(π, σ)`: its
range-proof prover `rp 0` is the stacked front end's prover, which sends the claims `Ŷ_1` and `Ŷ_0`
at `r'_hi`, and its fold prover runs DR-001's fold at `d = 1` on the rows
`stackRowPoly r'_hi G'`, with the multipliers `G' = stackMult` of `π`, on the input
`(cm_0, Ŷ_0, σ⃗, 0, u_0)`, `(cm_1, Ŷ_1)` (`stackFoldInput`). So `bindExtract`, `bindCollision`,
`OnLine` and `stepOut1` of `Proofs.Folding.Merged.Extractor` apply as they are.

* `stackInst o r G` is DR-001's accumulator `o` with the carried point `r` and the multipliers `G`;
  for the stacked rows at `r` with `G` and slack `1`, DR-001's relation is `StackAccRel`
  (`stackAccRel_stackInst_iff`).
* `StackStepAccepts`: the stacked front end accepts `π` and DR-001's verifier accepts the fold at
  `(δ, α_f, c)` with output bound `γ`. The output accumulator is `stackStepOut`, with the carried
  point `r'_hi` and the multipliers `G'`, in `StackAccRel` (`stackStepAccepts_out`).
* `StackBindValid`: the fresh opening is in `CCSFreshRelCoeff` with bound `b − 1`, and the
  accumulator's opening is in `StackAccRel` with bound `γ + T(b − 1)`.
* `stack_step_complete`: from a fresh witness in `CCSFreshRelCoeff` and an accumulator witness in
  `StackAccRel`, the honest prover is accepted at every tuple with `c ∈ C`, with output
  `w_0 + c w_1`, bound `γ + T(b − 1)`, and its output in `StackAccRel`; every stacked row of the
  output vanishes (`stackRow_add_smul`), so `e* = 0`.
* `stackCollision_spec`, `mulVec_stackExtract`, `stack_bind_compare`: the accepted outputs open
  `cm_0 + c cm_1` whatever the path, so every accepted tuple's collision against openings
  extracted from two values of `c` is `0` or a solution of `MSIS_{6Tγ}`, and openings extracted at
  two tuples agree or one of two computed vectors is such a solution.
* `stack_identity_at`: at one `((π, σ), δ, α_f)`, two accepted values of `c` on an opening's line
  give the stacked front end's acceptance and the fold's two identities on the stacked rows.
* `stack_step_tree_extract`: special soundness on trees. If the step accepts at every leaf of a
  tree of the stacked front end (`stackTree`) with, below every `π`, `ν` values of `σ`, `ν` of `δ`,
  `t + 1` of `α_f` and `2` of `c` for `ν ≤ 2^t`, then the collision at every leaf is `0` or a
  solution of `MSIS_{6Tγ}`, and if every collision is `0` the extracted openings are valid. The
  fold's tree lemma (`rowFold_sound_tree`) makes the stacked rows exact on every path `π`, and the
  stacked front end's tree soundness (`stack_sound_tree_fresh`) gives the fresh relation and the
  accumulator's equation.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Defs

/-- The stacked step's prover, a `StepProver` whose path is `(π, σ)`: the stacked front end's
prover `rp 0`, and DR-001's fold prover after `(π, σ)`. -/
abbrev StackStepProver (R E : Type*) [CommRing R] [CommRing E] (ℓ₀ ℓ ℓ₂ J ν m t : ℕ) : Type _ :=
  StepProver R m t 1 (StackPath E ℓ₀ ℓ ℓ₂ × R) (StackProver R E ℓ₀ ℓ ℓ₂ J ν)

/-- The stacked front end's paths with `σ`: `π` in the set `Γ` and `σ ∈ Sσ π`. -/
def stackSTree {E R : Type*} {ℓ₀ ℓ ℓ₂ : ℕ} (Γ : Set (StackPath E ℓ₀ ℓ ℓ₂))
    (Sσ : StackPath E ℓ₀ ℓ ℓ₂ → Finset R) : Set (StackPath E ℓ₀ ℓ ℓ₂ × R) :=
  {τ | τ.1 ∈ Γ ∧ τ.2 ∈ Sσ τ.1}

end Defs

section Inst

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} {cr : CoeffRep q R D}
  {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ m s κ t : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)

/-- DR-001's accumulator `(cm, x, β, e, u)` with the carried point `r` and the multipliers `G`:
`(cm, r, G, x, β, e, u)`. -/
def stackInst (o : HAccInst R κ ν t) (r : Fin ℓ₁ → E) (G : Fin (s + 1) → Fin D → E) :
    StackAccInst R E κ ℓ₁ s D ν t :=
  ⟨o.cm, r, G, o.x, o.β, o.e, o.u⟩

/-- For the stacked rows at `r` with the multipliers `G` and slack `1`, DR-001's homogenized
relation is `StackAccRel`. -/
theorem stackAccRel_stackInst_iff (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (γ : ℕ) (o : HAccInst R κ ν t) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (w : Fin m → R) :
    StackAccRel bE rt pos N A cs γ (stackInst o r G) w ↔
      HAccRel N A (stackRowPoly bE rt pos cs r G) 1 γ 1 o ⟨w, 1⟩ := by
  have he : (∑ a : Fin ν, pow o.β a * stackRow bE rt pos cs r G a o.u o.x w = o.e) ↔
      HAccEq (stackRowPoly bE rt pos cs r G) 1 o w := by
    simp only [HAccEq, eval_homogenize_stackRowPoly]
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
  (rt : RingTwist cr) {ℓ₁ m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

section Accept

/-- The fold's input on the path `(π, σ)`: the accumulator `(cm_0, Ŷ_0, σ⃗, 0, u_0)` and the
fresh input `(cm_1, Ŷ_1)`, with the stacked front end's claims on `π`. -/
def stackFoldInput (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) :
    HFoldInput R κ ν t 1 :=
  pointFoldInput t inst.cm cm1 inst.u (fe.Y0 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2)
    (fe.Y1 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2) τ.2

/-- The stacked step accepts at the tuple `y = ((π, σ), δ, α_f, c)` with output bound `γ`: the
stacked front end accepts `π`, and DR-001's verifier accepts the fold at `d = 1` of the `ν`
stacked rows at `r'_hi` with the multipliers `stackMult` of `π`. -/
def StackStepAccepts (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (b γ : ℕ)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t)
    (y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R) : Prop :=
  (pr.rp 0).Accepts cr ctw idx bE rt bits b cs P x inst y.1.1 ∧
    HFoldAccepts N A (stackRowPoly bE rt pos (cs.priv P) (mergedHi y.1.1.1)
        (stackMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2 y.1.1.2)) 1 γ
      (stackFoldInput inst cm1 (pr.rp 0) y.1) (pr.fold fun _ => y.1) y.2.1 y.2.2.1
      fun _ => y.2.2.2

/-- The output accumulator at `y = ((π, σ), δ, α_f, c)`: `(cm_0 + c cm_1, r'_hi, G',
Ŷ_0 + c Ŷ_1, σ⃗ + α_f δ⃗, ∑_i F_i α_f^i + G(c), u_0 + c)`, with the multipliers `G' = stackMult` of
`π`. -/
noncomputable def stackStepOut (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t)
    (y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R) : StackAccInst R E κ ℓ₁ s D ν t :=
  stackInst (hfoldVerifier (stackFoldInput inst cm1 (pr.rp 0) y.1) y.2.1 y.2.2.1
      ((pr.fold fun _ => y.1).F y.2.1) ((pr.fold fun _ => y.1).G y.2.1 y.2.2.1) fun _ => y.2.2.2)
    (mergedHi y.1.1.1)
    (stackMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2 y.1.1.2)

variable {cr ctw idx bE rt pos bits}

/-- An accepted output opens `cm_0 + c cm_1` with norm at most `γ`, whatever the path. -/
theorem StackStepAccepts.isAffOpening {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {b γ : ℕ} {cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s} {P : Finset (Fin ℓ₁ → Bool)}
    {x : (Fin ℓ₁ → Bool) → ZMod q} {inst : StackAccInst R E κ ℓ₁ s D ν t} {cm1 : Fin κ → R}
    {pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t}
    {y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R}
    (h : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr y) :
    IsAffOpening N A γ (Fin.cons inst.cm fun _ => cm1 : Fin (1 + 1) → Fin κ → R)
      (fun _ => y.2.2.2) (stepOut1 pr y) :=
  h.2.isAffOpening

/-- The output accumulator is in `StackAccRel` with bound `γ`, with the output witness. -/
theorem stackStepAccepts_out {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {b γ : ℕ}
    {cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s} {P : Finset (Fin ℓ₁ → Bool)} {x : (Fin ℓ₁ → Bool) → ZMod q}
    {inst : StackAccInst R E κ ℓ₁ s D ν t} {cm1 : Fin κ → R}
    {pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t}
    {y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R}
    (h : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr y) :
    StackAccRel bE rt pos N A (cs.priv P) γ (stackStepOut cr ctw idx bE rt bits inst cm1 pr y)
      (stepOut1 pr y) :=
  (stackAccRel_stackInst_iff bE rt pos N A (cs.priv P) γ _ _ _ _).mpr (rowFold_out h.2)

end Accept

section Valid

/-- The openings `o = (w̄_0, w̄_1)` are valid: `w̄_1` is a fresh witness of `cm_1` in
`CCSFreshRelCoeff` with bound `b − 1`, and `w̄_0` is in `StackAccRel` with bound `γ + T(b − 1)`. -/
def StackBindValid (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (b γ T : ℕ) (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (o : Fin (1 + 1) → Fin m → R) : Prop :=
  CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 (o 1) ∧
    StackAccRel bE rt pos N A (cs.priv P) (γ + T * (b - 1)) inst (o 0)

end Valid

section Complete

/-- The honest stacked step prover from the openings `w_0` of `cm_0` and `w_1` of `cm_1`: the
stacked front end's honest prover, and DR-001's honest fold on every path. -/
noncomputable def stackStepHonest (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R) (w0 w1 : Fin m → R) :
    StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t where
  rp _ := stackHonest cr ctw idx bE rt pos bits b cs P x inst w0 w1
  fold τ := hfoldHonest 1 (stackRowPoly bE rt pos (cs.priv P) (mergedHi (τ 0).1.1)
      (stackMult cr ctw idx bE bits (inst.toLin bE rt) (τ 0).1.1.2.1 (τ 0).1.1.2.2.2 (τ 0).1.2))
    (stackFoldInput inst cm1 (stackHonest cr ctw idx bE rt pos bits b cs P x inst w0 w1) (τ 0))
    (Fin.cons w0 fun _ => w1)

/-- Completeness of the stacked step. For a norm that is the largest centred coefficient, a fresh
witness `w_1` of `cm_1` in `CCSFreshRelCoeff` with bound `b − 1` and an accumulator witness `w_0`
in `StackAccRel` with bound `γ`, the honest prover is accepted at every tuple
`((π, σ), δ, α_f, c)` with `c ∈ C`, with output bound `γ + T(b − 1)`; its output witness is
`w_0 + c w_1`; the output accumulator, at the carried point `r'_hi` with the multipliers
`stackMult` of `π`, is in `StackAccRel` with that bound; and every stacked row of the output
vanishes, so its `e*` is `0`. -/
theorem stack_step_complete {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) {cm1 : Fin κ → R} {w0 w1 : Fin m → R} {γ : ℕ}
    (hfresh : CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1)
    (hacc : StackAccRel bE rt pos N A (cs.priv P) γ inst w0)
    (y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R) (hy : y.2.2.2 ∈ Ch.C) :
    StackStepAccepts cr ctw idx bE rt pos bits N A b (γ + Ch.T * (b - 1)) cs P x inst cm1
        (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y ∧
      stepOut1 (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y =
        w0 + y.2.2.2 • w1 ∧
      StackAccRel bE rt pos N A (cs.priv P) (γ + Ch.T * (b - 1))
        (stackStepOut cr ctw idx bE rt bits inst cm1
          (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y)
        (w0 + y.2.2.2 • w1) ∧
      (∀ a, stackRow bE rt pos (cs.priv P)
        (stackStepOut cr ctw idx bE rt bits inst cm1
          (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).r
        (stackStepOut cr ctw idx bE rt bits inst cm1
          (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).G a
        (stackStepOut cr ctw idx bE rt bits inst cm1
          (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).u
        (stackStepOut cr ctw idx bE rt bits inst cm1
          (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).Y
        (w0 + y.2.2.2 • w1) = 0) ∧
      (stackStepOut cr ctw idx bE rt bits inst cm1
        (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).e = 0 := by
  set fe := stackHonest cr ctw idx bE rt pos bits b cs P x inst w0 w1
  set G := stackMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2 y.1.1.2
  set Y1 := fe.Y1 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2
  set Y0 := fe.Y0 y.1.1.1.1 y.1.1.1.2.1 y.1.1.1.2.2.1 y.1.1.1.2.2.2 y.1.1.2
  have hv : MergedValidL cr idx bE pos b cs P x (inst.toLin bE rt) w0 w1 :=
    (mergedValidL_stack_iff bE rt pos idx b cs P x inst w0 w1).mpr
      ⟨(freshNC_iff cr idx pos hN hb hDM w1).mpr hfresh.2.1, hfresh.2.2, hacc.2.2⟩
  obtain ⟨hfe, hex⟩ := stack_complete cr ctw idx bE rt pos bits hb hDM cs P x inst hv y.1.1
  have hex' : ∀ a, stackRow bE rt pos (cs.priv P) (mergedHi y.1.1.1) G a 1 Y1 w1 = 0 ∧
      stackRow bE rt pos (cs.priv P) (mergedHi y.1.1.1) G a inst.u Y0 w0 = 0 := hex
  obtain ⟨hfold, hw⟩ := rowFold_complete Ch
    (totalDegree_stackRowPoly_le bE rt pos (cs.priv P) (mergedHi y.1.1.1) G) hacc.1 hacc.2.1
    hfresh.1 hfresh.2.1 (u0 := inst.u) (Y0 := Y0) (Y1 := Y1)
    (fun a => by rw [eval_stackRowPoly, eval_homogenize_stackRowPoly]; exact hex' a)
    y.1.2 y.2.1 y.2.2.1 hy
  have h : StackStepAccepts cr ctw idx bE rt pos bits N A b (γ + Ch.T * (b - 1)) cs P x inst cm1
      (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y := ⟨hfe, hfold⟩
  have hrel : StackAccRel bE rt pos N A (cs.priv P) (γ + Ch.T * (b - 1))
      (stackStepOut cr ctw idx bE rt bits inst cm1
        (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y)
      (w0 + y.2.2.2 • w1) := by
    rw [← hw]
    exact stackStepAccepts_out h
  have hrow : ∀ a, stackRow bE rt pos (cs.priv P) (mergedHi y.1.1.1) G a
      (inst.u + ∑ _j : Fin 1, y.2.2.2) (Y0 + ∑ _j : Fin 1, y.2.2.2 • Y1)
      (w0 + y.2.2.2 • w1) = 0 := fun a => by
    rw [Fin.sum_univ_one, Fin.sum_univ_one, show inst.u + y.2.2.2 = inst.u + y.2.2.2 * 1 by ring,
      stackRow_add_smul, (hex' a).2, (hex' a).1, mul_zero, add_zero]
  have hrow' : ∀ a, stackRow bE rt pos (cs.priv P)
      (stackStepOut cr ctw idx bE rt bits inst cm1
        (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).r
      (stackStepOut cr ctw idx bE rt bits inst cm1
        (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).G a
      (stackStepOut cr ctw idx bE rt bits inst cm1
        (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).u
      (stackStepOut cr ctw idx bE rt bits inst cm1
        (stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1) y).Y
      (w0 + y.2.2.2 • w1) = 0 := hrow
  refine ⟨h, hw, hrel, hrow', ?_⟩
  have he := hrel.2.2
  simp only [hrow', mul_zero, sum_const_zero] at he
  exact he.symm

end Complete

section Bind

variable {cr ctw idx bE rt pos bits} {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {b γ : ℕ}
  {cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s} {P : Finset (Fin ℓ₁ → Bool)} {x : (Fin ℓ₁ → Bool) → ZMod q}
  {inst : StackAccInst R E κ ℓ₁ s D ν t} {cm1 : Fin κ → R}
  {pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t}

/-- Binding by comparing outputs: the collision of an accepted tuple against the openings
extracted from two accepted values `c ≠ c'` of `C` at one `((π, σ), δ, α_f)` is `0` or a solution
of `MSIS_{6Tγ}`, for every path of the tuple. -/
theorem stackCollision_spec (Ch : ChallengeSet N) {τ₀ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R}
    {δ₀ α₀ c c' : R} (hc : c ∈ Ch.C) (hc' : c' ∈ Ch.C) (hne : c ≠ c')
    (h₁ : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ₀, δ₀, α₀, c))
    (h₂ : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ₀, δ₀, α₀, c'))
    {y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R} (hy : y.2.2.2 ∈ Ch.C)
    (hyacc : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr y) :
    bindCollision pr τ₀ δ₀ α₀ c c' y = 0 ∨
      IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₀ δ₀ α₀ c c' y) :=
  rewindCollision_one_spec (w := fun c => ((pr.fold fun _ => τ₀).out δ₀ α₀ c).w)
    (c := fun _ => c) (c' := fun _ => c') (c'' := fun _ => y.2.2.2) Ch hc hc' hy hne
    h₁.isAffOpening h₂.isAffOpening hyacc.isAffOpening

/-- The extracted openings open the commitments: `A w̄_0 = cm_0` and `A w̄_1 = cm_1`. -/
theorem mulVec_stackExtract {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R} {δ α c c' : R}
    (hz : IsUnit (c - c'))
    (h₁ : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ, δ, α, c))
    (h₂ : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ, δ, α, c')) :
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
`c_2 ≠ c_2'`, all accepted and in `C`, the paths `τ_i = (π_i, σ_i)` of the stacked front end
arbitrary. The two collisions of the second pair's outputs against the first openings are `0` or
solutions of `MSIS_{6Tγ}`, and if both are `0` the two extractions agree, both openings at
once. -/
theorem stack_bind_compare (Ch : ChallengeSet N) {τ₁ τ₂ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R}
    {δ₁ α₁ c₁ c₁' δ₂ α₂ c₂ c₂' : R} (hc₁ : c₁ ∈ Ch.C) (hc₁' : c₁' ∈ Ch.C) (hne₁ : c₁ ≠ c₁')
    (hc₂ : c₂ ∈ Ch.C) (hc₂' : c₂' ∈ Ch.C) (hne₂ : c₂ ≠ c₂')
    (h₁ : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ₁, δ₁, α₁, c₁))
    (h₁' : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr
      (τ₁, δ₁, α₁, c₁'))
    (h₂ : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ₂, δ₂, α₂, c₂))
    (h₂' : StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr
      (τ₂, δ₂, α₂, c₂')) :
    (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂) = 0 ∨
        IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂))) ∧
      (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂') = 0 ∨
        IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂'))) ∧
      (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂) = 0 →
        bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂') = 0 →
        bindExtract pr τ₂ δ₂ α₂ c₂ c₂' = bindExtract pr τ₁ δ₁ α₁ c₁ c₁') :=
  ⟨stackCollision_spec Ch hc₁ hc₁' hne₁ h₁ h₁' hc₂ h₂,
    stackCollision_spec Ch hc₁ hc₁' hne₁ h₁ h₁' hc₂' h₂', fun e₁ e₂ =>
      rewindExtract_one_of_collision (w := fun c => ((pr.fold fun _ => τ₁).out δ₁ α₁ c).w)
        (w₂ := fun c => ((pr.fold fun _ => τ₂).out δ₂ α₂ c).w) (c := fun _ => c₁)
        (c' := fun _ => c₁') (c₂ := fun _ => c₂) (c₂' := fun _ => c₂')
        (Ch.isUnit_sub _ hc₁ _ hc₁' hne₁) (Ch.isUnit_sub _ hc₂ _ hc₂' hne₂) e₁ e₂⟩

/-- The fixed-`((π, σ), δ, α_f)` step. Let `S` be a sampling set with at least two elements. If at
every `c ∈ S` the step accepts at `((π, σ), δ, α_f, c)` with its output on the line of
`o = (w̄_0, w̄_1)`, then the stacked front end accepts `π`, the fresh input's stacked rows at
`r'_hi` with the multipliers `G'` of `π` satisfy `∑_a pow_a(σ⃗ + α_f δ⃗) row_a(1, Ŷ_1, w̄_1) = 0`,
and the accumulator's satisfy `∑_a pow_a(σ⃗ + α_f δ⃗) row_a(u_0, Ŷ_0, w̄_0) = ∑_{i=1}^t F_i α_f^i`. -/
theorem stack_identity_at {o : Fin (1 + 1) → Fin m → R} {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R}
    {δ α : R} {S : Finset R} (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R)
    (hcard : 1 < #S)
    (hon : ∀ c ∈ S,
      StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ, δ, α, c) ∧
        OnLine pr o (τ, δ, α, c)) :
    (pr.rp 0).Accepts cr ctw idx bE rt bits b cs P x inst τ.1 ∧
      ∑ a : Fin ν, pow (fun l => sigmaVec t τ.2 l + α * δ ^ 2 ^ (l : ℕ)) a *
          stackRow bE rt pos (cs.priv P) (mergedHi τ.1.1)
            (stackMult cr ctw idx bE bits (inst.toLin bE rt) τ.1.1.2.1 τ.1.1.2.2.2 τ.1.2) a 1
            ((pr.rp 0).Y1 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2) (o 1) = 0 ∧
      ∑ a : Fin ν, pow (fun l => sigmaVec t τ.2 l + α * δ ^ 2 ^ (l : ℕ)) a *
          stackRow bE rt pos (cs.priv P) (mergedHi τ.1.1)
            (stackMult cr ctw idx bE bits (inst.toLin bE rt) τ.1.1.2.1 τ.1.1.2.2.2 τ.1.2) a inst.u
            ((pr.rp 0).Y0 τ.1.1.1 τ.1.1.2.1 τ.1.1.2.2.1 τ.1.1.2.2.2 τ.1.2) (o 0) =
        0 + ∑ i : Fin t, (pr.fold fun _ => τ).F δ i * α ^ ((i : ℕ) + 1) := by
  obtain ⟨c₁, hc₁⟩ : S.Nonempty := card_pos.mp (by omega)
  have h₁ := (hon c₁ hc₁).1
  have hat := rowFold_identity_at hS hcard
    (totalDegree_stackRowPoly_le bE rt pos (cs.priv P) (mergedHi τ.1.1)
      (stackMult cr ctw idx bE bits (inst.toLin bE rt) τ.1.1.2.1 τ.1.1.2.2.2 τ.1.2))
    (inp := stackFoldInput inst cm1 (pr.rp 0) τ) (F := (pr.fold fun _ => τ).F δ)
    (G := (pr.fold fun _ => τ).G δ α) h₁.2.1 (w0 := o 0) (w1 := o 1) fun c hc => by
      obtain ⟨hacc, hline⟩ := hon c hc
      have h := hacc.2.2.2.2.2.2
      have e : ((pr.fold fun _ => τ).out δ α fun _ => c).w = o 0 + c • o 1 := hline
      rwa [e] at h
  simp only [eval_stackRowPoly, eval_homogenize_stackRowPoly] at hat
  exact ⟨h₁.1, hat.1, hat.2⟩

end Bind

section Tree

variable {cr ctw idx bE rt pos bits}

/-- Special soundness of the stacked step on trees. For a norm that is the largest centred
coefficient, `1 ≤ b`, `D ≤ M` and `ν ≤ 2^t` stacked rows, take a tree of the stacked front end
(`stackTree`: at least `2` children per coordinate of `α` and of `β_lo`, `3` values of `γ`, more
than `mergedDeg i` children in round `i`, and at least `2` children per coordinate of `λ⃗`), and
below every path `π` of it a set `Sσ π ⊆ C` of at least `ν` values of `σ`, below every `(π, σ)` a
set `Sδ ⊆ C` of at least `ν` values of `δ`, below each a set `Sα ⊆ C` of at least `t + 1` values
of `α_f`, and below each a set `Sc ⊆ C` of at least `2` values of `c`. Suppose the step accepts at
every leaf, and extract `w̄ = bindExtract P τ_0 δ_0 α_0 c c'` from two leaves with `c ≠ c'`. Then
the collision at every leaf is `0` or a solution of `MSIS_{6Tγ}`, and if all are `0`, `w̄` is
valid: `w̄_1` is a fresh witness of `cm_1` in `CCSFreshRelCoeff` with bound `b − 1`, so its
decoding with `z_P = x` satisfies the CCS, and `w̄_0` is in `StackAccRel` with the input's carried
point `r` and multipliers `G` and bound `γ + T(b − 1)`. -/
theorem stack_step_tree_extract {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t) {γ : ℕ}
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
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
      StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr y)
    {τ₀ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R} {δ₀ α₀ c c' : R}
    (h₀ : StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc (τ₀, δ₀, α₀, c))
    (h₀' : StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc (τ₀, δ₀, α₀, c'))
    (hne : c ≠ c') :
    (∀ y, StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc y →
        bindCollision pr τ₀ δ₀ α₀ c c' y = 0 ∨
          IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₀ δ₀ α₀ c c' y)) ∧
      ((∀ y, StepTreeLeaf (stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ) Sδ Sα Sc y →
          bindCollision pr τ₀ δ₀ α₀ c c' y = 0) →
        StackBindValid cr bE rt pos N A cs P x b γ Ch.T inst cm1
          (bindExtract pr τ₀ δ₀ α₀ c c')) := by
  classical
  set Γ := stackTree Tα Tβ Sγ Tr Tlam
  set Γ' := stackSTree Γ Sσ
  have hleafC : ∀ y, StepTreeLeaf Γ' Sδ Sα Sc y → y.2.2.2 ∈ Ch.C := fun y hy =>
    (hSc y.1 hy.1 _ hy.2.1 _ hy.2.2.1).1 hy.2.2.2
  have h₁ := hacc _ h₀
  have h₂ := hacc _ h₀'
  have hz : IsUnit (c - c') := Ch.isUnit_sub _ (hleafC _ h₀) _ (hleafC _ h₀') hne
  refine ⟨fun y hy => stackCollision_spec Ch (hleafC _ h₀) (hleafC _ h₀') hne h₁ h₂ (hleafC y hy)
    (hacc y hy), fun hzero => ?_⟩
  set o := bindExtract pr τ₀ δ₀ α₀ c c'
  obtain ⟨ho0, ho1⟩ := mulVec_stackExtract hz h₁ h₂
  have hC : ∀ a ∈ Ch.C, ∀ b ∈ Ch.C, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a ha b hb hab).mem_nonZeroDivisors
  have hν : 0 < ν := Fin.pos_iff_nonempty.mpr bE.index_nonempty
  have hout : ∀ τ ∈ Γ', ∀ δ ∈ Sδ τ, ∀ α ∈ Sα τ δ, ∀ c'' ∈ Sc τ δ α,
      StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr (τ, δ, α, c'') ∧
        OnLine pr o (τ, δ, α, c'') := fun τ hτ δ hδ α hα c'' hc'' =>
    ⟨hacc _ ⟨hτ, hδ, hα, hc''⟩, (bindCollision_eq_zero_iff hz _).mp (hzero _ ⟨hτ, hδ, hα, hc''⟩)⟩
  have hex : ∀ π ∈ Γ, (pr.rp 0).Accepts cr ctw idx bE rt bits b cs P x inst π ∧
      (pr.rp 0).Exact cr ctw idx bE rt pos bits cs P inst (o 0) (o 1) π := by
    intro π hπ
    obtain ⟨σ, hσ⟩ : (Sσ π).Nonempty := card_pos.mp (by have := (hSσ π hπ).2; omega)
    have hτ : (π, σ) ∈ Γ' := ⟨hπ, hσ⟩
    obtain ⟨δ, hδ⟩ : (Sδ (π, σ)).Nonempty := card_pos.mp (by have := (hSδ _ hτ).2; omega)
    obtain ⟨α, hα⟩ : (Sα (π, σ) δ).Nonempty := card_pos.mp (by have := (hSα _ hτ δ hδ).2; omega)
    obtain ⟨c'', hc''⟩ : (Sc (π, σ) δ α).Nonempty :=
      card_pos.mp (by have := (hSc _ hτ δ hδ α hα).2; omega)
    refine ⟨(hout _ hτ δ hδ α hα c'' hc'').1.1, fun a => ?_⟩
    have hcl := rowFold_sound_tree hC hn
      (totalDegree_stackRowPoly_le bE rt pos (cs.priv P) (mergedHi π.1)
        (stackMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2 π.2))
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
    rw [eval_stackRowPoly, eval_homogenize_stackRowPoly] at h
    exact h
  obtain ⟨hfr, heq⟩ := stack_sound_tree_fresh cr ctw idx bE rt pos bits hN hb hDM A cs P x inst
    (pr.rp 0) ho1 hα hβ hγ hr hlam hex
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
