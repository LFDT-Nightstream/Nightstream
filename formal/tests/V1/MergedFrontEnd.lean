import ProtogaLattice.Spec.Folding.Stack.Step
import tests.Meta.AxiomAudit

/-!
# DR-015: the accumulator with a carried point, the batching identity, `σ` and the merged front end

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, sections 1 to 5 and its list "What
Lean must prove before it is accepted", items 1 to 4. Each `def … : Prop` states one claim, and
the `theorem` after it proves it from the library (`Foundations.Sumcheck.Rounds`, `Spec/Folding/Merged/`). The
statements are over any `ℤ_q`-algebra `R` with a coefficient representation, any extension `E`
with a basis, any constant-term identity and padded layout, and any CCS with as many rows as
columns; v1's instance is the next unit's.

* `SumcheckRounds`: the sum-check with a degree bound per round is complete, sound on trees with
  more than `D_i` children in round `i`, and passes a false claim on at most a `∑_i D_i/|S|`
  fraction of the paths.
* `PointAccRelation` (item 1): the claim rows at the carried point `r` have degree `1`, are
  DR-001's homogenized rows, are linear in `(u, Y, w)` with no constant term, and vanish exactly
  when the claims are the evaluations at `r`; the relation's equation is DR-001's `HAccEq`, and the
  all-zero accumulator holds at `w = 0`.
* `MergedBatching` (item 2):
  `∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z) = ∑_x eq(β_lo, x) cf(Z)_{idx(x)}`, and
  `K̃_i(y) = ct(ê(β_lo) · pow_i(β) · a(y))`. `MergedConjugate`: `ẽ_0` and `ẽ_1` from `eq(r, ·)` and
  `eq(r̄, ·)` over `F_q(√d)`.
* `SigmaSeed` (item 4's lemma): `pow_i(σ⃗) = σ^i`; `2^t` values of `σ` with unit differences that
  zero `∑_i pow_i(σ⃗) v_i` give `v = 0`; a nonzero `v` is zeroed by at most `2^t − 1` of them.
* `MergedFrontEndComplete`, `MergedFrontEndTree`, `MergedFrontEndFresh` (item 3): the honest
  prover passes on every path; on fixed openings `(w̄_0, w̄_1)` and no norm, a tree with `2`
  children per coordinate of `α` and of `β_lo`, `3` values of `γ`, `2b + 1` children per
  coefficient round and `max(2b, deg + 1) + 1` per position round, accepting with exact claims,
  gives `NC(w̄_1) = 0` on the cube, the CCS for the decoding of `w̄_1` with `z_P = x`, and the
  accumulator's equation for `w̄_0` at `r`.
* `MergedFrontEndCount`, `MergedFrontEndCountV1`: on fixed openings for which that conclusion
  fails, at most `2 + ℓ + ℓ₀ + 2bℓ₀ + max(2b, deg + 1) ℓ₁` units of `|S|` per path accept with exact
  claims; at `b = 2`, `ℓ₀ = 6`, `ℓ₁ = 20` and degree at most `7`, v1's sizes, that is `218/|S|`.
* `StackAccRelation`, `StackBatching`, `StackFrontEndComplete` (DR-027): `PointAccRelation`'s,
  `MergedBatching`'s and `MergedFrontEndComplete`'s counterparts for the stacked accumulator
  `(cm, r, G, Ŷ, β, e, u)` (`Spec.Folding.Stack.Acc`), which the front end reads through its linear
  equation `toLin`, and the stacked front end (`Spec.Folding.Stack.FrontEnd`).
-/

namespace ProtogaLattice.Tests.MergedFrontEnd

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols
open scoped Matrix

open Classical in
/-- The sum-check with a degree bound `D_i` per round: the honest prover passes on every path; on a
tree with more than `D_i` children from a sampling set at every node of level `i`, acceptance with
true output claims forces the claim; and on a false claim at most `(∑_i D_i) |S|^{ℓ−1}` of the
paths in `S^ℓ` pass the round checks with a true output claim (`SumcheckPassesAt`). -/
def SumcheckRounds : Prop :=
  ∀ (R : Type) [CommRing R] (ℓ : ℕ) (D : Fin ℓ → ℕ) (Q : MvPolynomial (Fin ℓ) R),
    (∀ i, Q.degreeOf i ≤ D i) →
    (∀ r, RoundChecksAt D (cubeSum Q) ((honest Q).msgs r) r ∧
      reducedClaim (cubeSum Q) ((honest Q).msgs r) r = eval r Q) ∧
    (∀ T : ChallengeTree R ℓ, (∀ i pre, (∀ a ∈ T i pre, ∀ b ∈ T i pre, a ≠ b →
        a - b ∈ nonZeroDivisors R) ∧ D i < (T i pre).card) →
      ∀ (c : R) (P : SumcheckProver R ℓ), (∀ r, T.IsPath r →
        RoundChecksAt D c (P.msgs r) r ∧ reducedClaim c (P.msgs r) r = eval r Q) → c = cubeSum Q) ∧
    ∀ S : Finset R, (∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) →
      ∀ c : R, c ≠ cubeSum Q → ∀ P : SumcheckProver R ℓ,
        #{r ∈ Fintype.piFinset (fun _ : Fin ℓ => S) | SumcheckPassesAt D Q c P r} ≤
          (∑ i, D i) * #S ^ (ℓ - 1)

theorem sumcheckRounds : SumcheckRounds := fun _ _ _ _ _ hQ =>
  ⟨sumcheck_complete_at hQ, fun T hT _ P h => sumcheck_sound_tree_at T hT hQ P h,
    fun _ hS _ hc P => by classical exact sumcheck_count_at hS hQ hc P⟩

/-- The claim rows at a carried point have degree `1` and no constant term, and the all-zero
accumulator satisfies the relation (DR-015 section 1, item 1). In detail: the row `(l, a)` at `r`,
`row^r_{l,a}(u, Y, w) = ∑_j coord_a(eq(r, j)) L_l(u, w)_j − Y_{νl+a}`, is DR-001's homogenization
of a polynomial of degree `1` in `(Y, w)`; the rows are additive and homogeneous in `(u, Y, w)`;
the `ν` rows of claim `l` vanish exactly when `Y_l = ∑_j eq(r, j) L_l(u, w)_j` in `R ⊗ E`; the
relation's equation `∑_i pow_i(β) row^r_i(u, Y, w) = e` is DR-001's `HAccEq` at `d = 1`; and the
all-zero accumulator holds at `w = 0` for any carried point. -/
def PointAccRelation : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type) [Field E] [Algebra (ZMod q) E] (ν : ℕ)
    (bE : Module.Basis (Fin ν) (ZMod q) E) (ℓ₁ m s : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E),
    (∀ i, (pointRowPoly (R := R) bE pos cs r i).totalDegree ≤ 1 ∧
      ∀ (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R),
        eval (Option.elim' u (Sum.elim Y w)) (homogenize 1 (pointRowPoly bE pos cs r i)) =
          pointRow bE pos cs r i u Y w) ∧
    (∀ i (u u' : R) (Y Y' : Fin ((s + 1) * ν) → R) (w w' : Fin m → R),
      pointRow bE pos cs r i (u + u') (Y + Y') (w + w') =
        pointRow bE pos cs r i u Y w + pointRow bE pos cs r i u' Y' w') ∧
    (∀ i (c u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R),
      pointRow bE pos cs r i (c * u) (c • Y) (c • w) = c * pointRow bE pos cs r i u Y w) ∧
    (∀ i, pointRow bE pos cs r i (0 : R) 0 0 = 0) ∧
    (∀ (l : Fin (s + 1)) (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R),
      (∀ a, pointRow bE pos cs r (finProdFinEquiv (l, a)) u Y w = 0) ↔
        liftECoeff cr bE (fun a => Y (finProdFinEquiv (l, a))) =
          ringEval (fun j => cr.rep (claimLVal pos cs l u w j)) r) ∧
    ∀ (κ t : ℕ) (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (γ : ℕ),
      (∀ (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (w : Fin m → R),
        (∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos cs inst.r i inst.u inst.Y w =
          inst.e) ↔ HAccEq (pointRowPoly bE pos cs inst.r) 1 inst.toHAcc w) ∧
      PointAccRel bE pos N A cs γ (⟨0, r, 0, 0, 0, 0⟩ : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) 0

theorem pointAccRelation : PointAccRelation := by
  intro q _ R _ _ D cr E _ _ ν bE ℓ₁ m s pos cs r
  exact ⟨fun i => ⟨totalDegree_pointRowPoly_le bE pos cs r i,
      fun u Y w => eval_homogenize_pointRowPoly bE pos cs r i u Y w⟩,
    fun i u u' Y Y' w w' => pointRow_add bE pos cs r i u u' Y Y' w w',
    fun i c u Y w => pointRow_smul bE pos cs r i c u Y w, fun i => pointRow_zero bE pos cs r i,
    fun l u Y w => pointRows_eq_zero_iff bE pos cr cs r l u Y w,
    fun κ t N A γ => ⟨fun inst w => pointAccEq_iff bE pos cs inst w,
      pointAccRel_zero bE pos N A cs γ r⟩⟩

/-- The stacked claim rows at a carried point with multipliers have degree `1` and no constant
term, and the all-zero accumulator satisfies the relation (`PointAccRelation`'s counterpart for the
stacked accumulator). In detail: the row `a < ν` at `r` with the multipliers `G`, coordinate `a` of
`∑_l G_l · X_l(u, w) − Ŷ`, is DR-001's homogenization of a polynomial of degree `1` in `(Ŷ, w)`;
the rows are additive and homogeneous in `(u, Ŷ, w)`; the `ν` rows vanish exactly when
`Ŷ = ∑_l G_l · X_l(u, w)` in `R ⊗ E`; the relation at DR-001's accumulator with the point `r` and
the multipliers `G` (`stackInst`) is DR-001's `HAccRel` at `d = 1` and slack `1`; its equation
`∑_a pow_a(β) row_a(u, Ŷ, w) = e` is the linear equation `∑_i ω_i X_i(u, w) = c_0` of `toLin`; and
the all-zero accumulator holds at `w = 0` for any carried point and multipliers. -/
def StackAccRelation : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type) [Field E] [Algebra (ZMod q) E] (ν : ℕ)
    (bE : Module.Basis (Fin ν) (ZMod q) E) (rt : RingTwist cr) (ℓ₁ m s : ℕ)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E),
    (∀ a, (stackRowPoly bE rt pos cs r G a).totalDegree ≤ 1 ∧
      ∀ (u : R) (Y : Fin ν → R) (w : Fin m → R),
        eval (Option.elim' u (Sum.elim Y w)) (homogenize 1 (stackRowPoly bE rt pos cs r G a)) =
          stackRow bE rt pos cs r G a u Y w) ∧
    (∀ a (u u' : R) (Y Y' : Fin ν → R) (w w' : Fin m → R),
      stackRow bE rt pos cs r G a (u + u') (Y + Y') (w + w') =
        stackRow bE rt pos cs r G a u Y w + stackRow bE rt pos cs r G a u' Y' w') ∧
    (∀ a (c u : R) (Y : Fin ν → R) (w : Fin m → R),
      stackRow bE rt pos cs r G a (c * u) (c • Y) (c • w) = c * stackRow bE rt pos cs r G a u Y w) ∧
    (∀ a, stackRow bE rt pos cs r G a (0 : R) 0 0 = 0) ∧
    (∀ (u : R) (Y : Fin ν → R) (w : Fin m → R),
      (∀ a, stackRow bE rt pos cs r G a u Y w = 0) ↔
        Y = ∑ l, mulCoord bE rt (G l) (claimOf (fun i => pointVal bE pos cs r i u w) l)) ∧
    ∀ (κ t : ℕ) (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (γ : ℕ),
      (∀ (o : HAccInst R κ ν t) (w : Fin m → R),
        StackAccRel bE rt pos N A cs γ (stackInst o r G) w ↔
          HAccRel N A (stackRowPoly bE rt pos cs r G) 1 γ 1 o ⟨w, 1⟩) ∧
      (∀ (inst : StackAccInst R E κ ℓ₁ s D ν t) (w : Fin m → R),
        (∑ a : Fin ν, pow inst.β a * stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w =
            inst.e) ↔
          ∑ i : Fin ((s + 1) * ν), (inst.toLin bE rt).ω i *
              pointVal bE pos cs (inst.toLin bE rt).r i (inst.toLin bE rt).u w =
            (inst.toLin bE rt).c0) ∧
      StackAccRel bE rt pos N A cs γ (⟨0, r, G, 0, 0, 0, 0⟩ : StackAccInst R E κ ℓ₁ s D ν t) 0

theorem stackAccRelation : StackAccRelation := by
  intro q _ R _ _ D cr E _ _ ν bE rt ℓ₁ m s pos cs r G
  exact ⟨fun a => ⟨totalDegree_stackRowPoly_le bE rt pos cs r G a,
      fun u Y w => eval_homogenize_stackRowPoly bE rt pos cs r G a u Y w⟩,
    fun a u u' Y Y' w w' => stackRow_add bE rt pos cs r G a u u' Y Y' w w',
    fun a c u Y w => stackRow_smul bE rt pos cs r G a c u Y w,
    fun a => stackRow_zero bE rt pos cs r G a,
    fun u Y w => stackRows_eq_zero_iff bE rt pos cs r G u Y w,
    fun κ t N A γ => ⟨fun o w => stackAccRel_stackInst_iff bE rt pos N A cs γ o r G w,
      fun inst w => stackAccEq_iff_lin bE rt pos cs inst w,
      stackAccRel_zero bE rt pos N A cs γ r G⟩⟩

/-- The batching identity `∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z) = ∑_x eq(β_lo, x) cf(Z)_{idx(x)}`
with `Z = ∑_i pow_i(β) row^r_i(u, Y, w) − e`, and `K̃_i`'s closed form
`K̃_i(y) = ct(ê(β_lo) · pow_i(β) · a(y))`, for a padded layout `D ≤ M` (DR-015 section 2,
item 2). -/
def MergedBatching : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D)
    (ℓ₀ M : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (ℓ₁ m s t : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s),
    1 ≤ D → D ≤ M → ∀ (r : Fin ℓ₁ → E) (β : Fin t → R) (βlo : Fin ℓ₀ → E) (e u : R)
      (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R),
      cubeSum (accPoly cr ctw idx bE pos cs r β βlo u w) - vAcc cr ctw idx β βlo e Y =
          ctw.ct (ctw.tw (eqLo idx βlo) * (cr.rep (∑ i : Fin ((s + 1) * ν),
            pow β i * pointRow bE pos cs r i u Y w - e)).map (algebraMap (ZMod q) E)) ∧
        ctw.ct (ctw.tw (eqLo idx βlo) * (cr.rep (∑ i : Fin ((s + 1) * ν),
            pow β i * pointRow bE pos cs r i u Y w - e)).map (algebraMap (ZMod q) E)) =
          ∑ x : Fin ℓ₀ → Bool, eqVal βlo (cube x) * algebraMap (ZMod q) E
            ((cr.rep (∑ i : Fin ((s + 1) * ν), pow β i * pointRow bE pos cs r i u Y w -
              e)).coeff (idx x)) ∧
        ∀ (i : ℕ) (y : Fin ℓ₀ → E), eval y (mle (K := E) (kVec cr ctw idx β βlo i)) =
          ctw.ct (ctw.tw (eqLo idx βlo) * liftECoeff cr bE fun b => pow β i * eqLoElt cr idx bE y b)

theorem mergedBatching : MergedBatching := by
  intro q _ R _ _ D cr E _ _ ctw ℓ₀ M idx ν bE ℓ₁ m s t pos cs hD hDM r β βlo e u Y w
  exact ⟨cubeSum_accPoly_sub_vAcc cr ctw idx bE pos hDM cs r β βlo e u Y w,
    ctAt_eqLo_eq_sum_cube cr ctw idx hDM βlo _,
    fun i y => eval_mle_kVec cr ctw idx bE hD hDM β βlo i y⟩

/-- The batching identity at the stacked accumulator `(cm, r, G, Ŷ, β, e, u)` (`MergedBatching`'s
counterpart), for a padded layout `D ≤ M`. The front end reads it through its linear equation
`toLin`, the point `r`, the weights `ω_{νl+b} = ∑_a pow_a(β) mulCoordCoeff(G_l, b, a)`, the constant
`c_0 = e + ∑_a pow_a(β) Ŷ_a` and the slack `u`. At `toLin`,
`∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z) = ∑_x eq(β_lo, x) cf(Z)_{idx(x)}` with
`Z = ∑_a pow_a(β) row_a(u, Ŷ, w) − e`, and `K̃_i`'s closed form is
`K̃_i(y) = ct(ê(β_lo) · ω_i · a(y))`. -/
def StackBatching : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D)
    (ℓ₀ M : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (rt : RingTwist cr) (ℓ₁ m s κ t : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s), D ≤ M →
    ∀ (inst : StackAccInst R E κ ℓ₁ s D ν t) (βlo : Fin ℓ₀ → E) (w : Fin m → R),
      let L := inst.toLin bE rt
      L = ⟨inst.r, fun i => ∑ a : Fin ν, pow inst.β a *
          mulCoordCoeff bE rt (inst.G (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 a,
        inst.e + ∑ a : Fin ν, pow inst.β a * inst.Y a, inst.u⟩ ∧
      cubeSum (accPolyL cr ctw idx bE pos cs L.r L.ω βlo L.u w) - vAccL cr ctw idx βlo L.c0 =
          ctw.ct (ctw.tw (eqLo idx βlo) * (cr.rep (∑ a : Fin ν,
            pow inst.β a * stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w - inst.e)).map
              (algebraMap (ZMod q) E)) ∧
        ctw.ct (ctw.tw (eqLo idx βlo) * (cr.rep (∑ a : Fin ν,
            pow inst.β a * stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w - inst.e)).map
              (algebraMap (ZMod q) E)) =
          ∑ x : Fin ℓ₀ → Bool, eqVal βlo (cube x) * algebraMap (ZMod q) E
            ((cr.rep (∑ a : Fin ν, pow inst.β a *
              stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w - inst.e)).coeff (idx x)) ∧
        ∀ (i : Fin ((s + 1) * ν)) (y : Fin ℓ₀ → E),
          eval y (mle (K := E) (kVecL cr ctw idx (L.ω i) βlo)) =
            ctw.ct (ctw.tw (eqLo idx βlo) * liftECoeff cr bE fun b => L.ω i * eqLoElt cr idx bE y b)

theorem stackBatching : StackBatching := by
  intro q _ R _ _ D cr E _ _ ctw ℓ₀ M idx ν bE rt ℓ₁ m s κ t pos cs hDM inst βlo w L
  have hlin := (stackAccEq_iff_lin bE rt pos cs { inst with e := (∑ a : Fin ν, pow inst.β a *
    stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w) } w).mp rfl
  have hZ : accZL bE pos cs L.r L.ω L.c0 L.u w = ∑ a : Fin ν, pow inst.β a *
      stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w - inst.e := by
    simp only [StackAccInst.toLin] at hlin
    simp only [L, StackAccInst.toLin, accZL, hlin]
    ring
  refine ⟨rfl, ?_, ctAt_eqLo_eq_sum_cube cr ctw idx hDM βlo _,
    fun i y => eval_mle_kVecL cr ctw idx bE cr.one_le hDM (L.ω i) βlo y⟩
  rw [cubeSum_accPolyL_sub_vAccL cr ctw idx bE pos hDM cs L.r L.ω βlo L.c0 L.u w, hZ]
  rfl

/-- The conjugate formulas `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` and
`ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2√d)` at every point `x`, for `E = F_q(√d)` with the basis `1, √d`
and the conjugation `σ(√d) = −√d`, `r̄ = σ(r)` and `ẽ_a` the multilinear extension of
`j ↦ coord_a(eq(r, j))` (DR-015 section 2 item 5). -/
def MergedConjugate : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (σ : E →ₐ[ZMod q] E), bE 0 = 1 → σ (bE 1) = -bE 1 →
    (2 : E) ≠ 0 → ∀ (ℓ : ℕ) (r x : Fin ℓ → E),
      eval x (mle (E := E) fun j : Fin ℓ → Bool => bE.repr (eqVal (cube j) r) 0) =
          (eqVal r x + eqVal (fun l => σ (r l)) x) / 2 ∧
        eval x (mle (E := E) fun j : Fin ℓ → Bool => bE.repr (eqVal (cube j) r) 1) =
          (eqVal r x - eqVal (fun l => σ (r l)) x) / (2 * bE 1)

theorem mergedConjugate : MergedConjugate := fun _ _ _ _ _ bE σ hb0 hσ h2 _ r x =>
  ⟨eval_mle_eCoord_zero bE σ hb0 hσ h2 r x, eval_mle_eCoord_one bE σ hb0 hσ h2 r x⟩

open Classical in
/-- `σ`'s lemma for the fold's input `(σ⃗, 0)`: `2^t` values of `σ` with unit differences that zero
`∑_i pow_i(σ⃗) v_i` give `v = 0`, and a nonzero `v` is zeroed by at most `2^t − 1` of them
(DR-015 section 3, item 4). Here `σ⃗ = (σ, σ², σ⁴, …)` and `pow_i(σ⃗) = σ^i`. -/
def SigmaSeed : Prop :=
  ∀ (R : Type) [CommRing R] (S : Finset R), (∀ a ∈ S, ∀ b ∈ S, a ≠ b → IsUnit (a - b)) →
    ∀ (t n : ℕ), n ≤ 2 ^ t → ∀ v : Fin n → R,
      (∀ (σ : R) (i : ℕ), i < 2 ^ t → pow (fun l : Fin t => σ ^ 2 ^ (l : ℕ)) i = σ ^ i) ∧
      (2 ^ t ≤ S.card →
        (∀ σ ∈ S, ∑ i : Fin n, pow (fun l : Fin t => σ ^ 2 ^ (l : ℕ)) i * v i = 0) →
        ∀ i, v i = 0) ∧
      ∀ i₀, v i₀ ≠ 0 →
        #{σ ∈ S | ∑ i : Fin n, pow (fun l : Fin t => σ ^ 2 ^ (l : ℕ)) i * v i = 0} ≤ 2 ^ t - 1

theorem sigmaSeed : SigmaSeed := by
  classical
  intro R _ S hS t n hn v
  have hS' : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (hS a ha b hb hab).mem_nonZeroDivisors
  refine ⟨fun σ i hi => pow_sigma σ hi, fun hcard h => eq_zero_of_sigma hS' (hn.trans hcard)
    fun σ hσ => by rw [← sum_pow_sigma hn]; exact h σ hσ, fun i₀ hv => ?_⟩
  refine le_trans (card_le_card fun σ hσ => ?_) ((card_sigma_zeros_le hS' hv).trans (by omega))
  rw [mem_filter] at hσ ⊢
  exact ⟨hσ.1, by rw [← sum_pow_sigma hn]; exact hσ.2⟩

/-- The merged front end is complete: the honest prover is accepted on every path
`(α, β_lo, γ, r')` with exact claims (DR-015 section 6, item 3). Its input is a fresh witness `w̄_1`
in `CCSFreshRelCoeff` with bound `b − 1` and an accumulator witness `w̄_0` in `PointAccRel` for the
rows of `priv P`, for a norm that is the largest centred coefficient. -/
def MergedFrontEndComplete : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (N : NormModel R),
    (∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) →
    ∀ (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) (ℓ₀ M : ℕ)
      (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
      (ℓ₁ m s κ t b : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m), 1 ≤ b → 1 ≤ D → D ≤ M →
    ∀ (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
      (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
      (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (cm1 : Fin κ → R) (w0 w1 : Fin m → R)
      (γacc : ℕ),
      CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 →
      PointAccRel bE pos N A (cs.priv P) γacc inst w0 → ∀ ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁),
        (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Accepts cr ctw idx bE b cs P x inst ρ ∧
          (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Exact bE pos cs P inst w0 w1 ρ

theorem mergedFrontEndComplete : MergedFrontEndComplete := by
  intro q _ R _ _ D cr N hN E _ _ ctw ℓ₀ M idx ν bE ℓ₁ m s κ t b pos hb hD hDM A cs P x inst cm1 w0
    w1 γacc hfresh hacc ρ
  exact merged_complete_of_rel cr ctw idx bE pos hN hb hD hDM A cs P x inst hfresh hacc ρ

/-- The stacked front end is complete (`MergedFrontEndComplete`'s counterpart): the honest prover
(`stackHonest`) is accepted on every path `(α, β_lo, γ, r', λ⃗)` with exact claims. Its input is a
fresh witness `w̄_1` in `CCSFreshRelCoeff` with bound `b − 1` and an accumulator witness `w̄_0` in
`StackAccRel` for the rows of `priv P`, for a norm that is the largest centred coefficient and the
readings' points `bits : Fin (s + 2) ↪ {0,1}^{ℓ₂}`. -/
def StackFrontEndComplete : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (N : NormModel R),
    (∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) →
    ∀ (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) (ℓ₀ M : ℕ)
      (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
      (rt : RingTwist cr) (ℓ₁ ℓ₂ m s κ t b : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
      (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)), 1 ≤ b → D ≤ M →
    ∀ (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
      (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
      (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R) (w0 w1 : Fin m → R)
      (γacc : ℕ),
      CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 →
      StackAccRel bE rt pos N A (cs.priv P) γacc inst w0 → ∀ π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂,
        (stackHonest cr ctw idx bE rt pos bits b cs P x inst w0 w1).Accepts cr ctw idx bE rt bits b
            cs P x inst π ∧
          (stackHonest cr ctw idx bE rt pos bits b cs P x inst w0 w1).Exact cr ctw idx bE rt pos
            bits cs P inst w0 w1 π

theorem stackFrontEndComplete : StackFrontEndComplete := by
  intro q _ R _ _ D cr N hN E _ _ ctw ℓ₀ M idx ν bE rt ℓ₁ ℓ₂ m s κ t b pos bits hb hDM A cs P x
    inst cm1 w0 w1 γacc hfresh hacc π
  exact stack_complete cr ctw idx bE rt pos bits hb hDM cs P x inst
    ((mergedValidL_stack_iff bE rt pos idx b cs P x inst w0 w1).mpr
      ⟨(freshNC_iff cr idx pos hN hb hDM w1).mpr hfresh.2.1, hfresh.2.2, hacc.2.2⟩) π

/-- The merged front end is sound on trees: on fixed openings `(w̄_0, w̄_1)` with no norm, a tree
accepting with exact claims gives `NC(w̄_1) = 0` on the cube, the CCS for the decoding of `w̄_1`
with `z_P = x`, and the accumulator's equation for `w̄_0` at `r` (DR-015 section 5, item 3). The
tree has, in transcript order, at least `2` children per coordinate of `α` and of `β_lo`, `3`
values of `γ`, `2b + 1` children in each coefficient round and `max(2b, deg + 1) + 1` in each
position round (`9` at degree `7` and `b = 2`). -/
def MergedFrontEndTree : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D)
    (ℓ₀ M : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (ℓ₁ m s κ t b : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m), 1 ≤ b → 1 ≤ D → D ≤ M →
    ∀ (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
      (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
      (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (w0 w1 : Fin m → R)
      (Tα : ChallengeTree E (ℓ₀ + ℓ₁)) (Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀)
      (Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E)
      (Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)),
      (∀ i pre, 2 ≤ (Tα i pre).card) → (∀ α i pre, 2 ≤ (Tβ α i pre).card) →
      (∀ α βlo, 3 ≤ (Sγ α βlo).card) →
      (∀ α βlo γ (i : Fin ℓ₀) pre, 2 * b + 1 ≤ (Tr α βlo γ (Fin.castAdd ℓ₁ i) pre).card) →
      (∀ α βlo γ (i : Fin ℓ₁) pre,
        max (2 * b) (cs.degree + 1) + 1 ≤ (Tr α βlo γ (Fin.natAdd ℓ₀ i) pre).card) →
      (∀ ρ ∈ mergedTree Tα Tβ Sγ Tr, pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
        pr.Exact bE pos cs P inst w0 w1 ρ) →
      (∀ y, ∏ a ∈ Ioo (-(b : ℤ)) b, (cfVec idx (fun j => cr.rep (w1 (pos j))) y - a) = 0) ∧
        cs.Sat (pubSubst P x (decodeCoeff cr pos w1)) ∧
        ∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y
          w0 = inst.e

theorem mergedFrontEndTree : MergedFrontEndTree := by
  intro q _ R _ _ D cr E _ _ ctw ℓ₀ M idx ν bE ℓ₁ m s κ t b pos hb hD hDM cs P x inst pr w0 w1 Tα Tβ
    Sγ Tr hα hβ hγ hlo hhi h
  exact merged_sound_tree cr ctw idx bE pos hb hD hDM cs P x inst pr w0 w1
    (fun i pre => by have := hα i pre; omega) (fun α i pre => by have := hβ α i pre; omega) hγ
    (mergedDeg_lt_of_arity hlo hhi) h

/-- On the trees of `MergedFrontEndTree`, an opening `w̄_1` of `cm_1` is in `CCSFreshRelCoeff` with
bound `b − 1`, and `w̄_0` satisfies the accumulator's equation at `r`, for a norm that is the
largest centred coefficient. -/
def MergedFrontEndFresh : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (N : NormModel R),
    (∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) →
    ∀ (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) (ℓ₀ M : ℕ)
      (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
      (ℓ₁ m s κ t b : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m), 1 ≤ b → 1 ≤ D → D ≤ M →
    ∀ (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
      (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
      (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
      (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (cm1 : Fin κ → R) (w0 w1 : Fin m → R),
      A *ᵥ w1 = cm1 →
    ∀ (Tα : ChallengeTree E (ℓ₀ + ℓ₁)) (Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀)
      (Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E)
      (Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)),
      (∀ i pre, 2 ≤ (Tα i pre).card) → (∀ α i pre, 2 ≤ (Tβ α i pre).card) →
      (∀ α βlo, 3 ≤ (Sγ α βlo).card) →
      (∀ α βlo γ (i : Fin ℓ₀) pre, 2 * b + 1 ≤ (Tr α βlo γ (Fin.castAdd ℓ₁ i) pre).card) →
      (∀ α βlo γ (i : Fin ℓ₁) pre,
        max (2 * b) (cs.degree + 1) + 1 ≤ (Tr α βlo γ (Fin.natAdd ℓ₀ i) pre).card) →
      (∀ ρ ∈ mergedTree Tα Tβ Sγ Tr, pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
        pr.Exact bE pos cs P inst w0 w1 ρ) →
      CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 ∧
        ∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y
          w0 = inst.e

theorem mergedFrontEndFresh : MergedFrontEndFresh := by
  intro q _ R _ _ D cr N hN E _ _ ctw ℓ₀ M idx ν bE ℓ₁ m s κ t b pos hb hD hDM A cs P x inst pr cm1
    w0 w1 hA Tα Tβ Sγ Tr hα hβ hγ hlo hhi h
  exact merged_sound_tree_fresh cr ctw idx bE pos hN hb hD hDM A cs P x inst pr hA
    (fun i pre => by have := hα i pre; omega) (fun α i pre => by have := hβ α i pre; omega) hγ
    (mergedDeg_lt_of_arity hlo hhi) h

open Classical in
/-- On fixed openings for which `MergedFrontEndTree`'s conclusion fails, every prover is accepted
with exact claims on at most `(2 + ℓ + ℓ₀ + 2bℓ₀ + max(2b, deg + 1) ℓ₁) |S|^{2ℓ+ℓ₀}` of the
`|S|^{2ℓ+ℓ₀+1}` paths (DR-015 section 5, the binding route's form of item 3). The paths are
`S^ℓ × S^{ℓ₀} × S × S^ℓ` with `ℓ = ℓ₀ + ℓ₁`, and the units are `2` for `γ`, `ℓ` for `α`, `ℓ₀` for
`β_lo`, `2b` per coefficient round and `max(2b, deg + 1)` per position round. -/
def MergedFrontEndCount : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D)
    (ℓ₀ M : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (ℓ₁ m s κ t b : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m), 1 ≤ b → 1 ≤ D → D ≤ M →
    ∀ (S : Finset E) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
      (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
      (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (w0 w1 : Fin m → R),
      ¬ ((∀ y, ∏ a ∈ Ioo (-(b : ℤ)) b, (cfVec idx (fun j => cr.rep (w1 (pos j))) y - a) = 0) ∧
        cs.Sat (pubSubst P x (decodeCoeff cr pos w1)) ∧
        ∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y
          w0 = inst.e) →
      #{ρ ∈ mergedPaths S ℓ₀ (ℓ₀ + ℓ₁) | pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
          pr.Exact bE pos cs P inst w0 w1 ρ} ≤
        (2 + (ℓ₀ + ℓ₁) + ℓ₀ + (2 * b * ℓ₀ + max (2 * b) (cs.degree + 1) * ℓ₁)) *
          #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀)

theorem mergedFrontEndCount : MergedFrontEndCount := by
  intro q _ R _ _ D cr E _ _ ctw ℓ₀ M idx ν bE ℓ₁ m s κ t b pos hb hD hDM S cs P x inst pr w0 w1 hv
  exact merged_count cr ctw idx bE pos hb hD hDM S cs P x inst pr hv

open Classical in
/-- At v1's sizes a CCS on fixed openings that fail is accepted with exact claims on at most a
`218/|S|` fraction of the paths, so `218/|E|` with `S = E` (DR-015 section 5, DR-026). This holds
for any CCS of degree at most `7`, with `ℓ₀ = 6` coefficient variables, `ℓ₁ = 20` position
variables and `b = 2`. -/
def MergedFrontEndCountV1 : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) (M : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (m s κ t : ℕ) (pos : (Fin 20 → Bool) ≃ Fin m), 1 ≤ D → D ≤ M →
    ∀ (S : Finset E), S.Nonempty → ∀ (cs : FieldCCS (ZMod q) 20 20 s), cs.degree ≤ 7 →
    ∀ (P : Finset (Fin 20 → Bool)) (x : (Fin 20 → Bool) → ZMod q)
      (inst : PointAccInst R E κ 20 ((s + 1) * ν) t)
      (pr : MergedProver R E 6 (6 + 20) ((s + 1) * ν)) (w0 w1 : Fin m → R),
      ¬ ((∀ y, ∏ a ∈ Ioo (-(2 : ℤ)) 2, (cfVec idx (fun j => cr.rep (w1 (pos j))) y - a) = 0) ∧
        cs.Sat (pubSubst P x (decodeCoeff cr pos w1)) ∧
        ∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y
          w0 = inst.e) →
      (#{ρ ∈ mergedPaths S 6 (6 + 20) | pr.Accepts cr ctw idx bE 2 cs P x inst ρ ∧
          pr.Exact bE pos cs P inst w0 w1 ρ} : ℚ) / #(mergedPaths S 6 (6 + 20)) ≤ 218 / #S

theorem mergedFrontEndCountV1 : MergedFrontEndCountV1 := by
  intro q _ R _ _ D cr E _ _ ctw M idx ν bE m s κ t pos hD hDM S hS cs hdeg P x inst pr w0 w1 hv
  have h := merged_count_div cr ctw idx bE pos (b := 2) (by norm_num) hD hDM S hS cs P x inst pr
    (w0 := w0) (w1 := w1) hv
  have hU : mergedUnits 6 20 2 cs.degree ≤ 218 := by
    rw [← mergedUnits_v1]
    unfold mergedUnits
    have := Nat.mul_le_mul_right 20
      (max_le_max (le_refl (2 * 2)) (show cs.degree + 1 ≤ 7 + 1 by omega))
    omega
  exact h.trans (div_le_div_of_nonneg_right (by exact_mod_cast hU) (Nat.cast_nonneg _))

/-! ## Axiom audit: targets and every library theorem of `Foundations.Sumcheck.Rounds` and
`Spec/Folding/Merged/` -/

#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.sumcheckRounds
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.pointAccRelation
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.mergedBatching
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.mergedConjugate
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.sigmaSeed
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.mergedFrontEndComplete
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.mergedFrontEndTree
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.mergedFrontEndFresh
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.mergedFrontEndCount
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.mergedFrontEndCountV1
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.stackAccRelation
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.stackBatching
#audit_axioms ProtogaLattice.Tests.MergedFrontEnd.stackFrontEndComplete
-- Foundations.Sumcheck.Rounds
#audit_axioms ProtogaLattice.RoK.roundChecksAt_const
#audit_axioms ProtogaLattice.RoK.roundChecksAt_succ
#audit_axioms ProtogaLattice.RoK.sumcheck_complete_at
#audit_axioms ProtogaLattice.RoK.sumcheck_sound_tree_at
#audit_axioms ProtogaLattice.RoK.sumcheckPassesAt_cons
#audit_axioms ProtogaLattice.RoK.mul_sum_mul_pow_pred
#audit_axioms ProtogaLattice.RoK.sumcheck_count_at
-- Spec.Folding.Merged.Acc
#audit_axioms ProtogaLattice.Protocols.eval_homogenize_one_of_totalDegree_le
#audit_axioms ProtogaLattice.Protocols.ringValAt_one
#audit_axioms ProtogaLattice.Protocols.ringValAt_add
#audit_axioms ProtogaLattice.Protocols.ringValAt_smul
#audit_axioms ProtogaLattice.Protocols.ringValAt_zero
#audit_axioms ProtogaLattice.Protocols.claimLVal_zero_idx
#audit_axioms ProtogaLattice.Protocols.claimLVal_succ
#audit_axioms ProtogaLattice.Protocols.claimLVal_add
#audit_axioms ProtogaLattice.Protocols.claimLVal_smul
#audit_axioms ProtogaLattice.Protocols.claimLVal_zero
#audit_axioms ProtogaLattice.Protocols.pointRow_add
#audit_axioms ProtogaLattice.Protocols.pointRow_smul
#audit_axioms ProtogaLattice.Protocols.pointRow_zero
#audit_axioms ProtogaLattice.Protocols.pointRow_add_smul
#audit_axioms ProtogaLattice.Protocols.pointRow_affine
#audit_axioms ProtogaLattice.Protocols.eval_claimLPoly
#audit_axioms ProtogaLattice.Protocols.totalDegree_claimLPoly_le
#audit_axioms ProtogaLattice.Protocols.eval_pointRowPoly
#audit_axioms ProtogaLattice.Protocols.totalDegree_pointRowPoly_le
#audit_axioms ProtogaLattice.Protocols.eval_homogenize_pointRowPoly
#audit_axioms ProtogaLattice.Protocols.pointRows_eq_zero_iff
#audit_axioms ProtogaLattice.Protocols.pointAccEq_iff
#audit_axioms ProtogaLattice.Protocols.pointAccRel_zero
#audit_axioms ProtogaLattice.Protocols.pow_sigma
#audit_axioms ProtogaLattice.Protocols.sum_pow_sigma
#audit_axioms ProtogaLattice.Protocols.eq_zero_of_sigma
#audit_axioms ProtogaLattice.Protocols.card_sigma_zeros_le
-- Proofs.Folding.Merged.Batch
#audit_axioms ProtogaLattice.Protocols.CoeffRep.coeff_rep_basisElt
#audit_axioms ProtogaLattice.Protocols.CoeffRep.sum_basisElt
#audit_axioms ProtogaLattice.Protocols.ctAt_eq_sum
#audit_axioms ProtogaLattice.Protocols.ctAt_add
#audit_axioms ProtogaLattice.Protocols.ctAt_sub
#audit_axioms ProtogaLattice.Protocols.ctAt_sum
#audit_axioms ProtogaLattice.Protocols.ctAt_algebraMap_mul
#audit_axioms ProtogaLattice.Protocols.ctAt_eqLo_eq_sum_cube
#audit_axioms ProtogaLattice.Protocols.sum_cube_idx_eq_sum_range
#audit_axioms ProtogaLattice.Protocols.kVec_eq_lin
#audit_axioms ProtogaLattice.Protocols.sum_kVecL_mul
#audit_axioms ProtogaLattice.Protocols.sum_kVec_mul
#audit_axioms ProtogaLattice.Protocols.eval_cube_rename_castAdd
#audit_axioms ProtogaLattice.Protocols.eval_cube_rename_natAdd
#audit_axioms ProtogaLattice.Protocols.sum_eCoord_mul_claimLVal
#audit_axioms ProtogaLattice.Protocols.pointRow_eq_pointVal_sub
#audit_axioms ProtogaLattice.Protocols.pointAccEq_iff_lin
#audit_axioms ProtogaLattice.Protocols.accPoly_eq_lin
#audit_axioms ProtogaLattice.Protocols.vAcc_eq_lin
#audit_axioms ProtogaLattice.Protocols.accZ_eq_lin
#audit_axioms ProtogaLattice.Protocols.cubeSum_accPolyL_sub_vAccL
#audit_axioms ProtogaLattice.Protocols.cubeSum_accPoly_sub_vAcc
#audit_axioms ProtogaLattice.Protocols.natDegree_liftECoeff_lt
#audit_axioms ProtogaLattice.Protocols.eval_mle_kVecL
#audit_axioms ProtogaLattice.Protocols.eval_mle_kVec
#audit_axioms ProtogaLattice.Protocols.sum_eqVal_cube_mul
#audit_axioms ProtogaLattice.Protocols.algHom_eqVal_cube
#audit_axioms ProtogaLattice.Protocols.algebraMap_repr_zero
#audit_axioms ProtogaLattice.Protocols.algebraMap_repr_one
#audit_axioms ProtogaLattice.Protocols.eval_mle_eCoord_zero
#audit_axioms ProtogaLattice.Protocols.eval_mle_eCoord_one
-- Spec.Folding.Merged.FrontEnd
#audit_axioms ProtogaLattice.Protocols.mergedDeg_le_max
#audit_axioms ProtogaLattice.Protocols.degreeOf_rename_eq_zero
#audit_axioms ProtogaLattice.Protocols.castAdd_ne_natAdd
#audit_axioms ProtogaLattice.Protocols.sum_mergedDeg
#audit_axioms ProtogaLattice.Protocols.mergedDeg_lt_of_arity
#audit_axioms ProtogaLattice.Protocols.mergedFinal_eq_lin
#audit_axioms ProtogaLattice.Protocols.mergedAccepts_iff_lin
#audit_axioms ProtogaLattice.Protocols.MergedProver.accepts_iff_lin
#audit_axioms ProtogaLattice.Protocols.MergedProver.exact_iff_lin
#audit_axioms ProtogaLattice.Protocols.mergedQ_eq_lin
#audit_axioms ProtogaLattice.Protocols.degreeOf_accPolyL_le
#audit_axioms ProtogaLattice.Protocols.degreeOf_accPoly_le
#audit_axioms ProtogaLattice.Protocols.degreeOf_mergedQL_le
#audit_axioms ProtogaLattice.Protocols.degreeOf_mergedQ_le
#audit_axioms ProtogaLattice.Protocols.ncTheta_one
#audit_axioms ProtogaLattice.Protocols.cubeSum_mergedQL
#audit_axioms ProtogaLattice.Protocols.cubeSum_mergedQ
#audit_axioms ProtogaLattice.Protocols.ctE_claimOf_of_rows
#audit_axioms ProtogaLattice.Protocols.eval_mergedQL_of_exact
#audit_axioms ProtogaLattice.Protocols.eval_mergedQ_of_exact
#audit_axioms ProtogaLattice.Protocols.mergedValid_iff_lin
#audit_axioms ProtogaLattice.Protocols.cubeSum_mergedQL_of_valid
#audit_axioms ProtogaLattice.Protocols.cubeSum_mergedQ_of_valid
#audit_axioms ProtogaLattice.Protocols.mergedHonest_eq_lin
#audit_axioms ProtogaLattice.Protocols.merged_completeL
#audit_axioms ProtogaLattice.Protocols.merged_complete
#audit_axioms ProtogaLattice.Protocols.mergedValidL_of_identities
#audit_axioms ProtogaLattice.Protocols.mergedValid_of_identities
#audit_axioms ProtogaLattice.Protocols.merged_sound_treeL
#audit_axioms ProtogaLattice.Protocols.merged_sound_tree
#audit_axioms ProtogaLattice.Protocols.freshNC_iff
#audit_axioms ProtogaLattice.Protocols.mergedValid_iff_norm
#audit_axioms ProtogaLattice.Protocols.merged_complete_of_rel
#audit_axioms ProtogaLattice.Protocols.merged_sound_tree_freshL
#audit_axioms ProtogaLattice.Protocols.merged_sound_tree_fresh
-- Proofs.Folding.Merged.Count
#audit_axioms ProtogaLattice.Protocols.mem_mergedTree_const
#audit_axioms ProtogaLattice.Protocols.card_mergedPaths
#audit_axioms ProtogaLattice.Protocols.mergedUnits_v1
#audit_axioms ProtogaLattice.Protocols.mul_le_mul_pow_of_le_pred
#audit_axioms ProtogaLattice.Protocols.merged_countL
#audit_axioms ProtogaLattice.Protocols.merged_count
#audit_axioms ProtogaLattice.Protocols.merged_count_divL
#audit_axioms ProtogaLattice.Protocols.merged_count_div
-- Implementation.Folding.Stack.Twist
#audit_axioms ProtogaLattice.Protocols.ctR_mulCoord
#audit_axioms ProtogaLattice.Protocols.ctR_sum_mulCoord
-- Proofs.Folding.Stack.Reads
#audit_axioms ProtogaLattice.Protocols.CoeffRep.one_le
#audit_axioms ProtogaLattice.Protocols.ctE_eq_sum
#audit_axioms ProtogaLattice.Protocols.claimValCoeff_eq_sum
#audit_axioms ProtogaLattice.Protocols.readCf_mergedCf
#audit_axioms ProtogaLattice.Protocols.mergedFinalL_eq_finalV
#audit_axioms ProtogaLattice.Protocols.ctR_stackClaim
#audit_axioms ProtogaLattice.Protocols.stackClaim_add
#audit_axioms ProtogaLattice.Protocols.stackClaim_smul
#audit_axioms ProtogaLattice.Protocols.sum_eqVal_bits
#audit_axioms ProtogaLattice.Protocols.eq_of_stack_tree
#audit_axioms ProtogaLattice.Protocols.card_stack_zeros_le
-- Spec.Folding.Stack.Acc
#audit_axioms ProtogaLattice.Protocols.mulCoord_eq_sum
#audit_axioms ProtogaLattice.Protocols.pointVal_add
#audit_axioms ProtogaLattice.Protocols.pointVal_smul
#audit_axioms ProtogaLattice.Protocols.pointVal_zero
#audit_axioms ProtogaLattice.Protocols.stackRow_eq_sum
#audit_axioms ProtogaLattice.Protocols.stackRow_add
#audit_axioms ProtogaLattice.Protocols.stackRow_smul
#audit_axioms ProtogaLattice.Protocols.stackRow_zero
#audit_axioms ProtogaLattice.Protocols.stackRow_add_smul
#audit_axioms ProtogaLattice.Protocols.stackRow_affine
#audit_axioms ProtogaLattice.Protocols.stackRows_eq_zero_iff
#audit_axioms ProtogaLattice.Protocols.eval_stackRowPoly
#audit_axioms ProtogaLattice.Protocols.totalDegree_stackRowPoly_le
#audit_axioms ProtogaLattice.Protocols.eval_homogenize_stackRowPoly
#audit_axioms ProtogaLattice.Protocols.stackAccRel_zero
#audit_axioms ProtogaLattice.Protocols.stackAccEq_iff_lin
#audit_axioms ProtogaLattice.Protocols.mergedValidL_stack_iff
-- Spec.Folding.Stack.FrontEnd
#audit_axioms ProtogaLattice.Protocols.ctR_of_stackRows
#audit_axioms ProtogaLattice.Protocols.stack_complete
#audit_axioms ProtogaLattice.Protocols.stack_sound_tree
#audit_axioms ProtogaLattice.Protocols.stack_sound_tree_fresh

end ProtogaLattice.Tests.MergedFrontEnd
