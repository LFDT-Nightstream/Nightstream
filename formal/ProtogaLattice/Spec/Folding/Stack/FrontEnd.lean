import ProtogaLattice.Spec.Folding.Stack.Acc
import ProtogaLattice.Proofs.Folding.Stack.Reads

/-!
# The stacked step's front end: the merged sum-check, then one claim per instance

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 1 and 2. It runs DR-015's
merged sum-check (`Spec.Folding.Merged.FrontEnd`) on the stacked accumulator's linear equation, and in
place of each instance's `s + 1` claims sends the values of the `s + 2` readings that the final
check reads, then one claim in `R ⊗ E` (`Proofs.Folding.Stack.Reads`).

Setting as in `Spec.Folding.Merged.FrontEnd`, with a ring twist `rt : RingTwist cr`, an input
accumulator `inst : StackAccInst` read through its linear equation `L = toLin`
(`Spec.Folding.Stack.Acc`), and the readings' points `bits : Fin (s + 2) ↪ {0,1}^{ℓ₂}`. A path is a
path `(α, β_lo, γ, r')` of the merged front end, then `λ⃗ ∈ E^{ℓ₂}` (`StackPath`). The prover
(`StackProver`) sends the sum-check's messages after `(α, β_lo, γ)`, the values `v_1` of the fresh
input's readings and `v_0` of the accumulator's after `r'`, and the claims `Ŷ_1`, `Ŷ_0 ∈ R ⊗ E`
after `λ⃗`. The true claims of an opening `w̄` at `r'_hi` are `X(u, w̄)` (`pointVal`).

* `stackAccepts` is the verifier on one path: the round checks with the bounds `mergedDeg` for the
  claim `γ² v_acc` of `L`, the final check `finalV` on `v_{1,0}, …, v_{1,s}` and `v_{0,s+1}`, and
  `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for both instances. The output point is `r'_hi`, and the
  output multipliers are `G_l = ∑_k eq(λ⃗, bits(k)) C_{k,l}` of the readings `C = mergedCf` at
  `r'_lo` with the accumulator's weights `μ = accWt` (`stackMult`).
* `StackProver.Exact`: the claims are exact for the openings `(w̄_0, w̄_1)`: the `ν` stacked rows at
  `r'_hi` with the multipliers `G` vanish, the fresh input's at `u = 1` and the accumulator's at
  its `u`. Then `ct(Ŷ_i)` is `∑_k eq(λ⃗, bits(k))` times the readings of the true claims
  (`ctR_of_stackRows`).
* `StackProver.toMerged`: the merged prover with `pr`'s sum-check and the true claims of
  `(w̄_0, w̄_1)`, which are exact.
* `stack_complete`: from `MergedValidL` at `toLin`, the honest prover (`stackHonest`) passes on
  every path, with exact claims.
* `stack_sound_tree`: on fixed openings and no norm, if every leaf of a tree (`stackTree`) whose
  front-end part is a `mergedTree` with the arities of `merged_sound_treeL`, and with at least `2`
  children per coordinate of `λ⃗` below each of its paths, accepts with exact claims, then
  `MergedValidL` at `toLin`. Over the tree of `λ⃗` the values are the true claims' readings
  (`eq_of_stack_tree`), so `toMerged` passes the merged tree (`mergedFinalL_eq_finalV`) and
  `merged_sound_treeL` applies. `stack_sound_tree_fresh`: the fresh opening in `CCSFreshRelCoeff`
  with bound `b − 1`, and the stacked accumulator's equation at `r`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Defs

/-- A path of the stacked front end: a path `(α, β_lo, γ, r')` of the merged front end, then
`λ⃗ ∈ E^{ℓ₂}`. -/
abbrev StackPath (E : Type*) (ℓ₀ ℓ ℓ₂ : ℕ) : Type _ :=
  MergedPath E ℓ₀ ℓ × (Fin ℓ₂ → E)

/-- A deterministic prover for the stacked front end. The sum-check prover depends on
`(α, β_lo, γ)`; the values `v_1` of the fresh input's `J` readings and `v_0` of the accumulator's
depend on `(α, β_lo, γ, r')`; the claims `Ŷ_1` and `Ŷ_0 ∈ R ⊗ E`, by their `ν` coordinates, depend
on the whole path. -/
structure StackProver (R E : Type*) [CommRing E] (ℓ₀ ℓ ℓ₂ J ν : ℕ) where
  sc : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → SumcheckProver E ℓ
  v1 : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → (Fin ℓ → E) → Fin J → E
  v0 : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → (Fin ℓ → E) → Fin J → E
  Y1 : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → (Fin ℓ → E) → (Fin ℓ₂ → E) → Fin ν → R
  Y0 : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → (Fin ℓ → E) → (Fin ℓ₂ → E) → Fin ν → R

/-- The paths of a tree of the stacked front end: `ρ` a path of the merged front end's tree, and
`λ⃗` a path of `Tlam ρ`. -/
def stackTree {E : Type*} {ℓ₀ ℓ ℓ₂ : ℕ} (Tα : ChallengeTree E ℓ)
    (Tβ : (Fin ℓ → E) → ChallengeTree E ℓ₀) (Sγ : (Fin ℓ → E) → (Fin ℓ₀ → E) → Finset E)
    (Tr : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → ChallengeTree E ℓ)
    (Tlam : MergedPath E ℓ₀ ℓ → ChallengeTree E ℓ₂) : Set (StackPath E ℓ₀ ℓ ℓ₂) :=
  {π | π.1 ∈ mergedTree Tα Tβ Sγ Tr ∧ (Tlam π.1).IsPath π.2}

end Defs

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

section Verifier

/-- The output multipliers `G_l = ∑_k eq(λ⃗, bits(k)) C_{k,l}` of the readings `C_k = mergedCf` at
`r'_lo` with the weights `μ = accWt` of the accumulator's linear equation `L`. -/
noncomputable def stackMult (L : AccLin R E ℓ₁ ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (lam : Fin ℓ₂ → E) : Fin (s + 1) → Fin D → E :=
  stackCf bits (mergedCf idx (fun j => r (Fin.castAdd ℓ₁ j)) (accWt cr ctw idx bE L βlo r)) lam

/-- The stacked verifier on one path `(α, β_lo, γ, r', λ⃗)` for the input accumulator `inst`, with
the sum-check's messages `g`, the values `v_1`, `v_0` and the claims `Ŷ_1`, `Ŷ_0`: the round checks
with the bounds `mergedDeg` for the claim `γ² v_acc` of `L = toLin`, the final check on
`v_{1,0}, …, v_{1,s}` and `v_{0,s+1}`, and `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for both
instances. -/
def stackAccepts (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : StackAccInst R E κ ℓ₁ s D ν t)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (lam : Fin ℓ₂ → E) (g : Fin (ℓ₀ + ℓ₁) → Polynomial E) (v1 v0 : Fin (s + 2) → E)
    (Y1 Y0 : Fin ν → R) : Prop :=
  RoundChecksAt (mergedDeg ℓ₀ ℓ₁ b cs.degree)
      (γ ^ 2 * vAccL cr ctw idx βlo (inst.toLin bE rt).c0) g r ∧
    reducedClaim (γ ^ 2 * vAccL cr ctw idx βlo (inst.toLin bE rt).c0) g r =
      finalV b cs P x α γ r (fun l => v1 l.castSucc) (v0 (Fin.last _)) ∧
    ctR cr bE Y1 = ∑ k, eqVal lam (cube (bits k)) * v1 k ∧
    ctR cr bE Y0 = ∑ k, eqVal lam (cube (bits k)) * v0 k

/-- The prover `pr` is accepted on the path `π`. -/
def StackProver.Accepts (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : StackAccInst R E κ ℓ₁ s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  stackAccepts cr ctw idx bE rt bits b cs P x inst π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2
    ((pr.sc π.1.1 π.1.2.1 π.1.2.2.1).msgs π.1.2.2.2) (pr.v1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2)
    (pr.v0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2) (pr.Y1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2)
    (pr.Y0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2)

/-- The prover's claims on the path `π` are exact for the openings `(w̄_0, w̄_1)`: the `ν` stacked
rows of `priv P` at `r'_hi` with the multipliers `stackMult` vanish, the fresh input's at `u = 1`
and the accumulator's at `inst.u`. -/
def StackProver.Exact (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (w0 w1 : Fin m → R) (π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  ∀ a, stackRow bE rt pos (cs.priv P) (fun j => π.1.2.2.2 (Fin.natAdd ℓ₀ j))
      (stackMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2 π.2) a 1
      (pr.Y1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) w1 = 0 ∧
    stackRow bE rt pos (cs.priv P) (fun j => π.1.2.2.2 (Fin.natAdd ℓ₀ j))
      (stackMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2 π.2) a inst.u
      (pr.Y0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) w0 = 0

omit [Fact q.Prime] in
/-- When the `ν` stacked rows at `r_hi` with the multipliers of the readings `mergedCf` vanish,
`ct(Ŷ) = ∑_k eq(λ⃗, bits(k)) v_k` for the readings `v = mergedRead` of the true claims `X(u, w)`. -/
theorem ctR_of_stackRows (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (rhi : Fin ℓ₁ → E) (rlo : Fin ℓ₀ → E)
    (μ : Fin (s + 1) → E) (lam : Fin ℓ₂ → E) (u : R) (Y : Fin ν → R) (w : Fin m → R)
    (h : ∀ a, stackRow bE rt pos cs rhi (stackCf bits (mergedCf idx rlo μ) lam) a u Y w = 0) :
    ctR cr bE Y = ∑ k, eqVal lam (cube (bits k)) *
      mergedRead cr ctw idx bE rlo μ (fun i => pointVal bE pos cs rhi i u w) k := by
  rw [(stackRows_eq_zero_iff bE rt pos cs rhi _ u Y w).mp h]
  exact (ctR_stackClaim bE rt bits (mergedCf idx rlo μ) lam
    (claimOf fun i => pointVal bE pos cs rhi i u w)).trans
      (sum_congr rfl fun k _ => by rw [readCf_mergedCf])

end Verifier

section Complete

/-- The honest prover on the openings `(w̄_0, w̄_1)`: the honest sum-check prover for `Q` of
`L = toLin`, the readings `mergedRead` of the true claims at `r'`, and the true claims stacked
with the multipliers `stackMult` (`stackClaim`). -/
noncomputable def stackHonest (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (w0 w1 : Fin m → R) :
    StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν where
  sc α βlo γ := honest (mergedQL cr ctw idx bE pos b cs P x (inst.toLin bE rt) α βlo γ w0 w1)
  v1 _ βlo _ r := mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j))
    (accWt cr ctw idx bE (inst.toLin bE rt) βlo r)
    fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i 1 w1
  v0 _ βlo _ r := mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j))
    (accWt cr ctw idx bE (inst.toLin bE rt) βlo r)
    fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i inst.u w0
  Y1 _ βlo _ r lam := stackClaim bE rt bits
    (mergedCf idx (fun j => r (Fin.castAdd ℓ₁ j)) (accWt cr ctw idx bE (inst.toLin bE rt) βlo r))
    lam (claimOf fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i 1 w1)
  Y0 _ βlo _ r lam := stackClaim bE rt bits
    (mergedCf idx (fun j => r (Fin.castAdd ℓ₁ j)) (accWt cr ctw idx bE (inst.toLin bE rt) βlo r))
    lam (claimOf fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i inst.u w0)

/-- Completeness: if `MergedValidL` holds at `toLin`, the honest prover is accepted on every path,
with exact claims. -/
theorem stack_complete {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) {w0 w1 : Fin m → R}
    (hv : MergedValidL cr idx bE pos b cs P x (inst.toLin bE rt) w0 w1)
    (π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    (stackHonest cr ctw idx bE rt pos bits b cs P x inst w0 w1).Accepts cr ctw idx bE rt bits b
        cs P x inst π ∧
      (stackHonest cr ctw idx bE rt pos bits b cs P x inst w0 w1).Exact cr ctw idx bE rt pos bits
        cs P inst w0 w1 π := by
  obtain ⟨⟨α, βlo, γ, r⟩, lam⟩ := π
  obtain ⟨⟨hc, hfin⟩, -⟩ := merged_completeL cr ctw idx bE pos hb cr.one_le hDM cs P x
    (inst.toLin bE rt) hv (α, βlo, γ, r)
  have hrows : ∀ (u : R) (w : Fin m → R), ∀ a, stackRow bE rt pos (cs.priv P)
      (fun j => r (Fin.natAdd ℓ₀ j))
      (stackMult cr ctw idx bE bits (inst.toLin bE rt) βlo r lam) a u
      (stackClaim bE rt bits (mergedCf idx (fun j => r (Fin.castAdd ℓ₁ j))
        (accWt cr ctw idx bE (inst.toLin bE rt) βlo r)) lam
        (claimOf fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i u w)) w = 0 :=
    fun u w => (stackRows_eq_zero_iff bE rt pos (cs.priv P) _ _ u _ w).mpr rfl
  refine ⟨⟨hc, hfin.trans (mergedFinalL_eq_finalV cr ctw idx bE b cs P x _ α βlo γ r _ _),
    ctR_of_stackRows cr ctw idx bE rt pos bits (cs.priv P) _ _ _ lam 1 _ w1 (hrows 1 w1),
    ctR_of_stackRows cr ctw idx bE rt pos bits (cs.priv P) _ _ _ lam inst.u _ w0
      (hrows inst.u w0)⟩, fun a => ⟨hrows 1 w1 a, hrows inst.u w0 a⟩⟩

end Complete

section Sound

/-- The merged prover of the reduction: `pr`'s sum-check prover, and the true claims of the
openings `(w̄_0, w̄_1)` at `r'_hi`, the fresh input's at `u = 1` and the accumulator's at
`inst.u`. -/
noncomputable def StackProver.toMerged (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (inst : StackAccInst R E κ ℓ₁ s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (w0 w1 : Fin m → R) :
    MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν) where
  sc := pr.sc
  fresh _ _ _ r i := pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i 1 w1
  acc _ _ _ r i := pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i inst.u w0

/-- Soundness on trees, on fixed openings `(w̄_0, w̄_1)` and with no norm assumed. Let every node of
`Tα` and of every `Tβ α` have at least two children, every `Sγ α β_lo` at least three elements,
every node of level `i` of every `Tr α β_lo γ` more than `mergedDeg i` children, and every node of
every `Tlam ρ` at least two children. If at every leaf the prover is accepted and its claims are
exact for `(w̄_0, w̄_1)`, then `MergedValidL` at `toLin`. -/
theorem stack_sound_tree {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    (w0 w1 : Fin m → R) {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
    {Tlam : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂} (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    (h : ∀ π ∈ stackTree Tα Tβ Sγ Tr Tlam, pr.Accepts cr ctw idx bE rt bits b cs P x inst π ∧
      pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 π) :
    MergedValidL cr idx bE pos b cs P x (inst.toLin bE rt) w0 w1 := by
  refine merged_sound_treeL cr ctw idx bE pos hb cr.one_le hDM cs P x (inst.toLin bE rt)
    (pr.toMerged bE pos cs P inst w0 w1) w0 w1 hα hβ hγ hr ?_
  rintro ⟨α, βlo, γ, r⟩ hρ
  have hv1 : pr.v1 α βlo γ r = mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j))
      (accWt cr ctw idx bE (inst.toLin bE rt) βlo r)
      (fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i 1 w1) :=
    eq_of_stack_tree bits (Tlam (α, βlo, γ, r)) (hlam _) fun lam hlam' => by
      obtain ⟨⟨-, -, h1, -⟩, hex⟩ := h ((α, βlo, γ, r), lam) ⟨hρ, hlam'⟩
      exact h1.symm.trans (ctR_of_stackRows cr ctw idx bE rt pos bits (cs.priv P) _ _ _ lam 1 _ w1
        fun a => (hex a).1)
  have hv0 : pr.v0 α βlo γ r = mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j))
      (accWt cr ctw idx bE (inst.toLin bE rt) βlo r)
      (fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i inst.u w0) :=
    eq_of_stack_tree bits (Tlam (α, βlo, γ, r)) (hlam _) fun lam hlam' => by
      obtain ⟨⟨-, -, -, h0⟩, hex⟩ := h ((α, βlo, γ, r), lam) ⟨hρ, hlam'⟩
      exact h0.symm.trans (ctR_of_stackRows cr ctw idx bE rt pos bits (cs.priv P) _ _ _ lam inst.u
        _ w0 fun a => (hex a).2)
  obtain ⟨lam₀, hlam₀⟩ := (Tlam (α, βlo, γ, r)).exists_isPath fun i pre =>
    card_pos.mp (by have := hlam (α, βlo, γ, r) i pre; omega)
  obtain ⟨⟨hc, hfin, -, -⟩, -⟩ := h ((α, βlo, γ, r), lam₀) ⟨hρ, hlam₀⟩
  refine ⟨⟨hc, ?_⟩, fun i => ⟨sub_self _, sub_self _⟩⟩
  refine hfin.trans ?_
  rw [hv1, hv0]
  exact (mergedFinalL_eq_finalV cr ctw idx bE b cs P x _ α βlo γ r _ _).symm

/-- `stack_sound_tree` with the fresh opening in `CCSFreshRelCoeff`: for a norm that is the largest
centred coefficient, an opening `w̄_1` of `cm_1` that passes the tree is a fresh witness with bound
`b − 1`, and `w̄_0` satisfies the stacked accumulator's equation at `r` for the rows of
`priv P`. -/
theorem stack_sound_tree_fresh {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    {cm1 : Fin κ → R} {w0 w1 : Fin m → R} (hA : A *ᵥ w1 = cm1)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
    {Tlam : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂} (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    (h : ∀ π ∈ stackTree Tα Tβ Sγ Tr Tlam, pr.Accepts cr ctw idx bE rt bits b cs P x inst π ∧
      pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 π) :
    CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 ∧
      ∑ a : Fin ν, pow inst.β a *
        stackRow bE rt pos (cs.priv P) inst.r inst.G a inst.u inst.Y w0 = inst.e := by
  obtain ⟨hNC, hsat, heq⟩ := (mergedValidL_stack_iff bE rt pos idx b cs P x inst w0 w1).mp
    (stack_sound_tree cr ctw idx bE rt pos bits hb hDM cs P x inst pr w0 w1 hα hβ hγ hr hlam h)
  exact ⟨⟨hA, (freshNC_iff cr idx pos hN hb hDM w1).mp hNC, hsat⟩, heq⟩

end Sound

end ProtogaLattice.Protocols
