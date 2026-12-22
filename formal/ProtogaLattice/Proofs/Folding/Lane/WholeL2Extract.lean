import ProtogaLattice.Proofs.Folding.Lane.Chain
import ProtogaLattice.Proofs.Folding.Range.Nega
import ProtogaLattice.Foundations.Norms.WholeWitnessL2
import ProtogaLattice.Proofs.Compression.Lib.LogUp

/-!
# Lane extraction with a whole-witness Euclidean bound

DR-030, section 2, item 4. The bound at a fold uses the number of folds below it.
`CollOKWholeL2` considers a node once all extracted collisions in its children vanish.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Step

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

theorem freshNC_coeff_bound {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (w : Fin m → R)
    (h : ∀ y, freshNC cr idx pos b w y = 0) :
    ∀ i (t : Fin D), cabs ((cr.rep (w i)).coeff t) ≤ b - 1 := by
  intro i t
  have hy := h (Fin.append (idx.symm ⟨t, t.isLt.trans_le hDM⟩) (pos.symm i))
  obtain ⟨a, ha, hx⟩ := prod_eq_zero_iff.mp hy
  have hc : (cr.rep (w i)).coeff t = a := by
    simpa [freshCf, cfVec, Fin.append_left, Fin.append_right, sub_eq_zero] using hx
  rw [hc]
  refine (cabs_intCast_le a).trans ?_
  rw [mem_Ioo] at ha
  omega

theorem freshNC_imp_vecNorm_scaled {N : NormModel R} {K : ℕ}
    (hN_le : ∀ x B, (∀ i : Fin D, cabs ((cr.rep x).coeff i) ≤ B) → N.norm x ≤ K * B)
    {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (w : Fin m → R)
    (h : ∀ y, freshNC cr idx pos b w y = 0) : N.vecNorm w ≤ K * (b - 1) := by
  exact N.vecNorm_le_iff.mpr fun i => hN_le _ _ (freshNC_coeff_bound cr idx pos hb hDM w h i)

def LaneBindValidScaled (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (b γ T K : ℕ) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cm1 : Fin κ → R) (o : Fin (1 + 1) → Fin m → R) : Prop :=
  CCSFreshRelLane cr N A lay cs P x (K * (b - 1)) cm1 (o 1) ∧
    LaneAccRel bE rt pos lay N A (cs.priv P) (γ + T * (K * (b - 1))) inst (o 0) ∧
    ∀ i (t : Fin D), cabs ((cr.rep (o 1 i)).coeff t) ≤ b - 1

variable {cr ctw idx bE rt pos lay bits}

theorem lane_step_tree_extract_split {N : NormModel R} {K : ℕ}
    (hN_le : ∀ x B, (∀ i : Fin D, cabs ((cr.rep x).coeff i) ≤ B) → N.norm x ≤ K * B)
    {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t)
    (C_row : Finset R) (hRowUnit : ∀ a ∈ C_row, ∀ b ∈ C_row, a ≠ b → IsUnit (a - b))
    (Ch : ChallengeSet N) (hSub : Ch.C ⊆ C_row) (A : Matrix (Fin κ) (Fin m) R)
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
    (hSσ : ∀ π ∈ stackTree Tα Tβ Sγ Tr Tlam, Sσ π ⊆ C_row ∧ ν ≤ #(Sσ π))
    {Sδ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → Finset R}
    {Sα : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Finset R}
    {Sc : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → Finset R}
    (hSδ : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, Sδ τ ⊆ C_row ∧ ν ≤ #(Sδ τ))
    (hSα : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, ∀ δ ∈ Sδ τ,
      Sα τ δ ⊆ C_row ∧ t + 1 ≤ #(Sα τ δ))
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
        LaneBindValidScaled cr bE rt pos lay N A cs P x b γ Ch.T K inst cm1
          (bindExtract pr τ₀ δ₀ α₀ c c')) := by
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
  have hC : ∀ a ∈ C_row, ∀ b ∈ C_row, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (hRowUnit a ha b hb hab).mem_nonZeroDivisors

  have hline : ∀ y, StepTreeLeaf Γ' Sδ Sα Sc y → OnLine pr o y :=
    fun y hy => (bindCollision_eq_zero_iff hz y).mp (hzero y hy)
  have hν : 0 < ν := Fin.pos_iff_nonempty.mpr bE.index_nonempty
  have exists_c := fun τ hτ δ hδ α hα =>
    card_pos.mp (lt_of_lt_of_le (by decide : 0 < 2) (hSc τ hτ δ hδ α hα).2)
  have hex : ∀ π ∈ Γ, (pr.rp 0).LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
      (pr.rp 0).LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (o 1) π := by
    intro π hπ
    obtain ⟨σ, hσ⟩ := card_pos.mp (hν.trans_le (hSσ π hπ).2)
    have hτ : (π, σ) ∈ Γ' := ⟨hπ, hσ⟩
    obtain ⟨δ, hδ⟩ := card_pos.mp (hν.trans_le (hSδ _ hτ).2)
    obtain ⟨α, hα⟩ := card_pos.mp ((Nat.succ_pos t).trans_le (hSα _ hτ δ hδ).2)
    obtain ⟨c'', hc''⟩ := exists_c _ hτ δ hδ α hα
    refine ⟨(hacc ((π, σ), δ, α, c'') ⟨hτ, hδ, hα, hc''⟩).1, fun a => ?_⟩
    have hcl := rowFold_sound_tree hC hn
      (totalDegree_laneStackRowPoly_le bE rt pos lay (cs.priv P) π.1.2.2.2
        (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2 π.2))
      inst.cm cm1 inst.u ((pr.rp 0).Y0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2)
      ((pr.rp 0).Y1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) (hSσ π hπ).1 (hSσ π hπ).2
      (Sδ := fun σ => Sδ (π, σ)) (Sα := fun σ => Sα (π, σ)) (Sc := fun σ => Sc (π, σ))
      (fun σ hσ' => hSδ _ ⟨hπ, hσ'⟩)
      (fun σ hσ' δ hδ => hSα _ ⟨hπ, hσ'⟩ δ hδ)
      (fun σ hσ' δ hδ α hα =>
        ⟨(hSc _ ⟨hπ, hσ'⟩ δ hδ α hα).1.trans hSub, (hSc _ ⟨hπ, hσ'⟩ δ hδ α hα).2⟩)
      (fun σ => pr.fold fun _ => (π, σ))
      (fun σ hσ' δ hδ α hα => by
        obtain ⟨c'', hc''⟩ := exists_c (π, σ) ⟨hπ, hσ'⟩ δ hδ α hα
        exact (hacc ((π, σ), δ, α, c'') ⟨⟨hπ, hσ'⟩, hδ, hα, hc''⟩).2.1)
      (w0 := o 0) (w1 := o 1) fun σ hσ' δ hδ α hα c'' hc'' => by
        have hy : StepTreeLeaf Γ' Sδ Sα Sc ((π, σ), δ, α, c'') := ⟨⟨hπ, hσ'⟩, hδ, hα, hc''⟩
        have e : ((pr.fold fun _ => (π, σ)).out δ α fun _ => c'').w = o 0 + c'' • o 1 :=
          hline _ hy
        rw [← e]
        exact (hacc _ hy).2.2.2.2.2.2
    simpa only [eval_laneStackRowPoly, eval_homogenize_laneStackRowPoly] using hcl a
  obtain ⟨hNC, hsat, heq⟩ := lane_sound_tree cr ctw idx bE rt pos lay bits hb hDM cs P x inst
    (pr.rp 0) (o 0) (o 1) hα hβ hγ hr hlam hex
  have hf := freshNC_imp_vecNorm_scaled cr idx pos hN_le hb hDM (o 1) hNC
  refine ⟨⟨ho1, hf, hsat⟩, ⟨ho0, ?_, (laneAccEq_iff_lin bE rt pos lay (cs.priv P) inst (o 0)).mpr heq⟩,
    freshNC_coeff_bound cr idx pos hb hDM _ hNC⟩
  have h0 : o 0 = stepOut1 pr (τ₀, δ₀, α₀, c) - c • o 1 := by
    rw [hline _ h₀, add_sub_cancel_right]
  rw [h0]
  exact (N.vecNorm_sub_le _ _).trans (Nat.add_le_add h₁.isAffOpening.2
    ((N.vecNorm_smul_le _ _).trans (Nat.mul_le_mul (Ch.opNorm_le _ (hleafC _ h₀)) hf)))

theorem lane_step_tree_extract_scaled {N : NormModel R} {K : ℕ}
    (hN_le : ∀ x B, (∀ i : Fin D, cabs ((cr.rep x).coeff i) ≤ B) → N.norm x ≤ K * B)
    {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R)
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
        LaneBindValidScaled cr bE rt pos lay N A cs P x b γ Ch.T K inst cm1
          (bindExtract pr τ₀ δ₀ α₀ c c')) :=
  lane_step_tree_extract_split hN_le hb hDM hn Ch.C Ch.isUnit_sub Ch (Subset.refl _) A cs P x inst
    cm1 pr hα hβ hγ hr hlam hSσ hSδ hSα hSc hacc h₀ h₀' hne

end Step

namespace LaneChain

variable {q : ℕ} [Fact q.Prime] {R : Type*} {E : Type*} [CommRing R] [Algebra (ZMod q) R]
  [Field E] [Algebra (ZMod q) E] {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ}

variable (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

def FreshOKScaled (K : ℕ)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    {L : ℕ} → List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t →
      LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm1 x fe F G next =>
      CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P x (K * (C.b - 1)) cm1
        (bindExtract (stackNodeProver fe F G fun y =>
            laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y))
          (st h).τ (st h).δ (st h).α (st h).c (st h).c' 1) ∧
      ∀ y, C.Leaf y → FreshOKScaled K st (y :: h) (laneNext C inst cm1 fe F G y) (next y)

private theorem extract_fold_scaled {N : NormModel R} {K : ℕ}
    (hN_le : ∀ x B, (∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → N.norm x ≤ K * B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t} {cm1 : Fin κ → R}
    {x : (Fin ℓz → Bool) → ZMod q} {fe : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν}
    {F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Fin t → R}
    {G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → R → MvPolynomial (Fin 1) R}
    {W : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → R} {γ : ℕ}
    (hA : ∀ y, C.Leaf y →
      fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x inst y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1))
    (hW : ∀ y, C.Leaf y → LaneAccRel C.bE C.rt C.pos C.lay N C.A (C.cs.priv C.P) γ
      (laneNext C inst cm1 fe F G y) (W y))
    {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R} {δ α c c' : R} (h₀ : C.Leaf (τ, δ, α, c))
    (h₀' : C.Leaf (τ, δ, α, c')) (hne : c ≠ c') :
    (∀ y, C.Leaf y → bindCollision (stackNodeProver fe F G W) τ δ α c c' y = 0 ∨
        IsMSISSolution N C.A (6 * Ch.T * γ)
          (bindCollision (stackNodeProver fe F G W) τ δ α c c' y)) ∧
      ((∀ y, C.Leaf y → bindCollision (stackNodeProver fe F G W) τ δ α c c' y = 0) →
        LaneBindValidScaled C.cr C.bE C.rt C.pos C.lay N C.A C.cs C.P x C.b γ Ch.T K inst cm1
          (bindExtract (stackNodeProver fe F G W) τ δ α c c')) := by
  have hc2 : 2 ≤ #C.grid := one_lt_card.mpr ⟨_, h₀.2.2.2.2, _, h₀'.2.2.2.2, hne⟩
  have h1S : 1 < #C.S := by omega
  have key := lane_step_tree_extract_scaled (cr := C.cr) (ctw := C.ctw) (idx := C.idx) (bE := C.bE)
    (rt := C.rt) (pos := C.pos) (lay := C.lay) (bits := C.bits) hN_le hb hDM hn Ch C.A C.cs C.P x
    inst cm1 (stackNodeProver fe F G W) (γ := γ) (Tα := fun _ _ => C.S) (fun _ _ => h1S)
    (Tβ := fun _ _ _ => C.S) (fun _ _ _ => h1S) (Sγ := fun _ _ => C.S) (fun _ _ => hS3)
    (Tr := fun _ _ _ _ _ => C.S) (fun _ _ _ _ _ => hSd)
    (Tlam := fun _ _ _ => C.S) (fun _ _ _ => h1S) (Sσ := fun _ => C.grid)
    (fun _ _ => ⟨hgrid, hσ⟩) (Sδ := fun _ => C.grid) (Sα := fun _ _ => C.grid)
    (Sc := fun _ _ _ => C.grid) (fun _ _ => ⟨hgrid, hσ⟩) (fun _ _ _ _ => ⟨hgrid, hα⟩)
    (fun _ _ _ _ _ _ => ⟨hgrid, hc2⟩)
    (fun y hy => by
      have hy' := (C.stepTreeLeaf_iff y).mp hy
      exact ⟨(hA y hy').1, (hA y hy').2, rfl,
        (laneAccRel_stackInst_iff C.bE C.rt C.pos C.lay N C.A (C.cs.priv C.P) _ _ _ _ _).mp
          (hW y hy')⟩)
    ((C.stepTreeLeaf_iff _).mpr h₀) ((C.stepTreeLeaf_iff _).mpr h₀') hne
  exact ⟨fun y hy => key.1 y ((C.stepTreeLeaf_iff y).mpr hy),
    fun hz => key.2 fun y hy => hz y ((C.stepTreeLeaf_iff y).mp hy)⟩

theorem extract_scaled {K : ℕ}
    (hN_le : ∀ x B, (∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → C.N.norm x ≤ K * B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hst : C.ValidStrategy st) :
    ∀ {L : ℕ} (tr : LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L) (h)
      (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t), C.Accepts inst tr →
      C.CollOK st (fun j => 6 * Ch.T * (C.γmax + j * Ch.T * (K * (C.b - 1)))) h inst tr ∧
        (C.AllZero st h inst tr →
          LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
              (C.γmax + L * Ch.T * (K * (C.b - 1))) inst (laneExt C st h inst tr) ∧
            C.FreshOKScaled K st h inst tr) := by
  intro L tr
  induction tr with
  | leaf w =>
    intro h inst hA
    simp only [Accepts] at hA
    simp only [CollOK, AllZero, FreshOKScaled, laneExt, zero_mul, add_zero]
    exact ⟨trivial, fun _ => ⟨hA, trivial⟩⟩
  | fold cm1 x fe F G next ih =>
    rename_i L
    intro h inst hA
    simp only [Accepts] at hA
    have hch := fun y (hy : C.Leaf y) =>
      ih y (y :: h) (laneNext C inst cm1 fe F G y) (hA y hy).2.2
    obtain ⟨hτ, hσ₀, hδ, hα₀, hc, hc', hne⟩ := hst h
    have key := fun (hz : ∀ y, C.Leaf y →
        C.AllZero st (y :: h) (laneNext C inst cm1 fe F G y) (next y)) =>
      C.extract_fold_scaled hN_le hb hDM hn Ch hgrid hσ hα hS3 hSd
        (fun y hy => ⟨(hA y hy).1, (hA y hy).2.1⟩) (fun y hy => ((hch y hy).2 (hz y hy)).1)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c) from ⟨hτ, hσ₀, hδ, hα₀, hc⟩)
        (show C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c') from ⟨hτ, hσ₀, hδ, hα₀, hc'⟩) hne
    simp only [CollOK, AllZero, FreshOKScaled, laneExt]
    refine ⟨⟨fun hz y hy => (key hz).1 y hy, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    have hz := fun y hy => (hzero y hy).2
    obtain ⟨hfr, hacc, _⟩ := (key hz).2 fun y hy => (hzero y hy).1
    refine ⟨hacc.mono (le_of_eq (by ring)), hfr, fun y hy => ((hch y hy).2 (hz y hy)).2⟩

end LaneChain

open Matrix

def LaneAccRelWholeL2 {E : Type*} [Field E] [Algebra (ZMod Params.v1Modulus) E]
    {ℓ₀ ℓ₁ ℓz m s κ t ν : ℕ}
    (bE : Module.Basis (Fin ν) (ZMod Params.v1Modulus) E)
    {cr : CoeffRep Params.v1Modulus (NegaQ Params.v1Modulus 64) 64} (rt : RingTwist cr)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (lay : Layout Params.v1Modulus ℓz m 64)
    (A : Matrix (Fin κ) (Fin m) (NegaQ Params.v1Modulus 64))
    (cs : FieldCCS (ZMod Params.v1Modulus) (ℓ₀ + ℓ₁) ℓz s)
    (γ : ℝ) (inst : StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t)
    (w : Fin m → NegaQ Params.v1Modulus 64) : Prop :=
  A *ᵥ w = inst.cm ∧ wholeVecL2Real w ≤ γ ∧
    ∑ a : Fin ν, pow inst.β a *
      laneStackRow bE rt pos lay cs inst.r inst.G a inst.u inst.Y w = inst.e

def CCSFreshRelWholeL2 {ℓn ℓz m s κ : ℕ}
    (A : Matrix (Fin κ) (Fin m) (NegaQ Params.v1Modulus 64))
    (lay : Layout Params.v1Modulus ℓz m 64)
    (cs : FieldCCS (ZMod Params.v1Modulus) ℓn ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod Params.v1Modulus)
    (γ_fresh : ℝ) (cm : Fin κ → NegaQ Params.v1Modulus 64)
    (w : Fin m → NegaQ Params.v1Modulus 64) : Prop :=
  A *ᵥ w = cm ∧ wholeVecL2Real w ≤ γ_fresh ∧
    cs.Sat (pubSubst P x (decodeLane (negaCoeffRep Params.v1Modulus 64) lay w))

section WholeL2Chain

variable {E : Type*} [Field E] [Algebra (ZMod Params.v1Modulus) E]
  {ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ}

def AcceptsWithLeafBound
    (C : LaneChain Params.v1Modulus (NegaQ Params.v1Modulus 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (bound : (Fin m → NegaQ Params.v1Modulus 64) → Prop) :
    {L : ℕ} → StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t →
      LaneTree Params.v1Modulus (NegaQ Params.v1Modulus 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, inst, .leaf w =>
      C.A *ᵥ w = inst.cm ∧ bound w ∧
        ∑ a : Fin ν, pow inst.β a *
          laneStackRow C.bE C.rt C.pos C.lay (C.cs.priv C.P) inst.r inst.G a inst.u inst.Y w = inst.e
  | _, inst, .fold cm1 x fe F G next => ∀ y, C.Leaf y →
      fe.LaneAccepts C.cr C.ctw C.idx C.bE C.rt C.bits C.b C.cs C.P x inst y.1.1 ∧
        hfoldChecks 1 (G y.1 y.2.1 y.2.2.1) ∧
          AcceptsWithLeafBound C bound (laneNext C inst cm1 fe F G y) (next y)

def WholeL2Bound {n : ℕ} (γ : ℝ) (w : Fin n → NegaQ Params.v1Modulus 64) : Prop :=
  wholeVecL2Real w ≤ γ

def CollOKWholeL2
    (C : LaneChain Params.v1Modulus (NegaQ Params.v1Modulus 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (st : List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackPick (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (β : ℕ → ℝ) :
    {L : ℕ} → List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t →
      LaneTree Params.v1Modulus (NegaQ Params.v1Modulus 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold (L := L) cm1 _ fe F G next =>
      ((∀ y, C.Leaf y → C.AllZero st (y :: h) (laneNext C inst cm1 fe F G y) (next y)) →
        ∀ y, C.Leaf y →
          bindCollision (stackNodeProver fe F G fun y' =>
              laneExt C st (y' :: h) (laneNext C inst cm1 fe F G y') (next y'))
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y = 0 ∨
          IsWholeL2MSISSolution C.A (β L) (bindCollision (stackNodeProver fe F G fun y' =>
              laneExt C st (y' :: h) (laneNext C inst cm1 fe F G y') (next y'))
            (st h).τ (st h).δ (st h).α (st h).c (st h).c' y)) ∧
      ∀ y, C.Leaf y → CollOKWholeL2 C st β (y :: h) (laneNext C inst cm1 fe F G y) (next y)

def FreshOKWholeL2
    (C : LaneChain Params.v1Modulus (NegaQ Params.v1Modulus 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (st : List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackPick (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (γ_fresh : ℝ) :
    {L : ℕ} → List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t →
      LaneTree Params.v1Modulus (NegaQ Params.v1Modulus 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm1 x fe F G next =>
      let w := bindExtract (stackNodeProver fe F G fun y =>
            laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y))
          (st h).τ (st h).δ (st h).α (st h).c (st h).c' 1
      CCSFreshRelWholeL2 C.A C.lay C.cs C.P x γ_fresh cm1 w ∧
      (∀ k t, (Nega.cf (ZMod Params.v1Modulus) 64 (w k) t).valMinAbs.natAbs ≤ C.b - 1) ∧
      ∀ y, C.Leaf y → FreshOKWholeL2 C st γ_fresh (y :: h) (laneNext C inst cm1 fe F G y) (next y)

def FreshSupportOK
    (C : LaneChain Params.v1Modulus (NegaQ Params.v1Modulus 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (st : List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackPick (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (S : Finset (Fin m × Fin 64)) :
    {L : ℕ} → List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t →
      LaneTree Params.v1Modulus (NegaQ Params.v1Modulus 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm1 _ fe F G next =>
      (∀ j i, (j, i) ∉ S →
        Nega.cf (ZMod Params.v1Modulus) 64
          (bindExtract (stackNodeProver fe F G fun y =>
            laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y))
          (st h).τ (st h).δ (st h).α (st h).c (st h).c' 1 j) i = 0) ∧
      ∀ y, C.Leaf y → FreshSupportOK C st S (y :: h) (laneNext C inst cm1 fe F G y) (next y)

omit [Algebra (ZMod Params.v1Modulus) E] in
private theorem bindCollision_wholeVecL2Real_le
    {Ch : ChallengeSet exactL2NormModel} {γ : ℝ}
    {fe : StackProver (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν}
    {F : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ Params.v1Modulus 64 → NegaQ Params.v1Modulus 64 →
      Fin t → NegaQ Params.v1Modulus 64}
    {G : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ Params.v1Modulus 64 → NegaQ Params.v1Modulus 64 →
      NegaQ Params.v1Modulus 64 → MvPolynomial (Fin 1) (NegaQ Params.v1Modulus 64)}
    {W : StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Fin m → NegaQ Params.v1Modulus 64}
    {τ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ Params.v1Modulus 64}
    {δ α c c' : NegaQ Params.v1Modulus 64}
    (hc : c ∈ Ch.C) (hc' : c' ∈ Ch.C) (hne : c ≠ c')
    {y : StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂} (hy : y.2.2.2 ∈ Ch.C)
    (hwc : wholeVecL2Real (W (τ, δ, α, c)) ≤ γ)
    (hwc' : wholeVecL2Real (W (τ, δ, α, c')) ≤ γ)
    (hwy : wholeVecL2Real (W y) ≤ γ) :
    wholeVecL2Real (bindCollision (stackNodeProver fe F G W) τ δ α c c' y) ≤
      6 * (Ch.T : ℝ) * γ := by
  have hz : IsUnit (c - c') := Ch.isUnit_sub c hc c' hc' hne
  have hcol : bindCollision (stackNodeProver fe F G W) τ δ α c c' y =
      (c - c') • W y + (c' - y.2.2.2) • W (τ, δ, α, c) + (y.2.2.2 - c) • W (τ, δ, α, c') := by
    simpa only [bindCollision, stepCollision, stackNodeProver] using
      rewindCollision_one (w := fun a => W (τ, δ, α, a 0)) (c := fun _ => c)
        (c' := fun _ => c') hz (fun _ => y.2.2.2) (W y)
  rw [hcol]
  have h1 : (exactL2OpNorm (c - c') : ℝ) ≤ 2 * (Ch.T : ℝ) := by
    exact_mod_cast Ch.opNorm_sub_le hc hc'
  have h2 : (exactL2OpNorm (c' - y.2.2.2) : ℝ) ≤ 2 * (Ch.T : ℝ) := by
    exact_mod_cast Ch.opNorm_sub_le hc' hy
  have h3 : (exactL2OpNorm (y.2.2.2 - c) : ℝ) ≤ 2 * (Ch.T : ℝ) := by
    exact_mod_cast Ch.opNorm_sub_le hy hc
  have s1 : wholeVecL2Real ((c - c') • W y) ≤ 2 * (Ch.T : ℝ) * γ :=
    (wholeVecL2Real_smul_le _ _).trans (mul_le_mul h1 hwy (wholeVecL2Real_nonneg _) (by positivity))
  have s2 : wholeVecL2Real ((c' - y.2.2.2) • W (τ, δ, α, c)) ≤ 2 * (Ch.T : ℝ) * γ :=
    (wholeVecL2Real_smul_le _ _).trans (mul_le_mul h2 hwc (wholeVecL2Real_nonneg _) (by positivity))
  have s3 : wholeVecL2Real ((y.2.2.2 - c) • W (τ, δ, α, c')) ≤ 2 * (Ch.T : ℝ) * γ :=
    (wholeVecL2Real_smul_le _ _).trans (mul_le_mul h3 hwc' (wholeVecL2Real_nonneg _) (by positivity))
  have t1 := wholeVecL2Real_add_le ((c - c') • W y + (c' - y.2.2.2) • W (τ, δ, α, c))
    ((y.2.2.2 - c) • W (τ, δ, α, c'))
  have t2 := wholeVecL2Real_add_le ((c - c') • W y) ((c' - y.2.2.2) • W (τ, δ, α, c))
  linarith

theorem wholeL2_lane_chain_extract_support
    (C : LaneChain Params.v1Modulus (NegaQ Params.v1Modulus 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hcr : C.cr = negaCoeffRep Params.v1Modulus 64)
    {γ_leaf : ℝ}
    (hb : 1 ≤ C.b) (hDM : 64 ≤ M) (hn : ν ≤ 2 ^ t)
    (Ch : ChallengeSet exactL2NormModel)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {st : List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackPick (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hst : C.ValidStrategy st) (S : Finset (Fin m × Fin 64)) :
    ∀ {L : ℕ} (tr : LaneTree Params.v1Modulus (NegaQ Params.v1Modulus 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L)
      (h) (inst : StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t),
      AcceptsWithLeafBound C (WholeL2Bound γ_leaf) inst tr →
      FreshSupportOK C st S h inst tr →
      let γ_fresh : ℝ := Real.sqrt (S.card : ℝ) * ((C.b - 1 : ℕ) : ℝ)
      CollOKWholeL2 C st (fun j => 6 * (Ch.T : ℝ) * (γ_leaf + (j : ℝ) * (Ch.T : ℝ) * γ_fresh))
          h inst tr ∧
        (C.AllZero st h inst tr →
          LaneAccRelWholeL2 C.bE C.rt C.pos C.lay C.A (C.cs.priv C.P)
            (γ_leaf + (L : ℝ) * (Ch.T : ℝ) * γ_fresh) inst (laneExt C st h inst tr) ∧
          FreshOKWholeL2 C st γ_fresh h inst tr) := by
  have hN_le : ∀ x B, (∀ i : Fin 64, cabs ((C.cr.rep x).coeff i) ≤ B) →
      exactL2NormModel.norm x ≤ 8 * B := by
    rw [hcr]
    simp only [negaCoeffRep_coeff]
    exact euclideanNorm_le_of_coeff_bound
  intro L tr
  induction tr with
  | leaf w =>
    intro h inst hA _
    simp only [AcceptsWithLeafBound] at hA
    simp only [CollOKWholeL2, FreshOKWholeL2, laneExt, Nat.cast_zero, zero_mul, add_zero]
    exact ⟨trivial, fun _ => ⟨hA, trivial⟩⟩
  | fold cm1 x fe F G next ih =>
    rename_i L
    intro h inst hA hSupp
    dsimp only
    set γ_fresh : ℝ := Real.sqrt (S.card : ℝ) * ((C.b - 1 : ℕ) : ℝ)
    have hch := fun y (hy : C.Leaf y) =>
      ih y (y :: h) (laneNext C inst cm1 fe F G y) (hA y hy).2.2 (hSupp.2 y hy)
    obtain ⟨hτ, hσ₀, hδ, hα₀, hc_grid, hc'_grid, hne⟩ := hst h
    have hc : (st h).c ∈ Ch.C := hgrid hc_grid
    have hc' : (st h).c' ∈ Ch.C := hgrid hc'_grid
    have hleaf_c : C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c) := ⟨hτ, hσ₀, hδ, hα₀, hc_grid⟩
    have hleaf_c' : C.Leaf ((st h).τ, (st h).δ, (st h).α, (st h).c') := ⟨hτ, hσ₀, hδ, hα₀, hc'_grid⟩
    simp only [CollOKWholeL2, LaneChain.AllZero, FreshOKWholeL2, laneExt]
    have key := fun (hz : ∀ y, C.Leaf y →
        C.AllZero st (y :: h) (laneNext C inst cm1 fe F G y) (next y)) =>
      C.extract_fold_scaled (inst := inst) (cm1 := cm1) (fe := fe) (F := F) (G := G) (x := x)
        (W := fun y => laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y))
        (γ := Nat.ceil (γ_leaf + (L : ℝ) * (Ch.T : ℝ) * γ_fresh))
        hN_le hb hDM hn Ch hgrid hσ hα hS3 hSd
        (fun y hy => ⟨(hA y hy).1, (hA y hy).2.1⟩) (fun y hy => by
          have child := ((hch y hy).2 (hz y hy)).1
          exact ⟨child.1, exactL2NormModel_vecNorm_le_of_wholeVecL2Real _ child.2.1, child.2.2⟩)
        hleaf_c hleaf_c' hne
    refine ⟨⟨fun hz y hy => ?_, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    · rcases (key hz).1 y hy with h0 | hmsis
      · exact Or.inl h0
      · refine Or.inr ⟨hmsis.1, hmsis.2.1, ?_⟩
        exact bindCollision_wholeVecL2Real_le hc hc' hne (hgrid hy.2.2.2.2)
          ((hch _ hleaf_c).2 (hz _ hleaf_c)).1.2.1
          ((hch _ hleaf_c').2 (hz _ hleaf_c')).1.2.1
          ((hch y hy).2 (hz y hy)).1.2.1
    · have hz := fun y hy => (hzero y hy).2
      obtain ⟨hfr_base, hacc_base, hB_coeff⟩ := (key hz).2 (fun y hy => (hzero y hy).1)
      simp only [hcr, negaCoeffRep_coeff, cabs] at hB_coeff
      let o := bindExtract (stackNodeProver fe F G fun y =>
          laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y))
        (st h).τ (st h).δ (st h).α (st h).c (st h).c'
      have hfr1_l2 : wholeVecL2Real (o 1) ≤ γ_fresh :=
        wholeVecL2Real_le_of_support_coeff_bound (o 1) S hSupp.1 (fun p _ => hB_coeff p.1 p.2)
      have hline_c : OnLine (stackNodeProver fe F G fun y =>
          laneExt C st (y :: h) (laneNext C inst cm1 fe F G y) (next y)) o
          ((st h).τ, (st h).δ, (st h).α, (st h).c) :=
        (bindCollision_eq_zero_iff (Ch.isUnit_sub _ hc _ hc' hne) _).mp (hzero _ hleaf_c).1
      have h0_eq : o 0 =
          laneExt C st (((st h).τ, (st h).δ, (st h).α, (st h).c) :: h)
            (laneNext C inst cm1 fe F G ((st h).τ, (st h).δ, (st h).α, (st h).c))
            (next ((st h).τ, (st h).δ, (st h).α, (st h).c)) - (st h).c • o 1 := by
        have hline_c' : laneExt C st (((st h).τ, (st h).δ, (st h).α, (st h).c) :: h)
            (laneNext C inst cm1 fe F G ((st h).τ, (st h).δ, (st h).α, (st h).c))
            (next ((st h).τ, (st h).δ, (st h).α, (st h).c)) = o 0 + (st h).c • o 1 := hline_c
        rw [hline_c', add_sub_cancel_right]
      have h0_l2 : wholeVecL2Real (o 0) ≤ γ_leaf + ((L + 1 : ℕ) : ℝ) * (Ch.T : ℝ) * γ_fresh := by
        rw [h0_eq]
        have hchild := ((hch _ hleaf_c).2 (hz _ hleaf_c)).1.2.1
        have hc_op : (exactL2OpNorm (st h).c : ℝ) ≤ (Ch.T : ℝ) := by
          exact_mod_cast Ch.opNorm_le _ hc
        have hsmul : wholeVecL2Real ((st h).c • o 1) ≤ (Ch.T : ℝ) * γ_fresh :=
          (wholeVecL2Real_smul_le _ _).trans
            (mul_le_mul hc_op hfr1_l2 (wholeVecL2Real_nonneg _) (Nat.cast_nonneg _))
        have hsub := wholeVecL2Real_sub_le
          (laneExt C st (((st h).τ, (st h).δ, (st h).α, (st h).c) :: h)
            (laneNext C inst cm1 fe F G ((st h).τ, (st h).δ, (st h).α, (st h).c))
            (next ((st h).τ, (st h).δ, (st h).α, (st h).c))) ((st h).c • o 1)
        push_cast
        linarith
      refine ⟨⟨hacc_base.1, h0_l2, hacc_base.2.2⟩,
        ⟨hfr_base.1, hfr1_l2, by simpa only [hcr] using hfr_base.2.2⟩, hB_coeff, fun y hy => ((hch y hy).2 (hz y hy)).2⟩

theorem wholeL2_lane_chain_extract
    (C : LaneChain Params.v1Modulus (NegaQ Params.v1Modulus 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hcr : C.cr = negaCoeffRep Params.v1Modulus 64)
    {γ_leaf : ℝ}
    (hb : 1 ≤ C.b) (hDM : 64 ≤ M) (hn : ν ≤ 2 ^ t)
    (Ch : ChallengeSet exactL2NormModel)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {st : List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackPick (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hst : C.ValidStrategy st) :
    ∀ {L : ℕ} (tr : LaneTree Params.v1Modulus (NegaQ Params.v1Modulus 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L)
      (h) (inst : StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t),
      AcceptsWithLeafBound C (WholeL2Bound γ_leaf) inst tr →
      let γ_fresh : ℝ := Real.sqrt (64 * (m : ℝ)) * ((C.b - 1 : ℕ) : ℝ)
      CollOKWholeL2 C st (fun j => 6 * (Ch.T : ℝ) * (γ_leaf + (j : ℝ) * (Ch.T : ℝ) * γ_fresh))
          h inst tr ∧
        (C.AllZero st h inst tr →
          LaneAccRelWholeL2 C.bE C.rt C.pos C.lay C.A (C.cs.priv C.P)
            (γ_leaf + (L : ℝ) * (Ch.T : ℝ) * γ_fresh) inst (laneExt C st h inst tr) ∧
          FreshOKWholeL2 C st γ_fresh h inst tr) := by
  intro L tr h inst accepted
  have full : FreshSupportOK C st univ h inst tr := by
    clear accepted
    induction tr generalizing h inst with
    | leaf => trivial
    | fold cm1 x fe F G next ih =>
      exact ⟨by simp, fun y _ => ih y _ _⟩
  simpa only [card_univ, Fintype.card_prod, Fintype.card_fin, Nat.mul_comm m 64,
    Nat.cast_mul, Nat.cast_ofNat] using
    wholeL2_lane_chain_extract_support C hcr hb hDM hn Ch hgrid hσ hα hS3 hSd hst univ tr h inst accepted full

local notation "Q" => Params.v1Modulus

def LeafInfBound {n : ℕ} (γ_inf : ℕ) (w : Fin n → NegaQ Q 64) : Prop :=
  ∀ j i, (Nega.cf (ZMod Q) 64 (w j) i).valMinAbs.natAbs ≤ γ_inf

theorem accepts_iff_leafInfBound
    (C : LaneChain Q (NegaQ Q 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hN : C.N = negaNorm Q 64) {L : ℕ}
    (inst : StackAccInst (NegaQ Q 64) E κ (ℓ₀ + ℓ₁) s 64 ν t)
    (tr : LaneTree Q (NegaQ Q 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L) :
    C.Accepts inst tr ↔ AcceptsWithLeafBound C (LeafInfBound C.γmax) inst tr := by
  induction tr generalizing inst with
  | leaf w =>
    simp only [LaneChain.Accepts, LaneAccRel, AcceptsWithLeafBound, hN, NormModel.vecNorm_le_iff,
      negaNorm_norm_le_iff, negaCoeffRep_coeff, cabs, LeafInfBound]
  | fold cm1 x fe F G next ih =>
    simp only [LaneChain.Accepts, AcceptsWithLeafBound, ih]

open ProtogaLattice.Compression.Lib in
theorem leafInfBound_of_logUp {γ_inf L N T : ℕ} (w : Fin m → NegaQ Q 64)
    (cells table mult : ℕ → ZMod Q) (τ : Fin L → ZMod Q)
    (covers : ∀ j i, ∃ x < N, cells x = Nega.cf (ZMod Q) 64 (w j) i)
    (rangeBound : ∀ t < T, (table t).valMinAbs.natAbs ≤ γ_inf)
    (count : ∀ n : ℕ, 0 < n → n ≤ N → (n : ZMod Q) ≠ 0)
    (good : τ ∉ lookupBad L N T cells table mult)
    (noPole : ∀ k, (∀ y < N, τ k ≠ cells y) ∧ ∀ t < T, τ k ≠ table t)
    (balanced : ∀ k, ∑ y ∈ range N, 1 / (τ k - cells y) =
      ∑ t ∈ range T, mult t / (τ k - table t)) : LeafInfBound γ_inf w := by
  intro j i
  obtain ⟨x, hx, value⟩ := covers j i
  obtain ⟨a, ha, eq⟩ := lookup_sound L N T cells table mult count τ good noPole balanced x hx
  rw [← value, eq]
  exact rangeBound a ha

theorem wholeL2_lane_chain_extract_of_linf_leaf
    (C : LaneChain Params.v1Modulus (NegaQ Params.v1Modulus 64) E 64 ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hcr : C.cr = negaCoeffRep Params.v1Modulus 64)
    {γ_inf : ℕ}
    (hb : 1 ≤ C.b) (hDM : 64 ≤ M) (hn : ν ≤ 2 ^ t)
    (Ch : ChallengeSet exactL2NormModel)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ #C.grid) (hα : t + 1 ≤ #C.grid)
    (hS3 : 3 ≤ #C.S) (hSd : max (2 * C.b) (C.cs.degree + 1) < #C.S)
    {st : List (StackTuple (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) →
      StackPick (NegaQ Params.v1Modulus 64) E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂}
    (hst : C.ValidStrategy st) :
    ∀ {L : ℕ} (tr : LaneTree Params.v1Modulus (NegaQ Params.v1Modulus 64) E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L)
      (h) (inst : StackAccInst (NegaQ Params.v1Modulus 64) E κ (ℓ₀ + ℓ₁) s 64 ν t),
      AcceptsWithLeafBound C (LeafInfBound γ_inf) inst tr →
      let γ_fresh : ℝ := Real.sqrt (64 * (m : ℝ)) * ((C.b - 1 : ℕ) : ℝ)
      CollOKWholeL2 C st (fun j => 6 * (Ch.T : ℝ) *
          ((γ_inf : ℝ) + (j : ℝ) * (Ch.T : ℝ) * ((C.b - 1 : ℕ) : ℝ)) * Real.sqrt (64 * (m : ℝ)))
          h inst tr ∧
        (C.AllZero st h inst tr →
          LaneAccRelWholeL2 C.bE C.rt C.pos C.lay C.A (C.cs.priv C.P)
            ((γ_inf : ℝ) * Real.sqrt (64 * (m : ℝ)) + (L : ℝ) * (Ch.T : ℝ) * γ_fresh) inst (laneExt C st h inst tr) ∧
          FreshOKWholeL2 C st γ_fresh h inst tr) := by
  intro L tr h inst accepted
  have leaf : AcceptsWithLeafBound C (WholeL2Bound ((γ_inf : ℝ) * Real.sqrt (64 * (m : ℝ)))) inst tr := by
    induction tr generalizing inst with
    | leaf w =>
      exact ⟨accepted.1, wholeVecL2Real_le_of_infNorm w accepted.2.1, accepted.2.2⟩
    | fold cm1 x fe F G next ih =>
      exact fun y hy => ⟨(accepted y hy).1, (accepted y hy).2.1, ih y _ (accepted y hy).2.2⟩
  obtain ⟨collisions, opened⟩ := wholeL2_lane_chain_extract C hcr hb hDM hn Ch hgrid hσ hα hS3 hSd hst tr h inst leaf
  refine ⟨?_, opened⟩
  convert collisions using 2
  ring

end WholeL2Chain

end ProtogaLattice.Protocols
