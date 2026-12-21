import ProtogaLattice.Proofs.Folding.Sumcheck

/-! # DR-015 merged claims and the recovered-round check -/

namespace ProtogaLattice.Exec.MergedProverC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q r N M κ ℓ ℓ₀ ℓ₁ s n t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

abbrev Rounds (P : MergedProverC q r N ℓ₀ ℓ n t) :=
  ∀ α β γ, SumcheckProverC.Replacement (P.sc α β γ).run

def replace (P : MergedProverC q r N ℓ₀ ℓ n t) (S : P.Rounds) :
    MergedProverC q r N ℓ₀ ℓ n t :=
  { P with sc := fun α β γ => (S α β γ).toSumcheckBox }

omit [Fact (NonSquare q r)] in
theorem replace_toSpec (P : MergedProverC q r N ℓ₀ ℓ n t) (S : P.Rounds) :
    (P.replace S).toSpec = P.toSpec := by
  simp only [replace, toSpec, SumcheckProverC.Replacement.toSpec]

variable (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
  (x : Fin (cs.w + cs.w) → Fin q)
  (inst : PointAccInst (RqC q N) (Fq2 q r) κ ℓ₁ ((s + 1) * 2) t)
  (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)

theorem stored (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (β : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r) :
    (mergedTExpr b cs γ).Stored ((mergedHonestC b idx cs inst w0 w1).sc α β γ) := by
  simp only [mergedHonestC]
  exact ⟨_, rfl⟩

def ofLine (L : ∀ γ : Fq2 q r, TExpr.Line (mergedTExpr b cs γ)) :
    (mergedHonestC b idx cs inst w0 w1).Rounds :=
  fun α β γ => (stored b idx cs inst w0 w1 α β γ).replace (L γ)

theorem honest_toSpec (S : (mergedHonestC b idx cs inst w0 w1).Rounds)
    (hx : cs.pubOf (decodeC w1) = x) :
    ((mergedHonestC b idx cs inst w0 w1).replace S).toSpec =
      mergedHonest (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis (binEquiv ℓ₁) b
        cs.toSpec cs.pubSet (cs.pubVals x) (toRqAcc inst) (fun i => RqC.toRq (w0 i))
        fun i => RqC.toRq (w1 i) := by
  rw [replace_toSpec, toSpec_mergedHonestC b idx cs x inst w0 w1 hx]

variable (P : MergedProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * 2) t)
  (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (β : Fin ℓ₀ → Fq2 q r) (γ : Fq2 q r)
  (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)

/-- Serialize at the two message widths expected by `mergedHolds`. -/
def messages (deg : ℕ) (SC : SumcheckBox (Fq2 q r) (ℓ₀ + ℓ₁))
    (path : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (i : Fin (ℓ₀ + ℓ₁)) : List (Fq2 q r) :=
  let g := SC.run.msgs path i
  List.ofFn (compress (mergedDeg ℓ₀ ℓ₁ b deg i) g)

omit [Fact (NonSquare q r)] [NeZero N] in
theorem messages_eq (S : P.Rounds) (deg : ℕ) :
    messages b deg ((P.replace S).sc α β γ) ρ = messages b deg (P.sc α β γ) ρ := by
  funext i
  simp only [messages, replace, SumcheckProverC.Replacement.path]

def check : Bool :=
  mergedHolds idx b cs x inst α β γ ρ (messages b cs.degree (P.sc α β γ) ρ)
    (P.fresh α β γ ρ) (P.acc α β γ ρ)

theorem check_eq (S : P.Rounds) :
    check b idx cs x inst (P.replace S) α β γ ρ = check b idx cs x inst P α β γ ρ := by
  rw [check, messages_eq]
  rfl

theorem check_iff (S : P.Rounds) (hM : N ≤ M) (hb : 1 ≤ b) :
    check b idx cs x inst (P.replace S) α β γ ρ = true ↔
      mergedAccepts (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) idx Fq2.basis b cs.toSpec
        cs.pubSet (cs.pubVals x) (toRqAcc inst) α β γ ρ
        (fun i => (roundPolys (messages b cs.degree (P.sc α β γ) ρ) ρ
          (γ ^ 2 * vAccC idx inst.β β inst.e inst.Y) i).toPoly)
        (fun i => RqC.toRq (P.fresh α β γ ρ i)) (fun i => RqC.toRq (P.acc α β γ ρ i)) := by
  rw [check_eq, check]
  exact mergedHolds_iff hM hb idx cs x inst α β γ ρ (fun i => List.length_ofFn) _ _

end ProtogaLattice.Exec.MergedProverC
