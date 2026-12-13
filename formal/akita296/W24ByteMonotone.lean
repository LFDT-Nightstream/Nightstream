import W24ByteGame

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

variable {K R D A : Type} [Fintype D] (fs : K → R)

theorem mean_mono {f g : A → ℝ} (le : ∀ a, f a ≤ g a)
    (p : Run K R ByteArray D A) (c : Cache D) :
    mean fs f p c ≤ mean fs g p c := by
  induction p generalizing c with
  | done a => exact le a
  | challenge k _ ih => exact ih (fs k) c
  | digest x _ ih =>
    rw [mean, mean]
    cases c x with
    | some d => exact ih d (store c x d)
    | none => exact Finset.expect_le_expect fun d _ => ih d (store c x d)

end NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

namespace ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

open NightstreamFPrime.Spec.Compression.Akita.Digest
attribute [local instance low] Classical.propDecidable

theorem probability_mono {M K R D A B Seed : Type} [Fintype Seed] [Fintype (K → R)] [Fintype D]
    (e : ByteOracle.Encoding M) {limit : ℕ} (a : Producer Seed K R ByteArray D A limit) (verify : A → Run K R M D B)
    (s : W24.SetupVector) {f g : B → Prop} (subset : ∀ b, f b → g b) :
    probability e a verify f s ≤ probability e a verify g s := by
  unfold probability
  refine Finset.expect_le_expect fun _ _ => Finset.expect_le_expect fun _ _ =>
    ByteOracle.mean_mono _ (fun b => ?_) _ _
  by_cases h : f b
  · simp [h, subset b h]
  · simp [h, apply_ite]

end ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.mean_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.probability_mono
