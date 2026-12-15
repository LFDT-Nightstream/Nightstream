import K30RomLaw
import K30RomScript
import K30ChangeSubmittedProbability

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita
open Fresh24.Factored.Small.Ideal
open Live
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

abbrev Source (b : Setup) (T Tape : Type) (X : Seed → Type) :=
  ∀ a : Seed, Supply → Tape → Script (Compact.Point (b.programs.deploy a) (Serialized.Body b))
    Compact.TypedReply Compact.Input Compact.DigestValue T (Fin (2 ^ 20)) (X a)

theorem bank_mean (b : Setup) {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (a : Seed) (f : Serialized.Randomness b Tape a → Serialized.Table b a → ℝ) :
    (𝔼 r : Serialized.Bank b Tape, 𝔼 t : Coins (b.programs.deploy a) (Serialized.Body b),
      f (r a) t.1) =
    𝔼 z : Tape, 𝔼 hash : Compact.Hash, 𝔼 table : Serialized.Table b a,
      𝔼 aux : Serialized.Oracle b a, f (z, hash, aux) table := by
  rw [Families.resample a]
  simp only [Function.update_self, Finset.expect_const Finset.univ_nonempty]
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun hash _ => ?_
  conv_rhs => rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun aux _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  simp only [Finset.expect_const Finset.univ_nonempty]

theorem prefix_mean (b : Setup) {X : Seed → Type} {T Tape : Type}
    [Fintype Tape] [Nonempty Tape] [Fintype T] (p : Source b T Tape X)
    (project : ∀ a : Seed, (T → Fin (2^20)) → X a × List T → Serialized.Submission)
    (score : ∀ a : Seed, (T → Fin (2^20)) → X a × List T → Prop) :
    mean b.programs (Msg := Serialized.Body b) (Tape := Serialized.Bank b (Tape × (T → Fin (2^20))))
      (fun a s r t =>
        let z := r a
        let h := z.1.2
        let q := (p a s z.1.1).freeze h
        score a h (q.eval (Serialized.simulate b a s (q.map (project a h)) z.2.1 t.1 z.2.2) z.2.1)) =
    𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 hash : Compact.Hash, 𝔼 fs : Serialized.Oracle b a,
      𝔼 h : T → Fin (2^20),
        let q := (p a s z).externalRun fs hash
        if score a h (q.run h, q.queries h) then (1 : ℝ) else 0 := by
  unfold mean chance Bundle.Application.probability
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ => ?_
  refine (bank_mean b (Tape := Tape × (T → Fin (2^20))) a (fun z table =>
    let h := z.1.2
    let q := (p a s z.1.1).freeze h
    if score a h (q.eval (Serialized.simulate b a s (q.map (project a h)) z.2.1 table z.2.2) z.2.1)
    then 1 else 0)).trans ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => ?_
  rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun hash _ => ?_
  conv_rhs => rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun h _ => ?_
  refine (prefix_law (Serialized.config b a s) ((p a s z).freeze h)
    (project a h) hash (score a h)).trans ?_
  simp only [Script.eval_freeze]

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Source
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.bank_mean
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.prefix_mean
