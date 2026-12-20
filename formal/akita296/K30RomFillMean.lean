import K30RomFill
import K30RomMass

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 1024

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita
open Fresh24.Factored.Small.Ideal
open Live
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

abbrev Pads (b : Setup) := ∀ i, Serialized.Oracle b i

theorem fill_mean (b : Setup) {Ω X : Type} [Fintype Ω] [Nonempty Ω]
    (a : Seed) (s : Supply)
    (p : Ω → Compact.Experiment (b.programs.deploy a) (Serialized.Body b) Compact.TypedReply X)
    (project : Ω → X × List ((Compact.Point (b.programs.deploy a) (Serialized.Body b) ×
      Compact.TypedReply) ⊕ (Compact.Input × Compact.DigestValue)) → Serialized.Submission)
    (score : Ω → Compact.Hash → Serialized.Oracle b a → Prop) :
    (𝔼 r : Serialized.Bank b (Ω × Pads b), 𝔼 t : Coins (b.programs.deploy a) (Serialized.Body b),
      let z := r a
      let y := z.1.1
      let fs := Serialized.simulate b a s ((p y).logged.map (project y)) z.2.1 t.1 z.2.2
      if score y z.2.1 (fill ((p y).answered fs z.2.1) (z.1.2 a)) then (1 : ℝ) else 0) =
    𝔼 y : Ω, 𝔼 hash : Compact.Hash, 𝔼 fs : Serialized.Oracle b a,
      if score y hash fs then (1 : ℝ) else 0 := by
  refine (bank_mean b (Tape := Ω × Pads b) a (fun z table =>
    let y := z.1.1
    let fs := Serialized.simulate b a s ((p y).logged.map (project y)) z.2.1 table z.2.2
    if score y z.2.1 (fill ((p y).answered fs z.2.1) (z.1.2 a)) then 1 else 0)).trans ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun y _ => ?_
  rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun hash _ => ?_
  rw [Families.resample a]
  simp only [Function.update_self, Finset.expect_const Finset.univ_nonempty]
  refine Eq.trans ?_ (fill_law (p y) hash (fun fs => if score y hash fs then 1 else 0))
  conv_rhs => rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun g _ => ?_
  have law := prefix_law (Serialized.config b a s) (p y).logged (project y) hash
    (fun out => score y hash (fill out.2 g))
  simp only [Digest.Run.eval_logged] at law
  exact law

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pads
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.fill_mean
