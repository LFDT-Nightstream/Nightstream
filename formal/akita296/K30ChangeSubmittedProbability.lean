import K30ChangeSubmittedTrial

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Fresh24.Factored.Small.Ideal
open Wire
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) {Tape : Type} [Fintype Tape] [Nonempty Tape]
  (p : Adversary b Tape) (test : Test)

def probability : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 hash : Compact.Hash, 𝔼 fs : Oracle b a,
    if observed b test a s ((run b a s (p a s z)).eval fs hash) then (1 : ℝ) else 0

def unclean : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 hash : Compact.Hash, 𝔼 fs : Oracle b a,
    let q := run b a s (p a s z)
    if ¬ Compact.Clean q fs hash ∧ observed b test a s (q.eval fs hash) then (1 : ℝ) else 0

def simulatedMass : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 hash : Compact.Hash, 𝔼 table : Table b a,
    𝔼 aux : Oracle b a, if aligned b p test a s (z, hash, aux) table then (1 : ℝ) else 0

private theorem marginal {I : Type} [Fintype I] [DecidableEq I] {A : I → Type}
    [∀ i, Fintype (A i)] [∀ i, Nonempty (A i)] (i : I) (f : A i → ℝ) :
    (𝔼 t : ∀ j, A j, f (t i)) = 𝔼 x, f x := by
  rw [K30.Families.resample i]
  simp only [Function.update_self, Finset.expect_const Finset.univ_nonempty]

private theorem table_mean {A B : Type} [Fintype A] [Fintype B] [Nonempty B]
    (f : A → ℝ) : (𝔼 t : A × B, f t.1) = 𝔼 x, f x := by
  rw [← Finset.univ_product_univ, Finset.expect_product]
  simp only [Finset.expect_const Finset.univ_nonempty]

theorem simulated_mean :
    mean b.programs (matchedTrial b p test) = simulatedMass b p test := by
  unfold mean chance Bundle.Application.probability matchedTrial simulatedMass
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ => ?_
  let f := fun (z : Randomness b Tape a) (table : Table b a) =>
    if aligned b p test a s z table then (1 : ℝ) else 0
  have h (z : Randomness b Tape a) :
      (𝔼 t : Coins (b.programs.deploy a) (Body b), f z t.1) = 𝔼 table, f z table :=
    table_mean (B := _) (f z)
  refine (marginal (A := Randomness b Tape) a
    (fun z => 𝔼 t : Coins (b.programs.deploy a) (Body b), f z t.1)).trans ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun hash _ => ?_
  conv_rhs => rw [Finset.expect_comm]
  exact Finset.expect_congr rfl (fun aux _ => h (z, hash, aux))

theorem clean_split :
    probability b p test = unclean b p test + mean b.programs (matchedTrial b p test) := by
  rw [simulated_mean]
  unfold probability unclean simulatedMass
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ =>
    Finset.expect_congr rfl fun z _ => Finset.expect_congr rfl fun hash _ => ?_
  have law := Compact.clean_law (fun point => Compact.projection point.base)
    Compact.fibres (run b a s (p a s z)) hash (fun _ => observed b test a s)
  refine Eq.trans ?_ (congrArg (HAdd.hAdd _) (law.trans ?_))
  case refine_2 =>
    refine Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ => ?_
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun fs _ => ?_
  by_cases clean : Compact.Clean (run b a s (p a s z)) fs hash <;> simp [clean]

omit [Nonempty Tape] in
theorem unclean_nonneg : 0 ≤ unclean b p test := by
  unfold unclean
  repeat' refine Finset.expect_nonneg fun _ _ => ?_
  dsimp only
  split <;> norm_num

theorem unclean_le (lim : Budget b p) : unclean b p test ≤ 1 / 2^200 := by
  unfold unclean
  refine Finset.expect_le Finset.univ_nonempty fun a _ =>
    Finset.expect_le Finset.univ_nonempty fun s _ =>
    Finset.expect_le Finset.univ_nonempty fun z _ => ?_
  rw [Finset.expect_comm]
  refine Finset.expect_le Finset.univ_nonempty fun fs _ => ?_
  refine le_trans ?_ (Compact.bad_le (run b a s (p a s z))
    (Compact.check_bound (config b a s) (lim a s z)) fs)
  refine Finset.expect_le_expect fun hash _ => ?_
  dsimp only
  split
  · rename_i bad
    rw [ite_eq_left (by exact of_not_not (fun no => bad.1 (not_or.mp no)))]
  · split <;> norm_num

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.simulated_mean
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.clean_split
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.unclean_nonneg
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.unclean_le
