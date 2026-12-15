import K30RomReports

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 320000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance] Fresh.pointSpace tableSpace

noncomputable section

variable (b : Setup) {Root Proof Link Tape : Type} (reg : Registry b Root Proof Link)
  (p : Producer b Root Proof Link Tape)
local notation "tape" => TapeWith Root Proof Link Tape
local notation "prover" => Serialized.family b (projected b reg p)

variable {Coin : Type} (P : Serialized.Pool b (TapeWith Root Proof Link Tape) Coin)
  (plan : Fold.Plan P.typed)

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype Tape] [Nonempty Tape]
  [Fintype Coin] [Nonempty Coin]

variable (c : Fin 4)
local notation "μ" => mean b.programs

def loss : ℝ := 𝔼 d, μ (missed b reg p P plan d c)

def lossAt (k : Fin 2) : ℝ := 𝔼 d, μ (missingAt b reg p P plan d c k)

structure Caps : Prop where
  latest : (𝔼 d, μ (latestConflict b reg p P plan d c)) ≤ 1 / 2 ^ 23
  first : (𝔼 d, μ (firstConflict b reg p P plan d c)) ≤ 1 / 2 ^ 23
  unique : μ (duplicate b reg p c) ≤ 1 / 2 ^ 23
  interpolation : μ (alteration b reg p c) ≤ 1 / 2 ^ 23
  linear : μ (mismatch b reg p c) ≤ 1 / 2 ^ 23

omit [Nonempty Tape] in
theorem decomposition :
    loss b reg p P plan c ≤
      (𝔼 d, μ (latestConflict b reg p P plan d c)) +
      ((𝔼 d, μ (firstConflict b reg p P plan d c)) +
      (μ (sparse b reg p c) + (μ (duplicate b reg p c) +
      (μ (alteration b reg p c) + μ (mismatch b reg p c))))) := by
  let fixed := μ (sparse b reg p c) + (μ (duplicate b reg p c) +
    (μ (alteration b reg p c) + μ (mismatch b reg p c)))
  have h (d : Fold.Draw Coin) :
      μ (missed b reg p P plan d c) ≤ μ (latestConflict b reg p P plan d c) +
        (μ (firstConflict b reg p P plan d c) + fixed) := by
    refine (mean_mono b.programs (reduce b reg p P plan d c)).trans ?_
    unfold fixed
    iterate 4
      refine (mean_union b.programs _ _).trans (add_le_add le_rfl ?_)
    exact mean_union b.programs _ _
  have agg := Finset.expect_le_expect (s := Finset.univ) (fun d _ => h d)
  simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty] at agg
  exact agg

theorem opening {q : ℕ} (lim : Budget b p q) (cap : Caps b reg p P plan c) :
    loss b reg p P plan c ≤ 41 / 2 ^ 26 := by
  refine (decomposition b reg p P plan c).trans ?_
  refine (add_le_add cap.latest (add_le_add cap.first
    (add_le_add (sparse_le b reg p c lim) (add_le_add cap.unique
    (add_le_add cap.interpolation cap.linear))))).trans ?_
  norm_num

omit [Nonempty Tape] [Nonempty Coin] in
theorem position (k : Fin 2) : lossAt b reg p P plan c k ≤ loss b reg p P plan c :=
  Finset.expect_le_expect fun _ _ =>
    mean_mono b.programs fun _ _ _ _ miss => ⟨k, miss⟩

def anyMiss (d : Fold.Draw Coin) : Serialized.Trial b tape := fun a s r t =>
  ∃ j, missed b reg p P plan d j a s r t

def joint : ℝ := 𝔼 d, μ (anyMiss b reg p P plan d)

theorem all_positions {q : ℕ} (lim : Budget b p q) (cap : ∀ j, Caps b reg p P plan j) :
    joint b reg p P plan ≤ 41 / 2 ^ 24 := by
  unfold joint anyMiss
  refine (Finset.expect_le_expect fun d _ =>
    mean_any b.programs (missed b reg p P plan d)).trans ?_
  rw [Finset.expect_sum_comm]
  refine (Finset.sum_le_sum (fun j _ => opening b reg p P plan j lim (cap j))).trans ?_
  norm_num

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.loss
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.lossAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Caps
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.decomposition
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.opening
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.position
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.anyMiss
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.joint
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.all_positions
