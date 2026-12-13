import ProtogaLattice.Proofs.Compression.Batch.StatementBytes
import ProtogaLattice.Proofs.Compression.Batch.EndToEnd

/-! # A work bound for the public header and original proof bits together -/

namespace ProtogaLattice.RoK.Batch

open Gates Profile Exec.IVC.Lane Finset
open scoped Classical BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096
attribute [local irreducible] Check verify decode Profile.Verify Profile.Invalid

variable {e k : ℕ} (P : Profile e k) {Tape : Type} [Fintype Tape] [Nonempty Tape]
  (A : Tape → Prover k) (header : Tape → SampleSpace (Row k) → List UInt8)
  (size : Tape → ℕ)

theorem affine_bytes (adm : ∀ r, Admitted (A r) (size r))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    let p := 𝔼 r, 𝔼 M, 𝔼 O, if ∃ s, P.Posted M O (header r (M,O)) (A r (M,O)) s ∧ P.Invalid s
      then (1:ℝ) else 0
    (p - (replayError + 1/2^12)) * (2^72+1) ≤ meanSize size ∧
    (meanSize size ≤ 2^61 → p < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ meanSize size) := by
  intro p
  let s (r : Tape) (ω : SampleSpace (Row k)) : Request k :=
    (readHeader (header r ω)).getD (P.statement (decode P.encoding (A r ω).1).statement)
  have included : p ≤ P.success P.encoding A s := by
    refine expect_le_expect fun r _ => expect_le_expect fun M _ => expect_le_expect fun O _ => ?_
    split_ifs with ok bad
    · exact le_rfl
    · obtain ⟨st,⟨read,accept⟩,no⟩ := ok
      have same : s r (M,O) = st := by simp only [s,read,Option.getD_some]
      exact False.elim (bad (same.symm ▸ And.intro accept no))
    · norm_num
    · exact le_rfl
  have rate := included.trans (P.average P.encoding A s size adm hard)
  have small (h : meanSize size ≤ 2^61) : p < 1/2^10 :=
    lt_of_le_of_lt rate (mean_numerical size h)
  refine ⟨?_,small,?_⟩
  · apply (le_div_iff₀ (by positivity)).mp
    apply sub_le_iff_le_add'.mpr
    simpa only [circuitBudget,Nat.cast_pow,Nat.cast_ofNat] using rate
  · intro hit
    by_contra! cheap
    exact not_lt_of_ge hit ((small (cheap.le.trans (by norm_num))).trans (by norm_num))

open Reference in
theorem reference_posted (z : Starts) (M : Key) (O : Oracle 32) :
    let file := prover z profile.encoding (M,O)
    let s := publicInputs z
    profile.Posted M O (bytes s) file s ∧ (bytes s).length = 2304 := by
  intro file s
  refine ⟨(profile.posted_iff M O file s).mpr ?_,header_size _⟩
  have ok := profile.accepts (runs z) fits (valid z) Reference.masks profile.encoding M O
  rw [inputs] at ok
  exact ok

end ProtogaLattice.RoK.Batch
