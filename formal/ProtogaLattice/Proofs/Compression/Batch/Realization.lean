import ProtogaLattice.Proofs.Compression.Batch.Complete
import ProtogaLattice.Proofs.Compression.Batch.Recover

/-! # Nonvacuity of the sampled experiment and its success branch -/

namespace ProtogaLattice.RoK.Batch

open Gates Finset
open scoped Classical BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096
attribute [local irreducible] Check solution readTables

def distinctTrials (j : Fin retries) : Coins := fun _ => Fin.ofNat 128 j.val

theorem enough_distinct {P : Coins → Prop} (every : ∀ x, P x) : Enough P distinctTrials := by
  refine ⟨0,?_⟩
  have eq : values P distinctTrials 0 = univ := by
    apply eq_univ_of_forall
    intro x
    let j : Fin retries := ⟨x.val,lt_of_lt_of_le x.isLt (by decide)⟩
    exact mem_image.mpr ⟨j,mem_filter.mpr ⟨mem_univ _,every _⟩,Fin.ext (Nat.mod_eq_of_lt x.isLt)⟩
  rw [eq,card_univ,Fintype.card_fin]
  decide

namespace Profile

noncomputable section

variable {e k : ℕ} (P : Profile e k) (runs : P.Programs)
  (spans : ∀ c, (P.app c).FitsSpans (P.spans c))
  (valid : ∀ c, (runs c).Valid (P.lane c)) (b : Blinders (Row k))
  (enc : Encoding P.Paths P.Index)

def honest := (P.assignment runs spans valid).prove b P.degree enc

theorem admitted :
    Admitted (P.honest runs spans valid b enc) (2^55) :=
  (P.assignment runs spans valid).admitted b P.degree enc (row_bound P.lanes.2)

theorem accepts (M : Key) (O : Oracle k) :
    P.Verify enc M O (P.request runs) (P.honest runs spans valid b enc (M,O)) :=
  by
    refine ⟨?_,(P.assignment runs spans valid).accepts b P.degree enc (M,O)⟩
    simp only [honest,Assignment.prove,decode_serialize]
    exact (P.endpoints runs).symm

theorem rejects_change (M : Key) (O : Oracle k) (s : Request k) (h : s ≠ P.request runs) :
    ¬P.Verify enc M O s (P.honest runs spans valid b enc (M,O)) :=
  fun accepted => h (accepted.1.trans (P.accepts runs spans valid b enc M O).1.symm)

theorem recovers (M : Key) (O : Oracle k) :
    let A := P.honest runs spans valid b enc
    recovered A M O distinctTrials = P.tables runs ∧ P.Extracts enc A M O distinctTrials := by
  intro A
  let a := P.assignment runs spans valid
  have eq : recovered A M O distinctTrials = P.tables runs :=
    a.recovered b P.degree enc (M,O) distinctTrials (enough_distinct (a.always_returns b P.degree enc (M,O)))
  refine ⟨eq,?_⟩
  unfold Extracts
  rw [eq]
  refine P.readback _ enc M O (A (M,O)) (P.accepts runs spans valid b enc M O).2 ?_ ?_
  · simp only [A,honest,Assignment.prove,decode_serialize]
    exact a.constraints
  · intro j
    simp only [A,honest,Assignment.prove,Assignment.message,serialize,assignment,witnessTag,read_write_tag]

theorem acceptance_one :
    (𝔼 M, 𝔼 O, if P.Verify enc M O (P.request runs) (P.honest runs spans valid b enc (M,O))
      then (1:ℝ) else 0) = 1 := by
  simp only [P.accepts runs spans valid b enc,ite_true,Fintype.expect_const]

theorem recovery_error :
    let A := P.honest runs spans valid b enc
    (𝔼 M, 𝔼 O, 𝔼 T : Fin retries → Coins,
      if recovered A M O T ≠ P.tables runs then (1:ℝ) else 0) ≤ replayError := by
  intro A
  refine le_trans ?_ (shortfall_bound enc P.pre P.equations A regular (Gates.Build.pad (P.admitted runs spans valid b enc) (by decide)))
  refine expect_le_expect fun M _ => expect_le_expect fun O _ => expect_le_expect fun T _ => ?_
  split_ifs with miss bad
  · exact le_rfl
  · have many := Classical.byContradiction fun h => bad ⟨(P.accepts runs spans valid b enc M O).2,h⟩
    exact False.elim (miss ((P.assignment runs spans valid).recovered b P.degree enc (M,O) T many))
  · norm_num
  · exact le_rfl

end
end Profile
end ProtogaLattice.RoK.Batch
