import ProtogaLattice.Proofs.Compression.Batch.Projection
import ProtogaLattice.Proofs.Compression.Batch.Security

/-! # Recovering all application witnesses as a bounded array of field elements -/

namespace ProtogaLattice.RoK.Batch.Profile

open Math Exec Exec.IVC Exec.Circuit Exec.IVC.Lane Gates Finset
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
set_option maxRecDepth 4096
attribute [local irreducible] LaneIVC.pp LaneIVC.stateHash Duplex.hash

noncomputable section

variable {e k : ℕ} (P : Profile e k)

abbrev Coordinate := (c : Fin k) × Fin 64 × Fin (P.lane c).ww
abbrev Advice := P.Coordinate → Base

def project (W : Tables k) : P.Advice :=
  fun a => toZ (((P.rel a.1).read (packed (fun i => W (a.1,i)) a.2.1)).1.witness a.2.2)

def source (s : Request k) (V : P.Advice) (c : Fin k) :
    List (P.lane c).types.Witness :=
  Trace.advice (T := (P.lane c).types) (fun i j => ofZ (V ⟨c,i,j⟩)) (s c).steps

theorem source_eq (H : P.Paths) (W : Tables k) (c : Fin k) :
    P.source (P.statement H) (P.project W) c = P.recoverAdvice H W c := by
  simp only [source,project,ofZ_toZ]
  rfl

theorem width (c : Fin k) : (P.lane c).ww ≤ 2^26 := by
  have positive (xs : List Span) : xs.length ≤ spanLanes 41 xs := by
    induction xs with
    | nil => exact Nat.zero_le _
    | cons x xs ih =>
      rw [spanLanes_cons,List.length_cons]
      cases x <;> simp only [Span.width] <;> omega
  obtain ⟨_,_,size,fit⟩ := P.fits c
  have h := positive (P.spans c)
  unfold spanElements at fit
  change 4 + (P.app c).k ≤ 2^26
  omega

theorem coordinates : Fintype.card P.Coordinate ≤ 2^37 := by
  rw [Fintype.card_sigma]
  refine le_trans (sum_le_sum (g := fun _ => 64*2^26) ?_) ?_
  · intro c _
    rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_fin]
    exact Nat.mul_le_mul_left _ (P.width c)
  · simp only [sum_const,card_univ,Fintype.card_fin,smul_eq_mul]
    exact (Nat.mul_le_mul_right _ P.lanes.2).trans (by decide)

theorem word (W : Tables k) (c : Fin k) (i : Fin 64) (j : Fin (P.lane c).ww) :
    P.project W ⟨c,i,j⟩ = column (P.lane c).lay (W (c,i))
      (blockColumn 4 (laneZiColumn (P.base c)) (laneFprimeEnd (P.base c) P.h8 6 v1_hk)
        (1+4+j.val)) := rfl

theorem project_cost {K : Type} {Γ : Wires K} {W : World K → Tables k} (h : Build id Γ W 0) :
    Build id Γ (fun ω => P.project (W ω)) (2^64) := by
  refine Build.pad (a := Fintype.card P.Coordinate * 2^27) ?_
    ((Nat.mul_le_mul_right _ P.coordinates).trans (by decide))
  apply Build.tab
  rintro ⟨c,i,j⟩
  simp only [P.word]
  exact (h.get (c,i)).column_cost _ _

end

end ProtogaLattice.RoK.Batch.Profile
