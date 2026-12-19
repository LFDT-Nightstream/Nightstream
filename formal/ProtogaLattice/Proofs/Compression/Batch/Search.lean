import ProtogaLattice.Proofs.Compression.Batch.Tests

/-! # Three linear scans with shared wires for the selected samples -/

namespace ProtogaLattice.RoK.Batch.Gates.Build

open scoped Classical

variable {K Z : Type} {encode : K → Z} {Γ : Wires K} {m : ℕ}
  {U D : World K → Image17} {T : World K → Fin m → Trial}

theorem pick_cost (items : ∀ i, Build encode Γ (fun ω => T ω i) 0)
    (test : World K → Trial → Prop)
    (cost : ∀ i, Build encode Γ (fun ω => test ω (T ω i)) (2^41)) :
    Build encode Γ (fun ω => pick (T ω) (test ω)) (m*2^42) := by
  have start : Build encode Γ (fun ω => fallback (T ω)) 0 := by
    by_cases h : 0 < m
    · simp only [fallback,dite_eq_left h]
      exact items _
    · simp only [fallback,dite_eq_right h]
      exact .fixed _
  have h := scan_cost trial_width test T items cost (List.finRange m) start
  simp only [pick,List.ofFn_eq_map]
  rw [List.length_finRange] at h
  exact h.pad (Nat.mul_le_mul_left m (by decide))

theorem first_cost (hu : Build encode Γ U 0) (hd : Build encode Γ D 0)
    (items : ∀ i, Build encode Γ (fun ω => T ω i) 0) :
    Build encode Γ (fun ω => first norm64 ω.1 (U ω) (D ω) (T ω) Base (2^14)) (m*2^42) :=
  pick_cost items (fun ω => Opens norm64 ω.1 (U ω) (D ω) Base (2^14))
    fun i => (opens hu hd (items i)).pad (by decide)

theorem second_cost (hu : Build encode Γ U 0) (hd : Build encode Γ D 0)
    (items : ∀ i, Build encode Γ (fun ω => T ω i) 0)
    (hx : Build encode Γ (fun ω => first norm64 ω.1 (U ω) (D ω) (T ω) Base (2^14)) 0) :
    Build encode Γ (fun ω => second norm64 ω.1 (U ω) (D ω) (T ω) Base (2^14)) (m*2^42) := by
  unfold second
  apply pick_cost items
  intro i
  exact ((opens hu hd (items i)).both ((items i).fst.different hx.fst .index)).pad (by decide)

theorem third_cost (hu : Build encode Γ U 0) (hd : Build encode Γ D 0)
    (items : ∀ i, Build encode Γ (fun ω => T ω i) 0)
    (hx : Build encode Γ (fun ω => first norm64 ω.1 (U ω) (D ω) (T ω) Base (2^14)) 0)
    (hy : Build encode Γ (fun ω => second norm64 ω.1 (U ω) (D ω) (T ω) Base (2^14)) 0) :
    Build encode Γ (fun ω => third norm64 ω.1 (U ω) (D ω) (T ω) Base (2^14)) (m*2^42) := by
  unfold third
  apply pick_cost items
  intro i
  exact ((opens hu hd (items i)).both
    ((gap hx hy (items i)).different (.fixed 0) (vector_width _))).pad (by decide)

theorem kernel_cost (hu : Build encode Γ U 0) (hd : Build encode Γ D 0)
    (items : ∀ i, Build encode Γ (fun ω => T ω i) 0) :
    Build encode Γ (fun ω => kernel norm64 ω.1 (U ω) (D ω) (T ω) Base (2^14))
      ((m+1)*2^44) := by
  refine Build.pad (b := (m+1)*2^44) (a := m*2^42+(m*2^42+(m*2^42+2^30))) ?_ (by omega)
  refine (first_cost hu hd items).save fun Δ le x => ?_
  refine (second_cost (hu.keep le) (hd.keep le) (fun i => (items i).keep le) x).save
    fun Φ sub y => ?_
  refine (third_cost ((hu.keep le).keep sub) ((hd.keep le).keep sub)
    (fun i => ((items i).keep le).keep sub) (x.keep sub) y).save fun _ step z => ?_
  exact gap ((x.keep sub).keep step) (y.keep step) z

end ProtogaLattice.RoK.Batch.Gates.Build
