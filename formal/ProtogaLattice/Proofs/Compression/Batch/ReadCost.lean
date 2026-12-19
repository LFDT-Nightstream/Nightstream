import ProtogaLattice.Proofs.Compression.Batch.Secant
import ProtogaLattice.Proofs.Compression.Batch.Search

/-! # Cost of choosing two short readings without running the verifier -/

namespace ProtogaLattice.RoK.Batch.Gates.Build

open scoped Classical

variable {K Z : Type} {encode : K → Z} {Γ : Wires K} {m : ℕ}
  {U D : World K → Image17} {T : World K → Fin m → Trial}
  {x y : World K → Secant}

theorem take_cost (hu : Build encode Γ U 0) (hd : Build encode Γ D 0)
    (items : ∀ i, Build encode Γ (fun ω => T ω i) 0) :
    Build encode Γ (fun ω => Secant.take ω.1 (U ω) (D ω) (T ω)) (m*2^43) := by
  refine Build.pad (a := m*2^42 + (0 + m*2^42)) ?_ (by omega)
  refine (first_cost hu hd items).save fun Δ le u => ?_
  exact u.pair (second_cost (hu.keep le) (hd.keep le) (fun i => (items i).keep le) u)

theorem dx_cost (h : Build encode Γ x 0) :
    Build encode Γ (fun ω => (x ω).dx) 5 :=
  .apply .fieldSub (h.snd.abscissa.pair h.fst.abscissa)

theorem dy_cost (h : Build encode Γ x 0) :
    Build encode Γ (fun ω => (x ω).dy) (2^26) := by
  have op := Build.apply .sub (h.snd.snd.pair h.fst.snd)
  exact op

theorem valid_cost (hd : Build encode Γ D 0) (h : Build encode Γ x 0) :
    Build encode Γ (fun ω => Secant.Valid ω.1 (D ω) (x ω)) (2^41) := by
  have distinct := h.snd.fst.different h.fst.fst .index
  have v := Build.apply (.norm (2^14)) h.fst.snd
  have w := Build.apply (.norm (2^14)) h.snd.snd
  have prod := Build.apply .product (Build.matrix.pair h.dy_cost)
  have rhs := Build.apply .scale (h.dx_cost.pair hd)
  exact (distinct.both (v.both (w.both (prod.same rhs (vector_width 17))))).pad (by decide)

theorem choose_cost {S : World K → Fin 9 → Secant} (hd : Build encode Γ D 0)
    (hs : Build encode Γ S 0) :
    Build encode Γ (fun ω => Secant.choose ω.1 (D ω) (S ω)) (2^46) := by
  have h := scan_cost (.pair trial_width trial_width)
    (fun ω => Secant.Valid ω.1 (D ω)) S hs.get (fun i => valid_cost hd (hs.get i))
    (List.finRange 9) (.fixed 0)
  rw [List.length_finRange] at h
  exact h.pad (by decide)

theorem value_cost (h : Build encode Γ x 0) :
    Build encode Γ (fun ω => (x ω).value) (2^29) :=
  (Build.apply .scale ((Build.apply .fieldInv h.dx_cost).pair h.dy_cost)).pad (by decide)

theorem cross_cost (hx : Build encode Γ x 0) (hy : Build encode Γ y 0) :
    Build encode Γ (fun ω => Secant.cross (x ω) (y ω)) (2^30) := by
  have lhs := Build.apply .scale (hx.dx_cost.pair hy.dy_cost)
  have rhs := Build.apply .scale (hy.dx_cost.pair hx.dy_cost)
  exact (Build.apply .sub (lhs.pair rhs)).pad (by decide)

end ProtogaLattice.RoK.Batch.Gates.Build
