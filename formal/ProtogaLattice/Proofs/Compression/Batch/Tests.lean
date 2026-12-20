import ProtogaLattice.Proofs.Compression.Batch.Circuit
import ProtogaLattice.Proofs.Compression.Batch.Scan

/-! # Gate counts for the reduction's deterministic tests -/

namespace ProtogaLattice.RoK.Batch.Gates

open scoped Classical
open Math Relations Matrix

abbrev Trial := Sample Ring64 (2^19) 128

theorem trial_width : Width Trial (2^32) :=
  (Width.pair (.index (n := 128)) (vector_width (2^19))).pad (by decide)

variable {K Z : Type} {encode : K → Z} {Γ : Wires K}

namespace Build

theorem both {p q : World K → Prop} {a b : ℕ} (hp : Build encode Γ p a)
    (hq : Build encode Γ q b) :
    Build encode Γ (fun ω => p ω ∧ q ω) (a+b+1) :=
  .apply .conj (hp.pair hq)

theorem different {α : Type} {f g : World K → α} {a b c : ℕ} (h : Build encode Γ f a)
    (k : Build encode Γ g b) (width : Width α c) :
    Build encode Γ (fun ω => f ω ≠ g ω) (a+b+c+1) :=
  .apply .neg (h.same k width)

theorem abscissa {x : World K → Trial} (h : Build encode Γ x 0) :
    Build encode Γ (fun ω => point Base (x ω).1) 2 :=
  .apply (.scalarOfIndex (by decide : 128 ≤ 2^64)) h.fst

theorem opens {U D : World K → Image17} {x : World K → Trial}
    (hu : Build encode Γ U 0) (hd : Build encode Γ D 0) (h : Build encode Γ x 0) :
    Build encode Γ (fun ω => Opens norm64 ω.1 (U ω) (D ω) Base (2^14) (x ω)) (2^40) := by
  have left := Build.apply (.norm (2^14)) h.snd
  have prod := Build.apply .product (Build.matrix.pair h.snd)
  have rhs := Build.apply .add (hu.pair (Build.apply .scale (h.abscissa.pair hd)))
  exact (left.both (prod.same rhs (vector_width 17))).pad (by decide)

theorem gap {x y z : World K → Trial}
    (hx : Build encode Γ x 0) (hy : Build encode Γ y 0) (hz : Build encode Γ z 0) :
    Build encode Γ (fun ω => discrepancy Base (x ω) (y ω) (z ω)) (2^30) := by
  have a := Build.apply .fieldSub (hy.abscissa.pair hx.abscissa)
  have b := Build.apply .fieldSub (hz.abscissa.pair hx.abscissa)
  have left := Build.apply .scale (a.pair (Build.apply .sub (hz.snd.pair hx.snd)))
  have right := Build.apply .scale (b.pair (Build.apply .sub (hy.snd.pair hx.snd)))
  exact (Build.apply .sub (left.pair right)).pad (by decide)

theorem wins {x : World K → Column} (h : Build encode Γ x 0) :
    Build encode Γ (fun ω => Wins ω.1 (x ω)) (2^40) := by
  have nz := h.different (.fixed 0) (vector_width _)
  have zero := (Build.apply .product (Build.matrix.pair h)).same (.fixed 0) (vector_width 17)
  exact (nz.both (zero.both (.apply (.norm (2^24)) h))).pad (by decide)

theorem scan_cost {α ι : Type} {a b : ℕ} (width : Width α b)
    (test : World K → α → Prop) (xs : World K → ι → α)
    (items : ∀ i, Build encode Γ (fun ω => xs ω i) 0)
    (cost : ∀ i, Build encode Γ (fun ω => test ω (xs ω i)) a) (indices : List ι)
    {fallback : World K → α} (start : Build encode Γ fallback 0) :
    Build encode Γ (fun ω => scan (test ω) (fallback ω) (indices.map (xs ω)))
      (indices.length*(a+b)) := by
  induction indices with
  | nil =>
    rw [List.length_nil,Nat.zero_mul]
    exact start
  | cons i indices ih =>
    rw [List.length_cons,Nat.succ_mul]
    exact ((cost i).branch (items i) ih width).pad (by omega)

end Build

end ProtogaLattice.RoK.Batch.Gates
