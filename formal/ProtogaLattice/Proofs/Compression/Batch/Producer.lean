import ProtogaLattice.Proofs.Compression.Batch.Honest
import ProtogaLattice.Proofs.Compression.Batch.Reduction
import ProtogaLattice.Proofs.Compression.Batch.Meter

/-! # A single-query producer within the same matrix-dependent budget -/

namespace ProtogaLattice.RoK.Batch.Assignment

open Gates Matrix
attribute [local irreducible] Matrix.mulVec
set_option maxRecDepth 4096

variable {X I J : Type} [Fintype J] {allowed : X → Prop}
  {P : X → (J → Column) → I → Base}
  (a : Assignment allowed P) (b : Blinders J) (deg : ∀ x, Along (P x))
  (enc : Encoding X I)

omit [Fintype J] in
theorem tab_no_calls {ι : Type} [Fintype ι] {α : Type}
    {f : SampleSpace J → ι → α} {n : ℕ}
    (h : ∀ i, Meter (Serialized J) ∅ (fun ω => f ω i) n 0) :
    Meter (Serialized J) ∅ f (Fintype.card ι*n) 0 := by
  simpa only [Nat.mul_zero] using Meter.tab h

theorem writes (small : Fintype.card J ≤ 2048) :
    Meter (Serialized J) ∅
      (fun ω => serialize enc (a.message b deg ω.1)) (2^54) 0 := by
  have products (W : J → Column) :
      Meter (Serialized J) ∅ (fun ω j => writeTag (ω.1 *ᵥ W j))
        (Fintype.card J * (2^39 + 2^17)) 0 := by
    apply tab_no_calls
    intro j
    have prod : Build (K := Serialized J) id ∅ (fun ω => ω.1 *ᵥ W j) (2^39) :=
      .apply .product (Build.matrix.pair0 (.fixed (W j)))
    exact Meter.no_calls (prod.save (fun _ _ v => v.write_tag)) (by decide)
  have mask : Meter (Serialized J) ∅
      (fun ω i j => writeTag (ω.1 *ᵥ b.mask i j))
        (Fintype.card (Fin 9)*(Fintype.card J * (2^39 + 2^17))) 0 :=
    tab_no_calls fun i => products (b.mask i)
  refine ((Meter.fixed (enc.write (a.x,fun i j => Classical.choose (a.has_checks b deg i j)))).pair
    (mask.pair (products a.W))).pad ?_ le_rfl
  rw [Fintype.card_fin]
  omega

theorem replies (small : Fintype.card J ≤ 2048)
    {Γ : Wires (Serialized J)} {x : SampleSpace J → Coins}
    (draw : Build id Γ x 0) :
    Build id Γ (fun ω => a.answer b (x ω)) (2^46) := by
  have atSlot (i : Fin 9) (j : J) :
      Build id Γ (fun ω => a.answer b (x ω) i j) (2^28) := by
    have h := Build.apply (.scalarOfIndex (by decide : 128 ≤ 2^64)) (draw.get i)
    have scaled := Build.apply .scale (h.pair (.fixed (a.W j)))
    exact (Build.apply .add ((Build.fixed (b.mask i j)).pair scaled)).pad (by decide)
  refine Build.pad (a := Fintype.card (Fin 9) * (Fintype.card J * 2^28))
    (Build.tab fun i => Build.tab (atSlot i)) ?_
  rw [Fintype.card_fin]
  omega

theorem metered (small : Fintype.card J ≤ 2048) :
    Meter (Serialized J) ∅ (a.prove b deg enc) (2^54 + (2^46 + 2^46)) 1 := by
  let addr := fun ω : SampleSpace J => serialize enc (a.message b deg ω.1)
  let draw := fun ω : SampleSpace J => ω.2 (addr ω)
  let Γ := retain ∅ addr
  have saved : Meter (Serialized J) Γ addr 0 0 := .wire (Set.mem_insert _ _)
  have pair : Build id (retain Γ draw) (a.prove b deg enc) (0+(2^46+2^46)) := by
    have original : Build id Γ addr 0 := Build.retained
    have coin : Build id (retain Γ draw) draw 0 := Build.retained
    exact (original.prior draw).pair ((a.replies b small coin).save fun _ _ y =>
      y.write_responses small)
  exact (a.writes b deg enc small).share
    (saved.query.share (Meter.no_calls pair (by decide)))

theorem admitted (small : Fintype.card J ≤ 2048) : Admitted (a.prove b deg enc) (2^55) :=
  (a.metered b deg enc small).compile.pad (by decide)

end ProtogaLattice.RoK.Batch.Assignment
