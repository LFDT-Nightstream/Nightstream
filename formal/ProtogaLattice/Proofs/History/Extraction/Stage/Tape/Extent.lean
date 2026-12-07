import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance
import Mathlib.Data.Fintype.Pigeonhole

/-!
# The tape codec has unbounded width across finite tape types
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageTapeExtent

open Protocols.IVC

theorem encode_injective {α : Type} (enc : Encoding α) : Function.Injective enc.encode := by
  intro x y same
  have left := (enc.canonical (enc.encode x) x).mpr rfl
  have right := (enc.canonical (enc.encode x) y).mpr same.symm
  exact Option.some.inj (left.symm.trans right)

/-- Every fixed bit cap fails on some nonempty finite tape type. This concerns constant
wire length across tape types. -/
theorem exceeds {T : Types} (wire : StageWire T) (n : ℕ) :
    ∃ t : Fin (Fintype.card (FiniteStageAdvance.Prefix n)+1),
      n < ((wire.tape (Fin (Fintype.card (FiniteStageAdvance.Prefix n)+1))).encode t).length := by
  classical
  let N := Fintype.card (FiniteStageAdvance.Prefix n)+1
  let enc := wire.tape (Fin N)
  by_contra h
  have bounded (t : Fin N) : (enc.encode t).length ≤ n :=
    Nat.le_of_not_gt (fun long => h ⟨t,long⟩)
  let pack (t : Fin N) : FiniteStageAdvance.Prefix n := ⟨enc.encode t,bounded t⟩
  have inj : Function.Injective pack := fun _ _ h => encode_injective enc (congrArg Subtype.val h)
  have cardinality := Fintype.card_le_of_injective pack inj
  rw [Fintype.card_fin] at cardinality
  dsimp only [N] at cardinality
  omega

theorem no_uniform_bound {T : Types} (wire : StageWire T) :
    ¬ ∃ n, ∀ (α : Type) [Fintype α] [Nonempty α], ∀ t : α, ((wire.tape α).encode t).length ≤ n := by
  rintro ⟨n,all⟩
  obtain ⟨t,long⟩ := exceeds wire n
  exact (not_lt_of_ge (all _ t)) long

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageTapeExtent
