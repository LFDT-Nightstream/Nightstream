import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Producer

/-! # Two possible values of the first reply bit in the canonical permutation encoding -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open scoped Classical BigOperators
local notation "fixed" => CheckpointDeployedWorld.world

attribute [local irreducible] word
set_option maxRecDepth 4096
def firstBit (x : Block) := (word x).headD false

theorem first_cons (x : Block) : word x = firstBit x :: (word x).tail := by
  have len := word_length x
  unfold firstBit
  cases h : word x with
  | nil => rw [h] at len; contradiction
  | cons => rfl

private def rest (x : Block) : Fin 1023 → Bool :=
  fun i => ((word x).tail)[i.val]'(by rw [List.length_tail,word_length]; omega)

private theorem rest_word (x : Block) : List.ofFn (rest x) = (word x).tail := by
  apply List.ext_getElem
  · rw [List.length_ofFn,List.length_tail,word_length]
  intro i hi hj
  rw [List.getElem_ofFn]
  rfl

attribute [local irreducible] firstBit rest
theorem different_bit (x : Block) : ∃ y, firstBit y ≠ firstBit x := by
  by_contra! same
  have inj : Function.Injective rest := by
    intro a b eq
    have tail := congrArg List.ofFn eq
    rw [rest_word,rest_word] at tail
    have e : word a = word b := (first_cons a).trans (by rw [tail,same a,←same b,←first_cons])
    exact Option.some.inj ((read_word a).symm.trans ((congrArg read e).trans (read_word b)))
  have card := Fintype.card_le_of_injective rest inj
  rw [← Fintype.card_congr CheckpointFullOutput.blockCodec,Fintype.card_fin,
    Fintype.card_fun,Fintype.card_fin,Fintype.card_bool] at card
  exact (by decide +kernel : 2^1023 < Params.v1Modulus^16).not_ge card

private theorem vary {α : Type} (f : α → Bool) (P : Equiv.Perm α) (ask : α)
    (ne : ∃ y, f y ≠ f (P ask)) : ∃ Q : Equiv.Perm α, f (Q ask) ≠ f (P ask) := by
  obtain ⟨y,diff⟩ := ne
  refine ⟨P.trans (Equiv.swap (P ask) y),?_⟩
  simpa only [Equiv.trans_apply,Equiv.swap_apply_left] using diff

theorem alternative (ask : Block) : ∃ P : World, firstBit (P ask) ≠ firstBit (fixed ask) :=
  vary firstBit fixed ask (different_bit _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
