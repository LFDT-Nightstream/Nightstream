import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BlockCache

/-! # Canonical 1024-bit permutation requests and answers -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open CheckpointPermutation (Block)
open CheckpointFullOutput (blockCodec)
open InteractiveGame (bitIndex)
open InteractiveGame.Checkpoint.Ideal.Byte.Lazy (Cache)

def word (x : Block) : List Bool :=
  Cache.path blockCodec (w := 1024) (by decide +kernel) x

def read (bs : List Bool) : Option Block :=
  List.ofFnRec (C := fun _ => Option Block) (fun n bits =>
    if n = 1024 then
      let rank := bitIndex n bits
      if h : rank.val < Params.v1Modulus ^ 16 then some (blockCodec ⟨rank.val, h⟩) else none
    else none) bs

theorem word_length (x : Block) : (word x).length = 1024 := List.length_ofFn

theorem read_word (x : Block) : read (word x) = some x := by
  simp only [read, word, Cache.path, List.ofFnRec_ofFn, ite_true, Equiv.apply_symm_apply,
    Fin.val_castLE, Fin.isLt, dite_true]
  exact congrArg some (blockCodec.apply_symm_apply x)

theorem word_read {bs : List Bool} {x : Block} (h : read bs = some x) : word x = bs := by
  induction bs using List.ofFnRec with
  | h n bits =>
    rw [read, List.ofFnRec_ofFn] at h
    split at h
    · subst n
      dsimp only at h
      split at h
      · cases Option.some.inj h
        unfold word Cache.path
        refine congrArg (List.ofFn (n := 1024)) ?_
        apply (bitIndex 1024).injective
        rw [Equiv.apply_symm_apply, Equiv.symm_apply_apply]
        rw [Fin.ext_iff, Fin.val_castLE]
      · contradiction
    · contradiction

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
