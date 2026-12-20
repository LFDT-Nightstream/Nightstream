import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ForwardObserver

/-! # Decoding the 1,024-bit block ranks and the ordered public log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput (blockCodec)
open CheckpointPermutation (Block)
open SeededRecursiveUpdate (Seed seedWire)

def takeWord (n : ℕ) (xs : List Bool) : Option (Word n × List Bool) :=
  if h : n ≤ xs.length then some (fun i => xs[i.val]'(by omega),xs.drop n) else none

theorem word_prefix {n : ℕ} (t : Word n) (tail : List Bool) :
    takeWord n (List.ofFn t ++ tail) = some (t,tail) := by
  have h : n ≤ (List.ofFn t ++ tail).length := by simp
  rw [takeWord,dite_eq_left h,Option.some.injEq,Prod.mk.injEq]
  constructor
  · funext i
    rw [List.getElem_append_left (by simp),List.getElem_ofFn]
  · exact List.drop_left' (List.length_ofFn (f := t))

def takeRank {X : Type} {M : ℕ} (w : ℕ) (codec : Fin M ≃ X) (xs : List Bool) : Option (X × List Bool) := do
  let (bits,rest) ← takeWord w xs
  let j := bitIndex w bits
  if h : j.val < M then some (codec ⟨j.val,h⟩,rest) else none

theorem rank_prefix {X : Type} {M w : ℕ} (codec : Fin M ≃ X) (fit : M ≤ 2^w) (x : X) (tail : List Bool) :
    takeRank w codec (Cache.path codec fit x ++ tail) = some (x,tail) := by
  simp only [takeRank,Cache.path,word_prefix,Option.bind_eq_bind,Option.bind_some,Equiv.apply_symm_apply]
  rw [dite_eq_left (show (Fin.castLE fit (codec.symm x)).val < M from (codec.symm x).isLt)]
  exact congrArg (fun b => some (b,tail)) (codec.apply_symm_apply x)

variable {X : Type} {M w : ℕ} (codec : Fin M ≃ X) (fit : M ≤ 2^w)

def readPairs (w : ℕ) (codec : Fin M ≃ X) : ℕ → List Bool → Option (List (X × X))
  | 0,xs => if xs = [] then some [] else none
  | n+1,xs => do
    let (x,mid) ← takeRank w codec xs
    let (y,rest) ← takeRank w codec mid
    let tail ← readPairs w codec n rest
    return (x,y)::tail

theorem pairs_roundtrip (log : List (X × X)) :
    readPairs w codec log.length (log.flatMap fun e => Cache.path codec fit e.1 ++ Cache.path codec fit e.2) =
      some log := by
  induction log with
  | nil => rfl
  | cons e t ih =>
    rw [List.flatMap_cons,List.append_assoc,List.length_cons,readPairs]
    simp only [rank_prefix,Option.bind_eq_bind,Option.bind_some,ih]
    rfl

def readLog := readPairs 1024 blockCodec

theorem log_roundtrip (log : List (Block × Block)) : readLog log.length (logBits log) = some log :=
  pairs_roundtrip blockCodec block_fits log

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
