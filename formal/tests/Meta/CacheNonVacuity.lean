import tests.Meta.AxiomAudit
import ProtogaLattice.Claims.Security.Reductions.PermutationCache
import ProtogaLattice.Claims.Security.Reductions.PermutationExtractor
import ProtogaLattice.Claims.Security.Reductions.PermutationHistory
import ProtogaLattice.Claims.Security.Reductions.PermutationObserver
import ProtogaLattice.Claims.Security.Reductions.PermutationWitness

/-! # A three-element permutation with one private packet and an occupied output -/

namespace ProtogaLattice.Tests.CacheNonVacuity

open Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy

private def cacheProbe (first second : Fin 4) :=
  let codec := Equiv.refl (Fin 3)
  let fit : 3 ≤ 2^2 := by decide
  let word := (Exec.IVC.InteractiveGame.bitIndex 2).symm
  let plan : Plan (Fin 3) (Fin 3) := .ask 1 fun _ => .ask 1 fun y => .pure y
  Cache.execute codec fit 2 plan (Cache.load codec fit [(0,0)]).1 1
    ((word first,word second,()),())

theorem cacheReusesFreshAnswer :
    cacheProbe 0 1 = (some (1,[(1,1),(1,1)]),22) := by decide +kernel

theorem cacheRejectsUsedAndOutOfRange :
    cacheProbe 3 0 = (none,5) := by decide +kernel

private def streamProbe : Source (Word 1) (Packet 2 1) (Bool × Bool × Bool) :=
  .coin fun first =>
    if first 0 then
      .packet fun bits => .coin fun last => .finish (bits.1 0,bits.1 1,last 0)
    else .finish (false,false,false)

private def runProbe (n : ℕ) (t : Word n) :=
  (streamProbe.cap 1 2 n).consume (Equiv.refl _) (Source.packetBits 2 1) n t

theorem streamReadsConsecutiveBits :
    runProbe 4 ![true,true,false,true] = some (some (true,false,true)) := by decide +kernel

theorem streamRejectsAtLastCoin :
    runProbe 3 ![true,true,false] = some none := by decide +kernel

theorem streamStopsBeforePacket :
    runProbe 1 ![false] = some (some (false,false,false)) ∧
      runProbe 1 ![true] = some none ∧ runProbe 0 Fin.elim0 = some none := by decide +kernel

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame CheckpointPhysicalReport Delivery
open PhysicalBitProgram PhysicalOpeningParts FoldProjectionMachine

theorem reportRejectsUnknownTag (a : Application) (seed : List UInt8) :
    checkBytes a seed [] = false ∧ checkBytes a seed [2] = false := ⟨rfl,rfl⟩

theorem reportRejectsIdentical (a : Application) (seed : List UInt8) (x : Acc) :
    checkBytes a seed (CheckpointPhysicalReport.encode (.digest x x)) ≠ true := by
  rw [ne_eq,checkBytes_encode,digest_iff]
  exact fun h => h.1 rfl

theorem reportRejectsSubstitution (a : Application) (seed : List UInt8) (x y z : Acc) (changed : x ≠ z) :
    ¬DigestAt a seed x (some (CheckpointPhysicalReport.encode (.digest z y))) := by
  rintro ⟨_,eq,_⟩
  have read := congrArg CheckpointPhysicalReport.decode (Option.some.inj eq)
  rw [decode_encode,decode_encode] at read
  cases Option.some.inj read
  exact changed rfl

theorem readerRoutesKernel :
    let input := frame [false,true] (seedBits [1] ++ [true,false])
    kernelReader.eval input = [true,false] ∧ digestReader.eval input = [] := by
  simp only [kernelReader,digestReader,Expr.eval,breakBody,drop,Split.snd_frame]
  exact ⟨rfl,rfl⟩

private def opened (a : Application) (seed : List UInt8) (w : Delivery.Pair) : Entry :=
  ⟨a,seed,some (.inl (.inl w))⟩

theorem reportOmitsPair (a : Application) (seed : List UInt8) (w : Delivery.Pair) :
    packed (opened a seed w) = packed ⟨a,seed,none⟩ := rfl

theorem jointKeepsPair (a : Application) (seed : List UInt8) (w : Delivery.Pair) :
    (openingEncoding (n := 2^19)).decode (Split.snd (jointOutput (opened a seed w))) =
      some (.inl w) := by
  rw [Delivery.jointOutput,Split.snd_frame,pair_decodes]
  rfl

theorem jointRejectsChangedPair (a : Application) (seed : List UInt8) (u v : Delivery.Pair)
    (ne : u ≠ v) : jointOutput (opened a seed u) ≠ jointOutput (opened a seed v) := by
  intro eq
  have same := jointKeepsPair a seed u
  rw [eq,jointKeepsPair] at same
  exact ne (Sum.inl.inj (Option.some.inj same.symm))

theorem emptyPairLoses (e : CheckedEntry) : ¬pairWin e [] := by
  rintro ⟨_,_,_,bad,_⟩
  change none = some _ at bad
  contradiction

theorem jointLimit : jointWidth = 4294968339 := by decide +kernel

private def readOne := readPairs 2 (Equiv.refl (Fin 3)) 1

theorem readOrderedRanks :
    readOne (Cache.path (Equiv.refl (Fin 3)) (show 3 ≤ 2^2 by decide) 2 ++
      Cache.path (Equiv.refl (Fin 3)) (show 3 ≤ 2^2 by decide) 1) = some [(2,1)] := by decide +kernel

theorem rejectShortRank : readOne [false,false,true] = none := by decide +kernel

theorem rejectUnusedRank : readOne [false,false,true,true] = none := by decide +kernel

theorem rejectTrailingBit : readOne [false,false,false,false,true] = none := by decide +kernel

open CheckpointBlockChosen (World)
open scoped Classical

theorem oneRead (z : SeededRecursiveUpdate.Seed) (x : CheckpointPermutation.Block) (p q : World)
    (same : q x = p x) :
    let obs : Observer 0 0 1 := fun _ _ _ =>
      ⟨.query x fun _ => .pure (),.query fun _ => .pure () 0⟩
    observed obs (z,Fin.elim0,q,Fin.elim0) = observed obs (z,Fin.elim0,p,Fin.elim0) := by
  intro obs
  apply same_observation
  simp [obs,RoK.OracleComp.trace,RoK.Agrees,same]

private theorem short {X : Type} [Fintype X] (f : X → List Bool) (inj : Function.Injective f)
    (n : ℕ) (fits : ∀ x, (f x).length ≤ n) : Fintype.card X ≤ 2^(2*n+1) := by
  let bits (x : X) := frame (f x) (List.replicate (2*n-2*(f x).length) false)
  have len (x : X) : (bits x).length = 2*n+1 := by
    unfold bits
    rw [FramedMSIS.frame_length,List.length_replicate]
    have := fits x
    omega
  let z (x : X) : Fin (2*n+1) → Bool := (bits x).get ∘ Fin.cast (len x).symm
  have back (x : X) : List.ofFn (z x) = bits x := by
    apply List.ext_getElem
    · simp [len]
    · intro i hi hj
      rw [List.getElem_ofFn]
      rfl
  have distinct : Function.Injective z := by
    intro x y eq
    have h := congrArg Split.fst ((back x).symm.trans ((congrArg List.ofFn eq).trans (back y)))
    exact inj (by simpa only [bits,Split.fst_frame] using h)
  simpa only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin] using
    Fintype.card_le_of_injective z distinct

private theorem many {n m : ℕ} (h : 1 + (2*n+1+1) ≤ m) : 2^(2*n+1) < Nat.factorial m := by
  have p := @Nat.factorial_mul_pow_le_factorial 1 (2*n+1+1)
  simp only [Nat.factorial_one,one_mul] at p
  exact lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide : 1 < 2) (Nat.lt_succ_self _))
    (p.trans (Nat.factorial_le h))

theorem trial_width {b cap : ℕ} (input : Encoding (Trial b cap)) :
    ∃ t, 2^1020 < (input.encode t).length := by
  by_contra! fits
  let t (p : World) : Trial b cap := (fun _ => 0,fun _ => false,p,fun _ => false)
  have inj : Function.Injective (input.encode ∘ t) := by
    intro p q eq
    have h : t p = t q := Option.some.inj
      (((input.canonical _ (t p)).mpr rfl).symm.trans ((input.canonical _ (t q)).mpr eq.symm))
    exact congrArg (fun u : Trial b cap => u.2.2.1) h
  have small := short _ inj (2^1020) (fun p => fits (t p))
  unfold World at small
  rw [Fintype.card_perm,CheckpointLambdaUniform.block_card] at small
  exact (many (n := 2^1020) (m := Params.v1Modulus^16) (by decide +kernel)).not_ge small

open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open HistoryFoldCollision HistoryAdaptiveFork.ChosenFile CheckpointBlockWork

variable (a : Application) (seed : List UInt8) (B : Batch a seed)

theorem matchingIndex (i : Fin 64) (rows : Rows a seed) (r : Submission a seed)
    (found : rows i = some r) (eq : r.1.folds = i.val) :
    chooseRow a seed i rows = some r := by
  simp [chooseRow,found,eq]

theorem wrongIndex (i : Fin 64) (rows : Rows a seed) (r : Submission a seed)
    (found : rows i = some r) (ne : r.1.folds ≠ i.val) :
    chooseRow a seed i rows = none := by
  simp [chooseRow,found,ne]

theorem missingRow (p : World) (i : Fin 64) (empty : batchResult a seed B p i = none) :
    ¬ AllAccepted a seed B p := by
  intro h
  obtain ⟨r,eq⟩ := Option.isSome_iff_exists.mp (h i)
  have selected := projection_checked a seed B i p r eq
  simp [chooseRow,empty] at selected

attribute [local irreducible] anyMiss returnBound
set_option maxRecDepth 4096 in
theorem sharedVersusRepeated (bound : MixedBound B 978961) :
    anyMiss a seed (projection a seed B) 16 (2^142) (2^142) (2^20) 4 (2^184) < 1/2^100 ∧
    1/(2:ℝ)^100 < 64 * returnBound (978961 + 69615) (2^142) (2^142) 16 :=
  ⟨Claims.Security.permutation_history_long a seed B bound,
    Claims.Security.permutation_observer_guard_limit (m := 2^142) (n := 2^142) (slack := 16) 978961 (by decide +kernel)⟩

end ProtogaLattice.Tests.CacheNonVacuity

#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.cacheReusesFreshAnswer
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.cacheRejectsUsedAndOutOfRange
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.streamReadsConsecutiveBits
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.streamRejectsAtLastCoin
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.streamStopsBeforePacket
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.reportRejectsUnknownTag
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.reportRejectsIdentical
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.reportRejectsSubstitution
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.readerRoutesKernel
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.oneRead
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.short private_in tests.Meta.CacheNonVacuity
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.many private_in tests.Meta.CacheNonVacuity
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.trial_width
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.readOrderedRanks
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.rejectShortRank
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.rejectUnusedRank
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.rejectTrailingBit
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.reportOmitsPair
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.jointKeepsPair
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.jointRejectsChangedPair
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.emptyPairLoses
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.jointLimit
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.matchingIndex
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.wrongIndex
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.missingRow
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.sharedVersusRepeated
