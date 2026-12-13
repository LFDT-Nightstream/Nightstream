import tests.Meta.AxiomAudit
import ProtogaLattice.Claims.Security.Reductions.PermutationCache
import ProtogaLattice.Claims.Security.Reductions.PermutationExtractor
import ProtogaLattice.Claims.Security.Reductions.PermutationChain
import ProtogaLattice.Claims.Security.Reductions.PermutationPrivate
import ProtogaLattice.Claims.Security.Reductions.PermutationConstant
import ProtogaLattice.Claims.Security.Reductions.PermutationFalse
import ProtogaLattice.Claims.Security.Reductions.PermutationPrice
import ProtogaLattice.Claims.Security.Reductions.PermutationSeeded
import ProtogaLattice.Claims.Security.Reductions.PermutationProducer
import ProtogaLattice.Claims.Security.Reductions.PermutationResponsive
import ProtogaLattice.Claims.Security.Reductions.PermutationDeadline
import ProtogaLattice.Claims.Security.Reductions.PermutationRestoration
import ProtogaLattice.Claims.Security.Reductions.PermutationGamma
import ProtogaLattice.Claims.Security.Reductions.PermutationForks
import ProtogaLattice.Claims.Security.Reductions.PermutationRows
import ProtogaLattice.Claims.Security.Reductions.PermutationRowSampler
import ProtogaLattice.Claims.Security.Reductions.PermutationRowBits
import ProtogaLattice.Claims.Security.Reductions.PermutationHonest
import ProtogaLattice.Claims.Security.Reductions.PermutationBitTail
import ProtogaLattice.Claims.Security.Reductions.PermutationFresh
import ProtogaLattice.Claims.Security.Reductions.PermutationSites
import ProtogaLattice.Claims.Security.Reductions.PermutationClock
import ProtogaLattice.Claims.Security.Reductions.PermutationShift
import ProtogaLattice.Claims.Security.Reductions.PermutationRandom
import ProtogaLattice.Claims.Security.Reductions.PermutationConfirm
import ProtogaLattice.Claims.Security.Reductions.PermutationConfirmSeed
import ProtogaLattice.Claims.Security.Reductions.PermutationPrefix
import ProtogaLattice.Claims.Security.Reductions.PermutationAnswers
import ProtogaLattice.Claims.Security.Reductions.PermutationIndex
import ProtogaLattice.Claims.Security.Reductions.PermutationSamplerClock
import ProtogaLattice.Claims.Security.Reductions.PermutationReporter
import ProtogaLattice.Claims.Security.Reductions.PermutationAdvice
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Accepted
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalReference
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

open Recursive LaneCost CheckpointReachedPair
attribute [local instance] Circuit.fact_nonSquare_v1
open scoped BigOperators

theorem noExtraQuery : ¬ (0 + 63 * 15540 ≤ 978961) := by decide

theorem reverseIndex (i : Fin 64) : Recursive.index (63 - i.val) = i := by
  apply Fin.ext
  simp only [Recursive.index]
  omega

theorem unusedCoordinateMatters :
    ∃ (t : Tapes 1) (u : Word 1), (Function.update t 0 u) 0 ≠ t 0 := by
  refine ⟨fun _ _ => false,fun _ => true,?_⟩
  rw [Function.update_self]
  exact fun eq => Bool.false_ne_true (congrFun eq.symm 0)

variable (key : KeyInput) (z : Fin key.lane.zw → Fin Params.v1Modulus)
private def emptyFile : Recursive.Submit :=
  pure ⟨0,List.ofFn z,List.ofFn z,none⟩

theorem emptyAccepted (p : World) : Recursive.Accepted key (emptyFile key z) p := by
  apply (Kind14Verifier.acceptsV1 ..).mpr
  exact ⟨z,z,none,rfl,rfl,trivial,rfl,rfl⟩

theorem emptyBudget : MixedBound (emptyFile key z) 0 := by
  exact OracleComp.isQueryBound_pure ..

variable (c : Recursive.Limits) (t : Tapes c.cap) (p : World)
local notation "first" => Recursive.root key (emptyFile key z)

theorem doneUnchanged (r : CheckpointReachedPair.State key) (i : Fin 64)
    (e : Option (ReturnProof key.app (List.ofFn key.seed))) (h : r.2 = .done (.history [])) :
    (Recursive.update key i r e).2 = .done (.history []) := by
  have off : Recursive.active key i r ≠ true := by
    obtain ⟨claim,state⟩ := r
    change state = .done (.history []) at h
    rw [h]
    exact Bool.false_ne_true
  have eq : Recursive.update key i r e = r := by
    unfold Recursive.update
    exact ite_eq_right off
  exact (congrArg Prod.snd eq).trans h

theorem emptyStart : (stateAt key (first) p).2.2 = .done (.history []) := by
  rw [Recursive.root,CheckpointClearHistory.start_value,input_claim]
  let args : CheckpointClearFileProducer.Arguments := ⟨0,List.ofFn z,List.ofFn z,none⟩
  let decoded : Claim key.lane.types key.lane.types.RunningWitness := ⟨0,z,z,none⟩
  have read := (Kind14History.read_iff (CheckpointClearFileProducer.submission key.app args)
    key.seed decoded).mpr ⟨rfl,rfl,rfl,trivial⟩
  change Pending.start key.lane.scheme (fun _ _ w => w) (CheckpointClearFileProducer.claim key args) = _
  unfold CheckpointClearFileProducer.claim Kind14History.Submission.root
  rw [read]
  rfl

theorem emptyWalk (d : ℕ) : (stateAt key (walk key c (first) t d) p).2.2 = .done (.history []) := by
  induction d with
  | zero => exact emptyStart key z p
  | succ d ih =>
    rw [walk,step_value]
    exact doneUnchanged key _ _ _ ih

theorem emptyRecovered : Returns key c (emptyFile key z) t p := by
  exact ⟨[],z,emptyWalk key z c t p 64,rfl,rfl,trivial,rfl⟩

attribute [local irreducible] idealRate walk
set_option maxRecDepth 4096 in
theorem emptyLongProfile :
    idealRate (Lost key (longLimits 15539) (first)) < 1/2^100 :=
  Claims.Security.permutation_chain_long key (emptyFile key z) 0 15539 (emptyBudget key z) (by decide +kernel)


variable (profile : Private.Profile) (bits : Tapes profile.width)
local notation "emptyRoot" => Recursive.root key (emptyFile key z)

theorem privateEmptyWalk (d : ℕ) :
    (stateAt key (Private.drive key profile (emptyRoot) bits d) p).2.2 = .done (.history []) := by
  induction d with
  | zero => exact emptyStart key z p
  | succ d ih =>
    rw [Private.drive,Private.next_value]
    exact doneUnchanged key _ _ _ ih

theorem privateEmptyRecovered : Private.Returns key profile (emptyFile key z) bits p :=
  ⟨[],z,privateEmptyWalk key z p profile bits 64,rfl,rfl,trivial,rfl⟩

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus)
local notation "K" => Private.exampleKey salt
local notation "A" => Private.exampleFile salt x
local notation "pinned" => CheckpointDeployedWorld.world

attribute [local irreducible] Private.drive result
set_option maxRecDepth 4096

theorem oneAccepted : (𝔼 q : World, indicator (Recursive.Accepted K A q)) = 1 := by
  simp only [indicator,Private.example_accept,ite_true,Fintype.expect_const]

theorem oneLong :
    idealRate (Private.Lost K Private.long (Recursive.root K A)) < 1/2^100 :=
  Claims.Security.permutation_private_long K A
    (CheckpointVerifierBudget.monoBudget _ (Private.example_bound salt x) (by decide +kernel))

theorem onePending :
    (result (atFold K (Private.stages K profile (Recursive.root K A) bits 0) 0)
      (environment (K).app (List.ofFn (K).seed) pinned)).isSome = true :=
  Private.one_checked K A profile bits (Private.example_accept salt x pinned) rfl

attribute [local irreducible] pinnedRate Private.Failed Private.Reports Private.Lost Private.Disagree

theorem honestButMissed :
    (∃ out, Kind14Arguments.returnsHistory (Kind14Verifier.firstSubmission salt x) salt out) ∧
    pinnedRate (Private.Failed K Private.long A) = 1 ∧
    pinnedRate (Private.Reports K Private.long A) = 0 ∧
    pinnedRate (Private.Lost K Private.long (Recursive.root K A)) = 1 :=
  (Claims.Security.permutation_constant_example Private.long salt x).2.2

theorem largeDisagreement :
    1 - 1/2^100 < idealRate (Private.Disagree K Private.long (Recursive.root K A)) :=
  Claims.Security.permutation_constant_disagreement K A (Private.example_constant salt x)
    (Private.example_accept salt x pinned) (Private.example_positive salt x) (Private.example_budget salt x)

theorem noHalfTransfer :
    ¬ pinnedRate (Private.Lost K Private.long (Recursive.root K A)) ≤
      idealRate (Private.Lost K Private.long (Recursive.root K A)) + 1/2 := by
  intro bound
  have small := Claims.Security.permutation_constant_transfer K A (Private.example_constant salt x)
    (Private.example_accept salt x pinned) (Private.example_positive salt x)
    (Private.example_budget salt x) (1/2) bound
  norm_num at small

theorem referenceIsTrue :
    ¬ Private.FalseSubmission K (Recursive.input K A pinned) := by
  rintro ⟨_,absent⟩
  obtain ⟨_,ws,start,_,hz,len,valid,last⟩ := Private.honest_history salt x
  have run : Kind14Work.hasRun (Kind14Verifier.firstSubmission salt x) salt :=
    ⟨ws,start,hz,len,valid,last⟩
  exact absent run

theorem honestFalseLossZero :
    pinnedRate (Private.FalseLoss K profile A) = 0 := by
  have off (t : Tapes profile.width) : ¬ Private.FalseLoss K profile A t pinned :=
    fun h => referenceIsTrue salt x h.1
  simp only [pinnedRate,indicator,ite_eq_right (off _),Fintype.expect_const]

open Kind14Work
open Claims.Security

attribute [local irreducible] Private.Seeded.gap Private.Seeded.pinnedMiss Private.Seeded.idealMiss
  Private.Seeded.Miss Kind14Verifier.positiveBytes evidenceChance

theorem stationaryGapZero : Private.Seeded.gap stationaryRun = 0 := by
  have bounds := permutation_seeded_gap stationaryRun
  rw [stationary_false_rate, Rat.cast_zero, mul_zero] at bounds
  exact le_antisymm bounds.2 bounds.1

theorem honestLookupGap :
    ∃ (p : MachineProfile) (B : Run (fun _ => 0)),
      fitsPrice (tablePrice 8205993688) p ∧ TabulatedControl.Admits p (fun _ => 0) B ∧
      Private.Seeded.pinnedMiss B Private.long = 1 ∧
      Private.Seeded.idealMiss B < 1/2 ∧ Private.Seeded.gap B = 0 := by
  obtain ⟨p,B,fit,adm,_,miss,small,honest⟩ := permutation_seeded_example
  have bounds := permutation_seeded_gap B
  rw [honest, Rat.cast_zero, mul_zero] at bounds
  exact ⟨p,B,fit,adm,miss Private.long,lt_of_le_of_lt small (by norm_num : (1:ℝ)/2^100 < 1/2),le_antisymm bounds.2 bounds.1⟩

theorem gapPriceHalf : (221911 : ℕ∞) ≤ Private.Seeded.gapWork (1/2 : ℚ) :=
  permutation_price_half.trans (permutation_seeded_upper (1/2))

theorem presetBelowBudget (z : Kind14History.Seed) :
    price (ConstantOutput.tabulated 8205993688) < 2^35 ∧
    ∀ t : CheckpointChosenTape.Tape (fun _ => 0), ∀ u : Tapes Private.long.width,
      Private.Seeded.Miss z (CheckpointChosenTape.bytes (preset (Kind14Verifier.positiveBytes z)) t z)
        Private.long u pinned := by
  refine ⟨(permutation_price_preset_honest z).2.1.trans_lt (by decide),?_⟩
  intro t u
  rw [CheckpointChosenTape.bytes,preset]
  exact Private.Seeded.positive_miss z Private.long u

theorem priceBoundary :
    (221910 - 19 : ℚ)^2 < 12 * 8205993688 * (1/2) ∧
    12 * 8205993688 * (1/2 : ℚ) ≤ (221911 - 19)^2 := by
  norm_num

open Kind14History (Seed)
open Kind14Verifier (positiveSubmission positiveBytes emptyArguments verifyV1)
open CheckpointChosenTape (Tape)
open CheckpointPermutation (Block)
open Private.Responsive (Inert Fork blocked mean gap)
open Kind14Work.Producer (bitProfile original)

theorem honestResponsive (z : Seed) (ask : Block) :
    ∃ B : Run (fun _ => 0), TabulatedControl.Admits bitProfile (fun _ => 0) B ∧
      Kind14Work.Producer.cost bitProfile 1 < 2^100 ∧
      (1:ℝ)/2^256 ≤ 𝔼 w : Seed, if (∀ t : Tape (fun _ => 0),
        let D := original B 1 w t
        let s := positiveSubmission w
        D.trace pinned = [(ask,pinned ask)] ∧ Kind14Arguments.decode (D.run pinned) = some s ∧
        0 < s.steps.toNat ∧ verifyV1 (s.key w) s.steps s.start s.finish s.file = some () ∧
        hasRun s w ∧ Fork D (emptyArguments w (fun _ => 0))) then (1:ℝ) else 0 := by
  obtain ⟨B,_,adm,run⟩ := permutation_responsive_change z ask
  refine ⟨B,adm,permutation_responsive_cost,?_⟩
  rw [← CheckpointSeedBinding.seed_atom z]
  apply Finset.expect_le_expect
  intro w _
  by_cases eq : z = w
  · subst w
    rw [ite_eq_left rfl,ite_eq_left]
    intro t
    obtain ⟨tr,out,_,_,fork⟩ := run t
    obtain ⟨read,pos,ok,valid⟩ := permutation_seeded_accepted z
    exact ⟨tr,out.symm ▸ read,pos,ok,valid,fork⟩
  · rw [ite_eq_right eq]
    split <;> norm_num

theorem honestInert (z : Seed) (ask : Block) :
    ∃ B : Run (fun _ => 0), TabulatedControl.Admits bitProfile (fun _ => 0) B ∧
      ∀ t : Tape (fun _ => 0), let D := original B 1 z t;
        D.trace pinned = [(ask,pinned ask)] ∧ D.run pinned = positiveBytes z ∧ Inert D :=
  permutation_responsive_ignore z ask

theorem zeroQueryGap {bits : ℕ → ℕ} (B : Run bits) :
    (1 - 1/2^100) * (evidenceChance 32 B falseFile : ℝ) ≤ gap B 0 := by
  have bound := (permutation_responsive_loss B 0 (by decide)).2
  rw [permutation_responsive_zero,Kind14Work.Producer.no_queries] at bound
  rwa [sub_mul,one_mul]

open Kind14Work.Deadline (Device density win)

theorem deadlineTarget (hard : ∀ D : Device, D.bill < 2^102 → ∀ t, density D t win ≤ 1/4) :
    (2^100 : ℕ∞) ≤ Kind14Work.Producer.minimum (1/2) := by
  have h := permutation_deadline_transfer (2^100) (fun D cheap => hard D (cheap.trans_eq (by decide)))
  simpa only [Nat.cast_pow,Nat.cast_ofNat] using h

theorem clockControl (z : Seed) (ask : Block) :
    ∃ (D : Device) (t : Fin D.width → Bool) (P : World),
      D.bill < 2^100 ∧ D.fuel = 1538 ∧
      (D.tree t z).trace pinned = [(ask,pinned ask)] ∧
      (D.tree t z).run pinned ≠ (D.tree t z).run P ∧
      (let s := positiveSubmission z
       Kind14Arguments.decode ((D.tree t z).run pinned) = some s ∧
       verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ hasRun s z) ∧
      ({D with fuel := 0} : Device).tree t z = .pure [] := by
  obtain ⟨D,t,P,fit,_,_,fuel,tr,out,_,changed⟩ := permutation_deadline_example z ask
  refine ⟨D,t,P,fit,fuel,tr,?_,?_,permutation_deadline_zero D t z⟩
  · rw [out,changed]
    exact (Kind14Verifier.changed_ne z).symm
  · obtain ⟨read,_,ok,valid⟩ := permutation_seeded_accepted z
    exact ⟨out.symm ▸ read,ok,valid⟩

theorem restorationScale :
    CheckpointInitialAverage.capLoss (2^100) < 1/2^152 ∧
      1/(Params.v1Modulus:ℝ)^2 < 1/2^127 := by
  refine ⟨permutation_restoration_cap_at_target,?_⟩
  rw [Params.v1Modulus_eq]
  norm_num

open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open Restoration (distinctReturn gammaLoss)
local notation "checkpointStage" => Private.stages K profile (Recursive.root K A) bits 0
local notation "rowProducer" => atFold K (checkpointStage) 0
local notation "app₀" => KeyInput.app K
local notation "seed₀" => List.ofFn (KeyInput.seed K)

theorem gammaGuarded :
    MixedBound (CheckpointPermutation.guard app₀ seed₀ (verified app₀ seed₀ rowProducer)) (2^20) :=
  Restoration.reference_guard salt x profile bits

theorem positiveAt {Ω : Type} [Fintype Ω] (f : Ω → Bool) (w : Ω) (ok : f w = true) :
    0 < 𝔼 v, indicator (f v) := by
  apply Finset.expect_pos'
  · intro v _
    unfold indicator
    split <;> norm_num
  · exact ⟨w,Finset.mem_univ _,by simp [indicator,ok]⟩

theorem gammaAccepted (space : Fintype World) :
    letI := space
    0 < 𝔼 w : World, indicator (result rowProducer (environment app₀ seed₀ w)).isSome :=
  @positiveAt World space (fun w => (result rowProducer (environment app₀ seed₀ w)).isSome) pinned (onePending profile bits salt x)

theorem gammaOneStep (n : ℕ) :
    (𝔼 w : World, 𝔼 t, indicator ((result rowProducer (environment app₀ seed₀ w)).isSome ∧
      ((Restoration.program app₀ seed₀ rowProducer n t).run w).1 = none)) ≤ gammaLoss (2^20) n :=
  permutation_gamma_joint_miss app₀ seed₀ rowProducer n (2^20)
    (gammaGuarded profile bits salt x) (by decide +kernel)

theorem gammaStopsOnRepeat (g y : E) :
    distinctReturn g ((Restoration.scan (fun _ => .pure true) 2 (g,y,())).run p) = (none,1) := by
  simp only [Restoration.scan,RoK.OracleComp.run_bind,RoK.OracleComp.run]
  simp [distinctReturn]

theorem gammaReturnsSecond (g y : E) (ne : g ≠ y) :
    distinctReturn g ((Restoration.scan (fun z => .pure (decide (z = y))) 2 (g,y,())).run p) = (some y,2) := by
  simp only [Restoration.scan,RoK.OracleComp.run_bind,RoK.OracleComp.run]
  simp [distinctReturn,ne]

theorem forksOneStep (m n : ℕ) :
    (𝔼 w : World, 𝔼 ys, 𝔼 b, indicator ((result rowProducer (environment app₀ seed₀ w)).isSome ∧
      (Restoration.forkProgram app₀ seed₀ rowProducer 16 m n ys b).run w = none)) ≤
        Restoration.pairLoss (2^20) m n 16 :=
  permutation_forks_joint_miss app₀ seed₀ rowProducer 16 m n (2^20)
    (gammaGuarded profile bits salt x) (by decide +kernel)

theorem forksFrozen (m n L : ℕ) (ys : Retry.Tape E n) (b : Bits 16 m) :
    (result rowProducer (environment app₀ seed₀ pinned)).isSome ∧
    (Restoration.capped app₀ seed₀ rowProducer 16 m n L ys b).run pinned = none :=
  ⟨(permutation_forks_reference salt x profile bits).1,
    permutation_forks_reference_empty 16 m n L salt x profile bits ys b pinned⟩

theorem forksNoRetries (P : CheckpointBlockChosen.Producer a seed) (m : ℕ) (ys : Retry.Tape E 0) (b : Bits 16 m) :
    (Restoration.forkProgram a seed P 16 m 0 ys b).run p = none := by
  have no : Restoration.landing a seed P 0 p ys = none := by
    rw [Restoration.landing_none,Restoration.attempt]
    cases Restoration.selected a seed P p with
    | none => rfl
    | some k =>
      simp only [Restoration.retryAt]
      split <;> rfl
  rw [Restoration.fork_run,Restoration.paired,no]
  rfl

theorem rowsOneStep :
    (𝔼 w : World, indicator (result rowProducer (environment app₀ seed₀ w)).isSome) -
      Rows.charge (2^20) 16 (2^142) (2^142) (2^147) ≤
      𝔼 j, Rows.success app₀ seed₀ rowProducer 16 (2^142) (2^142) j (2^147) :=
  permutation_rows_success app₀ seed₀ rowProducer 16 (2^142) (2^142) (2^147)
    (2^20) (gammaGuarded profile bits salt x) (by decide +kernel)

theorem rowsFrozen (m n L : ℕ) (j : Sample 16 m) :
    Rows.success app₀ seed₀ rowProducer 16 m n j L = 0 := by
  obtain ⟨r,fixed⟩ := Restoration.reference_fixed salt x profile bits
  unfold Rows.success atReturn
  cases hit : Rows.pick app₀ seed₀ rowProducer 16 m j with
  | none => rfl
  | some h =>
    simp only [Option.map_some,Option.getD_some]
    apply Finset.expect_eq_zero
    intro tape _
    have empty := permutation_rows_fixed app₀ seed₀ rowProducer 16 m n h j r fixed hit tape
    simp [Rows.within,empty,indicator]

theorem rowsStopAtFirst {Ω κ : Type} [Fintype Ω] (visits : Ω → Finset κ) (choose : Ω → Option κ)
    (k : κ) (x y z : pool visits k) (miss : choose x.val ≠ some k) (found : choose y.val = some k) :
    seek visits choose 3 k (x,y,z,()) = (some y,2) := by
  simp [seek,Retry.search,returns,reached,miss,found]

theorem rowsSkipUnselected {Ω κ : Type} [Fintype Ω] (visits : Ω → Finset κ) (choose : Ω → Option κ)
    (k : κ) (i : Ω) (x y z : pool visits k) (miss : choose x.val ≠ some k)
    (found : choose y.val = some k) (scan replay : Ω → ℕ) :
    rowCalls visits choose scan replay 3 k i (x,y,z,()) =
      scan i + (scan x.val + scan y.val) + replay i + replay y.val := by
  unfold rowCalls
  simp only [rowsStopAtFirst visits choose k x y z miss found,Option.map_some,Option.getD_some]
  simp [Exec.IVC.InteractiveGame.Checkpoint.FinalResponse.prefixCost]

theorem samplerOneStep :
    (𝔼 w : World, indicator (result rowProducer (environment app₀ seed₀ w)).isSome) -
      Rows.Sampler.total (2^20) 16 (2^142) (2^142) 3 (2^147) ≤
      𝔼 w : World, 𝔼 ys, indicator
        ((Rows.Sampler.fixedTape app₀ seed₀ rowProducer 16 (2^142) (2^142) (2^20) 3 (2^147) ys).run w).isSome :=
  permutation_sampler_success app₀ seed₀ rowProducer 16 (2^142) (2^142) (2^20) 3 (2^147)
    (gammaGuarded profile bits salt x) (by decide +kernel)

theorem samplerFrozen (m n L : ℕ) (j : Sample 16 m)
    (u : Retry.Tape (Rows.Sampler.Coins 16 m (2^20) 3) n) :
    (Rows.Sampler.program app₀ seed₀ rowProducer 16 m n (2^20) 3 L j.2 u).run j.1 = none := by
  obtain ⟨r,fixed⟩ := Restoration.reference_fixed salt x profile bits
  exact permutation_sampler_frozen app₀ seed₀ rowProducer 16 m n (2^20) 3 j r fixed L u

private def samplerProbe (value : Fin 4) (L : ℕ) :=
  let word := (Exec.IVC.InteractiveGame.bitIndex 2).symm value
  let query : RoK.OracleComp (Fin 3) (Fin 3) (Fin 3 × Fin 3) :=
    .query 1 fun y => .query 1 fun z => .pure (y,z)
  meterRows (Equiv.refl (Fin 3)) 1 query [(0,0)] 1 ((word,()),()) L

theorem samplerReusesAnswer : samplerProbe 2 2 = (some (2,2),2) := by decide +kernel
theorem samplerCacheCut : samplerProbe 2 1 = (none,1) := by decide +kernel
theorem samplerUsed : samplerProbe 0 2 = (none,1) := by decide +kernel
theorem samplerOversize : samplerProbe 3 2 = (none,1) := by decide +kernel
theorem samplerNoCall : samplerProbe 2 0 = (none,0) := by decide +kernel

private def samplerScan (L : ℕ) :=
  walkRows (fun b : Bool => if b then some (some true,3) else some (none,2))
    2 (false,true,()) L

theorem samplerExact : samplerScan 5 = some true := by decide +kernel
theorem samplerShort : samplerScan 4 = none := by decide +kernel

theorem samplerAbort :
    walkRows (fun b : Bool => if b then some (some true,1) else none)
      2 (false,true,()) 6 = none := by decide +kernel

theorem bitsOneStep :
    (𝔼 w : World, indicator (result rowProducer (environment app₀ seed₀ w)).isSome) -
      Rows.Sampler.total (2^20) 16 (2^142) (2^142) 3 (2^147) ≤
      𝔼 w : World, 𝔼 t, indicator
        (Rows.Sampler.compact app₀ seed₀ rowProducer 16 (2^142) (2^142) (2^20) 3 (2^147)
          w (Rows.Sampler.reserve 16 (2^142) 3 (2^147)) t).join.isSome :=
  permutation_bits_success app₀ seed₀ rowProducer 16 (2^142) (2^142) (2^20) 3 (2^147)
    (gammaGuarded profile bits salt x) (by decide +kernel)

theorem bitsFrozen (m n L : ℕ) (p : World) (t : Word (Rows.Sampler.reserve 16 m 3 L)) :
    Rows.Sampler.compact app₀ seed₀ rowProducer 16 m n (2^20) 3 L p
      (Rows.Sampler.reserve 16 m 3 L) t = some none := by
  obtain ⟨y,ok⟩ := permutation_bits_enough app₀ seed₀ rowProducer 16 m n (2^20) 3 L p t
  obtain ⟨b,z,eq⟩ := Rows.Sampler.compact_support app₀ seed₀ rowProducer 16 m n (2^20) 3 L p _ t y ok
  rw [ok,← eq,samplerFrozen profile bits salt x m n L (p,b) z]

private def bitAttempt (L B : ℕ) (t : Word B) :=
  let trial : Demand (Word 1) (Fin 3) (Option Bool) 1 :=
    .ask 1 fun y => .ask 1 fun z =>
      if y = z ∧ y = 2 then .read fun c => .pure (some (c 0)) else .pure none
  let src := Source.stream (Demand.privateRows (w := 2) (Equiv.refl (Fin 3)) 1 trial [(0,0)] 1 L)
  src.consume (Equiv.refl _) (Source.packetBits 2 1) B t

theorem bitsExact : bitAttempt 2 3 ![false,true,true] = some (some (some true,0)) := by decide +kernel
theorem bitsMissingCoin : bitAttempt 2 2 ![false,true] = none := by decide +kernel
theorem bitsMiss : bitAttempt 2 2 ![true,false] = some (some (none,0)) := by decide +kernel
theorem bitsBadPacket : bitAttempt 2 2 ![false,false] = some none := by decide +kernel
theorem bitsAtLimit : bitAttempt 1 2 ![false,true] = some none := by decide +kernel
theorem bitsNoRequest : bitAttempt 0 0 Fin.elim0 = some none := by decide +kernel

open HistoryHonest (initialState referenceProducer)
open Kind14Verifier (reference)
open Rows.Sampler (compact reserve)
attribute [local irreducible] compact reserve Finset.expect Restoration.program

theorem honestGuard :
    MixedBound (CheckpointPermutation.guard reference (List.ofFn salt)
      (verified reference (List.ofFn salt) (referenceProducer salt x))) 135252 ∧
      ∀ w : World, (result (referenceProducer salt x) (environment reference (List.ofFn salt) w)).isSome :=
  ⟨permutation_honest_calls reference (List.ofFn salt) (initialState salt x),
    permutation_honest_first salt x⟩

theorem positiveChoice {X Y Z : Type} [Fintype X] [Nonempty X] [Fintype Y] [Nonempty Y]
    [Fintype Z] [Nonempty Z] (f : X → Y → Z → Prop)
    (h : 1 - (1:ℝ)/2^100 < 𝔼 i, 𝔼 j, 𝔼 k, indicator (f i j k)) : ∃ i j k, f i j k := by
  by_contra! never
  simp only [indicator,never,ite_false,Fintype.expect_const] at h
  norm_num at h

theorem honestSimultaneous :
    ∃ w : World, ∃ b t,
      compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^142) (2^142)
        (2^20) 3 (2^147) w (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((initialState salt x).run.w,(initialState salt x).w)))) ∧
        (((Restoration.program reference (List.ofFn salt) (referenceProducer salt x) (2^142)) t).run w).1.isSome :=
  positiveChoice _ (permutation_honest_joint salt x)

theorem noPrivateAttempt (P : CheckpointBlockChosen.Producer a seed)
    (m N L : ℕ) (w : World) (b : Word (reserve 16 m 3 L)) :
    compact a seed P 16 m 0 N 3 L w (reserve 16 m 3 L) b = some none := by
  obtain ⟨y,ok⟩ := permutation_bits_enough a seed P 16 m 0 N 3 L w b
  rw [ok]
  cases y with
  | none => rfl
  | some e =>
    obtain ⟨v,z,out⟩ := Rows.Sampler.compact_support a seed P 16 m 0 N 3 L w _ b _ ok
    obtain ⟨k,hit,t,h⟩ := Rows.Sampler.lift_report a seed P 16 m 0 N 3 (w,v) L z e out
    unfold Rows.within at h
    split at h
    · rw [Rows.run_eq a seed P 16 m 0 k (w,v) t hit] at h
      obtain ⟨_,falseHit,_⟩ := Option.bind_eq_some_iff.mp h
      simp only [seek,Retry.search] at falseHit
      cases falseHit
    · cases h

theorem honestNoPrivateAttempt (w : World) (b : Word (reserve 16 (2^142) 3 (2^147))) :
    compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^142) 0 (2^20) 3 (2^147)
      w (reserve 16 (2^142) 3 (2^147)) b = some none :=
  noPrivateAttempt reference (List.ofFn salt) (referenceProducer salt x) (2^142) (2^20) (2^147) w b

open HistoryHonest (producer stateAfter)

theorem honestLast :
    (stateAfter salt x 63).run.index = 63 ∧
    (1 - (1:ℝ)/2^100 < 𝔼 w : World, 𝔼 b,
      indicator (compact reference (List.ofFn salt) (producer reference (List.ofFn salt) (stateAfter salt x 63))
        16 (2^142) (2^142) (2^20) 3 (2^147) w (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w)))))) :=
  ⟨(HistoryHonest.after_honest salt x 63 (by decide)).index, permutation_honest_depth salt x 63 (by decide)⟩

private def variableLength : Source Bool Bool Bool :=
  .coin fun choice => if choice then .packet fun bit => .finish bit else .finish false

theorem tailTwoBits :
    variableLength.mean 1 1 = 3/2 ∧
    variableLength.law 1 1 (fun _ i => indicator (1 < i)) = 1/2 ∧
    variableLength.law 1 1 (fun _ i => indicator (2 < i)) = 0 := by
  have avg (f : Bool → ℝ) : (𝔼 c, f c) = (f true + f false) / 2 := by
    rw [Fintype.expect_eq_sum_div_card,Fintype.sum_bool]
    norm_num
  simp only [variableLength,Source.mean,Source.law,avg]
  norm_num [Source.law,avg,indicator]

theorem tailSaturates :
    1 < Rows.Sampler.bitLoss 135252 (2^142) 16 1 (2^45) :=
  permutation_tail_obstruction (2^142) 16 1 (2^45) le_rfl le_rfl

theorem tailOneStep :
    (𝔼 w : World, 𝔼 t, indicator
      (compact app₀ seed₀ rowProducer 16 (2^142) (2^142) (2^20) 3 (2^147) w (2^60) t = none)) < 1/100 :=
  lt_of_le_of_lt (permutation_tail_exhaustion app₀ seed₀ rowProducer 16 (2^142) (2^142) (2^20) 3 (2^147)
    (2^60) (gammaGuarded profile bits salt x) (by decide +kernel)) permutation_tail_profile.2.1

theorem tailLast :
    ∃ w : World, ∃ b t,
      compact reference (List.ofFn salt) (producer reference (List.ofFn salt) (stateAfter salt x 63))
        16 (2^142) (2^142) 135252 3 (2^147) w (2^148) b =
          some (some (.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
          (producer reference (List.ofFn salt) (stateAfter salt x 63)) (2^142) t).run w).1.isSome :=
  positiveChoice _ (permutation_tail_selected_short salt x 63 (by decide))

theorem tailReserveSavings :
    1024 * 2^148 < reserve 16 (2^142) 3 (2^147) ∧
    16 * 2^51 < reserve 16 (2^25) 3 (2^44) := by decide +kernel

theorem freshRepeated :
    Source.fresh ({0} : Finset (Fin 3)) [0,1,0,1] = 1 ∧
    Source.fresh ({0,1} : Finset (Fin 3)) [0,1,0,1] = 0 ∧
    Source.fresh (∅ : Finset (Fin 3)) [0,1,0,1] = 2 := by decide

theorem freshTwoChoices (i : Bool) :
    supported (fun _ : Bool => Finset.univ) (fun j => some j) i = Finset.univ ∧
    supported (fun _ : Bool => Finset.univ) (fun _ => some true) i = {true} ∧
    supported (fun _ : Bool => (Finset.univ : Finset Bool)) (fun _ => none) i = ∅ := by
  refine ⟨?_,?_,?_⟩ <;> ext k <;> simp [supported_mem,eq_comm]

set_option exponentiation.threshold 1024 in
theorem freshOldCharge :
    1/2^100 < Rows.Sampler.bitLoss 135252 (2^142) 16 3 (2^147) ∧
    1/10 < Rows.Sampler.bitLoss 135252 (2^36) 16 3 (2^50) := by
  norm_num [Rows.Sampler.bitLoss,Rows.Sampler.bitMean,Rows.Sampler.widthMean,Rows.Sampler.pricedMean,replayCalls,
    replayDraws,inflation,CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

theorem freshLast :
    ∃ w : World, ∃ b t,
      compact reference (List.ofFn salt) (producer reference (List.ofFn salt) (stateAfter salt x 63))
        16 (2^142) (2^142) 135252 3 (2^147) w (2^147) b =
          some (some (.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
          (producer reference (List.ofFn salt) (stateAfter salt x 63)) (2^142) t).run w).1.isSome :=
  positiveChoice _ (permutation_fresh_selected_short salt x 63 (by decide))

theorem sitesNotPointwise :
    (Retry.search id 2 (false,true,())).2 = 2 ∧
    (Retry.search id 2 (true,false,())).2 = 1 ∧
    Retry.calls (1/2) 2 = 3/2 := by
  refine ⟨rfl,rfl,?_⟩
  norm_num [Retry.calls]

set_option exponentiation.threshold 1024 in
theorem sitesCost :
    Rows.siteQueries 1 135252 16 1 < 1623035 ∧
    2^26 < Rows.cost 135252 16 ∧
    Rows.Sampler.siteBits 1 135252 (2^25) 16 1 1 < 831000000 ∧
    2^34 < Rows.Sampler.widthMean 1 135252 (2^25) 16 1 := by
  norm_num [Rows.siteQueries,Rows.siteReads,Rows.cost,Rows.Sampler.siteBits,Rows.Sampler.widthMean,
    Rows.Sampler.pricedMean,replayCalls,replayDraws,inflation,CheckpointBlockChosen.capacityLoss,
    Params.v1Modulus_eq]

theorem sitesLast :
    ∃ w : World, ∃ b t,
      compact reference (List.ofFn salt) (producer reference (List.ofFn salt) (stateAfter salt x 63))
        16 (2^142) (2^142) 135252 3 (2^124) w (2^132) b =
          some (some (.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w)))) ∧
        ((Restoration.program reference (List.ofFn salt)
          (producer reference (List.ofFn salt) (stateAfter salt x 63)) (2^142) t).run w).1.isSome :=
  positiveChoice _ (permutation_sites_short salt x 63 (by decide))

private def clockTrial (repeatInput : Bool) (L : ℕ) :=
  let codec := Equiv.refl (Fin 3)
  let fit : 3 ≤ 2^2 := by decide
  let base := Cache.load codec fit [(0,0)]
  let trial : Demand (Word 1) (Fin 3) Bool 1 :=
    .ask 1 fun y => .ask (if repeatInput then 1 else 2) fun z =>
      .read fun c => .pure (y == z && c 0)
  Clock.debit base.2 fun _ =>
    Clock.serve (Equiv.refl _) codec fit 1 Clock.stop trial base.1 2 L

theorem clockExact :
    clockTrial true 2 3 ![false,true,true] 35 = some (some (some (true,0))) ∧
    clockTrial true 2 3 ![false,true,true] 34 = none := by decide +kernel

theorem clockWordShort :
    clockTrial true 2 2 ![false,true] 34 = some none ∧
    clockTrial true 2 2 ![false,true] 33 = none := by decide +kernel

theorem clockReject :
    clockTrial true 2 2 ![false,false] 19 = some (some none) ∧
    clockTrial true 2 2 ![false,false] 18 = none ∧
    clockTrial true 2 2 ![true,true] 16 = some (some none) ∧
    clockTrial true 2 2 ![true,true] 15 = none := by decide +kernel

theorem clockOwned :
    clockTrial false 2 5 ![false,true,false,true,true] 100 = some (some none) ∧
    clockTrial false 2 5 ![false,true,true,false,true] 100 = some (some (some (false,0))) := by
  decide +kernel

theorem clockNoRequest :
    clockTrial true 0 0 Fin.elim0 12 = some (some none) ∧
    clockTrial true 0 0 Fin.elim0 11 = none := by decide +kernel

theorem clockLast :
    ∃ w : World, ∃ b t,
      Rows.Sampler.timed reference (List.ofFn salt) (producer reference (List.ofFn salt) (stateAfter salt x 63))
        16 (2^25) (2^25) 135252 1 (2^26) w (2^34) b 172537774416 =
          some (some (some (.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w))))) ∧
        ((Restoration.program reference (List.ofFn salt)
          (producer reference (List.ofFn salt) (stateAfter salt x 63)) (2^25) t).run w).1.isSome := by
  have pos := permutation_clock_single salt x 63 (by decide)
  by_contra never
  simp only [not_exists] at never
  simp only [indicator,never,ite_false,Fintype.expect_const] at pos
  norm_num at pos

private def sharedClock (ticks : ℕ) :=
  let calls : RoK.OracleComp Bool Bool Bool := .query true fun y => .query y .pure
  Clock.beforeSampler (!·) (fun b left => if b then some left else none) calls ticks

theorem shiftClock :
    sharedClock 1 = none ∧ sharedClock 2 = some 0 ∧ sharedClock 7 = some 5 := by decide +kernel

theorem shiftSelective :
    let accepts := fun g : E => decide (g ≠ 1)
    accepts 0 = true ∧
    Restoration.distinctReturn 0 (Retry.search accepts 1 ((0:E)+1,())) = (none,1) ∧
    Restoration.distinctReturn 0 (Retry.search accepts 1 ((2:E),())) = (some 2,1) := by
  decide +kernel

theorem shiftLast :
    ∃ p : World, ∃ b g,
      Rows.Sampler.jointRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x 63)) 16 (2^25) (2^25) 135252 1 (2^26) p (2^34) b
        172538044926 =
          some (some g,some (some (.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w))))) := by
  have pos := permutation_shift_single salt x 63 (by decide)
  by_contra never
  simp only [not_exists] at never
  have no (p : World) (b : Word (2^34)) := not_exists.mpr (never p b)
  simp only [indicator,no,ite_false,Fintype.expect_const] at pos
  norm_num at pos

private def gammaWord (i : Fin (2^144)) := (Exec.IVC.InteractiveGame.bitIndex 144).symm i

private def gammaScan (i j : Fin (2^144)) (ticks : ℕ) :=
  let probe : E → RoK.OracleComp Block Block Bool :=
    fun g => .query 0 fun _ => .pure (decide (g ≠ 0))
  Restoration.clockScan 16 probe id 2 (gammaWord i,gammaWord j,())
    (fun out left => some (out.1.isSome,out.2,left)) ticks

theorem randomSecond :
    gammaScan 0 1 290 = some (true,2,0) ∧ gammaScan 0 1 289 = none := by decide +kernel

theorem randomStops :
    gammaScan 1 0 145 = some (true,1,0) ∧ gammaScan 1 1 151 = some (true,1,6) ∧
    gammaScan 1 0 144 = none ∧ gammaScan 1 0 143 = none := by decide +kernel

theorem randomRejected :
    gammaScan 0 0 290 = some (false,2,0) ∧ gammaScan 0 0 289 = none := by decide +kernel

theorem randomWrap :
    Restoration.drawGamma 16 (gammaWord ⟨Params.v1Modulus^2,by decide +kernel⟩) =
      Restoration.drawGamma 16 (gammaWord 0) := by
  simp [Restoration.drawGamma,gammaWord,Exec.IVC.InteractiveGame.modSample]

theorem randomPairGate :
    Rows.Sampler.pairedReport (some ((none : Option E),some (some true))) = none ∧
    Rows.Sampler.pairedReport (some (some (0:E),some (some true))) = some true ∧
    Rows.Sampler.pairedReport (some (some (0:E),some (none : Option Bool))) = none := by
  decide +kernel

theorem randomLast :
    ∃ p : World, ∃ w g,
      Rows.Sampler.randomRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x 63)) 16 (2^30) (2^30) 135252
        1 (2^28) 16575889408 16 (2^22) p w 944203010474 =
          some (some g,some (some (.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w))))) := by
  have pos := permutation_random_small salt x 63 (by decide)
  by_contra never
  simp only [not_exists] at never
  have no (p : World) (w : Word (Rows.Sampler.randomWidth 16575889408 16 (2^22))) :=
    not_exists.mpr (never p w)
  simp only [indicator,no,ite_false,Fintype.expect_const] at pos
  norm_num at pos

theorem confirmPreserves (r : Submission a seed) (e : ReturnProof a seed) :
    Restoration.prioritize a seed r r e = e :=
  Rows.Sampler.keep_report a seed r r e rfl

theorem confirmChanged (r : Submission a seed) (pair : Delivery.Pair) :
    ∃ z : Submission a seed, r.1.running ≠ z.1.running ∧
      Restoration.prioritize a seed r z (.inl (.inl pair)) = .inr (r.1,z.1) := by
  let acc : Acc := r.1.running
  let other : Acc := {acc with μ0 := acc.μ0 + 1}
  let z : Submission a seed := ({r.1 with running := other},r.2)
  have ne : r.1.running ≠ z.1.running := by
    intro same
    have eq : acc.μ0 = acc.μ0 + 1 := congrArg (fun x : Acc => x.μ0) same
    simp at eq
  exact ⟨z,ne,Rows.Sampler.replace_report a seed r z _ ne⟩

theorem confirmOutputCut (e : ReturnProof a seed) (g : E) :
    let cost := 128 + (Restoration.evidenceBits e).length
    Restoration.emit a seed g (some e) cost = some (g,e) ∧
      Restoration.emit a seed g (some e) (cost-1) = none := by
  intro cost
  simp only [Restoration.emit,Restoration.pay,cost,le_refl,ite_true]
  rw [ite_eq_right (by omega)]
  exact ⟨trivial,rfl⟩

theorem confirmReserve (p : World) (w : Word (Rows.Sampler.randomWidth 16575889408 16 (2^22))) :
    Rows.Sampler.confirmedRun reference (List.ofFn salt)
      (producer reference (List.ofFn salt) (stateAfter salt x 63)) 16 (2^30) (2^30) 135252
      1 (2^28) 16575889408 16 (2^22) p w (Restoration.confirmLimit 135252 - 1) = none := by
  rw [Rows.Sampler.confirmedRun,Restoration.pay,ite_eq_right (by decide +kernel)]

theorem confirmLast :
    ∃ p : World, ∃ w g,
      Rows.Sampler.confirmedRun reference (List.ofFn salt)
        (producer reference (List.ofFn salt) (stateAfter salt x 63)) 16 (2^30) (2^30) 135252
        1 (2^28) 16575889408 16 (2^22) p w 948498501601 =
          some (some (g,.inl (.inl ((stateAfter salt x 63).run.w,(stateAfter salt x 63).w)))) := by
  have pos := permutation_confirm_small salt x 63 (by decide)
  by_contra never
  simp only [not_exists] at never
  have no (p : World) (w : Word (Rows.Sampler.randomWidth 16575889408 16 (2^22))) :=
    not_exists.mpr (never p w)
  simp only [indicator,no,ite_false,Fintype.expect_const] at pos
  norm_num at pos

private def forwardTest {b : ℕ} (w : Word b) (L : ℕ) :=
  let plan : Demand (Word 1) Bool Bool 1 := .read fun c => .ask (c 0) .pure
  let k : Option (Bool × ℕ) → Source (Word 1) (Word 1) (Option (Bool × Bool)) := fun
    | none => .finish none
    | some (y,_) => .packet fun u => .finish (some (y,u 0))
  Demand.forwardBits (Equiv.refl _) (Equiv.refl _) k plan L b w

theorem forwardWord :
    (forwardTest ![true,false] 1).trace (!·) = [(true,false)] ∧
    (forwardTest ![true,false] 1).run (!·) = some (some (false,false)) ∧
    (forwardTest ![false,true] 1).run (!·) = some (some (true,true)) := by decide +kernel

theorem forwardShort :
    (forwardTest (b := 0) Fin.elim0 1).trace (!·) = [] ∧
    (forwardTest ![true] 1).trace (!·) = [(true,false)] ∧
    (forwardTest ![true] 1).run (!·) = none ∧
    (forwardTest ![true,false] 0).trace (!·) = [] ∧
    (forwardTest ![true,false] 0).run (!·) = some none := by decide +kernel

theorem forwardGap :
    (forwardTest ![true,false] 1).run (!·) ≠ (forwardTest ![true,false] 1).run id ∧
    ((forwardTest ![true,false] 1).trace (!·)).take 0 =
      ((forwardTest ![true,false] 1).trace id).take 0 := by decide +kernel

private def setupInput (z : Fin 32 → UInt8) (t : Word 1) : Fin 4 → Fin Params.v1Modulus :=
  fun _ => if t 0 && z 0 == 0 then 1 else 0

theorem setupLast :
    let F := HistoryHonest.afterSetup setupInput 63
    Delivery.ProducerBound F 978961 ∧ Delivery.average F Delivery.acceptedMass = 1 ∧
      1 - 3/2000 < Delivery.Confirmed.openings F 16 (2^32) (2^32) (2^20) 2 (2^55)
        (2^64-144*2^32) 16 (2^32) (2^68) := by
  obtain ⟨budget,ok,short,_⟩ := permutation_seeded_confirm_reference setupInput 63 (by decide)
  exact ⟨budget,ok,short⟩

private def twoRequests : Source (Word 1) (Word 1) Bool :=
  .coin fun c => if c 0 then .packet fun r => .finish (r 0) else .finish false

theorem prefixIgnored :
    twoRequests.consumed (Equiv.refl _) (Equiv.refl _) 3 ![false,true,true] = [false] ∧
    twoRequests.consumed (Equiv.refl _) (Equiv.refl _) 3 ![true,true,false] = [true,true] ∧
    twoRequests.consumed (Equiv.refl _) (Equiv.refl _) 3 ![true,true,true] = [true,true] ∧
    twoRequests.consume (Equiv.refl _) (Equiv.refl _) 3 (Source.pad 3 [true,true]) = some true ∧
    twoRequests.consume (Equiv.refl _) (Equiv.refl _) 3 (Source.pad 3 [true]) = some false := by
  decide +kernel

theorem prefixExhausted :
    twoRequests.consumed (Equiv.refl _) (Equiv.refl _) 1 ![true] = [true] ∧
    twoRequests.consume (Equiv.refl _) (Equiv.refl _) 1 (Source.pad 1 [true]) = none ∧
    twoRequests.consume (Equiv.refl _) (Equiv.refl _) 2 (Source.pad 2 [true]) = some false := by
  decide +kernel

theorem prefixGamma :
    Restoration.gammaBits 16 2 (gammaWord 1,gammaWord 0,()) 1 =
      Restoration.gammaBits 16 2 (gammaWord 1,gammaWord 1,()) 1 ∧
    Restoration.drawGamma 16 (Restoration.fillGamma 16 2
      (Restoration.gammaBits 16 2 (gammaWord 0,gammaWord 1,()) 2)).2.1 ≠ 0 ∧
    Restoration.drawGamma 16 (Restoration.fillGamma 16 2
      (Restoration.gammaBits 16 2 (gammaWord 0,gammaWord 1,()) 1)).2.1 = 0 := by
  decide +kernel

theorem prefixLast :
    let F := HistoryHonest.afterSetup setupInput 63
    Delivery.average F Delivery.acceptedMass = 1 ∧
    1 - 1/2^100 < Delivery.Confirmed.openings F 16 (2^142) (2^142) (2^20) 3
      (2^147) (2^158+2^151) 16 (2^136) (2^161) ∧
    Delivery.Confirmed.prefixMean F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < 1 + 2^55 ∧
    Delivery.Confirmed.prefixMean F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < 1 + 2^55 := by
  obtain ⟨budget,ok,_,hit⟩ := permutation_seeded_confirm_reference setupInput 63 (by decide)
  exact ⟨ok,hit,by simpa only [Nat.cast_one] using permutation_prefix_short_mean _ budget,
    by simpa only [Nat.cast_one] using permutation_prefix_long_mean _ budget⟩

private def rankTwo (j : Fin 4) := List.ofFn ((Exec.IVC.InteractiveGame.bitIndex 2).symm j)

private def replayTwice (fuel : ℕ) (xs : List Bool) :=
  let plan : RoK.OracleComp (Fin 3) (Fin 3) (Fin 3 × Fin 3) :=
    .query 1 fun x => .query 1 fun y => .pure (x,y)
  Delivery.Answers.play 2 (Equiv.refl (Fin 3)) fuel plan xs

theorem answersCut :
    let xs := rankTwo 2 ++ rankTwo 2
    replayTwice 2 xs = some (2,2) ∧ replayTwice 1 xs = none ∧
      replayTwice 2 (xs.take 3) = none ∧ replayTwice 2 (xs.take 2) = none ∧
      replayTwice 3 (xs ++ [true]) = none ∧ replayTwice 2 (rankTwo 2 ++ rankTwo 3) = none := by
  decide +kernel

theorem answersUntrusted :
    replayTwice 2 (rankTwo 0 ++ rankTwo 2) = some (0,2) ∧
      ¬∃ p : Equiv.Perm (Fin 3), (p 1,p 1) = ((0,2) : Fin 3 × Fin 3) := by
  refine ⟨by decide +kernel,?_⟩
  rintro ⟨p,h⟩
  have e := Prod.mk.inj h
  exact (by decide : (0 : Fin 3) ≠ 2) (e.1.symm.trans e.2)

theorem answersLast :
    let F := HistoryHonest.afterSetup setupInput 63
    Delivery.average F Delivery.acceptedMass = 1 ∧
    1 - 3/2000 < Delivery.Confirmed.answerOpenings F 16 (2^32) (2^32) (2^20) 2
      (2^55) (2^64-144*2^32) 16 (2^32) ∧
    1 - 1/2^100 < Delivery.Confirmed.answerOpenings F 16 (2^142) (2^142) (2^20) 3
      (2^147) (2^158+2^151) 16 (2^136) := by
  obtain ⟨_,ok,both⟩ := permutation_answers_reference setupInput 63 (by decide)
  exact ⟨ok,both⟩

theorem answersPrice :
    let F := HistoryHonest.afterSetup setupInput 63
    Nonempty (Delivery.ObservedMachine ⟨6953,(1+2^55)+(1+2^54)+2⟩
      (Delivery.Confirmed.prefixInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (Delivery.Confirmed.answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))) := by
  obtain ⟨g,_⟩ := permutation_answers_reference setupInput 63 (by decide)
  exact permutation_answers_machine _ _ _ _ _ _ _ _ _ _ (U := 1+2^55) (V := 1+2^54)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (permutation_prefix_short_mean _ g).le)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (permutation_answers_short_mean _ g).le)

private abbrev PairBlock := Fin 2 × Fin 4

private def indexedPairs :=
  LocalIndex.scan (finProdFinEquiv (m := 2) (n := 4)).symm (w := 3) (by decide)
    (Equiv.refl (Fin 4)) (v := 2) (by decide) 0 LocalIndex.empty

private def firstPair : PairBlock × PairBlock := ((0,1),(1,2))

theorem indexFreshness :
    (indexedPairs [firstPair,firstPair]).2.1 = false ∧
    (indexedPairs [firstPair,((0,3),(0,0))]).2.1 = true ∧
    (indexedPairs [firstPair,((0,3),(0,3))]).2.1 = true ∧
    (indexedPairs [firstPair,((0,3),(1,1))]).2.1 = true ∧
    (indexedPairs [firstPair,((0,3),(0,2))]).2.1 = true := by decide +kernel

private def pairReads (x : PairBlock) (fuel : ℕ) :=
  LocalIndex.follow (finProdFinEquiv (m := 2) (n := 4)).symm (w := 3) (by decide)
    (indexedPairs [firstPair]).1.replies fuel
    (.query (0,1) fun _ => .query x fun y => .pure y)

theorem indexReadCut :
    (pairReads (0,1) 2).1 = some (1,2) ∧ (pairReads (0,1) 1).1 = none ∧
    (pairReads (1,1) 2).1 = none := by decide +kernel

theorem indexFirstVisit :
    Restoration.prior 3 [] [(1,4),(2,5),(3,6),(3,6)] = ([(2,5),(1,4)],3) := by decide +kernel

theorem indexCut (adversary : CheckpointBlockChosen.Producer a seed) (s h : ℕ) (w : World)
    (t : Restoration.GammaWords s h) (positive : 0 < Restoration.gammaTicks a seed adversary s h w t) :
    let price := 5389 * Restoration.gammaTicks a seed adversary s h w t
    let run := Restoration.reservedGamma a seed adversary w s h t (fun _ left => some left)
    run (price - 1) = none ∧ run price = some 0 ∧ run (price + 5388) = some 5388 := by
  dsimp only
  rw [Restoration.reserved_clock]
  unfold Restoration.pay
  split_ifs <;> simp only [and_self, true_and, and_true, Nat.sub_self, Nat.add_sub_cancel_left] <;> omega

theorem indexLast :
    (𝔼 w : World, 𝔼 u, (Restoration.indexedGammaTicks reference (List.ofFn salt)
      (producer reference (List.ofFn salt) (stateAfter salt x 63)) w 16 (2^136) u:ℝ)) < 2^53 :=
  lt_of_le_of_lt (permutation_index_mean _ _ _ _ _ _
    (HistoryHonest.profile_budget reference (List.ofFn salt) (stateAfter salt x 63)) (by decide +kernel))
    permutation_index_profile.2.1

private def pricedProbe (cost : ℕ) : RoK.OracleComp (Fin 3) (Fin 3) (Fin 3 × ℕ) :=
  .query 1 fun y => .pure (y,cost)

private def probeTail (y : Fin 3) : Demand (Word 1) (Fin 3) Bool 1 :=
  .ask 1 fun z => .read fun c => .pure (y == z && c 0)

private def pricedTrial (L : ℕ) :=
  let codec := Equiv.refl (Fin 3)
  let fit : 3 ≤ 2^2 := by decide
  let base := Cache.load codec fit [(0,0)]
  Clock.debit base.2 fun _ =>
    Rows.Sampler.privateSelection (Equiv.refl _) codec fit 1 Clock.stop probeTail
      (pricedProbe 11) base.1 2 L

theorem selectionFeeLimit :
    Rows.Sampler.Funded Prod.snd (pricedProbe 5388) 0 ∧
    ¬Rows.Sampler.Funded Prod.snd (pricedProbe 5389) 0 := by
  simp [pricedProbe,Rows.Sampler.Funded]

theorem selectionPrivateCut :
    pricedTrial 2 3 ![false,true,true] 46 = some (some (some (true,0))) ∧
    pricedTrial 2 3 ![false,true,true] 45 = none ∧
    pricedTrial 2 2 ![false,true] 45 = some none ∧
    pricedTrial 2 2 ![false,true] 44 = none := by decide +kernel

theorem selectionPrivateReject :
    pricedTrial 2 2 ![false,false] 19 = some (some none) ∧
    pricedTrial 2 2 ![false,false] 18 = none ∧
    pricedTrial 0 0 Fin.elim0 12 = some (some none) := by decide +kernel

private def sharedSelection (L : ℕ) :=
  let codec := Equiv.refl (Fin 3)
  let fit : 3 ≤ 2^2 := by decide
  let base := (Cache.load codec fit [(1,1)]).1
  let retry := fun (_ : Fin 3) => (Demand.pure () : Demand (Word 1) (Fin 3) Unit 1)
  let go := fun left => Rows.Sampler.privateSelection (Equiv.refl _) codec fit 1 Clock.stop
    probeTail (pricedProbe 11) base 2 left
  Rows.Sampler.publicSelection (Equiv.refl _) id (fun
    | none => Clock.stop none
    | some (_,left) => go left) retry (pricedProbe 5) L

theorem selectionSharedCut :
    sharedSelection 3 1 ![true] 24 = some (some (some (true,0))) ∧
    sharedSelection 3 1 ![true] 23 = none ∧
    sharedSelection 2 1 ![true] 24 = some (some none) ∧
    sharedSelection 1 0 Fin.elim0 6 = some (some none) := by decide +kernel

theorem selectionLast :
    let F := HistoryHonest.afterSetup setupInput 63
    Delivery.average F Delivery.acceptedMass = 1 ∧
    1 - 3/2000 < Delivery.Confirmed.indexedOpenings F 16 (2^32) (2^32) (2^20) 2
      (2^55) (2^64-144*2^32) 16 (2^32) (2^69) ∧
    1 - 1/2^100 < Delivery.Confirmed.indexedOpenings F 16 (2^142) (2^142) (2^20) 3
      (2^147) (2^158+2^151) 16 (2^136) (2^165) := by
  obtain ⟨_,ok,both⟩ := permutation_indexed_reference setupInput 63 (by decide)
  exact ⟨ok,both⟩

theorem reporterLast :
    let F := HistoryHonest.afterSetup setupInput 63
    Delivery.average F Delivery.acceptedMass = 1 ∧
    (Delivery.Confirmed.reporterCharge F 16 (2^32) (2^32) (2^20) 2 (2^55)
      (2^64-144*2^32) 16 (2^32) (1+2^55) (1+2^54)).control = 7011 ∧
    (Delivery.Confirmed.reporterCharge F 16 (2^142) (2^142) (2^20) 3 (2^147)
      (2^158+2^151) 16 (2^136) (1+2^55) (1+2^55)).control = 7011 := by
  obtain ⟨_,ok,_⟩ := permutation_indexed_reference setupInput 63 (by decide)
  refine ⟨ok,?_,?_⟩ <;> rw [permutation_reporter_reference]

theorem reporterCopy :
    2^100 < Delivery.Confirmed.Residual.control (List.ofFn : Word 100 → List Bool) id :=
  lt_of_lt_of_le (by decide +kernel) (permutation_reporter_copy 100)

section
open Delivery.Confirmed
open scoped Classical
attribute [local irreducible] Depth.depth Depth.family Delivery.average Delivery.acceptedMass Rows.Sampler.randomWidth

theorem depthChanges (addr other : Block) (ne : other ≠ addr) (z : Seed) (t : Word 1) :
    let table := fun y : Block => if y = addr then (0 : Fin 64) else 63
    let F := Depth.family addr table setupInput
    Delivery.ProducerBound F 65638 ∧ Delivery.Guarded F (2^20) ∧
      Delivery.average F Delivery.acceptedMass = 1 ∧
      Depth.depth F z t (Equiv.refl _) = some 0 ∧
      Depth.depth F z t (Equiv.swap addr other) = some 63 := by
  intro table F
  refine ⟨permutation_advice_budget addr table setupInput,permutation_advice_guard addr table setupInput,
    permutation_advice_accept addr table setupInput,?_,?_⟩
  · rw [permutation_advice_depth]
    simp [table]
  · rw [permutation_advice_depth]
    simp [table,ne]

theorem depthAdviceOrder (addr : Block) (table : Block → Fin 64) :
    Depth.agreement (Depth.family addr table setupInput)
      (fun _ _ (_ : Unit) p => some (table (p addr)).val) = 1 :=
  permutation_advice_informed addr table setupInput

theorem depthDescription (addr : Block)
    (predict : Word (2^100) → Seed → Word 1 → Unit → CheckpointBlockChosen.World → Option ℕ) :
    ∃ f : Block → Fin 64, ∀ c,
      Depth.agreement (Depth.family addr f setupInput) (predict c) < 1/40 := by
  have size (k : ℕ) : Fintype.card (Word k) ≤ 2^k := by
    simp [Word]
  exact permutation_advice_limit addr setupInput predict (2^100) (size _) permutation_advice_margin

private abbrev LongTrial :=
  Delivery.Trial 1 (Rows.Sampler.randomWidth (2^158+2^151) 16 (2^136))

theorem depthReplayLong (addr : Block) (wire : LongTrial → List Bool)
    (read : LongTrial → List Bool → Option Outcome) :
    ∃ f : Block → Fin 64,
      let F := Depth.family addr f setupInput
      Delivery.ProducerBound F 65638 ∧ Delivery.average F Delivery.acceptedMass = 1 ∧
        ∀ (price : Delivery.Charge) (out : LongTrial → List Bool),
          price.control < 2^250 → Nonempty (Delivery.ObservedMachine price wire out) →
          Depth.replayAgreement F 16 (2^142) (2^142) (2^20) 3 (2^147)
            (2^158+2^151) 16 (2^136) read out < 1/40 :=
  permutation_advice_replay addr setupInput 16 (2^142) (2^142) 3 (2^147)
    (2^158+2^151) 16 (2^136) wire read

end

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
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.noExtraQuery
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.reverseIndex
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.unusedCoordinateMatters
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.emptyAccepted
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.emptyBudget
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.emptyWalk
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.emptyRecovered
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.emptyLongProfile
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.doneUnchanged
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.privateEmptyWalk
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.privateEmptyRecovered
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.oneAccepted
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.oneLong
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.onePending
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.emptyStart
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestButMissed
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.largeDisagreement
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.noHalfTransfer
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.referenceIsTrue
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestFalseLossZero
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.stationaryGapZero
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestLookupGap
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.gapPriceHalf
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.priceBoundary
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.presetBelowBudget
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestResponsive
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestInert
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.zeroQueryGap
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.deadlineTarget
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.clockControl
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.restorationScale
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.gammaGuarded
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.positiveAt
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.gammaAccepted
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.gammaOneStep
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.gammaStopsOnRepeat
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.gammaReturnsSecond
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.forksOneStep
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.forksFrozen
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.forksNoRetries
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.rowsOneStep
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.rowsFrozen
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.rowsStopAtFirst
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.rowsSkipUnselected
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerOneStep
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerFrozen
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerReusesAnswer
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerCacheCut
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerUsed
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerOversize
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerNoCall
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerExact
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerShort
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.samplerAbort
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsOneStep
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsFrozen
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsExact
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsMissingCoin
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsMiss
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsBadPacket
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsAtLimit
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.bitsNoRequest
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestGuard
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.positiveChoice
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestSimultaneous
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.noPrivateAttempt
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestNoPrivateAttempt
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.honestLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.tailTwoBits
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.tailSaturates
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.tailOneStep
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.tailLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.tailReserveSavings
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.freshRepeated
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.freshTwoChoices
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.freshOldCharge
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.freshLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.sitesNotPointwise
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.sitesCost
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.sitesLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.clockExact
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.clockWordShort
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.clockReject
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.clockOwned
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.clockNoRequest
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.clockLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.shiftClock
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.shiftSelective
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.shiftLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.randomSecond
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.randomStops
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.randomRejected
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.randomWrap
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.randomLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.randomPairGate
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.confirmPreserves
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.confirmChanged
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.confirmOutputCut
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.confirmReserve
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.confirmLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.forwardWord
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.forwardShort
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.forwardGap
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.setupLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.prefixIgnored
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.prefixExhausted
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.prefixGamma
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.prefixLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.answersCut
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.answersUntrusted
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.answersLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.answersPrice
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.indexFreshness
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.indexReadCut
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.indexFirstVisit
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.indexLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.indexCut
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.selectionFeeLimit
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.selectionPrivateCut
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.selectionPrivateReject
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.selectionSharedCut
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.selectionLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.reporterLast
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.reporterCopy
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.depthChanges
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.depthAdviceOrder
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.depthDescription
#audit_axioms ProtogaLattice.Tests.CacheNonVacuity.depthReplayLong
