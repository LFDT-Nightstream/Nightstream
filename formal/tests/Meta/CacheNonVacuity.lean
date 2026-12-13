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
