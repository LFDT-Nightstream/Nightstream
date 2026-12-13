import ProtogaLattice.Implementation.Export.Circuits.RegisteredLane
import ProtogaLattice.Proofs.Compression.Akita.Registered.Equations
import ProtogaLattice.Proofs.Compression.Files.Budget
import ProtogaLattice.Proofs.Cost.TabulatedOutput
import ProtogaLattice.Claims.Compression.History.Curve
import ProtogaLattice.Claims.Compression.History.Honest
import ProtogaLattice.Claims.Compression.History
import ProtogaLattice.Claims.Compression.TerminalCubic
import tests.Meta.AxiomAudit

/-! # Checkpoint loss and rejection boundaries of the registered kind-15 verifier -/

namespace ProtogaLattice.Tests.CheckpointRegression

open Compression Compression.Game Exec.IVC.Lane SeededCheckpointTransfer

noncomputable def twoTapeCheckpoint : CheckpointOpening (.pure false) 0 Unit AkitaKey30Break where
  Tape := Bool
  finite := inferInstance
  strategy := fun _ _ _ => Classical.choice inferInstance
  actual := some
  recovered := fun _ => some false
  outcome := fun t => if t then none else some (.inl ())
  certified := by intro t c h; cases t <;> simp_all
  law := by
    classical
    intro event
    simp [chance, restore, prob, walk]

/-- On two equiprobable tapes one result is certified and one is missed. The real event
has mass one half, the restored game assigns it zero, and the miss term pays exactly the gap. -/
def CheckpointMissMass : Prop :=
  twoTapeCheckpoint.outcome false = some (.inl ()) ∧
    @chance _ twoTapeCheckpoint.finite (fun t => twoTapeCheckpoint.actual t = some true) = 1 / 2 ∧
    prob twoTapeCheckpoint.strategy (restore (.pure false) 0 []) (· = some true) = 0 ∧
    @chance _ twoTapeCheckpoint.finite twoTapeCheckpoint.Miss = 1 / 2 ∧
    @chance _ twoTapeCheckpoint.finite twoTapeCheckpoint.Collision = 0

theorem checkpointMissMass : CheckpointMissMass := by
  classical
  unfold CheckpointMissMass
  unfold CheckpointOpening.Miss CheckpointOpening.Collision twoTapeCheckpoint
  norm_num [chance, Fintype.expect_eq_sum_div_card, Fintype.sum_bool,
    prob, restore, walk]
  change ((Fintype.card Bool : ℝ)⁻¹) = 1 / 2
  norm_num

example : @chance _ twoTapeCheckpoint.finite (fun t => twoTapeCheckpoint.actual t = some true) ≤
    prob twoTapeCheckpoint.strategy (restore (.pure false) 0 []) (· = some true) +
      (@chance _ twoTapeCheckpoint.finite twoTapeCheckpoint.Miss + @chance _ twoTapeCheckpoint.finite (DigestBreak twoTapeCheckpoint) +
       @chance _ twoTapeCheckpoint.finite (CapacityBreak twoTapeCheckpoint) + @chance _ twoTapeCheckpoint.finite (MsisBreak twoTapeCheckpoint)) :=
  win_le_split twoTapeCheckpoint (· = some true) (by decide)

example : ¬ ∃ w : TerminalMsisWitness, w.v = 0 := by
  rintro ⟨w, zero⟩
  exact w.nz zero

example (b : AkitaKey30Break) (msis : b.IsMsis) :
    ∃ w : TerminalMsisWitness, b = .terminalMsis w ∧
      AkitaTerminalCheck.loadMatrix w.budget = some w.A ∧ w.v ≠ 0 ∧
      (∀ i, AkitaTerminalCheck.matVec w.A w.v i = 0) ∧
      AkitaTerminalEnergy.vectorEnergy w.v ≤ 61877599001600 := by
  cases b with
  | digestCollision => cases msis
  | capacityCollision => cases msis
  | terminalMsis w => exact ⟨w,rfl,w.loaded,w.nz,w.kernel,w.energy⟩

open AkitaRegisteredJoin CompressedArgument CompressedTranscript Exec.Circuit

attribute [local instance] fact_nonSquare_v1

example {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4 + 4 < 2 ^ e)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.replicate 32 0) B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : Key) (invalid : Bool) (plan : List AkitaTerminalReplay.Run)
    (offset budget : ℕ) (raw : List Bool) :
    verifyRegisteredBits st h8 (List.replicate 32 0) B spans S four span key invalid plan offset budget raw = none := by
  cases h : verifyRegisteredBits st h8 (List.replicate 32 0) B spans S four span key invalid plan offset budget raw with
  | none => rfl
  | some runs =>
    have pinned := (registered_runs_verified st h8 _ B spans S four span key invalid plan offset budget raw runs h).1
    exact False.elim ((by decide : List.replicate 32 (0 : UInt8) ≠ ScheduledFile.pinnedSeed) pinned)

open BatchHistory Claims.CompressedHistory
open scoped BigOperators

set_option maxRecDepth 4096 in
theorem tenBudget :
    ((32:ℕ):ℝ) * laneLoss (2^100) (foldRate 1023) (eventRate 1023) (eventRate 1023)
      (eventRate 1023) (eventRate 1023) (eventRate 1023) (eventRate 1023) < 1/2 :=
  (kind15_batch_curve (k := 32) (Q := 2^100) le_rfl le_rfl 1023).trans_lt (kind15_batch_threshold (by decide))

theorem tenBoundary :
    ceiling 1023 = (113672:ℝ)/262144 ∧ ceiling 1179 < 1/2 ∧
      1/2 ≤ ceiling 1180 ∧ 1/2 ≤ ceiling (2^11-1) := by
  norm_num [ceiling]

theorem tenDisjoint :
    chance (fun r : Fin 32 => ∃ c : Fin 32, r = c) = 1 ∧
      ∀ c : Fin 32, chance (fun r : Fin 32 => r = c) = 1/32 := by
  classical
  constructor
  · simp [chance]
  · intro c
    rw [chance,Fintype.expect_eq_sum_div_card,Fintype.card_fin]
    have sum : (∑ i : Fin 32, if i = c then (1:ℝ) else 0) = 1 := by simp
    convert congrArg (fun v : ℝ => v / 32) sum using 1
    push_cast
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    by_cases h : i = c <;> simp [h]

theorem tenInvalidReport {T : Protocols.IVC.Types} {P : Type}
    (S : Protocols.IVC.Scheme T) (R : Protocols.IVC.Relations T)
    (stage : Protocols.IVC.Stage T P) (t : stage.Tape) (b : T.Break)
    (reported : stage.pending t = .done (.broken b)) (invalid : ¬ R.breaks b) :
    ¬ collision S stage t ∧ ¬ broken R stage t := by
  simp [collision,broken,reported,invalid]

set_option maxRecDepth 4096 in
theorem tenFixedErrors {k Q : ℕ} (runs : k ≤ 32) (queries : Q ≤ 2^100) :
    k * laneLoss Q (1/2^22) (1/2^19) (1/2^19) (1/2^19) (1/2^19) (1/2^19) (1/2^19) < 1/2^10 := by
  have h := kind15_batch_curve runs queries 1
  norm_num [foldRate,eventRate,ceiling] at h
  norm_num
  linarith

theorem sharedBoundary :
    let f : ℝ := 1/2^22
    let b : ℝ := 1/2^19
    sharedLoss 32 (2^100) f b b b b b b = 641/2^20 ∧
    32 * laneLoss (2^100) f b b b b b b = 115/2^17 ∧
    sharedLoss 3 (2^100) f b b b b b b = 273/2^22 ∧
    sharedLoss 1 (2^100) f b b b b b b = laneLoss (2^100) f b b b b b b := by
  norm_num [sharedLoss,laneLoss]

theorem sharedCorrelated :
    let E : Fin 32 → Bool → Prop := fun _ b => b = true
    let C : Bool → Prop := fun b => b = false
    chance (fun b => ∃ i, E i b) = 1/2 ∧
    chance (fun b => ¬ C b) = 1/2 ∧
    ∀ i, chance (fun b => E i b ∧ C b) = 0 := by
  have constant : ∀ b : Bool, (∃ _ : Fin 32, b = true) ↔ b = true := by simp
  simp only [constant,chance,Fintype.expect_eq_sum_div_card,Fintype.sum_bool,Fintype.card_bool]
  norm_num

theorem adaptivePrice : (ReplayWork.Trace.mk (fun b : Bool => if b then 2 else 1)
    (fun b j => if j = 0 then if b then 3 else 1 else 2)).Priced 2 2 := by
  constructor
  · rw [Fintype.expect_eq_sum_div_card, Fintype.sum_bool]
    norm_num
  · intro j
    rw [chance, Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card,
      Fintype.sum_bool, Fintype.sum_bool]
    match j with
    | 0 | 1 | _ + 2 => norm_num

theorem priceRequiresReach :
    ¬ (ReplayWork.Trace.mk (fun b : Bool => if b then 2 else 1)
      (fun b j => if b && j == 1 then 4 else 0)).Priced 2 2 := by
  intro paid
  have h := paid.2 1
  rw [chance, Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card,
    Fintype.sum_bool, Fintype.sum_bool] at h
  norm_num at h

theorem priceRequiresPreparation {Ω : Type} [Fintype Ω] {levels n t : ℕ}
    (a : ReplayWork.Account Ω levels) :
    ¬ a.Priced (a.preparation+1) n t :=
  fun h => Nat.not_succ_le_self _ h.1

theorem pricedBoundaries :
    let K := 1879013896224768
    Fits (2^32 + AkitaCheckpoint.foldWork (2^22) (2^32)) 137
      (AkitaCheckpoint.bindingWork K (2^22) (2^32)) 118 ∧
    ¬ Fits (2^64 + AkitaCheckpoint.foldWork (2^40) (2^64)) 137
      (AkitaCheckpoint.bindingWork K (2^40) (2^64)) 118 ∧
    Fits (2^64 + AkitaCheckpoint.foldWork (2^40) (2^64)) 137
      (AkitaCheckpoint.bindingWork K (2^40) (2^64)) 190 ∧
    ¬ Fits (2^100 + AkitaCheckpoint.foldWork (2^100) (2^100)) 177
      (AkitaCheckpoint.bindingWork K (2^100) (2^100)) 214 := by
  decide +kernel

theorem rejectUnmatched {Ω α β : Type} {g : Game α} {q : ℕ} (p : JointOpening Ω g q)
    (view : Option α → Option β) (t : p.Tape) :
    ¬ p.unmatched (fun _ => none) view t := by
  simp [JointOpening.unmatched]

theorem alteredView {Ω α β : Type} {g : Game α} {q : ℕ} (p : JointOpening Ω g q)
    (view : Option α → Option β) (t : p.Tape) {x y : β} (neq : x ≠ y)
    (other : view (p.replay t) = some y) : p.unmatched (fun _ => some x) view t := by
  simp [JointOpening.unmatched,other,Ne.symm neq]

theorem zeroIsNotKernel (w : AkitaFamily.Witness) : w.solution.z ≠ 0 :=
  w.solution.nz

open Protocols.IVC Exec.IVC.AdaptiveFoldGame CompressedFileBudget
open Exec.Circuit Exec.Compress Exec.Compress.Lane AkitaRegisteredJoin
attribute [local instance] fact_nonSquare_v1

theorem tenOutputBudget {profile : MachineProfile} {preprocessing : ℕ}
    (small : work profile preprocessing < 2^10) :
    profile.time.eval 256 * TabulatedControl.outputRate profile.control ≤ 84001 := by
  unfold work at small
  unfold TabulatedControl.outputRate
  by_cases h : profile.control < 19
  · rw [Nat.sub_eq_zero_of_le h.le]
    simp
  let t := profile.time.eval 256
  let r := (profile.control-19)/3
  have sum : t + 3*r ≤ 1004 := by unfold t r; omega
  have sq := Nat.pow_le_pow_left sum 2
  have prod : 12 * (t*r) ≤ (t + 3*r)^2 := by
    zify
    nlinarith [sq_nonneg ((t:ℤ) - 3*r)]
  change t*r ≤ 84001
  omega

theorem tenMinimum {k : ℕ} (c : Fin k) (steps : Fin k → ℕ) :
    171352 ≤ minimumBits steps := by
  have part : partWidth (steps c) ≤ ((List.ofFn steps).map partWidth).sum :=
    List.single_le_sum (fun _ _ => Nat.zero_le _) _
      (List.mem_map.mpr ⟨steps c,List.mem_ofFn.mpr ⟨c,rfl⟩,rfl⟩)
  have positive := c.isLt
  by_cases one : k = 1 ∧ steps c = 1
  · obtain ⟨rfl,eq⟩ := one
    have same : steps = fun _ => 1 := funext fun i => (congrArg steps (Subsingleton.elim i c)).trans eq
    rw [same,minimumBits,single_run_sizes.1]
  unfold minimumBits minimumBytes
  rw [CompressedSchedule.claim_count]
  unfold partWidth at part ⊢
  split at part <;> omega

set_option maxRecDepth 4096 in
theorem tenAcceptance {e k : ℕ} (c : Fin k) (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4 < 2^e)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 ScheduledFile.pinnedSeed B spans)) (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key) (invalid : Bool) (plan : List AkitaTerminalReplay.Run)
    (offset budget : ℕ) {profile : MachineProfile} {preprocessing : ℕ}
    (small : work profile preprocessing < 2^10)
    {bits : ℕ → ℕ} {A : Run bits} (within : TabulatedControl.Admits profile bits A) :
    chance (fun r => (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span
      key invalid plan offset budget (A (seedBits ScheduledFile.pinnedSeed) r)).isSome) < 1/2 := by
  classical
  let x := seedBits ScheduledFile.pinnedSeed
  let verify := verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget
  let good := Finset.univ.filter fun r => (verify (A x r)).isSome
  have total : good.card * 171352 ≤ ∑ r, (A x r).length := calc
    _ = ∑ _ ∈ good, 171352 := by simp
    _ ≤ ∑ r ∈ good, (A x r).length := by
      apply Finset.sum_le_sum
      intro r hr
      obtain ⟨runs,accepted⟩ := Option.isSome_iff_exists.mp (Finset.mem_filter.mp hr).2
      obtain ⟨_,bs,f,_,_,_,_,_,_,_,octets,checked,_⟩ := registered_runs_verified st h8
        ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget (A x r) runs accepted
      obtain ⟨read,_⟩ := Option.filter_eq_some_iff.mp checked
      rw [← seedBits_readOctets octets,seedBits_length,file_length _ _ _ _ _ read,Nat.add_mul]
      exact (tenMinimum c _).trans (Nat.le_add_right _ _)
    _ ≤ _ := Finset.sum_le_univ_sum_of_nonneg fun _ => Nat.zero_le _
  have out := total.trans (TabulatedControl.expected_output_le within x)
  rw [show profile.time.eval x.length = profile.time.eval 256 from rfl, Nat.mul_right_comm] at out
  have cap := out.trans (Nat.mul_le_mul_right _ (tenOutputBudget small))
  have strict : good.card * 2 < 2 ^ bits x.length := by
    have : 0 < 2 ^ bits x.length := by positivity
    omega
  have mass : chance (fun r => (verify (A x r)).isSome) =
      (good.card : ℝ) / Fintype.card (Fin (bits x.length) → Bool) := by
    rw [← expect_mem _ good]
    unfold chance
    apply Finset.expect_congr rfl
    intro r _
    by_cases h : (verify (A x r)).isSome <;> simp [good,h]
  rw [mass,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
  push_cast
  rw [div_lt_div_iff₀ (by positivity) (by norm_num),one_mul]
  exact_mod_cast strict

theorem recordedBudget (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    {preprocessing : ℕ} (paid : preprocessing ≤ 2^18) :
    let profile : MachineProfile := ⟨2834984,2^20,Polynomial.X+2⟩
    TabulatedControl.Admits profile (fun _ => 0) (fun _ _ => seedBits bs) ∧
    work profile preprocessing < 2^22 := by
  constructor
  · apply RegisteredReplay.preset_admission
    · rw [size]
    · simp [Polynomial.eval_add]
  · simp [work,Polynomial.eval_add]
    omega

theorem wrongMainClaim {n : ℕ} (msgs : Fin (n+1) → CompressedArgument.Chunk 4)
    (rho : Fin (n+1) → CompressedArgument.E) (claim : CompressedArgument.E)
    (wrong : msgs 0 0 + (List.ofFn (msgs 0)).sum ≠ claim) :
    CompressedArgument.checkRounds msgs rho claim = none := by
  rw [CompressedArgument.checkRounds,ite_eq_right wrong]

open Export.LanePackage Exec Exec.IVC Exec.Circuit

theorem replayParameters {e : ℕ} (h8 : 4+4 < 2^e) (B : Block Params.v1Modulus 4)
    (spans : List Span) (seed : List UInt8) :
    let X := xc h8 B spans seed
      (assemble (rows (lfOps h8 B spans)) (laneZiColumn (laneShape h8 B spans)) (lfEnd h8 B spans) B)
    let digest := Export.Package.ppDigestS X.sponge X.params X.dk.seed 17 (2^19) X.dk.cs
      (spanWords (1+4+4+lfEnd h8 B spans) spans)
    digest = (v1LaneIVC h8 seed B spans).pp ∧
      (fun j : Fin 4 => (Duplex.elemsOfBytes (q := Params.v1Modulus) digest).getD j.val 0) =
        (v1LaneIVC h8 seed B spans).ppElems := by
  have head : 1+4+4+lfEnd h8 B spans = v1LaneFirstColumn := by
    rw [← (laneFprimeRowsOf_v1Base h8 B spans seed).2]
    exact v1_laneFirstColumn h8 seed B spans
  intro X digest
  have same : digest = (v1LaneIVC h8 seed B spans).pp := by
    unfold digest
    rw [head]
    have layout : spanWords v1LaneFirstColumn spans = X.layWords := rfl
    rw [layout,ppDigestS_pp]
    exact congrArg LaneIVC.pp (xc_eq h8 B spans seed)
  exact ⟨same,by rw [same]; rfl⟩

theorem registeredLane_eq {e k : ℕ} (h8 : 4 + 4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Span) (c : Fin k) :
    registeredLane h8 (B c) (spans c) = RegisteredLayout.inputs h8 B spans c := by
  have ext {x y : RegisteredReplay.LaneData e}
      (cs : x.cs = y.cs) (fields : x.spans = y.spans) (pp : x.pp = y.pp) : x = y := by
    cases x
    cases y
    simp_all
  refine ext ?_ rfl ?_
  · change (xc h8 (B c) (spans c) ScheduledFile.pinnedSeed _).dk.cs = _
    exact congrArg (fun x => x.dk.cs) (xc_eq h8 (B c) (spans c) ScheduledFile.pinnedSeed)
  · let X := xc h8 (B c) (spans c) ScheduledFile.pinnedSeed
      (assemble (rows (lfOps h8 (B c) (spans c))) (laneZiColumn (laneShape h8 (B c) (spans c)))
        (lfEnd h8 (B c) (spans c)) (B c))
    change (fun j : Fin 4 => (Duplex.elemsOfBytes (q:=Params.v1Modulus)
      (Export.Package.ppDigestS X.sponge X.params X.dk.seed 17 (2^19) X.dk.cs X.layWords)).getD j.val 0) = _
    rw [ppDigestS_pp]
    exact congrArg LaneIVC.ppElems (xc_eq h8 (B c) (spans c) ScheduledFile.pinnedSeed)

open RegisteredLayout CompressedSchedule

theorem recordedPlacement :
    let steps := fun _ : Fin 1 => 64
    let L := RegisteredLayout.layout steps
    pick (List.ofFn steps) = some (27,28) ∧ L.witnessVars = 27 ∧
    L.spanVars = 25 ∧ L.keyBlockVars = 19 ∧
    (L.witness ⟨0,by decide⟩).offset = 0 ∧ (L.witness ⟨1,by decide⟩).offset = 2^25 ∧
    (L.counts ⟨0,by decide⟩).offset = 2^26 ∧ (L.counts ⟨0,by decide⟩).vars = 14 := by
  decide

theorem mixedPlacement :
    let steps : Fin 3 → ℕ := ![2,1,64]
    let L := RegisteredLayout.layout steps
    pick (List.ofFn steps) = some (28,29) ∧
    (L.counts ⟨0,by decide⟩).offset = 5 * 2^25 ∧ (L.counts ⟨0,by decide⟩).vars = 9 ∧
    (L.counts ⟨1,by decide⟩).offset = 5 * 2^25 + 2^14 ∧ (L.counts ⟨1,by decide⟩).vars = 14 := by
  decide

theorem tooManyTables {k : ℕ} (st : Fin k → CompressedPrefix.Statement)
    (large : 8 < (longRuns (List.ofFn (CompressedPrefix.Statement.steps ∘ st))).length)
    (legal : ∀ i, 0 < (st i).steps ∧ (st i).steps ≤ 64)
    (pp : Fin k → CompressedPrefix.State) (key : CompressedTranscript.Key) (budget : ℕ)
    (bs : CompressedArgument.Bytes) :
    RegisteredReplay.read st pp key budget bs = none := by
  cases h : RegisteredReplay.read st pp key budget bs with
  | none => rfl
  | some f =>
    have picked := (RegisteredLayout.selected st h).1
    have cap := (runs_capacity (CompressedPrefix.Statement.steps ∘ st) legal).mp
      (Option.isSome_of_eq_some picked)
    rw [ite_eq_right (by omega)] at cap
    exact False.elim ((Nat.not_le_of_lt large) cap.2.2)

open ReplayWork

theorem publishedCut (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    {α : Type} (verify : List Bool → Option α) (r : (resubmit (seedBits bs)).Coins) :
    let A := resubmit (seedBits bs)
    A.cut 2835340 verify r = verify (seedBits bs) ∧ A.cut 2835339 verify r = none := by
  simp only [Solver.cut,resubmit_cost,resubmit_output,seedBits_length,size]
  norm_num

theorem chargeToy (A : Solver) (r : A.Coins) (Q : ℕ)
    (within : A.cost r ≤ workCut 910 Q) : A.cost r / 910 ≤ Q :=
  queries_within (by decide : 0 < 910) Q A (fun t => A.cost t / 910)
    (fun t => Nat.mul_div_le (A.cost t) 910) r within

theorem cutoffEndpoints (H : ℕ)
    (boundary : H = 9385652786 ∨ H = 18842781519) :
    let loss := fun J => successBound 32 J J 137 128 (replayFold J (2^32)) (replayAkita J (2^32)) (2^22)
    loss H < 1/2^10 ∧ 1/2^10 ≤ loss 9385652785 ∧ 1/2^10 ≤ loss 18842781520 := by
  dsimp only
  refine ⟨?_,?_,?_⟩
  · rw [kind15_small_range]; omega
  all_goals rw [← not_lt,kind15_small_range]; omega

theorem cutoffControls :
    (¬ ∃ H, successBound 32 H H 137 127 (replayFold H (2^32)) (replayAkita H (2^32)) (2^22) < 1/2^10) ∧
    (∃ H, successBound 32 H H 137 107 ⟨0,2^29⟩ ⟨0,44⟩ (2^100) < 1/2) ∧
    (¬ ∃ H, successBound 32 H H 137 107 ⟨0,2^29⟩ ⟨0,45⟩ (2^100) < 1/2) := by
  rw [kind15_small_exponent,kind15_hundred_maximum,kind15_hundred_maximum]
  decide

theorem toyRestoration :
    let g : Game Bool := .draw Bool ∅ fun c => .recv Bool fun m => .pure (m == c)
    ∃ strategy, prob strategy (restore g 1 []) (fun out => out ≠ some true) = 0 := by
  intro g
  have h : Reach 0 g (· = true) 1 0 := by
    apply Reach.draw
    intro c
    exact ⟨c,beq_self_eq_true c⟩
  have hit := (h.restored le_rfl le_rfl).mono (S:=fun out => out = some true)
    (by rintro _ ⟨_,rfl,rfl⟩; rfl)
  refine ⟨_,le_antisymm (hit.failure le_rfl |>.trans (by norm_num)) ?_⟩
  rw [prob_draws]
  exact Finset.expect_nonneg fun _ _ => by split <;> norm_num

section
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC verifyRegisteredBits
set_option maxRecDepth 4096

variable {e : ℕ} (h8 : 4+4 < 2^e) (B : Fin 1 → Block Params.v1Modulus 4)
  (spans : Fin 1 → List Exec.Span) (st : Fin 1 → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (setup h8 B spans)
local notation "view" => statements h8 seed B spans
local notation "verify" => verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
  (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget

theorem recordedDrawBoundary (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (f : CompressedVerifiedFile.File st) (step : (st 0).steps = 64)
    (accepted : RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f) :
    let A := resubmit (seedBits bs)
    let close := fun Q => ∃ p : JointOpening A.Coins (cfg).game Q,
      chance (p.unmatched (A.cut 2835340 verify) view) ≤ 1/2^47
    ¬ close 81 ∧ (close 82 ↔ HasWitnesses h8 B spans (f.runs st h8 seed B spans)) := by
  have eq : CompressedPrefix.Statement.steps ∘ st = fun _ => 64 := by
    funext i
    fin_cases i
    exact step
  have lower := kind15_published_opening h8 B spans st key budget bs size f accepted
    le_rfl (show 81 ≤ 2^100 by decide)
  have upper := kind15_published_opening h8 B spans st key budget bs size f accepted
    le_rfl (show 82 ≤ 2^100 by decide)
  dsimp only at lower upper ⊢
  rw [lower,upper,eq,kind15_draw_examples.1]
  simp

theorem droppedFile (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (Q : ℕ) (p : JointOpening (resubmit (seedBits bs)).Coins (cfg).game Q) :
    chance (p.unmatched ((resubmit (seedBits bs)).cut 2835339 verify) view) = 0 := by
  have dropped := fun t => (publishedCut bs size verify t).2
  simp only [chance,JointOpening.unmatched,dropped]
  simp

end

end ProtogaLattice.Tests.CheckpointRegression

#audit_axioms ProtogaLattice.Tests.CheckpointRegression.checkpointMissMass
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenBudget
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenBoundary
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenDisjoint
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenInvalidReport
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenFixedErrors
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.sharedBoundary
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.sharedCorrelated
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.adaptivePrice
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.priceRequiresReach
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.priceRequiresPreparation
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.pricedBoundaries
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.rejectUnmatched
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.alteredView
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.zeroIsNotKernel
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenOutputBudget
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenMinimum
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tenAcceptance
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.recordedBudget
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.wrongMainClaim
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.replayParameters
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.registeredLane_eq
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.recordedPlacement
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.mixedPlacement
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.tooManyTables
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.publishedCut
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.chargeToy
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.cutoffEndpoints
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.cutoffControls
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.toyRestoration
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.recordedDrawBoundary
#audit_axioms ProtogaLattice.Tests.CheckpointRegression.droppedFile
