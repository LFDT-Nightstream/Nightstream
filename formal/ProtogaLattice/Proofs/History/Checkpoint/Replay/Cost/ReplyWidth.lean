import ProtogaLattice.Proofs.History.Checkpoint.Recovery.OneFold

/-! # Observable reply lengths for deployed and ideal fold challenges -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplyWidth
open AdaptiveFoldGame HistoryAddressResume HistoryFoldCollision HistoryAddressPrefixes HistoryChallengeSchedule OracleSpec OracleComp
open HistoryAdaptiveFork.ChosenFile (File)

def width (op : Op) : ℕ :=
  match op.kind with
  | .squeeze => 8 * Duplex.requested op.payload
  | .absorb => 0

def ScheduledWidth (q : Spec.Domain) : Prop := ∃ op, q.1.getLast? = some op ∧ q.2 = width op

theorem read_size (H : CheckpointSupport.Oracle) (tr : Transcript) (s : String) (k : UInt8) (c n : ℕ)
    (hw : n = width (squeeze s k c)) : ∀ q ∈ addresses (runLog (answer H) (read tr s k c n)), ScheduledWidth q := by
  rw [read_address]
  intro q h
  obtain rfl := List.mem_singleton.mp h
  exact ⟨_,by simp [squeeze],hw⟩

theorem round_sizes (H : CheckpointSupport.Oracle) (tr : Transcript) (msgs : List (List UInt8)) :
    ∀ q ∈ addresses (runLog (answer H) (rounds Params.v1Modulus 2 tr msgs)), ScheduledWidth q := by
  induction msgs generalizing tr with
  | nil => simp [rounds,addresses]
  | cons m ms ih =>
    simp only [rounds,runLog_bind,runLog_pure,List.append_nil,addresses,List.map_append,List.mem_append]
    intro q h
    rcases h with first|rest
    · exact read_size H _ _ _ _ _ (by decide +kernel) q first
    · exact ih _ q rest

attribute [local irreducible] HistoryChallengeSchedule.read rounds runLog in
set_option maxHeartbeats 700000 in
theorem schedule_widths (a : Application) (seed : List UInt8) (f : File a seed) :
    ∀ q ∈ HistoryFileSchedule.reads a seed f, ScheduledWidth q := by
  let H : CheckpointSupport.Oracle := fun _ _ => []
  simp only [HistoryFileSchedule.reads,chart,run,runLog_bind,runLog_pure,List.append_nil,addresses,List.map_append,List.mem_append]
  intro q h
  rcases h with h|h|h|h|h|h|h|h|h
  all_goals first | exact round_sizes H _ _ q h | exact read_size H _ _ _ _ _ (by decide +kernel) q h

def HasReplyWidths (H : CheckpointSupport.Oracle) := ∀ tr op, tr.getLast? = some op →
  (H tr (width op)).length = width op ∧ ∀ n, H tr n = (H tr (width op)).take n

theorem deployed (a : Application) (seed : List UInt8) : HasReplyWidths (a.lane seed).xof.toFS.oracle := by
  intro tr op last
  obtain ⟨pre,rfl⟩ := List.getLast?_eq_some_iff.mp last
  let initial : Duplex.State Params.v1Modulus × List (Fin Params.v1Modulus) := (a.lane seed).xof.start
  let state := pre.foldl (Duplex.step Duplex.v1) initial
  let bytes := Duplex.bytesOfElems (Duplex.step Duplex.v1 state op).2
  have reply (n : ℕ) : (a.lane seed).xof.toFS.oracle (pre ++ [op]) n = bytes.take n := by
    change (Duplex.bytesOfElems ((pre ++ [op]).foldl (Duplex.step Duplex.v1) initial).2).take n = _
    rw [List.foldl_append]
    rfl
  have length : bytes.length = width op := by
    obtain ⟨kind,label,payload⟩ := op
    cases kind <;> simp [bytes,width,Circuit.step_squeeze,Circuit.step_absorb,Circuit.length_bytesOfElems,Circuit.length_squeezeVs]
  simp only [reply,length,List.take_of_length_le (show bytes.length ≤ width op from length.le),and_self,forall_const]

theorem exact_table {S : Type} (keys : Finset Transcript) (op : Op)
    (endOp : ∀ tr ∈ keys, tr.getLast? = some op) (encode : ↥keys → S → List UInt8)
    (len : ∀ k s, (encode k s).length = width op) (t : ↥keys → S)
    (H : CheckpointSupport.Oracle) (base : HasReplyWidths H) :
    HasReplyWidths (CheckpointTableRetry.oracle keys H (fun k s n => (encode k s).take n) t) := by
  intro tr tag last
  by_cases mem : tr ∈ keys
  · obtain rfl := Option.some.inj ((endOp tr mem).symm.trans last)
    have fits := (len ⟨tr,mem⟩ (t ⟨tr,mem⟩)).le
    simp [CheckpointTableRetry.oracle,mem,List.take_of_length_le fits,len]
  · simpa [CheckpointTableRetry.oracle,mem] using base tr tag last

open CheckpointSupport CheckpointInitialSelection
variable (a : Application) (seed : List UInt8) (H : Oracle)
theorem initial_exact (pt : CheckpointInitialFork.Point) (t : Table a seed pt) (h : HasReplyWidths H) :
    HasReplyWidths (field a seed pt H t) := by
  refine exact_table _ pt.request (fun _ => CheckpointOpeningLoss.key_last a seed pt) (fun _ x => encodeRound x) ?_ t H h
  intro k x
  rw [length_encodeRound]
  cases pt <;> decide +kernel

theorem ring_exact (pt : CheckpointRingFork.Point) (t : CheckpointRingFork.Table a seed pt) (h : HasReplyWidths H) :
    HasReplyWidths (CheckpointRingFork.field a seed pt H t) := by
  refine exact_table _ pt.request (fun _ k => (Finset.mem_filter.mp k).2) (fun _ x => CheckpointFinalFork.bytes x) ?_ t H h
  intro k x
  rw [CheckpointFinalFork.bytes,Circuit.length_bytesOfElems,List.length_ofFn]
  cases pt <;> decide +kernel

theorem stack_exact (t : CheckpointValueLoss.Table a seed) (h : HasReplyWidths H) :
    HasReplyWidths (CheckpointValueLoss.field a seed H t) := by
  refine exact_table _ (squeeze "sum/lambda" kindE 3) ?_ (fun _ x => encodeRound x) ?_ t H h
  · intro tr mem; obtain ⟨⟨k,v,w⟩,_,rfl⟩ := Finset.mem_image.mp mem
    simp [CheckpointValueAddress.appendValues]
  · intro k x; rw [length_encodeRound]; decide +kernel

theorem rounds_exact (t : CheckpointReportFork.Table a seed) (h : HasReplyWidths H) :
    HasReplyWidths (CheckpointRoundRoots.field a seed H t) := by
  refine exact_table _ (squeeze "sum/r" kindE 1) ?_ (fun _ x => encodeFq2 x) ?_ t H h
  · intro tr mem; obtain ⟨⟨k,ms,j⟩,_,eq⟩ := Finset.mem_image.mp mem
    exact (congrArg List.getLast? eq.symm).trans (CheckpointFoldTree.round_end k.val ((CheckpointRound.roundBytes ms).take (j.val+1)) (by simp [CheckpointRound.roundBytes]))
  · intro k x; rw [length_encodeFq2]; decide +kernel

theorem final_exact (t : CheckpointFinalFork.Table a seed) (h : HasReplyWidths H) :
    HasReplyWidths (CheckpointOneFold.finalField a seed H t) := by
  refine exact_table _ LaneFinalFork.request (fun _ => CheckpointOneFold.final_key a seed) (fun _ x => CheckpointFinalFork.bytes x) ?_ t H h
  intro k x
  rw [CheckpointFinalFork.bytes,Circuit.length_bytesOfElems,List.length_ofFn]
  decide +kernel

open CheckpointInitialLoss CheckpointOpeningLoss CheckpointOneFold Finset Fintype
open scoped BigOperators
theorem sample_congr {S : Type} [Fintype S] (put : Oracle → S → Oracle)
    (preserves : ∀ H s, HasReplyWidths H → HasReplyWidths (put H s)) {f g : Stat} (eqn : ∀ H, HasReplyWidths H → f H = g H) :
    ∀ H, HasReplyWidths H → sample put f H = sample put g H := by
  intro H exactH
  apply Finset.expect_congr rfl
  exact fun s _ => eqn _ (preserves H s exactH)

theorem all_congr {f g : Stat} (eqn : ∀ H, HasReplyWidths H → f H = g H) (exactH : HasReplyWidths H) :
    allTables a seed (finalMean a seed f) H = allTables a seed (finalMean a seed g) H := by
  let ext := fun p => CheckpointInitialSelection.field a seed p
  let ring := fun p => CheckpointRingFork.field a seed p
  let stack := CheckpointValueLoss.field a seed
  let rounds := CheckpointRoundRoots.field a seed
  let last := finalField a seed
  have lastEq := sample_congr last (fun H t => final_exact a seed H t) eqn
  have roundEq := sample_congr rounds (fun H t => rounds_exact a seed H t) lastEq
  have stackEq := sample_congr stack (fun H t => stack_exact a seed H t) roundEq
  have alphaEq := sample_congr (ring .alpha) (fun H t => ring_exact a seed H .alpha t) stackEq
  have sigmaEq := sample_congr (ring .sigma) (fun H t => ring_exact a seed H .sigma t) alphaEq
  have gammaEq := sample_congr (ext .gamma) (fun H t => initial_exact a seed H .gamma t) sigmaEq
  have betaEq := sample_congr (ext .beta) (fun H t => initial_exact a seed H .beta t) gammaEq
  exact sample_congr (ext .alpha) (fun H t => initial_exact a seed H .alpha t) betaEq H exactH


def readWidth (q : Spec.Domain) : ℕ := (q.1.getLast?.map (fun op => min q.2 (width op))).getD q.2

def capped (H : Oracle) : Oracle := fun tr n => H tr (readWidth (tr,n))

theorem capped_eq (h : HasReplyWidths H) : capped H = H := by
  funext tr n
  unfold capped readWidth
  cases last : tr.getLast? with
  | none => rfl
  | some op =>
    simp only [Option.map_some,Option.getD_some]
    obtain ⟨len,raw⟩ := h tr op last
    by_cases short : n ≤ width op
    · rw [Nat.min_eq_left short]
    · rw [Nat.min_eq_right (by omega),raw n,List.take_of_length_le (by omega)]

theorem original_reads (stat : Stat) (exactH : HasReplyWidths H) :
    allTables a seed (finalMean a seed (fun G => stat (capped G))) H =
      allTables a seed (finalMean a seed stat) H :=
  all_congr a seed H (fun G h => congrArg stat (capped_eq G h)) exactH

theorem deployed_and_ideal (a : Application) (seed : List UInt8) (stat : Stat) :
    let H := (a.lane seed).xof.toFS.oracle
    (∀ (f : File a seed), ∀ q ∈ HistoryFileSchedule.reads a seed f, ScheduledWidth q) ∧
      capped H = H ∧ allTables a seed (finalMean a seed (fun G => stat (capped G))) H =
        allTables a seed (finalMean a seed stat) H :=
  ⟨schedule_widths a seed,capped_eq _ (deployed a seed),original_reads a seed _ stat (deployed a seed)⟩

end ProtogaLattice.Exec.IVC.CheckpointReplyWidth
