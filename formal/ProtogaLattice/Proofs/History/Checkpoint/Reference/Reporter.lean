import ProtogaLattice.Proofs.History.Checkpoint.Reference.Replay

/-! # Choosing the reference-seed or capped-replay reporter from the original output -/

namespace ProtogaLattice.Exec.IVC.CheckpointReferenceReporter
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointPermutation CheckpointHistoryReplay
  OracleComp OracleSpec Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
variable (files : Finset (List Bool)) (reference : List Bool → Seed)

def lookup (bs : List Bool) : Option Submission :=
  if bs ∈ files then (Kind14Arguments.decode bs).bind (fun s =>
    if Kind14Verifier.verifyV1 (s.key (reference bs)) s.steps s.start s.finish s.file = some () then some s else none)
  else none

theorem lookup_iff (bs : List Bool) (s : Submission) : lookup files reference bs = some s ↔
    bs ∈ files ∧ Kind14Arguments.decode bs = some s ∧ CheckpointReferenceFiles.accepted s (reference bs) := by
  unfold lookup CheckpointReferenceFiles.accepted
  by_cases mem : bs ∈ files
  · rw [ite_eq_left mem]
    simp only [mem,true_and,Option.bind_eq_some_iff]
    constructor
    · rintro ⟨t,read,h⟩
      split at h
      · cases Option.some.inj h
        exact ⟨read,by assumption⟩
      · cases h
    · rintro ⟨read,ok⟩
      exact ⟨s,read,ite_eq_left ok⟩
  · simp [mem]

abbrev Result := (Submission × Seed × CheckpointSeedBinding.Evidence) ⊕ CheckpointChosenApplication.Evidence

def refResult (s : Submission) (u z : Seed) : Option Result :=
  (CheckpointSeedBinding.report s u z).map (fun e => .inl (s,u,e))

def Wins (z : Seed) : Option Result → Prop
  | some (.inl (s,u,e)) => CheckpointSeedBinding.wins s u e
  | some (.inr e) => CheckpointChosenApplication.wins z (some e)
  | none => False

theorem ref_win (s : Submission) (u z : Seed) (h : CheckpointSeedBinding.reported s u z) :
    Wins z (refResult s u z) := by
  obtain ⟨e,hit,win⟩ := h
  simpa only [refResult,hit,Option.map_some,Wins] using win

theorem fallback_win (z : Seed) (e : Option CheckpointChosenApplication.Evidence) :
    Wins z (e.map Sum.inr) ↔ CheckpointChosenApplication.wins z e := by
  cases e with
  | none => simp [Wins,CheckpointChosenApplication.wins]
  | some e => rfl

variable (schedule : ℕ → Limits) (cap : ℕ → ℕ)
noncomputable def report (z : Seed) (A : Raw) (b : CheckpointRescuedFiles.Tape schedule) :
    OracleComp PermSpec (Option Result) := do
  let bs ← lift A
  match lookup files reference bs with
  | some s => return refResult s (reference bs) z
  | none => return (← CheckpointRescuedFiles.selected schedule cap z A bs b).map Sum.inr

theorem reference_branch (z : Seed) (A : Raw) (b : CheckpointRescuedFiles.Tape schedule) (s : Submission)
    (hit : lookup files reference (A.run pinned) = some s) :
    evalWithAnswerFn (answers pinned) (report files reference schedule cap z A b) =
      refResult s (reference (A.run pinned)) z := by
  simp only [report,evalWithAnswerFn_bind,lift_value,hit,evalWithAnswerFn_pure]

theorem replay_branch (z : Seed) (A : Raw) (b : CheckpointRescuedFiles.Tape schedule)
    (miss : lookup files reference (A.run pinned) = none) :
    Wins z (evalWithAnswerFn (answers pinned) (report files reference schedule cap z A b)) ↔
      CheckpointChosenApplication.wins z (evalWithAnswerFn (answers pinned) (CheckpointRescuedFiles.report schedule cap z A b)) := by
  simp only [report,CheckpointRescuedFiles.report,evalWithAnswerFn_bind,lift_value,miss,evalWithAnswerFn_pure,fallback_win]

noncomputable def success (z : Seed) (A : Raw) : ℝ :=
  𝔼 t : CheckpointBaseDriver.Coins schedule, 𝔼 b : (schedule 63).Tape,
    if Wins z (evalWithAnswerFn (answers pinned) (report files reference schedule cap z A (t,b))) then 1 else 0

noncomputable def miss (z : Seed) (A : Raw) : ℝ :=
  if (lookup files reference (A.run pinned)).isSome then 0 else CheckpointRescuedFiles.replayLoss schedule cap z A

theorem point (z : Seed) (A : Raw) :
    (if FalseFile z A then (1:ℝ) else 0) ≤
      (if z ∈ files.image reference then 1 else 0) +
      (miss files reference schedule cap z A + success files reference schedule cap z A) := by
  cases hit : lookup files reference (A.run pinned) with
  | none =>
    have rate : success files reference schedule cap z A = CheckpointRescuedFiles.success schedule cap z A := by
      unfold success CheckpointRescuedFiles.success
      simp_rw [replay_branch files reference schedule cap z A _ hit]
    simp only [miss,hit,Option.isSome_none,Bool.false_eq_true,ite_false,rate]
    apply le_trans _ (le_add_of_nonneg_left (by split <;> norm_num))
    by_cases bad : FalseFile z A
    · exact (ite_eq_left bad).trans_le (CheckpointRescuedFiles.false_file schedule cap z A bad)
    · exact (ite_eq_right bad).trans_le (CheckpointRescuedFiles.nonneg schedule cap z A)
  | some s =>
    obtain ⟨mem,read,first⟩ := (lookup_iff files reference _ s).mp hit
    simp only [miss,hit,Option.isSome_some,ite_true,zero_add]
    have nonneg : 0 ≤ success files reference schedule cap z A :=
      expect_nonneg fun _ _ => expect_nonneg fun _ _ => by split <;> norm_num
    by_cases bad : FalseFile z A
    · rw [ite_eq_left bad]
      by_cases eqn : reference (A.run pinned) = z
      · have member : z ∈ files.image reference := eqn ▸ mem_image_of_mem reference mem
        simpa only [ite_eq_left member] using (le_add_of_nonneg_right nonneg : (1:ℝ) ≤ _)
      · obtain ⟨t,dec,ok,_⟩ := CheckpointChosenOutputMass.decoded (fun _ => A.run pinned) z bad
        cases Option.some.inj (dec.symm.trans read)
        have present := CheckpointReferenceFiles.files_present (fun _ => A.run pinned) z s bad read
        have win := ref_win s _ z (CheckpointSeedBinding.reports s _ _ eqn present first ok)
        have rate : success files reference schedule cap z A = 1 := by
          unfold success
          simp only [reference_branch files reference schedule cap z A _ s hit,ite_eq_left win,Fintype.expect_const]
        rw [rate]
        exact le_add_of_nonneg_left (by split <;> norm_num)
    · rw [ite_eq_right bad]
      exact add_nonneg (by split <;> norm_num) nonneg

theorem seeded {T : Type} [Fintype T] [Nonempty T] (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      ((files.image reference).card : ℝ) * (1 / 2^256) +
      (𝔼 z : Seed, 𝔼 t : T, miss files reference schedule cap z (attack z t)) +
      (𝔼 z : Seed, 𝔼 t : T, success files reference schedule cap z (attack z t)) := by
  have all := expect_le_expect (s := univ) fun z _ => expect_le_expect (s := univ) fun t _ =>
    point files reference schedule cap z (attack z t)
  simp only [expect_add_distrib,Fintype.expect_const] at all
  have atom : (𝔼 z : Seed, if z ∈ files.image reference then (1:ℝ) else 0) =
      ((files.image reference).card : ℝ) * (1 / 2^256) := by
    have row (z : Seed) : (if z ∈ files.image reference then (1:ℝ) else 0) =
        ∑ w ∈ files.image reference, if w = z then 1 else 0 := (Finset.sum_ite_eq' (files.image reference) z (fun _ => (1:ℝ))).symm
    simp only [row,expect_sum_comm,CheckpointSeedBinding.seed_atom,sum_const,nsmul_eq_mul]
  simpa only [atom,add_assoc] using all

end ProtogaLattice.Exec.IVC.CheckpointReferenceReporter
