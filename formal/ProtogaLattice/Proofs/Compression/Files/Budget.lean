import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport
import ProtogaLattice.Implementation.Compression.Akita.Root.Verifier
import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Transfer

/-! # Output budgets for registered kind-15 files

DR-028 §7 and `CompressedFinalProof::from_bytes`. The registered replay determines
the entire wire length outside the final Akita opening payload.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedFileBudget

open CompressedArgument CompressedPrefix CompressedOneStepLoss
open Circuit Protocols.IVC AdaptiveFoldGame Compression.Game
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

def partWidth (steps : ℕ) := if steps = 1 then 8736 else 24560

theorem parts_length {k : ℕ} (steps : Fin k → ℕ) (parts : Fin k → Part) :
    (bytes k steps parts).length = ((List.ofFn steps).map partWidth).sum := by
  induction k with
  | zero => simp [bytes]
  | succ k ih =>
    have head : (partBytes (steps 0) (parts 0)).length = partWidth (steps 0) := by
      unfold partBytes partWidth
      split <;> rw [LaneAccCodec.Fixed.size] <;> rfl
    rw [bytes, List.length_append, head, ih, List.ofFn_succ, List.map_cons, List.sum_cons]

theorem argument_length {k : ℕ} (steps : Fin k → ℕ) (valid : Bytes → Bool) (a : Argument steps valid) :
    ((argumentCodec steps valid).encode a).length =
      3600 * k + 5120 * claimCount steps + a.witnessCommitment.val.2.val.length +
      a.inverseCommitment.val.2.val.length + 64 * a.rounds.1.val + 48 * a.keyRounds.1.val +
      152 + a.opening.2.val.length := by
  simp only [argumentCodec, Codec.transport, Codec.pair, fixed, commitment, blob,
    roundList, counted, List.length_append, LaneAccCodec.Fixed.size]
  change k * (25 * (9 * 16)) + (claimCount steps * (5 * (64 * 16)) +
    (8 + a.witnessCommitment.val.1.val + (8 + a.inverseCommitment.val.1.val +
    (8 + a.rounds.1.val * (4 * 16) + (16 + (4 * 16 + (16 +
    (8 + a.keyRounds.1.val * (3 * 16) + (16 + (8 + a.opening.1.val)))))))))) = _
  rw [a.witnessCommitment.val.2.property, a.inverseCommitment.val.2.property, a.opening.2.property]
  omega

/-- Fixed bytes before the opening payload for the registered step counts and selected schedule. -/
def minimumBytes {k : ℕ} (steps : Fin k → ℕ) :=
  2299 + ((List.ofFn steps).map partWidth).sum + 3600 * k + 5120 * claimCount steps +
    64 * ((CompressedSchedule.pick (List.ofFn steps)).getD (0,0)).1

theorem single_run_sizes :
    minimumBytes (fun _ : Fin 1 => 1) = 21419 ∧
    minimumBytes (fun _ : Fin 1 => 64) = 42427 := by decide

def minimumBits {k : ℕ} (steps : Fin k → ℕ) := minimumBytes steps * 8

theorem file_length {k : ℕ} (st : Fin k → Statement) (key : CompressedTranscript.Key)
    (pp : Fin k → State) (bs : Bytes) (f : CompressedVerifiedFile.File st)
    (ok : CompressedVerifiedFile.read st key pp bs = some f) :
    bs.length = minimumBytes (Statement.steps ∘ st) + f.arg.opening.2.val.length := by
  obtain ⟨⟨parts, tail⟩, parsed, next⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨a, arg, next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨row, picked, next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨d, replayed, final⟩ := Option.bind_eq_some_iff.mp next
  cases final
  have gate : (a.rounds.1.val == row.1 && a.keyRounds.1.val == 25 &&
      CompressedProfile.check row a) = true := by
    by_contra wrong
    simp [CompressedTranscript.replay, picked, guard, wrong] at replayed
  obtain ⟨⟨main, keyCount⟩, profiles⟩ := Bool.and_eq_true_iff.mp gate |>.imp_left Bool.and_eq_true_iff.mp
  obtain ⟨w,v,x,y,_,hw,hv⟩ := (CompressedProfile.check_iff ..).mp profiles
  rw [(parsed |> CompressedPrefix.parsed _ _ _ _).2, List.length_append, List.length_append,
    parts_length, (CompressedArgument.canonical ..).mp arg, argument_length, hw, hv,
    CompressedProfile.encoded_size, CompressedProfile.encoded_size, beq_iff_eq.mp main,
    beq_iff_eq.mp keyCount, minimumBytes, picked]
  dsimp only [Option.getD_some]
  change 5 + _ + _ = _ + a.opening.2.val.length
  omega

variable {e k : ℕ} (K : Registry e k)
local notation "steps" => (Statement.steps ∘ K.statements)

theorem decoded_length {raw : List Bool} {f : CompressedVerifiedFile.File K.statements}
    (decoded : K.decode raw = some f) :
    raw.length = minimumBits steps + f.arg.opening.2.val.length * 8 := by
  obtain ⟨bs, octets, checked⟩ := Option.bind_eq_some_iff.mp decoded
  obtain ⟨read, _⟩ := Option.filter_eq_some_iff.mp checked
  rw [← seedBits_readOctets octets, seedBits_length, file_length _ _ _ _ _ read, Nat.add_mul]
  rfl

theorem accepted_length {raw : List Bool} {runs} (accepted : K.verify raw = some runs) :
    minimumBits steps ≤ raw.length := by
  obtain ⟨f, decoded, _⟩ := Option.map_eq_some_iff.mp accepted
  rw [decoded_length K decoded]
  omega

theorem registered_root_length (remaining : AkitaRootVerifier.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify remaining) {raw : List Bool} {runs}
    (accepted : K.verify raw = some runs) : minimumBits steps + 2048 ≤ raw.length := by
  obtain ⟨f, decoded, _⟩ := Option.map_eq_some_iff.mp accepted
  obtain ⟨bs, _, checked⟩ := Option.bind_eq_some_iff.mp decoded
  obtain ⟨_, pass⟩ := Option.filter_eq_some_iff.mp checked
  simp only [CompressedVerifiedFile.accepted, Bool.and_eq_true] at pass
  have opening := pass.2
  rw [fixed] at opening
  obtain ⟨_, r, _, _, wire, _⟩ := (AkitaRootVerifier.verify_iff ..).mp opening
  have length := (AkitaRootPayload.bounds _ _ _ ((AkitaRootPayload.read_iff ..).mpr wire)).1
  rw [decoded_length K decoded, length]
  omega

theorem too_short {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (admitted : p.Admits bits A)
    (seedSize : K.seed.length = 32) (short : OutputSupport.cap p < minimumBits steps)
    (r : Fin (bits (seedBits K.seed).length) → Bool) :
    K.verify (A (seedBits K.seed) r) = none := by
  cases ok : K.verify (A (seedBits K.seed) r) with
  | none => rfl
  | some runs =>
    have file := accepted_length K ok
    have bound := OutputSupport.output_le admitted K.seed seedSize r
    omega

theorem acceptance_chance {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits}
    (admitted : p.Admits bits A) (seedSize : K.seed.length = 32) :
    chance (fun r => (K.verify (A (seedBits K.seed) r)).isSome) ≤
      (meanOutputBudget p 256 : ℝ) / minimumBits steps := by
  classical
  let x := seedBits K.seed
  let good := Finset.univ.filter fun r => (K.verify (A x r)).isSome
  have inputSize : x.length = 256 := by rw [show x = seedBits K.seed from rfl, seedBits_length, seedSize]
  have total : good.card * minimumBits steps ≤ ∑ r, (A x r).length := calc
    _ = ∑ _ ∈ good, minimumBits steps := by simp
    _ ≤ ∑ r ∈ good, (A x r).length := by
      apply Finset.sum_le_sum
      intro r hr
      obtain ⟨runs, accepted⟩ := Option.isSome_iff_exists.mp (Finset.mem_filter.mp hr).2
      exact accepted_length K accepted
    _ ≤ _ := Finset.sum_le_univ_sum_of_nonneg fun _ => Nat.zero_le _
  have bound := total.trans (output_sum_le admitted x)
  rw [show meanOutputBudget p x.length = meanOutputBudget p 256 from congrArg _ inputSize] at bound
  have width : 0 < minimumBits steps := by unfold minimumBits minimumBytes; omega
  have mass : chance (fun r => (K.verify (A x r)).isSome) =
      (good.card : ℝ) / Fintype.card (Fin (bits x.length) → Bool) := by
    rw [← expect_mem _ good]
    unfold chance
    apply Finset.expect_congr rfl
    intro r _
    by_cases h : (K.verify (A x r)).isSome <;> simp [good,h]
  rw [mass, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
  push_cast
  exact (div_le_div_iff₀ (by positivity) (by exact_mod_cast width)).mpr (by exact_mod_cast bound)

theorem transfer_of_acceptance (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (c : Fin k) (budget : MachineProfile) (queries : ℕ) (ε : ℝ)
    (bound : ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
      chance (fun r => (K.verify (A (seedBits K.seed) r)).isSome) ≤ ε) :
    CompressedOpeningTransfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered)
      c budget queries ε := by
  unfold CompressedOpeningTransfer
  generalize hx : List.ofFn seed = bytes at registered ⊢
  cases registered
  intro bits A admitted
  let st : Strategy (Result (v1Runs K.h8 K.seed K.blocks K.spans)) := fun _ _ _ => Classical.choice inferInstance
  refine ⟨st, le_trans ?_ (le_add_of_nonneg_left (ScheduledFile.prob_nonnegative st _ _))⟩
  apply le_trans _ (bound bits A admitted)
  unfold chance
  apply Finset.expect_le_expect
  intro t _
  split_ifs with event accepted accepted
  · rfl
  · obtain ⟨runs, verified, _⟩ := event
    exact False.elim (accepted (Option.isSome_iff_exists.mpr ⟨runs, verified⟩))
  · norm_num
  · rfl

theorem transfer_zero (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (c : Fin k) (budget : MachineProfile) (queries : ℕ)
    (short : OutputSupport.cap budget < minimumBits steps) :
    CompressedOpeningTransfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered)
      c budget queries 0 := by
  apply transfer_of_acceptance K seed registered
  intro bits A admitted
  simp [chance, too_short K admitted (by rw [registered, List.length_ofFn]) short]

theorem transfer_mean (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (c : Fin k) (budget : MachineProfile) (queries : ℕ) :
    CompressedOpeningTransfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered)
      c budget queries ((meanOutputBudget budget 256 : ℝ) / minimumBits steps) := by
  apply transfer_of_acceptance K seed registered
  exact fun _ _ admitted => acceptance_chance K admitted (by rw [registered, List.length_ofFn])

end ProtogaLattice.Exec.IVC.Lane.CompressedFileBudget
