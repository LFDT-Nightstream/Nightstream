import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Comparison

/-! # The 25 sum-check round addresses and their committed messages -/

namespace ProtogaLattice.Exec.IVC.CheckpointRound

open AdaptiveFoldGame HistoryFoldCollision HistoryAddressPrefixes CheckpointGamma HistoryJointOracle
  HistoryByteSubmission HistoryAddressResume CheckpointSupport CheckpointTableRetry OracleComp Finset Fintype
open HistoryAdaptiveFork.ChosenFile (File Submission)
open scoped BigOperators

def extend (tr : Transcript) (ms : List (List UInt8)) := tr ++ (ms.map roundOps).flatten

theorem prefix_at (tr : Transcript) (xs : List Transcript) (i : ℕ) (h : i < xs.length) :
    (prefixes tr xs)[i]? = some (tr ++ (xs.take (i+1)).flatten) := by
  induction xs generalizing tr i with
  | nil => simp at h
  | cons x xs ih =>
    cases i with
    | zero => simp [prefixes]
    | succ i =>
      simp only [prefixes,List.getElem?_cons_succ,List.take_succ_cons,List.flatten_cons]
      rw [ih _ _ (by simpa using h),List.append_assoc]

variable (a : Application) (seed : List UInt8)

def slot (j : Fin 25) : Fin 33 := ⟨3+j.val,by omega⟩

noncomputable def addr (f : File a seed) (j : Fin 25) :=
  extend (HistoryReplayGammaLimit.address a seed f) (f.proof.roundBytes.take (j.val+1))

theorem read_address (f : File a seed) (j : Fin 25) :
    (HistoryRawRoute.addresses a seed f)[(slot j).val]? = some (addr a seed f j) := by
  change ((HistoryChallengeSchedule.chart _ _ _).map Prod.fst)[3+j.val]? = _
  rw [chart_prefixes]
  let ms := f.proof.roundBytes.map roundOps
  have len : ms.length = 25 := by simp [ms,StackProof.roundBytes]
  let tail := (blocks (ℓ₂ := 3) f.proof).drop 28
  have blocksEq : blocks (ℓ₂ := 3) f.proof =
      [[squeeze "sum/alpha" kindE 25],[squeeze "sum/beta" kindE 6],[squeeze "sum/gamma" kindE 1]] ++
        (ms ++ tail) := by
    simp [tail,blocks,ms,StackProof.roundBytes]
  rw [blocksEq,Nat.add_comm 3 j.val]
  change (prefixes (HistoryReplayGammaLimit.address a seed f) (ms ++ tail))[j.val]? = _
  rw [prefix_at _ _ _ (by simp [len]; omega), List.take_append_of_le_length (by rw [len]; omega)]
  simp [addr,extend,ms]

theorem messages (tr : Transcript) (xs : List (List UInt8)) :
    HistoryCheckpointBytes.absorbed (extend tr xs) = HistoryCheckpointBytes.absorbed tr ++ xs := by
  induction xs generalizing tr with
  | nil => simp [extend]
  | cons x xs ih =>
    rw [show extend tr (x::xs) = extend (tr ++ roundOps x) xs by simp [extend,List.append_assoc],ih]
    simp [HistoryCheckpointBytes.absorbed,roundOps,absorb,squeeze,List.append_assoc]

theorem compatible (f g : File a seed) (j : Fin 25) (same : addr a seed f j = addr a seed g j) :
    HistoryReplayGammaLimit.address a seed f = HistoryReplayGammaLimit.address a seed g ∧
      f.proof.roundBytes.take (j.val+1) = g.proof.roundBytes.take (j.val+1) := by
  have len := (verifier_depth a seed f 2 _ (CheckpointGamma.stage a seed f)).trans
    (verifier_depth a seed g 2 _ (CheckpointGamma.stage a seed g)).symm
  have pre := congrArg (List.take (HistoryReplayGammaLimit.address a seed f).length) same
  unfold addr extend at pre
  rw [List.take_left,len,List.take_left] at pre
  have rows := congrArg HistoryCheckpointBytes.absorbed same
  simp only [addr,messages,pre,List.append_right_inj] at rows
  exact ⟨pre,rows⟩

abbrev RoundMessages := (Fin 6 → Fin 8 → E) × (Fin 19 → Fin 8 → E)

def roundBytes (m : RoundMessages) := (List.ofFn (fun i => encodeRound (m.1 i))) ++ List.ofFn (fun i => encodeRound (m.2 i))

noncomputable def roundKeys :=
  univ.image fun p : ↥(CheckpointGamma.keys a seed) × RoundMessages × Fin 25 =>
    extend p.1.val ((roundBytes p.2.1).take (p.2.2.val+1))

theorem covers (G : Oracle) (A : Submitter a seed) (row : Submission a seed)
    (ok : evalWithAnswerFn (answer G) (checked a seed A) = some row) (j : Fin 25) :
    addr a seed row.1 j ∈ roundKeys a seed := by
  apply Finset.mem_image.mpr
  exact ⟨(⟨_,CheckpointGamma.covered a seed G A row ok⟩,(row.1.proof.lo,row.1.proof.hi),j),mem_univ _,rfl⟩

theorem sample_at (H : Oracle) (tr : Transcript) (ms : List (List UInt8)) (j : ℕ) (lt : j < ms.length) :
    ((scRounds (q := Params.v1Modulus) (r := 2) H "sum/round" "sum/r" tr ms).1.getD j 0) =
      sampleE Params.v1Modulus 2 (H (extend tr (ms.take (j+1))) 16) := by
  induction ms generalizing tr j with
  | nil => simp at lt
  | cons x xs ih =>
    cases j with
    | zero =>
      change sampleE _ _ (H _ 16) = _
      simp [extend,roundOps,absorb,squeeze,Transcript.absorb,List.append_assoc]
    | succ j =>
      let next := tr ++ roundOps x
      have step := ih next j (by simpa using lt)
      simp only [scRounds,Transcript.squeeze,Transcript.absorb,List.getD_cons_succ]
      simpa [extend,next,roundOps,absorb,squeeze,List.append_assoc] using step

theorem verifier_challenge (H : Oracle) (f : File a seed) (j : Fin 25) :
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof).ρ j =
      sampleE Params.v1Modulus 2 (H (addr a seed f j) 16) := by
  simp only [laneChallenges,LaneReplyFork.withOracle_reads]
  change ((scRounds H "sum/round" "sum/r" (HistoryReplayGammaLimit.address a seed f) f.proof.roundBytes).1.getD j.val 0) = _
  apply sample_at
  simp [StackProof.roundBytes]

theorem prior (H G : Oracle) (f g : File a seed) (j : Fin 25) (same : addr a seed f j = addr a seed g j)
    (outside : ∀ tr n, tr ≠ addr a seed f j → G tr n = H tr n) (i : Fin 25) (lt : i < j) :
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof).ρ i =
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof G) (fileStatement a seed g) g.proof).ρ i := by
  obtain ⟨gamma,rows⟩ := compatible a seed f g j same
  have early := congrArg (List.take (i.val+1)) rows
  simp only [List.take_take,Nat.min_eq_left (show i.val+1 ≤ j.val+1 by omega)] at early
  have atI : addr a seed f i = addr a seed g i := by simp only [addr,gamma,early]
  have ne : addr a seed f i ≠ addr a seed f j := by
    intro eq
    have nodup := (HistoryFileSchedule.schedule a seed f).1
    have aI := read_address a seed f i
    have aJ := read_address a seed f j
    let xs := HistoryRawRoute.addresses a seed f
    change xs.Nodup at nodup
    change xs[(slot i).val]? = _ at aI
    change xs[(slot j).val]? = _ at aJ
    have len : xs.length = 33 := (List.length_map (f := Prod.fst)).trans (HistoryFileSchedule.schedule a seed f).2.1
    have bi : (slot i).val < xs.length := by rw [len]; exact (slot i).isLt
    have bj : (slot j).val < xs.length := by rw [len]; exact (slot j).isLt
    rw [List.getElem?_eq_getElem bi,Option.some.injEq] at aI
    rw [List.getElem?_eq_getElem bj,Option.some.injEq] at aJ
    have index := congrArg xs.idxOf (aI.trans (eq.trans aJ.symm))
    simp only [nodup.idxOf_getElem] at index
    change 3+i.val = 3+j.val at index
    omega
  rw [verifier_challenge,verifier_challenge,← atI,outside _ _ ne]

theorem typed_messages (f g : File a seed) (j : Fin 25) (same : addr a seed f j = addr a seed g j)
    (i : Fin 25) (le : i ≤ j) : f.proof.msgs i = g.proof.msgs i := by
  let rows (f : File a seed) : Fin 25 → Fin 8 → E := Fin.append f.proof.lo f.proof.hi
  have bytes (f : File a seed) :
      f.proof.roundBytes = (List.ofFn (rows f)).map encodeRound := by
    have join := List.ofFn_fin_append (m := 6) (n := 19) f.proof.lo f.proof.hi
    change _ = (List.ofFn (Fin.append f.proof.lo f.proof.hi)).map encodeRound
    rw [join,List.map_append,List.map_ofFn,List.map_ofFn]
    rfl
  have eq := congrArg (fun xs : List (List UInt8) => xs[i.val]?) (compatible a seed f g j same).2
  simp only [bytes,List.getElem?_take,show i.val < j.val+1 by omega,ite_true,List.getElem?_map,
    List.getElem?_ofFn,i.isLt,dite_true,Option.map_some,Option.some.injEq] at eq
  have row : rows f i = rows g i := LaneCost.VerifierCompact.encodeFn_injective
    LaneCost.VerifierCompact.ext_injective length_encodeFq2 8 eq
  have msg (f : File a seed) : f.proof.msgs i = List.ofFn (rows f i) := by
    refine Fin.addCases (motive := fun i : Fin (6+19) => f.proof.msgs i = List.ofFn (rows f i)) ?_ ?_ i
    · intro x; simp [StackProof.msgs,rows]; rfl
    · intro x; simp [StackProof.msgs,rows]; rfl
  rw [msg,msg,row]

def fieldEntry (_ : ↥(roundKeys a seed)) (z : E) (n : ℕ) := (encodeFq2 z).take n

theorem decode (base : Oracle) (t : ↥(roundKeys a seed) → E) (f : File a seed) (j : Fin 25)
    (mem : addr a seed f j ∈ roundKeys a seed) :
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof (oracle _ base (fieldEntry a seed) t))
      (fileStatement a seed f) f.proof).ρ j = t ⟨_,mem⟩ := by
  rw [verifier_challenge]
  simp only [CheckpointTableRetry.oracle,dite_eq_left mem,fieldEntry]
  rw [List.take_of_length_le (show (encodeFq2 (t ⟨_,mem⟩)).length ≤ 16 by rw [length_encodeFq2])]
  exact HistoryPathFeed.field_one _

theorem retries (base : Oracle) (A : Submitter a seed) (j : Fin 25) (n : ℕ) :
    let K := roundKeys a seed
    let e := fieldEntry a seed
    let R := (𝔼 t, ((atDepth (stageDepth a seed (slot j)) (reads (oracle K base e t) A)).length : ℝ))+1
    (𝔼 t, ∑ k, failure K base e a seed A (slot j) (fun _ z => z) n t k (t k)) ≤
      R*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ∧
    (𝔼 t, ∑ k, runs K base e a seed A (slot j) n t k (t k)) ≤ R :=
  adaptive _ base _ a seed A (slot j) _ n _ (by positivity) (fun _ x => (atom x).le)

end ProtogaLattice.Exec.IVC.CheckpointRound
