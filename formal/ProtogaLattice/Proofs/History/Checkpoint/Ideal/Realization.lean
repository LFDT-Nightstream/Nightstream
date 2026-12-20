import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Prefixes

/-! # Reconstructing the deployed challenges from one address-indexed answer function -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

open HistoryAddressPrefixes HistoryFoldCollision

noncomputable section

theorem field_member (x : E) : x ∈ fieldChallenges := by
  cases x with | mk u v => exact PathIndex.field_mem (u,v)

def vector (n : ℕ) (bs : List UInt8) : Vectors n :=
  ⟨sampleEs Q 2 n bs,mem_piFinset.mpr fun _ => field_member _⟩

variable (H : Exec.Transcript → ℕ → List UInt8) (root : Exec.Transcript)

def width : Key → ℕ
  | .fresh => 400
  | .running => 96
  | .batch | .round .. => 16
  | .mix .. => 48
  | .sigma .. | .delta .. | .alpha .. | .last .. => 40

set_option maxRecDepth 4000 in
theorem ring_member (bs : List UInt8) :
    RqC.toRq (sampleChallenge Q 64 bs) ∈ Params.nega64ChallengeSet.C := by
  rw [Params.nega64ChallengeSet_C]
  exact toRq_sampleChallenge_mem (by decide) _

def decoded : Answers := fun k =>
  let bs := H (encodeKey root k) (width k)
  ⟨vector 25 bs,vector 6 bs,vector 3 bs,
    ⟨sampleE Q 2 bs,field_member _⟩,
    ⟨RqC.toRq (sampleChallenge Q 64 bs),ring_member bs⟩⟩

theorem decode_rounds {n : ℕ} (p : Past n) (g : Fin n → Polynomial E) :
    scRounds (q := Q) (r := 2) H "sum/round" "sum/r" (pastOps root p) (roundData g) =
      (List.ofFn fun i => scalar (decoded H root (rounds p g i)),
       pastOps root p ++ ((roundData g).map roundOps).flatten) := by
  induction n with
  | zero => simp [roundData,scRounds]
  | succ n ih =>
    have step := ih (.step p (g 0)) (Fin.tail g)
    simp only [roundData,List.ofFn_succ,scRounds,List.map_cons,List.flatten_cons,rounds,
      Fin.cons_zero,Fin.cons_succ]
    rw [← List.append_assoc]
    have tr (a : Exec.Transcript) (b : List UInt8) :
        Exec.Transcript.absorb a "sum/round" b ++ [squeeze "sum/r" kindE 1] = a ++ roundOps b := by
      simp [Exec.Transcript.absorb,roundOps,absorb]
    simp only [Exec.Transcript.squeeze]
    unfold squeeze at tr
    rw [tr]
    exact congrArg (fun out : List E × Exec.Transcript =>
      (scalar (decoded H root (.round p (g 0))) :: out.1,out.2)) step

variable {w : ℕ} (X : LaneHash Q 2 64 17 6 19 4 3 1)
  (st : LaneStatement Q 2 64 17 6 19 4 3 1 w) (t : Transcript)

def readPath (J : Answers) (t : Transcript) :=
  leaf (prefixOf J t) (challenge (J (lastKey t)))

theorem decode_path :
    readPath (decoded X.toFS.oracle (laneStatementTranscript X.digest st)) t =
      stackTuple (laneChallenges X st (proofOf t)) := by
  let base := laneStatementTranscript X.digest st
  let J := decoded X.toFS.oracle base
  have rounds_eq : scRounds (q := Q) (r := 2) X.toFS.oracle "sum/round" "sum/r"
      (third base) (proofOf t).roundBytes =
      (List.ofFn (point J t.rounds),third base ++ ((roundData t.rounds).map roundOps).flatten) := by
    rw [encoded_data]
    exact decode_rounds X.toFS.oracle base .start t.rounds
  have get (i : Fin 25) : (List.ofFn (point J t.rounds)).getD i.val 0 = point J t.rounds i := by
    rw [List.getD_eq_getElem _ _ (by simp),List.getElem_ofFn]
  simp only [laneChallenges,stackTuple,Exec.Transcript.squeeze]
  unfold third second first base squeeze at rounds_eq
  rw [rounds_eq]
  simp only [get]
  rfl

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

def statementRoot {seed : List UInt8} (s : Statement seed) : Exec.Transcript :=
  let X := s.1.lane seed
  laneStatementTranscript X.xof.digest
    (⟨Duplex.bytesOfElems (List.ofFn X.scheme.key),s.2.folds,s.2.running,s.2.fresh.1,s.2.fresh.2⟩ :
      LaneStatement Q 2 64 17 6 19 4 3 1 X.dk.cs.w)

def deployed {seed : List UInt8} (s : Statement seed) : Answers :=
  decoded (s.1.lane seed).xof.toFS.oracle (statementRoot s)

def fileAnswers := deployed (seed := seed) ⟨a,f.folds,f.running,f.fresh⟩

theorem file_path :
    readPath (fileAnswers a seed f) (fileTranscript a seed f) = filePath a seed f := by
  change readPath (decoded (a.lane seed).xof.toFS.oracle (origin a seed f)) _ = _
  unfold origin
  rw [decode_path,file_proof]
  rfl

theorem file_checked (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    checkedPath (seed := seed) ⟨a,f.folds,f.running,f.fresh⟩ (fileTranscript a seed f)
      (fileAnswers a seed f) := by
  change Replay.checks seed _ (readPath _ _) _
  rw [file_path]
  have cap := (((a.lane seed).scheme_verify_eq_some_iff_holds (by decide) (a.lane seed).scheme.key
    f.folds f.running f.fresh f.proof f.folded).mp ok.1).1
  exact (Replay.check_eq seed _ _ _).mpr ⟨cap,(matched_readback a seed f ok).checked⟩

end

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
