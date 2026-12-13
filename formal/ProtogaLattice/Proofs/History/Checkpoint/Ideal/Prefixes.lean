import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Encoding
import ProtogaLattice.Proofs.History.Checkpoint.Addresses.Prefixes

/-! # Mapping the typed keys to the v1 absorb and squeeze operations -/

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

variable (root : Exec.Transcript)

def first := root ++ [squeeze "sum/alpha" kindE 25]
def second := first root ++ [squeeze "sum/beta" kindE 6]
def third := second root ++ [squeeze "sum/gamma" kindE 1]

def pastOps : {n : ℕ} → Past n → Exec.Transcript
  | _,.start => third root
  | _,.step p g => pastOps p ++ roundOps (encodeRound (message g))

def roundData {n : ℕ} (g : Fin n → Polynomial E) := List.ofFn fun i => encodeRound (message (g i))

def valuesOps (v : Reads) :=
  (third root ++ ((roundData v.rounds).map roundOps).flatten) ++
    [absorb "sum/values" (encodeRound v.fresh ++ encodeRound v.running)] ++ [squeeze "sum/lambda" kindE 3]

def claimOps (z : Claims) :=
  valuesOps root z.reads ++ [absorb "sum/claims"
    (RqC.encodeVec (RqC.ofRq ∘ z.fresh) ++ RqC.encodeVec (RqC.ofRq ∘ z.running))] ++ [squeeze "fold/sigma" kindC 1]

def deltaOps (z : Claims) := claimOps root z ++ [squeeze "fold/delta" kindC 1]

def coeffOps (z : Claims) (F : Fin 1 → R) :=
  deltaOps root z ++ [absorb "fold/F" (RqC.encodeVec (RqC.ofRq ∘ F))] ++ [squeeze "fold/alpha" kindC 1]

def encodeKey : Key → Exec.Transcript
  | .fresh => first root
  | .running => second root
  | .batch => third root
  | .round p g => pastOps root p ++ roundOps (encodeRound (message g))
  | .mix v => valuesOps root v
  | .sigma z => claimOps root z
  | .delta z => deltaOps root z
  | .alpha z F => coeffOps root z F
  | .last z F _ => coeffOps root z F ++ [squeeze "fold/c" kindC 1]

theorem encode_rounds {n : ℕ} (p : Past n) (g : Fin n → Polynomial E) :
    (List.ofFn (rounds p g)).map (encodeKey root) =
      prefixes (pastOps root p) ((roundData g).map roundOps) := by
  induction n with
  | zero => simp [roundData,prefixes]
  | succ n ih =>
    simp only [roundData,List.ofFn_succ]
    simp only [List.map_cons,prefixes,rounds,Fin.cons_zero,Fin.cons_succ,encodeKey]
    exact congrArg (List.cons _) (ih (.step p (g 0)) (Fin.tail g))

theorem encoded_data (t : Transcript) : (proofOf t).roundBytes = roundData t.rounds := by
  rw [StackProof.roundBytes,← List.ofFn_fin_append]
  apply congrArg List.ofFn
  funext i
  refine Fin.addCases ?_ ?_ i
  · intro j
    rw [Fin.append_left]
    rfl
  · intro j
    rw [Fin.append_right]
    rfl

theorem encode_schedule (t : Transcript) :
    (schedule t).map (encodeKey root) =
      prefixes root (blocks (ℓ₂ := 3) (proofOf t)) := by
  simp only [schedule,before,List.map_append,encode_rounds,List.map_cons,List.map_nil,
    blocks,encoded_data,prefixes_append,prefixes,List.flatten_cons,List.flatten_nil]
  simp only [List.flatten_cons, List.cons_append,List.nil_append,List.append_nil,List.append_assoc,
    lastKey,encodeKey,pastOps,coeffOps,deltaOps,claimOps,valuesOps,third,second,first,
    claims,StackProof.valueBytes,StackProof.claimBytes,proofOf]

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

def origin := laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)

theorem file_schedule :
    (schedule (fileTranscript a seed f)).map (encodeKey (origin a seed f)) =
      HistoryRawRoute.addresses a seed f := by
  rw [encode_schedule,file_proof]
  exact (chart_prefixes (a.lane seed).xof (fileStatement a seed f) f.proof).symm

end

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
