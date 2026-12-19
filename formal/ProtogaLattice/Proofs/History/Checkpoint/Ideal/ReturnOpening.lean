import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnDigest

/-! # Exact alternatives for the two canonical report tags and for opening both inputs -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus

def Solved (seed : List UInt8) (bs : Option (List UInt8)) : Prop :=
  keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (msisVectorOutput bs)

variable {a : Application} {seed : List UInt8}

def Opens (row : Option (Submission a seed)) (out : Option Pair) : Prop :=
  ∃ r pair, row = some r ∧ out = some pair ∧ ValidPair a seed r.1 pair

def Collides (row : Option (Submission a seed)) (bs : Option (List UInt8)) : Prop :=
  ∃ r, row = some r ∧ DigestAt a seed r.1.running bs

def FromRow (row : Option (Submission a seed)) (e : Option (ReturnProof a seed)) : Prop :=
  ∀ out, e = some out → ∃ r, row = some r ∧ Proves (statement a seed r.1) out

theorem no_digest (row : Option (Submission a seed)) : ¬Collides row none := by
  rintro ⟨_,_,_,eq,_⟩
  contradiction

theorem no_opening (row : Option (Submission a seed)) : ¬Opens row none := by
  rintro ⟨_,_,_,eq,_⟩
  contradiction

theorem no_kernel (seed : List UInt8) : ¬Solved seed none := empty_solution seed

theorem digest_not_kernel (seed : List UInt8) (x y : Acc) :
    ¬Solved seed (some (CheckpointPhysicalReport.encode (.digest x y))) := by
  unfold Solved msisVectorOutput
  rw [Option.bind_some,decode_encode]
  exact empty_solution seed

theorem kernel_not_digest (row : Option (Submission a seed)) (z : Kernel) :
    ¬Collides row (some (CheckpointPhysicalReport.encode (.msis z))) := by
  rintro ⟨_,_,_,eq,_⟩
  have parsed := congrArg CheckpointPhysicalReport.decode (Option.some.inj eq)
  rw [decode_encode,decode_encode] at parsed
  cases Option.some.inj parsed

theorem kernel_wins (a : Application) (seed : List UInt8) (z : Kernel)
    (ok : (a.relation seed).breaks z) :
    Solved seed (some (CheckpointPhysicalReport.encode (.msis z))) := by
  apply CheckpointPhysicalOutcome.msis_wins a seed
  exact ⟨_,z,rfl,decode_encode _,(checkBytes_encode a seed _).trans ((msis_iff a seed z).mpr ok)⟩

theorem pair_from_row (row : Option (Submission a seed)) (e : Option (ReturnProof a seed))
    (valid : FromRow row e) (pair : Pair) (got : witnesses e = some pair) :
    ∃ r, row = some r ∧ ValidPair a seed r.1 pair := by
  have eq : e = some (.inl (.inl pair)) := by
    unfold witnesses at got
    split at got
    · simp_all only [Option.some.injEq]
    · contradiction
  obtain ⟨r,hit,ok⟩ := valid _ eq
  exact ⟨r,hit,opening_valid r.1 (.inl pair) ok⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
