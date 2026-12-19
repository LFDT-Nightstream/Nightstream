import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnReport
import ProtogaLattice.Proofs.Security.StateHash.KeyedAccumulatorBreak

/-! # The accumulator branch of DR-018 with the original running accumulator on the left -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open FramedStateHash KeyedAccumulatorBreak
attribute [local irreducible] Duplex.hash Circuit.laneAccDigest
variable (a : Application) (seed : List UInt8)

noncomputable def digestBits (bs : Option (List UInt8)) : List Bool :=
  match bs.bind CheckpointPhysicalReport.decode with
  | some (.digest x y) =>
    let key := (a.scheme seed).key
    seedBits (payload.encode (recordOf key x,recordOf key y))
  | _ => []

def DigestAt (left : Acc) (bs : Option (List UInt8)) : Prop :=
  ∃ right, bs = some (CheckpointPhysicalReport.encode (.digest left right)) ∧
    left ≠ right ∧ Circuit.laneAccDigest 2 Params.v1.words left =
      Circuit.laneAccDigest 2 Params.v1.words right ∧
    unkeyedAccumulatorBranch seed (digestBits a seed bs)

theorem digest_wins (x y : Acc) (ne : x ≠ y)
    (eq : Circuit.laneAccDigest 2 Params.v1.words x = Circuit.laneAccDigest 2 Params.v1.words y) :
    unkeyedAccumulatorBranch seed (digestBits a seed (some (CheckpointPhysicalReport.encode (.digest x y)))) := by
  let key := (a.scheme seed).key
  let d := (recordOf key x,recordOf key y)
  have structured := pair_wins_structured a seed x y ne eq
  obtain ⟨z,read,valid,width,won⟩ := structured
  rw [readOctets_seedBits,Option.bind_some] at read
  have same : some d = some z := ((payload.canonical _ d).mpr rfl).symm.trans read
  cases Option.some.inj same
  rw [digestBits,Option.bind_some,decode_encode]
  refine ⟨d,?_,valid,?_,width,won⟩
  · rw [readOctets_seedBits,Option.bind_some]
    exact (payload.canonical _ d).mpr rfl
  · simp only [d,words,recordOf,eq]

theorem digest_at (f g r : File a seed)
    (proof : Proves (statement a seed r) (Sum.inr (f,g))) :
    DigestAt a seed r.running (reportBytes (some (.inr (f,g)))) := by
  have same := left_running f r proof.1
  obtain ⟨ne,eq⟩ := proof.2
  rw [digest_deployed a seed f.running,digest_deployed a seed g.running] at eq
  have equal := congrArg (Duplex.elemsOfBytes (q := Q)) eq
  simp only [Circuit.elemsOfBytes_bytesOfElems (by decide : Q ≤ 2^64)] at equal
  rw [← same]
  exact ⟨g.running,rfl,ne,equal,digest_wins a seed _ _ ne equal⟩

theorem digest_size (x y : Acc) :
    (digestBits a seed (some (CheckpointPhysicalReport.encode (.digest x y)))).length = 254848 := by
  rw [digestBits,Option.bind_some,decode_encode]
  dsimp only
  rw [seedBits_length,payload_size]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
