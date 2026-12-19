import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnOpening

/-! # Disjoint loss events on a single accepted row and a single replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
variable {a : Application} {seed : List UInt8}
attribute [local irreducible] Solved ValidPair

theorem row_partition (row : Option (Submission a seed)) (e : Option (ReturnProof a seed))
    (valid : FromRow row e) :
    indicator (row.isSome = true ∧ ¬Opens row (witnesses e)) =
      indicator (row.isSome = true ∧ e = none) +
        indicator (Solved seed (reportBytes e)) + indicator (Collides row (reportBytes e)) := by
  cases e with
  | none =>
    simp only [witnesses,reportBytes,no_opening,no_kernel,no_digest,not_false_eq_true,and_true]
    simp [indicator]
  | some z =>
    obtain ⟨r,eq,proof⟩ := valid z rfl
    subst row
    cases z with
    | inl o =>
      have good := opening_valid r.1 o proof
      cases o with
      | inl pair =>
        have opened : Opens (some r) (some pair) := ⟨r,pair,rfl,rfl,good⟩
        simp only [witnesses,reportBytes,opened,no_kernel,no_digest]
        simp [indicator]
      | inr b =>
        simp only [witnesses,reportBytes,no_opening,kernel_not_digest,kernel_wins a seed b good]
        simp [indicator]
    | inr files =>
      obtain ⟨f,g⟩ := files
      have reached : Collides (some r) (some (CheckpointPhysicalReport.encode (.digest f.running g.running))) :=
        ⟨r,rfl,digest_at a seed f g r.1 proof⟩
      simp only [witnesses,reportBytes,no_opening,reached,digest_not_kernel]
      simp [indicator]

theorem digest_from_row (row : Option (Submission a seed)) (e : Option (ReturnProof a seed))
    (valid : FromRow row e) : Collides row (reportBytes e) ↔ Digest a seed (reportBytes e) := by
  constructor
  · rintro ⟨r,_,y,out,_⟩
    cases e with
    | none => contradiction
    | some z =>
      obtain ⟨r',_,ok⟩ := valid z rfl
      exact ⟨_,r.1.running,y,out,decode_encode _,report_checked r'.1 z ok _ out⟩
  · rintro ⟨bs,x,y,out,read,_⟩
    cases e with
    | none => contradiction
    | some z =>
      obtain ⟨r,eq,proof⟩ := valid z rfl
      cases z with
      | inl o =>
        cases o with
        | inl => contradiction
        | inr b =>
          cases Option.some.inj out
          rw [decode_encode] at read
          cases Option.some.inj read
      | inr files => exact ⟨r,eq,digest_at a seed files.1 files.2 r.1 proof⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
