import ProtogaLattice.Proofs.History.Checkpoint.Output.Binding
import ProtogaLattice.Proofs.Security.Seed.LabelMass

/-! # False acceptance grouped by the final digest of the submitted clear file -/

namespace ProtogaLattice.Exec.IVC.CheckpointOutputMass
open AdaptiveFoldGame CheckpointOutputBinding Kind14History CheckpointClearFileProducer Finset Fintype Protocols.IVC
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
abbrev Digest := Fin 4 → Fin Q
variable (app : Application) (A : Seed → CheckpointClearFileProducer.Arguments)

def output (z : Seed) : Option Digest :=
  let args := A z
  if Kind14Verifier.verifyV1 ((submission app args).key z) args.steps args.start args.finish args.file = some () then
    digest (submission app args) z else none

variable (keep : Seed → Prop)

noncomputable def kept (z : Seed) : Option Digest :=
  if keep z then output app A z else none

noncomputable def score (D : Finset Digest) (z : Seed) : ℝ :=
  SeedLabelMass.score (kept app A keep) D z

noncomputable def bucket (z : Seed) (d : Digest) : ℝ := SeedLabelMass.bucket (kept app A keep) z d

theorem split_score (D : Finset Digest) (z : Seed) : score app A keep D z = ∑ d ∈ D, bucket app A keep z d :=
  SeedLabelMass.split_score (kept app A keep) D z

theorem same_output (z w : Seed) (d : Digest) (distinct : z ≠ w)
    (hz : kept app A keep z = some d) (hw : kept app A keep w = some d) : reported app z w (A z) (A w) := by
  have found (i : Seed) (hi : kept app A keep i = some d) :
      digest (submission app (A i)) i = some d ∧
        Kind14Verifier.verifyV1 ((submission app (A i)).key i) (A i).steps (A i).start (A i).finish (A i).file = some () := by
    dsimp only [kept] at hi
    split at hi
    swap
    · cases hi
    dsimp only [output] at hi
    split at hi
    · exact ⟨hi,by assumption⟩
    · cases hi
  exact reports app z w _ _ distinct d (found _ hz).1 (found _ hw).1 (found _ hz).2 (found _ hw).2

theorem matched (D : Finset Digest) (z w : Seed) :
    (∑ d ∈ D, bucket app A keep z d * bucket app A keep w d) ≤
      (if z = w then score app A keep D z else 0) +
      if reported app z w (A z) (A w) then (1:ℝ) else 0 :=
  SeedLabelMass.matched (kept app A keep) _ (same_output app A keep) D z w

set_option maxRecDepth 4096 in
theorem concentration (D : Finset Digest) :
    let p := 𝔼 z : Seed, score app A keep D z
    p^2 ≤ (D.card : ℝ) * (p * (1 / 2^256) +
      𝔼 z : Seed, 𝔼 w : Seed, if reported app z w (A z) (A w) then (1:ℝ) else 0) :=
  SeedLabelMass.concentration (kept app A keep) _ (same_output app A keep) D

def FalseAccepted (z : Seed) :=
  let x := A z
  let s := submission app x
  Kind14Verifier.verifyV1 (s.key z) x.steps x.start x.finish x.file = some () ∧ ¬Kind14Work.hasRun s z

theorem has_digest (z : Seed) (bad : FalseAccepted app A z) : ∃ d, output app A z = some d := by
  let x := A z
  let s := submission app x
  obtain ⟨ok,absent⟩ := bad
  obtain ⟨z0,zn,p,h0,hn,wire,valid⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  let c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness := ⟨x.steps.toNat,z0,zn,p⟩
  have read := (read_iff s z c).2 ⟨rfl,h0,hn,wire⟩
  cases hp : p with
  | none =>
    change (s.key z).lane.scheme.Accepts (s.key z).lane.finalCheck ⟨x.steps.toNat,z0,zn,p⟩ at valid
    simp only [Scheme.Accepts,hp] at valid
    exact (absent ⟨[],z0,h0,valid.1.symm,trivial,(congrArg List.ofFn valid.2.symm).trans hn⟩).elim
  | some proof =>
    have someProof : c.proof = some proof := hp
    change ∃ d, (if Kind14Verifier.verifyV1 (s.key z) x.steps x.start x.finish x.file = some () then digest s z else none) = some d
    rw [ite_eq_left ok]
    exact ⟨fun j => proof.fresh.2 (Fin.natAdd 4 j),by simp only [digest,read,Option.bind_eq_bind,Option.bind_some,someProof,Option.pure_def]⟩

noncomputable def targets : Finset Digest :=
  univ.biUnion fun z => (kept app A (FalseAccepted app A) z).toFinset

theorem member_image {α β : Type} [Fintype α] [DecidableEq β] (f : α → Option β) (x : α) (b : β)
    (hit : f x = some b) : b ∈ univ.biUnion (fun y => (f y).toFinset) :=
  mem_biUnion.mpr ⟨x,mem_univ _,Option.mem_toFinset.mpr hit⟩

attribute [local irreducible] kept output FalseAccepted
set_option maxRecDepth 4096 in
theorem false_bound :
    let p := 𝔼 z : Seed, if FalseAccepted app A z then (1:ℝ) else 0
    p^2 ≤ ((targets app A).card : ℝ) * (p * (1 / 2^256) +
      𝔼 z : Seed, 𝔼 w : Seed, if reported app z w (A z) (A w) then (1:ℝ) else 0) := by
  intro p
  have exactScore (z : Seed) : score app A (FalseAccepted app A) (targets app A) z =
      if FalseAccepted app A z then (1:ℝ) else 0 := by
    by_cases bad : FalseAccepted app A z
    · obtain ⟨d,out⟩ := has_digest app A z bad
      have included : kept app A (FalseAccepted app A) z = some d := by unfold kept; rw [ite_eq_left bad,out]
      have member := member_image (kept app A (FalseAccepted app A)) z d included
      unfold score SeedLabelMass.score
      rw [ite_eq_left (show ∃ e ∈ targets app A, kept app A (FalseAccepted app A) z = some e from ⟨d,member,included⟩),ite_eq_left bad]
    · simp only [score,SeedLabelMass.score,kept,ite_eq_right bad,reduceCtorEq,and_false,exists_const,ite_false]
  have bound := concentration app A (FalseAccepted app A) (targets app A)
  simpa only [exactScore,p] using bound

end ProtogaLattice.Exec.IVC.CheckpointOutputMass
