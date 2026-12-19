import K30ChangePrefixRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Compression.Verifier
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {C : Type} [Fintype C] [Nonempty C]

def preimage (fair : ∃ decode : Reply → C, Fair decode) (x : C) : Reply :=
  (sample_surjective fair x).choose

theorem preimage_eq (fair : ∃ decode : Reply → C, Fair decode) (x : C) :
    sample Reply C (preimage fair x) = x := (sample_surjective fair x).choose_spec

variable (d : Deployment) {ends : Ends} (f : File ends)

def nativeReplies (k : ℕ) : Reply :=
  if h : k < 108 then
    let c : Fin 4 := ⟨k/27, by omega⟩
    let row := (path d f).fresh c
    if k%27 = 0 then preimage ⟨_, fair_fields (by decide)⟩ row.alpha
    else if k%27 = 1 then preimage ⟨_, fair_scalar⟩ row.gamma
    else preimage ⟨_, fair_scalar⟩ (row.rho ⟨k%27-2, by omega⟩)
  else if k = 108 then
    preimage (exists_fair_base (d.plan.setup.argParams d.steps) rfl) (path d f).aggregate.tau
  else if k = 109 then
    preimage (exists_fair_challenges (d.plan.setup.argParams d.steps) rfl
      d.plan.enough.claims d.plan.enough.span) (path d f).aggregate.challenges
  else if h : 110 ≤ k ∧ k-110 < f.arg.rounds.1.val then
    preimage ⟨_, fair_scalar⟩ ((path d f).aggregate.rho ⟨k-110, h.2⟩)
  else if k = 139 then preimage ⟨_, fair_fields (by decide)⟩ (path d f).aggregate.column
  else if h : 140 ≤ k ∧ k-140 < f.arg.keyRounds.1.val then
    preimage ⟨_, fair_scalar⟩ ((path d f).aggregate.zeta ⟨k-140, h.2⟩)
  else preimage ⟨_, fair_scalar⟩ (0 : E)

theorem nativeAnswers (ok : Checks d f) : Answers d f (nativeReplies d f) := by
  have w : f.arg.rounds.1.val = 29 := ok.aggregate.witnessCount.trans d.plan.witness
  constructor
  · intro c
    unfold nativeReplies
    rw [dite_eq_left (by omega)]
    dsimp only
    rw [ite_eq_left (by omega), preimage_eq]
    exact congrArg (fun i => ((path d f).fresh i).alpha) (Fin.ext (by simp only; omega))
  · intro c
    unfold nativeReplies
    rw [dite_eq_left (by omega)]
    dsimp only
    rw [ite_eq_right (by omega), ite_eq_left (by omega), preimage_eq]
    exact congrArg (fun i => ((path d f).fresh i).gamma) (Fin.ext (by simp only; omega))
  · intro c i
    unfold nativeReplies
    rw [dite_eq_left (by omega)]
    dsimp only
    rw [ite_eq_right (by omega), ite_eq_right (by omega), preimage_eq]
    exact congrArg₂ (fun j t => ((path d f).fresh j).rho t)
      (Fin.ext (by simp only; omega)) (Fin.ext (by simp only; omega))
  · unfold nativeReplies
    erw [dite_eq_right (by omega), ite_eq_left rfl, preimage_eq]
  · unfold weights nativeReplies
    erw [dite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl, preimage_eq]
    rfl
  · intro i
    unfold nativeReplies
    rw [dite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      dite_eq_left (by omega), preimage_eq]
    simp only [Nat.add_sub_cancel_left, Fin.eta]
  · unfold nativeReplies
    rw [dite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      dite_eq_right (by omega), ite_eq_left rfl, preimage_eq]
  · intro i
    unfold nativeReplies
    rw [dite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_left (by omega),
      preimage_eq]
    simp only [Nat.add_sub_cancel_left, Fin.eta]

theorem checked (key : CompressedTranscript.Key) (opening : CompressedVerifiedFile.VerifyOpening)
    (bs : Bytes) (pin : key.bytes = CompressedTranscript.key30Bytes)
    (ok : CompressedVerifiedFile.checked (statements ends) d.room d.seed d.block d.spans
      d.plan.setup rfl rfl key opening bs = some f) :
    native d key ends bs = some f ∧ Checks d f ∧ Answers d f (nativeReplies d f) ∧
    opening key (29,29) f.draws.sessionBytes (RegisteredReplay.requests key f) f.arg.opening.2.val = true := by
  obtain ⟨parsed, accepted⟩ := Option.filter_eq_some_iff.mp ok
  have decoded : native d key ends bs = some f := by
    unfold native read
    rw [ite_eq_left pin]
    exact parsed
  simp only [CompressedVerifiedFile.accepted, Bool.and_eq_true, decide_eq_true_eq] at accepted
  have valid : Checks d f := accepted.1.2
  refine ⟨decoded, valid, nativeAnswers d f valid, ?_⟩
  rw [← native_requests d decoded, ← (canonical decoded).2.1]
  exact accepted.2

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.preimage_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.nativeAnswers
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.checked
