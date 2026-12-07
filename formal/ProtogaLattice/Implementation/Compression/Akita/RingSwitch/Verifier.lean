import ProtogaLattice.Spec.Compression.Akita.RingSwitch.Protocol
import ProtogaLattice.Implementation.Compression.Akita.Successor.Verifier
import ProtogaLattice.Proofs.Compression.Akita.Relation.Claim

/-!
# Standard opening verifier through the root ring-switch points

Akita d50f700 `stages/ring_switch.rs::ring_switch_verifier_with_challenges` draws the points.
`stages/relation_claim.rs::prepare_relation_claim` evaluates the public rows at those points and alpha.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRingSwitchVerifier

open CompressedArgument CompressedTranscript CompressedPrefix AkitaRootVerifier
open AkitaRootSponge AkitaFoldChallengeVerifier AkitaRelationImages

def publicClaim (r : Root) (s : AkitaSuccessor.Checkpoint) (c : AkitaRingSwitch.Checkpoint) : E :=
  AkitaRelationClaim.evaluate (AkitaRelationClaim.start r.profiles.1 r.profiles.2) (images r) s.alpha c.tau1

theorem publicClaim_weighted (r : Root) (s : AkitaSuccessor.Checkpoint) (c : AkitaRingSwitch.Checkpoint) :
    publicClaim r s c = ∑ j ∈ Finset.range (2^c.tau1.length), Compression.Lib.eqAt c.tau1 j *
      (∑ k ∈ Finset.range 32, AkitaRelationClaim.table (AkitaRelationClaim.start r.profiles.1 r.profiles.2)
        (images r) j k * s.alpha^k) := AkitaRelationClaim.weighted ..

theorem relation_geometry (row : ℕ × ℕ) (w v : CompressedProfile.Profile) (g : AkitaRingSwitch.Shape)
    (profiles : CompressedProfile.catalog.lookup row = some (w,v)) (registered : AkitaRingSwitch.shape row = some g) :
    0 < g.liveCoefficients ∧ g.relationRows = AkitaRelationClaim.start w v + 5 := by
  have all : CompressedProfile.catalog.all (fun e => (AkitaRingSwitch.shape e.1).any fun shape =>
    decide (0 < shape.liveCoefficients ∧ shape.relationRows = AkitaRelationClaim.start e.2.1 e.2.2 + 5)) = true := by decide
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp profiles
  have mem : (row,w,v) ∈ CompressedProfile.catalog := by rw [eq]; exact List.mem_append_right _ (List.mem_cons_self ..)
  have matchShape := List.all_eq_true.mp all (row,w,v) mem
  simpa [registered] using matchShape

abbrev RemainingVerifier := Key → (ℕ × ℕ) → Bytes → (r : Root) → Draw → Decoded r →
  AkitaSuccessor.Checkpoint → AkitaRingSwitch.Checkpoint → E → Bool

def check (remaining : RemainingVerifier) : AkitaSuccessorVerifier.RemainingVerifier :=
  fun key row session r d c s _ => (AkitaRingSwitch.read row s).any fun t =>
    remaining key row session r d c s t (publicClaim r s t)

theorem check_iff (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint) (rhs : List Field) :
    check remaining key row session r d c s rhs = true ↔ ∃ t, AkitaRingSwitch.read row s = some t ∧
      remaining key row session r d c s t (publicClaim r s t) = true := by
  cases h : AkitaRingSwitch.read row s <;> simp [check,h]

def verify (remaining : RemainingVerifier) : CompressedVerifiedFile.VerifyOpening :=
  AkitaSuccessorVerifier.verify (check remaining)

theorem accepted (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify remaining key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
        (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        AkitaSuccessor.read c = some s ∧ AkitaRingSwitch.read row s = some t ∧
        remaining key row session r d c s t (publicClaim r s t) = true := by
  rw [verify,AkitaSuccessorVerifier.accepted]
  apply and_congr_right
  intro _
  constructor
  · rintro ⟨r,d,c,s,parsed,drawn,tail,dc,ds,pass⟩
    obtain ⟨t,dt,ok⟩ := (check_iff ..).mp pass
    exact ⟨r,d,c,s,t,parsed,drawn,tail,dc,ds,dt,ok⟩
  · rintro ⟨r,d,c,s,t,parsed,drawn,tail,dc,ds,dt,ok⟩
    exact ⟨r,d,c,s,parsed,drawn,tail,dc,ds,(check_iff ..).mpr ⟨t,dt,ok⟩⟩

theorem evaluations (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (ok : verify remaining key row session req proof = true)
    (table : Fin 3 → ℕ → E)
    (extract : ∀ r d c s t, AkitaRootVerifier.read row req proof = some r →
      AkitaReplayedRoot.draw row session r = some d → decode r d = some c → AkitaSuccessor.read c = some s →
      AkitaRingSwitch.read row s = some t → remaining key row session r d c s t (publicClaim r s t) = true →
      ∃ words, AkitaPackedOpening.Partials r words table ∧ AkitaPackedOpening.Equation r d.weights words ∧
        AkitaPackedOpening.Outside r d.weights table) :
    ∀ i, (req i).value = Compression.Lib.mle (req i).point (table i) := by
  apply AkitaSuccessorVerifier.evaluations _ key row session req proof ok table
  intro r d c s parsed drawn dc ds pass
  obtain ⟨t,dt,done⟩ := (check_iff ..).mp pass
  exact extract r d c s t parsed drawn dc ds dt done

end ProtogaLattice.Exec.IVC.Lane.AkitaRingSwitchVerifier
