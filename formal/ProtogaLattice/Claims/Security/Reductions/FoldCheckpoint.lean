import ProtogaLattice.Proofs.History.Checkpoint.Replay.CertificateRetry

/-! # A single checkpoint for the public-coin v1 fold -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols Protocols.IVC FoldSegment Math Relations RoK
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable {seed : List UInt8} {s : Statement seed} (x y : Certificate seed s)

theorem checkpoint_from_transcripts (p : Prefix) (c d : ↥Params.nega64ChallengeSet.C)
    (t u : InteractiveGame.Transcript) (distinct : c ≠ d) (shared : {t with opening := u.opening} = u)
    (left : Replay.checks seed s (leaf p c) t) (right : Replay.checks seed s (leaf p d) u)
    (mem : leaf p c ∈ paths) :
    let cert := combine p c d t u distinct shared left right
    recovered seed s (openingEncoding.encode (witness (candidate cert))) ∨ Hit cert (candidate cert) :=
  Checkpoint.extract_or_hit p c d t u distinct shared left right mem

theorem checkpoint_binding (different : candidate x ≠ candidate y) :
    concreteBreak seed s (collision x y) :=
  Checkpoint.binding x y different

theorem checkpoint_witness (cap : s.2.folds < 64) (ok : Good seed s (candidate x)) :
    recovered seed s (openingEncoding.encode (witness (candidate x))) :=
  Checkpoint.recovered_candidate x cap ok

theorem checkpoint_failure (mem : (x.pre.1,x.pre.2.1,x.pre.2.2,x.c.val) ∈ paths)
    (wrong : ¬Good seed s (candidate x)) : Hit x (candidate x) :=
  Checkpoint.detected x mem wrong

theorem checkpoint_rounds (seed : List UInt8) (s : Statement seed) (o : Openings)
    (α : Fin 25 → (Fq2 Params.v1Modulus 2)) (β : Fin 6 → (Fq2 Params.v1Modulus 2))
    (γ : (Fq2 Params.v1Modulus 2)) :
    let X := s.1.lane seed
    let rt := negaRingTwist Params.v1Modulus 64
    let L := (toLaneAcc X.idx X.bits s.2.running).toLin Fq2.basis rt
    laneDeg 25 2 X.dk.cs.toSpec.degree = (fun _ => 8) ∧
    RoundBounds (laneQ (negaCoeffRep Params.v1Modulus 64) (negaCtTwist (Fq2 Params.v1Modulus 2) 64)
      X.idx Fq2.basis rt (binEquiv 19)
      (X.lay.span.toLayout Params.v1Modulus) 2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2)
      L α β γ (o 0) (o 1)) :=
  Checkpoint.sumcheck_bounds seed s o α β γ

theorem checkpoint_field_sets (f g : Table (Fq2 Params.v1Modulus 2) 25) (h : Table (Fq2 Params.v1Modulus 2) 6)
    (u : Fin 3 → (Fq2 Params.v1Modulus 2))
    (bits : Fin 6 ↪ (Fin 3 → Bool)) (v w v₀ w₀ : Fin 6 → (Fq2 Params.v1Modulus 2)) :
    (hide fieldChallenges f g).card ≤ 25 * fieldChallenges.card^(25-1) ∧
    (hide fieldChallenges h 0).card ≤ 6 * fieldChallenges.card^(6-1) ∧
    (batchBad fieldChallenges u).card ≤ 2 ∧
    (readBad bits fieldChallenges v w v₀ w₀).card ≤ 3 * fieldChallenges.card^(3-1) :=
  Checkpoint.field_bounds f g h u bits v w v₀ w₀

theorem checkpoint_ring_sets (v a : Fin 2 → (NegaQ Params.v1Modulus 64))
    (σ δ : (NegaQ Params.v1Modulus 64)) (F : Fin 1 → (NegaQ Params.v1Modulus 64)) :
    (sigmaBad v a 1 Params.nega64ChallengeSet.C).card ≤ 1 ∧ (alphaBad v a 1 Params.nega64ChallengeSet.C σ δ F).card ≤ 1 :=
  Checkpoint.ring_bounds v a σ δ F

theorem checkpoint_arithmetic (queries : ℕ) :
    let tree : ℕ := 2^1 * 2
    tree + (queries+1)*(tree-1) = 3*queries + 7 ∧
    charge queries = (236 + 25*queries)/(Params.v1Modulus:ℚ)^2 + 3/5^64 :=
  Checkpoint.arithmetic queries

theorem checkpoint_scale :
    (1:ℚ)/2^24 < charge (2^100) ∧ charge (2^100) < 1/2^23 ∧
      64 * charge (2^100) < 1/2^17 ∧
      (2:ℕ)^201 < (3*2^100 + 7) * 2^100 :=
  Checkpoint.at_target

open scoped BigOperators
open HistoryAdaptiveFork.ChosenFile
variable {α : Type} (draw : α → Option (Certificate seed s)) (n : ℕ)

theorem checkpoint_retry_evidence (cap : s.2.folds < 64) (i : α) (t : Retry.Tape α n)
    (e : Opening (2^19)) (ok : (Checkpoint.run draw n i t).1 = some e) :
    recovered seed s (openingEncoding.encode e) :=
  Checkpoint.sound draw cap n i t e ok

variable [Fintype α] [Nonempty α]

theorem checkpoint_retry_cost :
    (𝔼 i, 𝔼 t : Retry.Tape α n, ((Checkpoint.run draw n i t).2 : ℝ)) ≤ 1 :=
  Checkpoint.paid draw n

theorem checkpoint_retry_loss (ε : ℝ) (nonneg : 0 ≤ ε) (allowed : Allowed draw)
    (localBound : ∀ w, fixedHit draw w ≤ ε) :
    (𝔼 i, 𝔼 t : Retry.Tape α n, lost draw n i t) ≤ ε + 1 / (n+1) :=
  Checkpoint.weighted draw n ε nonneg allowed localBound

end ProtogaLattice.Claims.Security
