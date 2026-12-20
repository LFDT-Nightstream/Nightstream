import ProtogaLattice.Proofs.History.Checkpoint.Replay.DrawCost

/-! # Single-checkpoint losses for a finite ideal table -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK ChallengeWords HistoryAdaptiveFork.ChosenFile
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable {K α β : Type} [Fintype K] {seed : List UInt8} {s : Statement seed}
  (book : Book K) (A : OracleComp K Word α)

theorem checkpoint_table_hits (draw : (K → Word) → Option (Certificate seed s))
    (observed : Recorded book A draw) (w : Openings) :
    fixedHit draw w ≤ 𝔼 J, bill book A J :=
  table_hits book A draw observed w

variable {τ : Type} [Fintype τ] [Nonempty τ] (P : OracleComp K Word β)
  (V : β → OracleComp K Word α) (draw : (K → Word) × τ → Option (Certificate seed s))
  (Q : ℕ) (queries : P.QueryBound Q) (schedule : Scheduled book P V)
  (observed : ∀ t, Recorded book (P.bind V) (fun J => draw (J,t)))

include queries schedule observed

theorem checkpoint_table_rate (w : Openings) :
    fixedHit draw w ≤ (236 + 25*Q)/(Params.v1Modulus:ℝ)^2 + 2/5^64 :=
  with_coins book P V draw Q queries schedule observed w

theorem checkpoint_table_loss (n : ℕ) (allowed : Allowed draw) :
    (𝔼 i, 𝔼 t : Retry.Tape ((K → Word) × τ) n, lost draw n i t) ≤
      (236 + 25*Q)/(Params.v1Modulus:ℝ)^2 + 2/5^64 + 1/(n+1) :=
  with_retries book P V draw Q n queries schedule observed allowed

omit queries schedule observed
open FinalResponse

variable (src : FinalResponse.Source K) (m n : ℕ) (ready : Ready src s)
  (final : K → Prop) (selected : Selected src.pick (P.bind V) final)
  (one : ∀ J, ((AddressCharge.visited (V (P.run J)) J).filter final).card ≤ 1)

omit [Fintype K] in
theorem checkpoint_preserves (pick : (K → Word) → Option K)
    (J : K → Word) (t : Retry.Tape Word m) (U : K → Word)
    (ok : (FinalResponse.replay pick m J t).1 = some U) :
    ∃ k, pick J = some k ∧ pick U = some k ∧ ringValue (J k) ≠ ringValue (U k) ∧
      ∀ j, j ≠ k → U j = J j :=
  FinalResponse.preserves pick m J t U ok

omit [Fintype K] in
theorem checkpoint_table_evidence (i : Coins K m) (t : Retry.Tape (Coins K m) n)
    (e : Opening (2^19)) (ok : (Checkpoint.run (FinalResponse.draw src m ready) n i t).1 = some e) :
    recovered seed s (openingEncoding.encode e) :=
  FinalResponse.evidence src m ready n i t e ok

include queries selected one

theorem checkpoint_table_executions :
    (𝔼 i, 𝔼 t : Retry.Tape (Coins K m) n, (total src m ready n i t:ℝ)) ≤ 2 * ((Q:ℝ) + 2) :=
  execution_bound src m ready P V Q queries n final selected one

include schedule in
theorem checkpoint_table_extraction (log : Logged src book (P.bind V)) :
    (𝔼 i, 𝔼 t : Retry.Tape (Coins K m) n, missed src m ready n i t) ≤
      ((Q:ℝ)+1) * (1/5^64 + 1/((m:ℝ)+1)) +
      ((236 + 25*Q)/(Params.v1Modulus:ℝ)^2 + 2/5^64 + 1/((n:ℝ)+1)) :=
  extraction_bound src m ready book P V Q queries schedule n final selected one log

end ProtogaLattice.Claims.Security
