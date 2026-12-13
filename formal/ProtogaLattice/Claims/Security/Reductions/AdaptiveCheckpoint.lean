import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowBound

/-! # An ideal oracle with adaptively selected predecessor statements -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK ChallengeWords HistoryAdaptiveFork.ChosenFile
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable {I K : Type} {seed : List UInt8} (stmt : I → Statement seed)
  (m n : ℕ) (book : Book (I × K)) (final : I × K → Prop)

theorem adaptive_checkpoint_evidence (A : Adaptive.Program I K) (ok : Adaptive.Checked stmt A)
    (shared : Adaptive.Bound A) (J : Adaptive.Grid I K) (t : Adaptive.Tapes K m n)
    (e : Opening (2^19)) (out : (Adaptive.extract stmt A ok shared m n J t).1 = some e) :
    ∃ r k, (Adaptive.verdict A J).key = some (r,k) ∧ recovered seed (stmt r) (openingEncoding.encode e) :=
  Adaptive.evidence stmt A ok shared m n J t e out

variable [Fintype I] [Fintype K] {β : Type} (P : OracleComp (I × K) Word β)
  (V : β → Adaptive.Program I K) (Q : ℕ) (queries : P.QueryBound Q)
  (oneRow : ∀ T, (AddressCharge.rows (V (P.run (Function.uncurry T))) T).card ≤ 1)
  (oneKey : ∀ T, ((AddressCharge.visited (V (P.run T)) T).filter final).card ≤ 1)
  (checks : Adaptive.Checked stmt (P.bind V)) (binding : Adaptive.Bound (P.bind V))
  (visits : Adaptive.Visits (P.bind V) final)

section
include queries oneRow oneKey checks binding visits

theorem adaptive_checkpoint_executions :
    (𝔼 T, 𝔼 t, ((Adaptive.extract stmt (P.bind V) checks binding m n T t).2:ℝ)) ≤ 3*(Q:ℝ) + 4 :=
  Adaptive.executions stmt m n final P V Q queries oneRow oneKey checks binding visits

theorem adaptive_checkpoint_loss (schedule : Scheduled book P V) (logs : Adaptive.Logs (P.bind V) book) :
    (𝔼 T, 𝔼 t, Adaptive.failure stmt (P.bind V) checks binding m n T t) ≤
      plainLoss Q + ((Q:ℝ)+1) * (FinalResponse.penalty m + 1/((n:ℝ)+1)) :=
  Adaptive.loss stmt m n book final P V Q queries oneRow oneKey checks binding visits schedule logs

theorem adaptive_checkpoint_separate (schedule : Scheduled book P V) (logs : Adaptive.Logs (P.bind V) book)
    (sep : Adaptive.Separate book final) :
    (𝔼 T, 𝔼 t, Adaptive.failure stmt (P.bind V) checks binding m n T t) ≤ Adaptive.lossBound Q m n :=
  Adaptive.separate_loss stmt m n book final P V Q queries oneRow oneKey checks binding visits schedule logs sep

end

theorem adaptive_checkpoint_charge (q m n : ℕ) :
    Adaptive.lossBound q m n = (charge q : ℝ) + ((q:ℝ)+1)/((m:ℝ)+1) + ((q:ℝ)+1)/((n:ℝ)+1) :=
  Adaptive.comparison q m n

theorem adaptive_checkpoint_scale :
    (1:ℝ) < Adaptive.lossBound 8 7 7 ∧
    (1:ℝ)/2^24 < Adaptive.lossBound (2^100) (2^128-1) (2^128-1) ∧
    Adaptive.lossBound (2^100) (2^128-1) (2^128-1) < (1:ℝ)/2^23 :=
  Adaptive.scale

end ProtogaLattice.Claims.Security
