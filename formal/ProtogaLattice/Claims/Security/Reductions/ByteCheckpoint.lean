import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Bounds

/-! # Predecessor recovery from checked byte submissions -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK ChallengeWords HistoryAdaptiveFork.ChosenFile
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

open Exec.IVC.InteractiveGame.Checkpoint.Ideal

open Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte HistoryFoldCollision
  _root_.OracleComp _root_.OracleSpec

open Math Relations Protocols HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  FinalResponse HistoryAdaptiveFork.ChosenFile.Retry

section
variable (a : Application) (seed : List UInt8) (H G : Environment) (f : File a seed)
  (w v : HistoryCheckpointGame.W a seed) (A : Ideal.Byte.Prover a seed) (r : Submission a seed)

theorem byte_checkpoint_submitted : (Ideal.Byte.view a seed H f w).opening.w = fun i => RqC.toRq (w i) :=
  Ideal.Byte.submitted a seed H f w

theorem byte_checkpoint_returned :
    Returned a seed H A r ↔
      evalWithAnswerFn (answer H.bytes) (byteRun H A) = some r ∧
      checkedPath (statement a seed r.1) (Ideal.Byte.view a seed H r.1 r.2) (Ideal.Byte.table a seed H r.1) :=
  Ideal.Byte.returned a seed H A r

theorem byte_checkpoint_log (ok : Returned a seed H A r) :
    (runLog (answer H.bytes) (HistoryJointOracle.checked a seed (byteRun H A))).map (fun e => e.1) =
      (runLog (answer H.bytes) (byteRun H A)).map (fun e => e.1) ++
        (schedule (Ideal.Byte.view a seed H r.1 r.2)).map (fun k => (encodeKey (origin a seed r.1) k,width k)) :=
  Ideal.Byte.returned_log a seed H A r ok

theorem byte_checkpoint_messages (earlier : Earlier a seed H G f) :
    {Ideal.Byte.view a seed H f w with opening := (Ideal.Byte.view a seed G f v).opening} = Ideal.Byte.view a seed G f v :=
  Ideal.Byte.messages a seed H G f w v earlier

end

variable {a : Application} {seed : List UInt8}

section
variable {A : Ideal.Byte.Prover a seed} (x : Ideal.Byte.Fork a seed A)

theorem byte_checkpoint_endpoints (clean : ¬ DigestCollision x) :
    let b := Ideal.Byte.certificate x clean
    response b (fun _ => b.c.val) = (fun j => RqC.toRq (x.val.first.2 j)) ∧
      response b (fun _ => b.d.val) = (fun j => RqC.toRq (x.val.second.2 j)) :=
  Ideal.Byte.endpoints x clean

end

section
variable (A : Ideal.Byte.Prover a seed) (H G : Environment) (s : Statement seed)
  (y : Certificate seed s) (ok : Ideal.Byte.trial A H G s = some y)
include ok

theorem byte_checkpoint_located (w : Openings) (hit : Hit y w) : BadRead A H s w :=
  Ideal.Byte.located A H G s y ok w hit

end

variable {I B : Type} (A : Ideal.Byte.Prover a seed) (H : I → Environment)
  (G : I → B → Environment) (s : Statement seed) (m n : ℕ)

theorem byte_checkpoint_evidence (i : Coins I B m) (t : Tape (Coins I B m) n) (e : Opening (2^19))
    (out : (Ideal.Byte.recover A H G s m n i t).1 = some e) :
    ∃ r, Ideal.Byte.result A (H i.1) = some r ∧ statement a seed r.1 = s ∧
      recovered seed (statement a seed r.1) (openingEncoding.encode e) :=
  Ideal.Byte.sound A H G s m n i t e out

variable [Fintype I] [Nonempty I] [Fintype B] [Nonempty B]

theorem byte_checkpoint_loss :
    (𝔼 i : Coins I B m, 𝔼 t, Ideal.Byte.indicator
      (Ideal.Byte.Selected A (H i.1) s ∧ (Ideal.Byte.recover A H G s m n i t).1 = none)) ≤
      (𝔼 i, innerLoss A (H i) (G i) s m) + worstRead A H s + 1/((n:ℝ)+1) :=
  Ideal.Byte.failure_bound A H G s m n

theorem byte_checkpoint_cost :
    (𝔼 i, 𝔼 t, (Ideal.Byte.work A H G s m n i t:ℝ)) ≤ 2 * (1 + 𝔼 i, innerWork A (H i) (G i) s m) :=
  Ideal.Byte.cost_bound A H G s m n

end ProtogaLattice.Claims.Security
