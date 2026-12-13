import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockAttempts
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockPublic
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SiteMean

/-! # Pointwise agreement with the finite word sampler, including exhausted words -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open CheckpointNestedBlock (Coin)
open CheckpointPermutation (Block)
open Lazy
open Lazy.Clock (Reader Agrees debit bitReserve)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "cc" => Equiv.refl (Coin slack)
local notation "pc" => Lazy.Source.packetBits 1024 d
local notation "report" => Option (ReturnProof a seed)
variable (L : ℕ) (p : World)

def clockLimit (N n L B : ℕ) := 4100*N + n + 1025 * L + bitReserve B

noncomputable def timed : Reader (Option (ReturnProof a seed)) :=
  Clock.original cc p (fun
    | some (some (k,r),left) =>
      let base := Cache.load blockCodec block_fits k.2
      debit base.2 fun _ => timedAttempts a seed A slack m N d k r base.1 n left
    | _ => Clock.stop none)
    (originalPlan a seed A slack m) L

attribute [local irreducible] timedAttempts attempts trialPlan result Finset.expect

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem selected_length (b : Bits slack m) (k : VisitKey) (r : Reply a seed) (left : ℕ)
    (hit : ((Demand.publicRows (D := Packet 1024 d) p (originalPlan a seed A slack m) L).run
      (320+slack) (1024*d) b ()).1 = some (some (k,r),left)) :
    k.2.length ≤ N := by
  apply prefix_bound a seed A slack m N k (p,b) budget
  rw [Demand.public_value,original_plan] at hit
  dsimp only at hit
  split at hit
  · rw [start,RoK.OracleComp.run_bind] at hit
    unfold pick
    dsimp only
    cases eq : (Restoration.selection a seed A).run p with
    | none => simp [eq] at hit
    | some key =>
      simp only [eq,RoK.OracleComp.run_map,Option.some.injEq,Prod.mk.injEq] at hit
      exact congrArg some hit.1.1
  · contradiction

theorem timed_agrees :
    Agrees cc pc (timed a seed A slack m n N d L p)
      (requests a seed A slack m n N d L p) (4100*N + n + 1025 * L) := by
  rw [timed,requests]
  refine Clock.original_agrees cc pc p _ _ (4100*N + n) (1025)
    (by decide) (fun x => ∀ k r, x = some (k,r) → k.2.length ≤ N)
    ?_ ?_ (originalPlan a seed A slack m) L _ le_rfl ?_
  · intro x left i ok room
    cases x with
    | none => exact Clock.stop_agrees _ _ _ _
    | some z =>
      obtain ⟨k,r⟩ := z
      have size := ok k r rfl
      dsimp only
      refine Clock.debit_agrees _ _ (by rw [Cache.load_cost]; omega) ?_
      exact timed_attempts a seed A slack m n N d k r _
        (Cache.load_matches blockCodec block_fits k.2) left _ (by rw [Cache.load_cost]; omega)
  · exact fun _ => Clock.stop_agrees _ _ _ _
  · rintro b _ left hit k r rfl
    exact selected_length a seed A slack m N d L p budget b k r left hit

theorem timed_cutoff (B : ℕ) (b : Word B) :
    ∃ used ≤ clockLimit N n L B, ∀ ticks,
      timed a seed A slack m n N d L p B b ticks =
        if used ≤ ticks then some (compact a seed A slack m n N d L p B b) else none :=
  timed_agrees a seed A slack m n N d L p budget B b

theorem timed_exact (B : ℕ) (b : Word B) (ticks : ℕ) (room : clockLimit N n L B ≤ ticks) :
    timed a seed A slack m n N d L p B b ticks = some (compact a seed A slack m n N d L p B b) := by
  obtain ⟨used,cap,eq⟩ := timed_cutoff a seed A slack m n N d L p budget B b
  rw [eq,ite_eq_left (cap.trans room)]

attribute [local irreducible] timed compact

theorem timed_success (room : N < Params.v1Modulus^5) (R : ℝ)
    (draws : (𝔼 w : World, (CheckpointBlockChosen.selected a seed A w m).2) ≤ R)
    (J : ℕ) (width : ∀ j, (supported (visited a seed A slack m) (pick a seed A slack m) j).card ≤ J)
    (B ticks : ℕ) (enoughTime : clockLimit N n L B ≤ ticks) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - siteLoss J N slack m n d L B R ≤
      𝔼 p : World, 𝔼 b, indicator (timed a seed A slack m n N d L p B b ticks).join.join.isSome := by
  simp only [fun p b => timed_exact a seed A slack m n N d L p budget B b ticks enoughTime,
    Option.join_some]
  exact site_success a seed A slack m n N d budget room R draws J width L B

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
