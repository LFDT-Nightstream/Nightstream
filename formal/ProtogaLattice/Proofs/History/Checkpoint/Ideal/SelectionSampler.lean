import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionPublic
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionAttempts

/-! # A single request allowance for public selection, all retries and row reading -/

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

def indexedLimit (N n L B : ℕ) := 4100*N + n + 6413 * L + bitReserve B

noncomputable def startAfter : Option VisitKey → Demand (Coin slack) Block (Option (VisitKey × Reply a seed)) m
  | none => .pure none
  | some k => (readingPlan a seed A slack m).map fun y => some (k,y)

noncomputable def indexedSampler : Reader (Option (ReturnProof a seed)) :=
  publicSelection cc p (fun
    | some (some (k,r),left) =>
      let base := Cache.load blockCodec block_fits k.2
      debit base.2 fun _ => indexedAttempts a seed A slack m N d k r base.1 n left
    | _ => Clock.stop none)
    (startAfter a seed A slack m) (pricedSelection a seed A) L

theorem public_projection :
    Demand.thenDo (Prod.fst <$> pricedSelection a seed A) (startAfter a seed A slack m) =
      originalPlan a seed A slack m := by
  rw [selection_projection,originalPlan]
  apply congrArg (Demand.thenDo _)
  funext key
  cases key <;> rfl

attribute [local irreducible] startAfter indexedAttempts pricedSelection attempts

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem indexed_agrees :
    Agrees cc pc (indexedSampler a seed A slack m n N d L p)
      (requests a seed A slack m n N d L p) (4100*N + n + 6413 * L) := by
  rw [indexedSampler,requests,← public_projection]
  refine public_selection cc pc p _ _ _ (4100*N + n)
    (fun x => ∀ k r, x = some (k,r) → k.2.length ≤ N)
    ?_ ?_ _ L _ 0 (selection_funded a seed A) le_rfl ?_
  · intro x left i ok room
    cases x with
    | none => exact Clock.stop_agrees _ _ _ _
    | some z =>
      obtain ⟨k,r⟩ := z
      have size := ok k r rfl
      dsimp only
      refine Clock.debit_agrees _ _ (by rw [Cache.load_cost]; omega) ?_
      exact indexed_attempts a seed A slack m n N d k r _
        (Cache.load_matches blockCodec block_fits k.2) left _ (by rw [Cache.load_cost]; omega)
  · exact fun _ => Clock.stop_agrees _ _ _ _
  · rintro b _ left hit k r rfl
    rw [public_projection] at hit
    exact selected_length a seed A slack m N d L p budget b k r left hit

theorem indexed_cutoff (B : ℕ) (b : Word B) :
    ∃ used ≤ indexedLimit N n L B, ∀ ticks,
      indexedSampler a seed A slack m n N d L p B b ticks =
        if used ≤ ticks then some (compact a seed A slack m n N d L p B b) else none :=
  indexed_agrees a seed A slack m n N d L p budget B b

theorem indexed_exact (B : ℕ) (b : Word B) (ticks : ℕ) (room : indexedLimit N n L B ≤ ticks) :
    indexedSampler a seed A slack m n N d L p B b ticks = some (compact a seed A slack m n N d L p B b) := by
  obtain ⟨used,cap,eq⟩ := indexed_cutoff a seed A slack m n N d L p budget B b
  rw [eq,ite_eq_left (cap.trans room)]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
