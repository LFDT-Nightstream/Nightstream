import W24CreateChainCount
import W24PoseidonSearch

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive

open W24 (Steps)
open Starstream (Program Budget Packet reporter)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

/-- Charges after recovery. The segment fee includes reading one lane and
copying its record list. Delivery covers returning the three optional inputs. -/
structure Fees where
  pair : Compact.Collision.Fee
  segment : ℕ
  delivery : ℕ

def Fees.segmentTime (f : Fees) : ℕ := 3 * (f.segment + 1 + 1) + (f.delivery + 1)

variable {l : Ledger} (r : Registration l) (f : Fees)

private def readRequests (z : Packet r.protocol.registry) : Steps (Option Requests) :=
  (Steps.collect (fun i => Steps.paid f.segment (fun _ => requests r z i))
    none (List.finRange 3)).bind fun xs => Steps.paid f.delivery fun _ => some xs

private theorem readRequests_within (z : Packet r.protocol.registry) :
    (readRequests r f z).Within (some (requests r z)) f.segmentTime := by
  have rows := Steps.collect_within
    (read := fun i => Steps.paid f.segment (fun _ => requests r z i))
    (value := requests r z) (price := fun _ => f.segment + 1)
    (fun i => Steps.paid_within f.segment (fun _ => requests r z i)) none (List.finRange 3)
  simp only [List.mem_finRange, ite_true] at rows
  simp only [List.finRange, List.map_ofFn, Function.comp_def,
    List.sum_ofFn, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at rows
  exact rows.bind (Steps.paid_within f.delivery _)

variable {Seed : Type} (program : Program (Entry l) Seed) (prices : Budget)
  (s : W24.SetupVector) (coins : W24.Raw.Coins Seed)

private theorem report_within :
    (reporter r.protocol.registry program prices s coins).Within
      (recover r program prices s coins) prices.time := by
  have cost := Starstream.reporter_cost r.protocol.registry program prices s coins
  unfold recover
  rw [Steps.runFor_eq, ite_eq_left cost]
  exact ⟨rfl, cost⟩

def findPair : Steps (Option Compact.Collision.Pair) :=
  (reporter r.protocol.registry program prices s coins).bind fun
    | none => .done none
    | some z => Compact.Collision.metered r.protocol.registry z f.pair

def findSegments : Steps (Option Requests) :=
  (reporter r.protocol.registry program prices s coins).bind fun
    | none => .done none
    | some z => readRequests r f z

private theorem returned {z : Packet r.protocol.registry} (h : recover r program prices s coins = some z) :
    (reporter r.protocol.registry program prices s coins).runFor prices.time = some (some z) := by
  unfold recover at h
  generalize (reporter r.protocol.registry program prices s coins).runFor prices.time = v at *
  cases v with
  | none => contradiction
  | some out => exact congrArg some h

theorem findPair_within (measured : r.toPrograms.Measured) :
    (findPair r f program prices s coins).Within (collision r program prices s coins)
      (prices.time + f.pair.time) := by
  unfold findPair collision
  refine (report_within r program prices s coins).bind ?_
  cases h : recover r program prices s coins with
  | none => exact Steps.done_within _ _
  | some z =>
    exact Compact.Collision.metered_within r.protocol.registry z f.pair
      (r.reporter_chain_pairs measured program prices s coins z
        (returned r program prices s coins h))

theorem findSegments_within :
    (findSegments r f program prices s coins).Within (segments r program prices s coins)
      (prices.time + f.segmentTime) := by
  unfold findSegments segments
  refine (report_within r program prices s coins).bind ?_
  cases recover r program prices s coins with
  | none => exact Steps.done_within _ _
  | some z => exact readRequests_within r f z

def stopped {α : Type} (work : W24.Raw.Coins Seed → Steps (Option α)) (t : ℕ)
    (coins : W24.Raw.Coins Seed) := ((work coins).runFor t).join

private theorem stopped_eq {α : Type} {work : W24.Raw.Coins Seed → Steps (Option α)}
    {t : ℕ} {out : W24.Raw.Coins Seed → Option α}
    (bound : ∀ c, (work c).Within (out c) t) : stopped work t = out := by
  funext c
  unfold stopped
  rw [Steps.runFor_eq, ite_eq_left (bound c).2, (bound c).1]
  rfl

theorem stopped_pair (measured : r.toPrograms.Measured) :
    stopped (findPair r f program prices s) (prices.time + f.pair.time) =
      collision r program prices s :=
  stopped_eq (fun c => findPair_within r f program prices s c measured)

theorem stopped_segments :
    stopped (findSegments r f program prices s) (prices.time + f.segmentTime) =
      segments r program prices s :=
  stopped_eq (findSegments_within r f program prices s)

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.stopped_pair
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.stopped_segments
