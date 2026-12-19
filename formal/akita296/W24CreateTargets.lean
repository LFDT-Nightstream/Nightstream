import W24CreateSegments
import W24MemoryTarget
import W24PoseidonPair
import W24FixedGame

set_option autoImplicit false
set_option maxRecDepth 2048
set_option maxHeartbeats 180000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Exec.Memory
open Starstream (Program Budget Packet reporter)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

def measuredGeometry (c : Fin 3) : Protocols.Memory.Geometry :=
  if c = 2 then Params.interleaving else Params.WasmSize.small.geometry

noncomputable section

variable {l : Ledger}

def Programs.Measured (p : Programs l) : Prop :=
  ∀ c, (p.run c).plan.toGeometry = measuredGeometry c

namespace Primitive

open Round.Target (Input Relation challenge)

abbrev Requests := Fin 3 → Option Input

def Hit (xs : Requests) : Prop :=
  ∃ c x, xs c = some x ∧ Relation x (challenge x)

variable (r : Registration l)

def requests (z : Packet r.protocol.registry) : Requests := fun c =>
  (Round.targets (z.2 c)).head?.map fun v =>
    ⟨(r.run c).plan.toGeometry, v.openTs, v.records⟩

private theorem head_of_mem {α : Type} {x : α} {xs : List α} (h : x ∈ xs)
    (le : xs.length ≤ 1) : xs.head? = some x := by
  cases xs with
  | nil => contradiction
  | cons y ys =>
    have empty : ys = [] := List.length_eq_zero_iff.mp (by simpa using le)
    subst ys
    simp only [List.mem_singleton] at h
    rw [h, List.head?_cons]

private theorem gate (measured : r.toPrograms.Measured) (c : Fin 3) :
    (r.run c).plan.FitsWord fieldModulus ∧
      (r.run c).plan.maxTuples ^ 3 * 2 ^ 150 ≤ fieldModulus ^ 3 := by
  rw [measured c, measuredGeometry]
  split <;> decide +kernel

theorem requests_hit (measured : r.toPrograms.Measured) (z : Packet r.protocol.registry)
    (limit : ∀ c, (Round.targets (z.2 c)).length ≤ 1) (h : Compact.eta r.protocol.registry z) :
    Hit (requests r z) := by
  obtain ⟨c, v, mem, eligible, bad⟩ :=
    Compact.etaHit (r.protocol.registry z.1).registered z.2 h
  obtain ⟨u, inside, same⟩ := List.mem_map.mp mem
  have eq : u = v := (Prod.mk.inj same).1
  subst u
  refine ⟨c, ⟨(r.run c).plan.toGeometry, v.openTs, v.records⟩, ?_, ?_⟩
  · exact Option.map_eq_some_iff.mpr ⟨v, head_of_mem inside (limit c), rfl⟩
  · exact Round.Target.reduce (r.run c).plan v eligible bad (r.run c).planValid (gate r measured c)

variable {Seed : Type} (program : Program (Entry l) Seed) (prices : Budget) (s : W24.SetupVector)

def recover (coins : W24.Raw.Coins Seed) : Option (Packet r.protocol.registry) :=
  ((reporter r.protocol.registry program prices s coins).runFor prices.time).join

def segments (coins : W24.Raw.Coins Seed) : Option Requests :=
  (recover r program prices s coins).map (requests r)

def collision (coins : W24.Raw.Coins Seed) : Option Compact.Collision.Pair :=
  (recover r program prices s coins).bind (Compact.Collision.solve r.protocol.registry)

private theorem recovered (coins : W24.Raw.Coins Seed) (z : Packet r.protocol.registry)
    (returned : (reporter r.protocol.registry program prices s coins).runFor prices.time =
      some (some z)) : recover r program prices s coins = some z :=
  congrArg Option.join returned

variable [Fintype Seed]

def success {α : Type} (out : W24.Raw.Coins Seed → Option α) (win : α → Prop) [DecidablePred win] : ℝ :=
  𝔼 coins : W24.Raw.Coins Seed, if ∃ x, out coins = some x ∧ win x then (1 : ℝ) else 0

private theorem indicator_le {a b : Prop} [Decidable a] [Decidable b] (h : a → b) :
    (if a then (1 : ℝ) else 0) ≤ if b then 1 else 0 := by
  split_ifs with ha hb
  · exact le_rfl
  · exact (hb (h ha)).elim
  · exact zero_le_one
  · exact le_rfl

theorem eta_le (measured : r.toPrograms.Measured) :
    Starstream.AtSetup.game r.protocol.registry program prices s (Compact.eta r.protocol.registry) ≤
      success (segments r program prices s) Hit := by
  unfold Starstream.AtSetup.game success
  refine Finset.expect_le_expect fun coins _ => @indicator_le _ _ _ _ ?_
  rintro ⟨z, returned, hit⟩
  refine ⟨requests r z, Option.map_eq_some_iff.mpr
    ⟨z, recovered r program prices s coins z returned, rfl⟩, ?_⟩
  exact requests_hit r measured z (r.reporter_targets_le_one program prices s coins z returned) hit

theorem collision_le (test : Packet r.protocol.registry → Prop)
    (hit : ∀ z, test z → Compact.lane r.protocol.registry z ∨ Compact.state r.protocol.registry z ∨
      Compact.chain r.protocol.registry z) :
    Starstream.AtSetup.game r.protocol.registry program prices s test ≤
      success (collision r program prices s) Compact.Collision.Pair.Wins := by
  unfold Starstream.AtSetup.game success
  refine Finset.expect_le_expect fun coins _ => @indicator_le _ _ _ _ ?_
  rintro ⟨z, returned, won⟩
  obtain ⟨p, found, wins⟩ := (Compact.Collision.solve_iff r.protocol.registry z).mpr (hit z won)
  exact ⟨p, Option.bind_eq_some_iff.mpr ⟨z, recovered r program prices s coins z returned, found⟩, wins⟩

end Primitive
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.requests_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.eta_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.collision_le
