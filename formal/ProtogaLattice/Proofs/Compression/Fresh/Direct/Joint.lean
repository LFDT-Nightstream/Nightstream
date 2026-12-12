import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows
import ProtogaLattice.Proofs.Compression.History.JointRegistration

/-!
# Joint application and memory at the direct one-step checkpoint

DR-034 and DR-038. Each compiled lane has one step. The direct assignment
opens the same endpoints as the registered joint statement.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.Joint

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Math
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.Circuit HeterogeneousFresh Lane.JointHistory
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2

section Base

variable {e k : ℕ} (b : Batch e k) (h : b.Fits)

def frame : LaneFrame k :=
  ⟨b.seed, fun _ => e, fun _ => b.h8, fun i => (b.jobs i).circuit, b.spans, h.layout⟩

abbrev lanes := (frame b h).toRegistered

def Good (ws : ∀ i, ((lanes b h).lane i).types.Witness) : Prop :=
  ∀ i, (b.jobs i).statement.Executes [(b.frame.project i (ws i)).ports] ∨
    (b.jobs i).statement.Collision (b.frame.project i) [ws i]

theorem pieces (one : ∀ i, b.counts i = 1)
    (ws : ∀ i, ((lanes b h).lane i).types.Witness)
    (valid : ∀ i, evidenceValid ((lanes b h).lane i).scheme (b.jobs i).statement.start
      (b.jobs i).statement.finish (.inl (ws i))) : Good b h ws := by
  intro i
  exact history (b.registered h i) (ws := [ws i])
    ⟨(one i).symm, ⟨(valid i).1, trivial⟩, (valid i).2⟩

theorem arity (i : Fin k) (t) (ht : t ∈ ((lanes b h).lane i).dk.cs.terms) :
    t.2.length ≤ 7 := by
  change t ∈ [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] at ht
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
  rcases ht with rfl | rfl | rfl <;> decide

end Base

structure Registered (draws : ℕ) where
  e : ℕ
  k : ℕ
  batch : Batch e k
  fits : batch.Fits
  one : ∀ i, batch.counts i = 1
  profile : DirectProfile (lanes batch fits).lane
  header : ∀ i, DirectProfile.DirectHeader ((lanes batch fits).lane i)
  aligned : ∀ i, (header i).z0 = (batch.jobs i).statement.start ∧
    (header i).zn = (batch.jobs i).statement.finish
  groups : ℕ
  split : RegisteredLanes.Grouping k groups
  degree : ∀ g, split.d g = 8
  size : ∀ g, split.n g + 8 + split.m g ≤ draws
  width : k + 5 + 2 ≤ draws
  packed : ∀ i, profile.chunkOffset i * 2 ^ profile.chunkVars + profile.directCols i ≤
    2 ^ profile.wVars
  support : RegisteredLanes.Supports (lanes batch fits) profile split

namespace Registered

variable {draws : ℕ} (r : Registered draws)

abbrev circuits := lanes r.batch r.fits
abbrev read := (frame r.batch r.fits).read

noncomputable abbrev batches := RegisteredLanes.batch r.circuits r.profile r.header r.split
noncomputable abbrev weights := RegisteredLanes.weights r.circuits r.profile r.split

noncomputable abbrev game :=
  r.circuits.openingGame r.profile r.batches r.split.group r.weights

def Extracted (W : ℕ → ZMod Q) : Prop :=
  Joined (fun i => (r.circuits.lane i).scheme) (Good r.batch r.fits)
    (r.profile.evidence r.read r.header W)

theorem rows :
    r.circuits.RowBinding r.profile r.header r.batches r.split.group r.weights :=
  RegisteredLanes.rowBinding _ _ _ _ (RegisteredLanes.packed_of_bounds _ _ r.packed) r.support

theorem extracted (W : ℕ → ZMod Q)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars) :
    r.Extracted W :=
  r.circuits.joined_of_cleared r.profile r.read r.header r.batches r.split.group r.weights
    (Good r.batch r.fits) (frame r.batch r.fits).circuitSound r.rows r.aligned
    (pieces r.batch r.fits r.one) W clear

def failed := r.circuits.OpeningFailed r.profile r.read r.header (Good r.batch r.fits)

theorem batchDegree (g : Fin r.groups) : (r.batches g).Degree :=
  RegisteredLanes.degree _ _ _ _ g (by rw [r.degree]; decide)
    (fun _ t ht => by rw [r.degree]; exact Nat.lt_succ_of_le (arity _ _ _ t ht))

theorem avoids : r.game.Avoids (fun o => ¬ r.failed (some o)) :=
  r.circuits.opening_avoids r.profile r.read r.header (Good r.batch r.fits)
    (frame r.batch r.fits).circuitSound r.batchDegree r.split.routes r.rows r.aligned
    (pieces r.batch r.fits r.one)

theorem density : r.game.DensityLe (draws / (Fintype.card E : ℝ)) := by
  have pos : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  refine r.circuits.opening_densityLe r.profile r.batchDegree ?_ ?_ ?_
  · intro g
    change 1 ≤ r.split.d g
    rw [r.degree]
    decide
  · intro g
    apply div_le_div_of_nonneg_right _ pos.le
    change ((r.split.n g + r.split.d g + r.split.m g : ℕ) : ℝ) ≤ draws
    rw [r.degree]
    exact_mod_cast r.size g
  · exact div_le_div_of_nonneg_right (by exact_mod_cast r.width) pos.le

def FalseClaim : Prop := ∃ i, ¬ ∃ trace, (r.batch.jobs i).statement.Executes trace

def Collision (W : ℕ → ZMod Q) : Prop :=
  let ev := r.profile.evidence r.read r.header W
  (∃ i w, ev i = .inl w ∧ (r.batch.jobs i).statement.Collision (r.batch.frame.project i) [w]) ∨
  ∃ i x y, ev i = .inr (x, y) ∧ x ≠ y ∧ (r.circuits.lane i).scheme.hash x =
    (r.circuits.lane i).scheme.hash y

theorem collision {W : ℕ → ZMod Q} (bad : r.FalseClaim) (found : r.Extracted W) :
    r.Collision W := by
  obtain ⟨i, absent⟩ := bad
  rcases found with ⟨ws, same, good⟩ | forged
  · exact Or.inl ⟨i, ws i, same i, (good i).resolve_left fun h => absent ⟨_, h⟩⟩
  · exact Or.inr forged

end Registered

variable {draws : ℕ}

abbrev Result (draws : ℕ) := RegisteredResult (Registered draws)

noncomputable def game (draws : ℕ) : Game (Result draws) := gameFor Registered.game

def Failure : Option (Result draws) → Prop := failureFor Registered.failed

theorem ideal (s : Strategy (Option (Result draws))) (queries : ℕ) :
    prob s (restore (game draws) queries []) Failure ≤
      queries * (draws / (Fintype.card E : ℝ)) := by
  have avoids : (game draws).Avoids fun out => ¬ Failure (some out) := by
    rintro (_ | r)
    · exact id
    · rw [avoids_bind]
      exact r.avoids.mono fun o ok => by
        cases o with
        | none => exact id
        | some _ => exact ok
  have density : (game draws).DensityLe (draws / (Fintype.card E : ℝ)) := by
    rintro (_ | r)
    · trivial
    · exact densityLe_bind r.density (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
        (fun _ _ => trivial)
  apply (prob_mono s _ ?_).trans (restore_sound _ s _ _ avoids density (by positivity) queries)
  rintro (_ | out) failure good
  · exact failure
  · exact good out rfl failure

def FalseClaim : Option (Result draws) → Prop
  | some (some (r, _)) => r.FalseClaim
  | _ => False

def Collision : Option (Result draws) → Prop
  | some (some (r, some W)) => r.Collision W
  | _ => False

theorem cover (o : Option (Result draws)) (bad : FalseClaim o) : Failure o ∨ Collision o := by
  classical
  rcases o with _ | (_ | ⟨r, _ | W⟩)
  · exact bad.elim
  · exact bad.elim
  · exact Or.inl (Or.inl rfl)
  by_cases found : r.Extracted W
  · exact Or.inr (r.collision bad found)
  · exact Or.inl (Or.inr ⟨W, rfl, found⟩)

/-- DR-034 checkpoint transfer for the one-step DR-038 relation. The checkpoint
break term is abstract. The last term is evidence from the extracted table. -/
theorem checkpoint {queries : ℕ} {Certificate Break : Type}
    (c : CheckpointOpening (game draws) queries Certificate Break) :
    @chance _ c.finite (fun t => FalseClaim (c.actual t)) ≤
      queries * (draws / (Fintype.card E : ℝ)) + (@chance _ c.finite c.Miss +
      @chance _ c.finite c.Collision) + @chance _ c.finite (fun t => Collision (c.actual t)) := by
  let _ := c.finite
  refine (Chain.chance_union _ (fun t => Failure (c.actual t)) _ (fun t => cover _)).trans ?_
  exact add_le_add_left ((c.win_le Failure (by exact id)).trans
    (add_le_add_left (ideal c.strategy queries) _)) _

end ProtogaLattice.Exec.IVC.DirectFresh.Joint
