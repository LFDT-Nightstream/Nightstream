import ProtogaLattice.Proofs.Nebula.Memory.Unified
import ProtogaLattice.Implementation.Nebula.Circuit.Joint

/-! # Joint histories with bounded initial and terminal openings -/

namespace ProtogaLattice.Protocols.Memory.Unified

open ProtogaLattice.Protocols.IVC

variable {σ : Type} {p : Geometry} {app : Transition σ}

def Bounded (p : Geometry) (m : Machine) : Prop :=
  ∀ i < p.cells, (m.memory i).value < 2 ^ 32

theorem Run.bounded {s t : σ} {m n : Machine} {trace}
    (run : Run p app s m trace t n) (initial : Bounded p m) : Bounded p n := by
  induction run with
  | nil => exact initial
  | step _ access _ ih =>
    obtain ⟨eq, valid⟩ := accessAll_eq_some access
    apply ih
    rw [eq]
    exact replay_values (fun a ha => (valid a ha).2.2.1) initial

theorem Holds.bounded {K : Type} [Field K] {w : Step σ} (h : Holds K p app w) :
    Bounded p w.before := by
  intro i lt
  refine (h.ranges (0, i, (w.before.memory i).value) ?_).2.2
  apply Multiset.mem_add.mpr
  apply Or.inl
  apply Multiset.mem_coe.mpr
  apply List.mem_append.mpr
  exact Or.inl (List.mem_map.mpr ⟨i, List.mem_range.mpr lt, rfl⟩)

variable {T : Types} {S : Scheme T} {K : Type} [Field K]
  {commit : σ × Image p → T.State} {read : T.Witness → Step σ}

theorem RefinesStep.bounded (refines : RefinesStep S commit read K app) {z : T.State}
    {ws : List T.Witness} (valid : S.ValidRun z ws) {w : T.Witness} (hw : w ∈ ws) :
    Bounded p (read w).before := by
  induction ws generalizing z with
  | nil => contradiction
  | cons a as ih =>
    rcases List.mem_cons.mp hw with rfl | rest
    · exact (refines.holds z w valid.1).bounded
    · exact ih valid.2 rest

local notation "Q" => Params.v1Modulus

/-- DR-038. The caller fixes the count, initial state and expected terminal opening.
    Timestamps are local to a step. Only the terminal values enter the claim. -/
structure Statement (a : ℕ) where
  geometry : Geometry
  aux : ℕ
  app : Transition (Fin a → Fin Q)
  steps : ℕ
  initial : Fin a → Fin Q
  memory : Machine
  initialBound : Bounded geometry memory
  final : Fin a → Fin Q
  values : Image geometry
  finalBound : ∀ i, values i < 2 ^ 32

namespace Statement

variable {a : ℕ} (J : Statement a)

def start := Exec.Memory.Joint.boundary J.geometry J.aux (J.initial, image J.geometry J.memory)

def finish := Exec.Memory.Joint.boundary J.geometry J.aux (J.final, J.values)

def Executes (trace : List (List (Option PortAccess))) : Prop :=
  trace.length = J.steps ∧ ∃ n, Run J.geometry J.app J.initial J.memory trace J.final n ∧
    image J.geometry n = J.values

variable {W : Type} (read : W → Step (Fin a → Fin Q)) (ws : List W)

/-- A prefix of the extracted history and a different opening from the next witness or
    the registered endpoint give two bounded inputs to the same four-word digest. -/
def Collision : Prop :=
  ∃ i s m other, i ≤ J.steps ∧
    Run J.geometry J.app J.initial J.memory ((ws.take i).map fun w => (read w).ports) s m ∧
    (ws[i]?.map (fun w => ((read w).input, image J.geometry (read w).before))).getD
      (J.final, J.values) = other ∧
    Bounded J.geometry m ∧ (∀ j, other.2 j < 2 ^ 32) ∧
    (s, image J.geometry m) ≠ other ∧
    Exec.Memory.Joint.boundary J.geometry J.aux (s, image J.geometry m) =
      Exec.Memory.Joint.boundary J.geometry J.aux other

theorem sound (S : Scheme T) (commit : (Fin a → Fin Q) × Image J.geometry → T.State)
    (bind : ∀ x y, commit x = commit y →
      Exec.Memory.Joint.boundary J.geometry J.aux x = Exec.Memory.Joint.boundary J.geometry J.aux y)
    (read : T.Witness → Step (Fin a → Fin Q)) (ws : List T.Witness)
    (fits : J.geometry.FitsWord Q) (refines : RefinesStep S commit read (ZMod Q) J.app)
    (length : ws.length = J.steps)
    (valid : S.ValidRun (commit (J.initial, image J.geometry J.memory)) ws)
    (last : ws.foldl S.step (commit (J.initial, image J.geometry J.memory)) =
      commit (J.final, J.values)) :
    J.Executes (ws.map fun w => (read w).ports) ∨ J.Collision read ws := by
  rcases run_sound S commit read fits refines valid with ⟨s,m,run,eq⟩ | ⟨i,s,m,w,atIndex,run,ne,eq⟩
  · by_cases same : (s, image J.geometry m) = (J.final, J.values)
    · obtain ⟨rfl, values⟩ := Prod.mk.inj same
      exact .inl ⟨(List.length_map ..).trans length, m, run, values⟩
    · refine .inr ⟨ws.length, s, m, (J.final, J.values), length.le, ?_, ?_,
        run.bounded J.initialBound, J.finalBound, same, bind _ _ (eq.symm.trans last)⟩
      · simpa using run
      · simp
  · have lt := (List.getElem?_eq_some_iff.mp atIndex).choose
    have bound := refines.bounded valid (List.mem_of_getElem? atIndex)
    refine .inr ⟨i, s, m, ((read w).input, image J.geometry (read w).before), by omega,
      run, ?_, run.bounded J.initialBound, fun j => bound j j.isLt, ne, bind _ _ eq⟩
    rw [atIndex]
    rfl

end Statement

end ProtogaLattice.Protocols.Memory.Unified
