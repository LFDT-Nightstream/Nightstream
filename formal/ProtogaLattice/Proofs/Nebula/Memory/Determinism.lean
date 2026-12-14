import ProtogaLattice.Proofs.Nebula.Memory.Unified

/-! # DR-038. Determinism of memory from ordered requests -/

namespace ProtogaLattice.Protocols.Memory.Unified

variable {σ K : Type} [Field K] {p : Geometry} {app : Transition σ}

/-- Operation requested by the application, omitting the value read. -/
def request (a : PortAccess) : Bool × ℕ × Option ℕ :=
  (a.isRam, a.addr, if a.isWrite then some a.vw else none)

theorem sameAccess {m n k : Machine} {a b : PortAccess}
    (ha : access p m a = some n) (hb : access p m b = some k)
    (eq : request a = request b) : a = b := by
  unfold access at ha hb
  split at ha <;> [rename_i ah; contradiction]
  split at hb <;> [rename_i bh; contradiction]
  obtain ⟨⟨_, _, _, ar, _⟩, av⟩ := ah
  obtain ⟨⟨_, _, _, br, _⟩, bv⟩ := bh
  rcases a with ⟨wa, ra, ia, va, ua⟩
  rcases b with ⟨wb, rb, ib, vb, ub⟩
  cases wa <;> cases wb <;> simp [request] at eq
  all_goals
    simp [PortAccess.globalIndex] at av bv ar br
    obtain ⟨rfl, rfl, rest⟩ := eq
    grind

theorem sameAccesses {m n k : Machine} {xs ys : List PortAccess}
    (hx : accessAll p m xs = some n) (hy : accessAll p m ys = some k)
    (eq : xs.map request = ys.map request) : xs = ys := by
  induction xs generalizing m ys with
  | nil => simpa using eq
  | cons a xs ih =>
    cases ys with
    | nil => simp at eq
    | cons b ys =>
      simp only [List.map_cons, List.cons.injEq] at eq
      have unfold (c : PortAccess) (cs : List PortAccess) :
          accessAll p m (c :: cs) = (access p m c).bind fun d => accessAll p d cs := rfl
      rw [unfold, Option.bind_eq_some_iff] at hx hy
      obtain ⟨i, hi, tx⟩ := hx
      obtain ⟨j, hj, ty⟩ := hy
      cases sameAccess hi hj eq.1
      rw [hi] at hj
      cases Option.some.inj hj
      exact congrArg (List.cons a) (ih tx ty eq.2)

def activePorts (ports : List (Option PortAccess)) := ports.filterMap id

/-- Any two covered steps from equal images with the same requests
give the same reads and final image. This requires packing to fit the field characteristic. -/
theorem Covered.deterministic {q : ℕ} [CharP K q] (fits : p.FitsWord q)
    {x y : Step σ} (hx : Covered K p app x) (hy : Covered K p app y)
    (before : image p x.before = image p y.before)
    (requests : (activePorts x.ports).map request = (activePorts y.ports).map request) :
    activePorts x.ports = activePorts y.ports ∧
    image p x.after = image p y.after := by
  obtain ⟨m, a, im⟩ := covered_step_sound fits hx before
  obtain ⟨n, b, jn⟩ := covered_step_sound fits hy (real := y.before) rfl
  have ports := sameAccesses a b requests
  refine ⟨ports, ?_⟩
  rw [ports, b] at a
  cases Option.some.inj a
  exact im.symm.trans jn

/-- Given the initial machine and the per-step requests, successful runs agree on
all active accesses and the final machine, even with different application states. -/
theorem Run.deterministic {s t u v : σ} {m n n' : Machine} {xs ys : List (List (Option PortAccess))}
    (h : Run p app s m xs t n) (h' : Run p app u m ys v n')
    (same : xs.map (fun ps => (activePorts ps).map request) =
            ys.map (fun ps => (activePorts ps).map request)) :
    xs.map activePorts = ys.map activePorts ∧ n = n' := by
  induction h generalizing u ys with
  | nil =>
    cases h' with
    | nil => exact ⟨rfl, rfl⟩
    | step => simp at same
  | step _ a _ ih =>
    cases h' with
    | nil => simp at same
    | step _ b tail =>
      simp only [List.map_cons, List.cons.injEq] at same ⊢
      have ports := sameAccesses a b same.1
      rw [ports, b] at a
      cases Option.some.inj a
      obtain ⟨rest, last⟩ := ih tail same.2
      exact ⟨⟨ports, rest⟩, last⟩

end ProtogaLattice.Protocols.Memory.Unified
