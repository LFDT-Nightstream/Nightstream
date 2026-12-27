import ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
import ProtogaLattice.Proofs.Nebula.Circuit.JointLane
import ProtogaLattice.Proofs.Nebula.Memory.JointStatement

/-! # DR-040. A committed RAM run with an authenticated terminal opening -/

namespace ProtogaLattice.Exec.Memory.Joint.Committed

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory Unified
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC Endpoints

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
  {p : Geometry} (prog : Program) (rom : Rom p) (spans : List Span)

theorem refines (bounds : GeometryBounds p) :
    RefinesStep (v1LaneIVC h8 seed (block prog rom) spans).scheme
      (commit prog rom) (read prog rom) (ZMod Q) (prog.step p) where
  holds _ _ valid := (block_sound (prog := prog) (rom := rom) bounds valid).1
  opens _ _ valid := (block_sound (prog := prog) (rom := rom) bounds valid).2.1
  closes _ _ valid := (block_sound (prog := prog) (rom := rom) bounds valid).2.2

theorem complete (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    (layout : V1LaneFits h8 (block prog rom) spans) (sized : (block prog rom).FitsSpans spans)
    {s t : Fin prog.width → F} {m n : Machine} {trace : List (List (Option PortAccess))}
    (initial : Bounded p m) (same : Matches rom m)
    (run : Run p (prog.step p) s m trace t n) (cap : trace.length ≤ 64) :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    let start := commit prog rom (s,image p m)
    ∃ ws : List X.types.Witness, ws.map (fun a => (read prog rom a).ports) = trace ∧
      X.scheme.Accepts X.finalCheck ⟨trace.length,start,opening prog rom (commitment p (image p n)) t,
        X.prove (v1LaneLayout h8 seed (block prog rom) spans) start ws⟩ := by
  have realizes : RealizesStep (v1LaneIVC h8 seed (block prog rom) spans).scheme
      (commit prog rom) (read prog rom) (ZMod Q) (prog.step p) (Matches rom) :=
    fun _ valid fixed => block_complete bounds fits valid fixed
  exact accepted_prefix _ _ _ (v1Lane_complete h8 seed (block prog rom) spans layout sized).1
    bounds.room realizes (matches_preserved p rom) initial same (trace_width p prog run) run cap

def InnerCollision (p : Geometry) (a b : Image p) : Prop :=
  ramWords p a ≠ ramWords p b ∧ commitment p a = commitment p b

def OuterCollision (a b : Root) (s t : Fin prog.width → F) : Prop :=
  (header prog rom ++ List.ofFn a ++ List.ofFn s ≠ header prog rom ++ List.ofFn b ++ List.ofFn t) ∧
    opening prog rom a s = opening prog rom b t

private theorem outer_collision {a b : Root} {s t : Fin prog.width → F}
    (ne : ¬ (s = t ∧ a = b)) (eq : opening prog rom a s = opening prog rom b t) :
    OuterCollision prog rom a b s t := by
  refine ⟨fun same => ne ?_,eq⟩
  rw [List.append_assoc,List.append_assoc] at same
  obtain ⟨first,last⟩ := List.append_inj (List.append_cancel_left same) (by simp only [List.length_ofFn])
  exact ⟨List.ofFn_injective last,List.ofFn_injective first⟩

private theorem image_eq {m n : Machine} (left : Bounded p m) (right : Bounded p n)
    (a : Matches rom m) (b : Matches rom n)
    (eq : ramWords p (image p m) = ramWords p (image p n)) : image p m = image p n := by
  funext i
  by_cases h : i.val < p.romSize
  · exact (a ⟨i,h⟩).trans (b ⟨i,h⟩).symm
  have lt : i.val - p.romSize < p.ramSize := by
    have hi : i.val < p.romSize + p.ramSize := i.isLt
    omega
  have same := congrArg (fun xs => xs.getD (i.val - p.romSize) 0) eq
  simp only [List.getD_eq_getElem _ _ (show i.val - p.romSize <
    (ramWords p (image p m)).length by rw [ramWords_length]; exact lt),
    List.getD_eq_getElem _ _ (show i.val - p.romSize <
    (ramWords p (image p n)).length by rw [ramWords_length]; exact lt)] at same
  simp only [ramWords,List.getElem_map,List.getElem_drop,List.getElem_ofFn,
    Nat.add_sub_of_le (Nat.le_of_not_lt h)] at same
  exact natWord_injective ((left _ i.isLt).trans (by decide))
    ((right _ i.isLt).trans (by decide)) same

private theorem run_matches {s t : Fin prog.width → F} {m n : Machine} {trace}
    (run : Run p (prog.step p) s m trace t n) (same : Matches rom m) : Matches rom n := by
  induction run with
  | nil => exact same
  | step _ access _ ih => exact ih (matches_preserved p rom access same)

def Collision {W : Type} (decode : W → Step (Fin prog.width → F))
    (s : Fin prog.width → F) (m : Machine) (ws : List W) (t : Fin prog.width → F) (ram : Root) : Prop :=
  ∃ i u n, i ≤ ws.length ∧
    Run p (prog.step p) s m ((ws.take i).map fun a => (decode a).ports) u n ∧
    match ws[i]? with
    | none => OuterCollision prog rom (commitment p (image p n)) ram u t
    | some w =>
      let other := image p (decode w).before
      InnerCollision p (image p n) other ∨
        OuterCollision prog rom (commitment p (image p n)) (commitment p other) u (decode w).input

theorem sound (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    {s : Fin prog.width → F} {m : Machine} (initial : Bounded p m) (same : Matches rom m) :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    let start := commit prog rom (s,image p m)
    ∀ (ws : List X.types.Witness) (t : Fin prog.width → F) (ram : Root),
      X.scheme.ValidRun start ws → ws.foldl X.scheme.step start = opening prog rom ram t →
      (∃ n, Run p (prog.step p) s m (ws.map fun a => (read prog rom a).ports) t n ∧
        commitment p (image p n) = ram) ∨
      Collision prog rom (W := X.types.Witness) (read prog rom) s m ws t ram := by
  intro X start ws t ram valid finish
  have ref := refines h8 seed prog rom spans bounds
  rcases run_sound X.scheme (commit prog rom) (read prog rom) fits ref valid with
    ⟨u,n,run,eq⟩ | ⟨i,u,n,w,atIndex,run,ne,eq⟩
  · by_cases agree : u = t ∧ commitment p (image p n) = ram
    · exact .inl ⟨n,agree.1 ▸ run,agree.2⟩
    refine .inr ⟨ws.length,u,n,le_rfl,by simpa using run,?_⟩
    rw [List.getElem?_eq_none le_rfl]
    exact outer_collision prog rom agree (eq.symm.trans finish)
  · have lt := (List.getElem?_eq_some_iff.mp atIndex).choose
    refine .inr ⟨i,u,n,lt.le,run,?_⟩
    rw [atIndex]
    let other := image p (read prog rom w).before
    by_cases agree : u = (read prog rom w).input ∧ commitment p (image p n) = commitment p other
    · refine Or.inl ⟨fun equal => ne (Prod.ext agree.1 ?_),agree.2⟩
      exact image_eq rom (run.bounded initial) (ref.bounded valid (List.mem_of_getElem? atIndex))
        (run_matches prog rom run same) (matches_rom w) equal
    · exact Or.inr (outer_collision prog rom agree eq)

end ProtogaLattice.Exec.Memory.Joint.Committed
