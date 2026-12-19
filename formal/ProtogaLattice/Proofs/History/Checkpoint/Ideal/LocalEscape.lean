import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalIndex

/-! # Detect exactly the fresh forward replies with a known capacity -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.LocalIndex
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

variable {R C : Type} {M K w v : ℕ} (codec : Fin M ≃ R × C) (fit : M ≤ 2^w)
  (cap : Fin K ≃ C) (small : K ≤ 2^v) [DecidableEq C] (root : C)

def check (i : Index R C) (x y : R × C) : Bool × ℕ :=
  let old := i.replies.read (Cache.path codec fit x)
  let known := i.capacities.read (Cache.path cap small y.2)
  (old.1.isNone && (known.1.isSome || decide (y.2 = x.2) || decide (y.2 = root)),old.2+known.2+2)

def scan (i : Index R C) : Hist (R × C) → Index R C × Bool × ℕ
  | [] => (i,false,0)
  | (x,y)::xs =>
    let bad := check codec fit cap small root i x y
    let saved := insert codec fit cap small i x y
    let rest := scan saved.1 xs
    (rest.1,bad.1 || rest.2.1,bad.2+saved.2+rest.2.2)

def entryCost (w v : ℕ) := 3*(w+1) + 5*(v+1) + 2

theorem scan_cost (i : Index R C) (xs : Hist (R × C)) :
    (scan codec fit cap small root i xs).2.2 ≤ entryCost w v * xs.length := by
  induction xs generalizing i with
  | nil => simp [scan]
  | cons e xs ih =>
    obtain ⟨x,y⟩ := e
    simp only [scan,check,insert_cost,List.length_cons,Nat.mul_succ,Nat.add_comm (_ * xs.length)]
    apply Nat.add_le_add _ (ih _)
    have a := Cache.read_cost codec fit i.replies x
    have b := Cache.read_cost cap small i.capacities y.2
    unfold entryCost
    omega

variable [DecidableEq R] [Fintype R] [Fintype C] (p : Equiv.Perm (R × C))
variable {i : Index R C} {h : Hist (R × C)} (ok : Matches codec fit cap small p i h)
  (ag : RoK.Agrees p h)
include ag

theorem known_cap (x y : R × C) :
    y ∈ RoK.capEsc {root} h (.inl x) ↔
      (∃ e ∈ h, e.1.2 = y.2 ∨ e.2.2 = y.2) ∨ y.2 = x.2 ∨ y.2 = root := by
  simp only [RoK.capEsc,Finset.mem_filter,Finset.mem_univ,true_and]
  constructor
  · intro m
    simp only [RoK.knownCaps,Finset.mem_union,Finset.mem_image,Finset.mem_insert,
      Finset.mem_singleton,RoK.PermQuery.cap] at m
    rcases m with ((⟨u,hu,eq⟩|⟨z,⟨u,hu,rfl⟩,eq⟩)|other)
    · obtain ⟨e,he,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hu)
      exact Or.inl ⟨e,he,Or.inl eq⟩
    · rw [← (RoK.agrees_iff_eqOn ag p).mp ag u hu] at eq
      obtain ⟨e,he,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hu)
      rw [ag e he] at eq
      exact Or.inl ⟨e,he,Or.inr eq⟩
    · exact Or.inr other
  · intro m
    by_contra no
    obtain ⟨a,b,c⟩ := RoK.not_mem_knownCaps ag no
    rcases m with ⟨e,he,hx|hy⟩|hx|hy
    · exact (c e he).1 hx
    · exact (c e he).2 hy
    · exact b hx
    · exact a (Finset.mem_singleton.mpr hy)

include ok
theorem check_iff (x y : R × C) :
    (check codec fit cap small root i x y).1 = true ↔
      ¬ RoK.PermQuery.Known h (.inl x) ∧ y ∈ RoK.capEsc {root} h (.inl x) := by
  rw [known_cap root p ag]
  simp only [check,Bool.and_eq_true,Bool.or_eq_true,decide_eq_true_eq,ok.seen,
    ok.reply,RoK.PermQuery.Known,or_assoc]
  split <;> simp_all

def entries (xs : Hist (R × C)) : List (RoK.PermQuery (R × C) × R × C) :=
  xs.map fun e => (.inl e.1,e.2)

theorem scan_spec (xs : Hist (R × C)) (valid : RoK.Agrees p xs) :
    let out := scan codec fit cap small root i xs
    Matches codec fit cap small p out.1 (xs.reverse ++ h) ∧
      (out.2.1 = true ↔ RoK.TraceEscapes (RoK.capEsc {root}) h (entries xs)) := by
  induction xs generalizing i h with
  | nil => simp [scan,entries,RoK.TraceEscapes,ok]
  | cons e xs ih =>
    obtain ⟨x,y⟩ := e
    obtain ⟨eq,prior⟩ := RoK.agrees_cons.mp valid
    change p x = y at eq
    subst y
    have step := ih (insert_matches codec fit cap small p ok x) (RoK.agrees_cons.mpr ⟨rfl,ag⟩) prior
    simp only [scan,List.reverse_cons,List.append_assoc,List.singleton_append,Bool.or_eq_true,
      check_iff codec fit cap small root p ok ag,entries,List.map_cons,RoK.TraceEscapes,RoK.PermQuery.reveal]
    exact step.imp id (fun law => or_congr_right law)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.LocalIndex
