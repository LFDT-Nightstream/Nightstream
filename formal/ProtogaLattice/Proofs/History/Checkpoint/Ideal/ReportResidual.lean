import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportAutomaton

/-! # Merge prefixes with identical future reports and retain one empty state -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

namespace Residual
abbrev Bits := List Bool
abbrev Response := Bits → Bits
def silent : Response := fun _ => []

variable {τ : Type} [Fintype τ] (input : τ → Bits) (out : Response)

noncomputable def support := (univ.image input).filter fun xs => out xs ≠ []
noncomputable def live := (support input out).biUnion fun xs => xs.inits.toFinset

noncomputable def response (xs : Bits) := if xs ∈ support input out then out xs else []

noncomputable def suffix (xs : Bits) : Response := fun ys => response input out (xs ++ ys)

noncomputable def states := insert silent ((live input out).image (suffix input out))

theorem generated (t : τ) : response input out (input t) = out (input t) := by
  by_cases h : out (input t) = []
  · simp [response,h]
  exact ite_eq_left (mem_filter.mpr ⟨mem_image_of_mem input (mem_univ t),h⟩)

theorem prefix_live {xs ys : Bits} (hit : response input out (xs ++ ys) ≠ []) :
    xs ∈ live input out := by
  have mem : xs ++ ys ∈ support input out := by
    by_contra h
    exact hit (ite_eq_right h)
  exact mem_biUnion.mpr ⟨xs ++ ys,mem,List.mem_toFinset.mpr ((List.mem_inits _ _).mpr ⟨ys,rfl⟩)⟩

theorem suffix_mem (xs : Bits) : suffix input out xs ∈ states input out := by
  by_cases h : xs ∈ live input out
  · exact mem_insert_of_mem (mem_image_of_mem _ h)
  have eq : suffix input out xs = silent := by
    funext ys
    exact not_ne_iff.mp fun bad => h (prefix_live input out (ys := ys) bad)
  rw [eq]
  exact mem_insert_self _ _

abbrev State := ↥(states input out)

noncomputable def start : State input out := ⟨suffix input out [],suffix_mem input out []⟩

def shift (f : Response) (b : Bool) : Response := fun ys => f (b :: ys)

theorem shift_mem (q : State input out) (b : Bool) : shift q.val b ∈ states input out := by
  obtain ⟨f,h⟩ := q
  rcases mem_insert.mp h with rfl | h
  · exact mem_insert_self _ _
  obtain ⟨xs,_,rfl⟩ := mem_image.mp h
  have eq : shift (suffix input out xs) b = suffix input out (xs ++ [b]) := by
    funext ys
    simp only [shift,suffix,List.append_assoc,List.singleton_append]
  exact eq.symm ▸ suffix_mem input out (xs ++ [b])

noncomputable def step (q : State input out) (b : Bool) : State input out :=
  ⟨shift q.val b,shift_mem input out q b⟩

def emit (q : State input out) : Bits := q.val []

theorem fold (xs ys : Bits) (q : State input out) :
    (xs.foldl (step input out) q).val ys = q.val (xs ++ ys) := by
  induction xs generalizing q with
  | nil => rfl
  | cons x xs ih => exact ih (step input out q x)

theorem output (t : τ) :
    emit input out ((input t).foldl (step input out) (start input out)) = out (input t) := by
  rw [emit,fold,List.append_nil]
  exact generated input out t

noncomputable def control := Scanner.price (emit input out)

theorem machine [Nonempty τ] (U : ℕ) (mean : (𝔼 t, ((input t).length:ℝ)) ≤ U) :
    Nonempty (ObservedMachine ⟨control input out,U+1⟩ input (out ∘ input)) := by
  have run := Scanner.observed (start input out) (step input out) (emit input out) input U mean
  have eq : (fun t => emit input out ((input t).foldl (step input out) (start input out))) =
      out ∘ input := funext (output input out)
  rw [eq] at run
  exact run

end Residual
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
