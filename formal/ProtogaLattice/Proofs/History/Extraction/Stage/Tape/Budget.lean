import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Chain

/-! # Tape widths before choosing a normalized extraction chain

HyperNova Lemma 18 and `Stage.next`. Each edge appends a fresh bit tape to the
existing product. The maximum uses the wire's encoder for each resulting type.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageTapeBudget

open Protocols.IVC FiniteStageChain

variable {T : Types}

def width (wire : StageWire T) (K : ℕ) : ℕ → (τ : Type) → [Fintype τ] → ℕ
  | 0, τ, _ => maxLength (wire.tape τ).encode
  | d+1, τ, _ => max (maxLength (wire.tape τ).encode)
      (Finset.univ.sup fun k : Fin (K+1) => width wire K d (τ × (Fin k.val → Bool)))

theorem root_le (wire : StageWire T) (K d : ℕ) (τ : Type) [Fintype τ] :
    maxLength (wire.tape τ).encode ≤ width wire K d τ := by
  cases d with
  | zero => rfl
  | succ => exact le_max_left _ _

theorem child_le (wire : StageWire T) (K d : ℕ) (τ : Type) [Fintype τ] (k : ℕ) (allowed : k ≤ K) :
    width wire K d (τ × (Fin k → Bool)) ≤ width wire K (d+1) τ := by
  let i : Fin (K+1) := ⟨k, Nat.lt_succ_of_le allowed⟩
  exact (Finset.le_sup (f := fun j : Fin (K+1) => width wire K d (τ × (Fin j.val → Bool)))
    (Finset.mem_univ i)).trans (le_max_right _ _)

inductive Path (K : ℕ) (τ : Type) : Type → ℕ → Prop
  | root : Path K τ τ 0
  | more {U : Type} [Fintype U] {n : ℕ} (prior : Path K τ U n) (k : ℕ) (allowed : k ≤ K) :
    Path K τ (U × (Fin k → Bool)) (n+1)

theorem Path.extend {K n : ℕ} {τ U : Type} [Fintype U] (path : Path K τ U n)
    (widths : List ℕ) (allowed : ∀ k ∈ widths, k ≤ K) :
    Path K τ (widths.foldl (fun parent k => parent × (Fin k → Bool)) U) (n+widths.length) := by
  induction widths generalizing U n with
  | nil => exact path
  | cons k ks ih =>
    have rest := ih (path.more k (allowed k List.mem_cons_self))
      (fun j hj => allowed j (List.mem_cons_of_mem k hj))
    simpa only [List.foldl_cons,List.length_cons,Nat.succ_add,Nat.add_succ] using rest

theorem subtree_le (wire : StageWire T) {K n : ℕ} {τ U : Type} [root : Fintype τ]
    (path : Path K τ U n) (d : ℕ) [leaf : Fintype U] :
    width wire K d U ≤ width wire K (n+d) τ := by
  revert leaf
  induction path generalizing d with
  | root =>
    intro leaf
    cases Subsingleton.elim leaf root
    simp
  | @more P finite m prior k allowed ih =>
    intro leaf
    cases Subsingleton.elim leaf (instFintypeProd P (Fin k → Bool))
    exact (child_le wire K d P k allowed).trans (by simpa only [Nat.succ_add,Nat.add_succ] using ih (d+1))

theorem path_le (wire : StageWire T) {K n d : ℕ} {τ U : Type} [Fintype τ] [Fintype U]
    (path : Path K τ U n) (depth : n ≤ d) :
    maxLength (wire.tape U).encode ≤ width wire K d τ := by
  obtain ⟨extra,rfl⟩ := Nat.exists_eq_add_of_le depth
  exact (root_le wire K extra U).trans (subtree_le wire path extra)

theorem encoded_le (wire : StageWire T) {K n d : ℕ} {τ U : Type} [Fintype τ] [Fintype U]
    (path : Path K τ U n) (depth : n ≤ d) (t : U) :
    ((wire.tape U).encode t).length ≤ width wire K d τ :=
  (length_le_max _ t).trans (path_le wire path depth)

/-- The parent and child encoders may receive the finite instances supplied by their stages. -/
theorem edge_inputs (wire : StageWire T) {K n d : ℕ} {τ U : Type} [Fintype τ] [Fintype U]
    (path : Path K τ U n) (k : ℕ) (allowed : k ≤ K) (depth : n+1 ≤ d)
    [Fintype (U × (Fin k → Bool))] :
    maxLength (wire.tape U).encode ≤ width wire K d τ ∧
    maxLength (wire.tape (U × (Fin k → Bool))).encode ≤ width wire K d τ :=
  ⟨path_le wire path (by omega), path_le wire (path.more k allowed) depth⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageTapeBudget
