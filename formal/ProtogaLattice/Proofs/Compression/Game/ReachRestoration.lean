import ProtogaLattice.Proofs.Compression.Game.Reach
import ProtogaLattice.Spec.Compression.Game.Restoration

/-! # Lifting an honest path to the state-restoration game -/

namespace ProtogaLattice.Compression.Game

open scoped Classical

variable {α : Type} {root node : Game α} {log : Log α} {P : α → Prop}
  {δ : ℝ} {n k q : ℕ}

namespace Reach

private structure Prefix (root node : Game α) (log : Log α) where
  lift : Pos node → Pos root
  node_eq : ∀ p, Pos.node root (lift p) = Pos.node node p
  walk_eq : ∀ log' : Log α, log ⊆ log' → ∀ p, walk log' root (lift p) = walk log' node p

private def Prefix.send {M : Type} [Nonempty M] {next : M → Game α}
    (pre : Prefix root (.recv M next) log) (m : M) :
    Prefix root (next m) log where
  lift p := pre.lift (some ⟨m,p⟩)
  node_eq p := pre.node_eq (some ⟨m,p⟩)
  walk_eq log' sub p := pre.walk_eq log' sub (some ⟨m,p⟩)

private def Prefix.receive {C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
    {next : C → Game α} (pre : Prefix root (.draw C bad next) log) (c : C) :
    Prefix root (next c) ((.draw C bad next,next c) :: log) where
  lift p := pre.lift (some ⟨c,p⟩)
  node_eq p := pre.node_eq (some ⟨c,p⟩)
  walk_eq log' sub p := by
    erw [pre.walk_eq log' (fun _ mem => sub (List.mem_cons_of_mem _ mem))]
    erw [walk,ite_eq_left (sub (by simp))]

private theorem finish {a : α} (pre : Prefix root (.pure a) log) (hit : P a)
    (pos : 0 ≤ δ) (q : ℕ) :
    Reach δ (restore root q log) (fun out => ∃ b, out = some b ∧ P b) q k := by
  induction q with
  | zero => exact ⟨pre.lift (),a,pre.walk_eq log (List.Subset.refl _) (),hit⟩
  | succ q ih =>
    refine ⟨pre.lift (),?_⟩
    dsimp only; erw [pre.node_eq]
    exact ih.widen pos (Nat.le_succ q) le_rfl

private theorem follow (h : Reach δ node P n k) (pos : 0 ≤ δ)
    (pre : Prefix root node log) (room : n ≤ q) :
    Reach δ (restore root q log) (fun out => ∃ a, out = some a ∧ P a) q k := by
  induction node generalizing n k log q with
  | pure a => exact finish pre h pos q
  | recv M next ih =>
    obtain ⟨m,ok⟩ := h
    exact ih m ok (pre.send m) room
  | draw C bad next ih =>
    obtain ⟨skip,m,l,lt,le,rate,ok⟩ := h
    cases q with
    | zero => omega
    | succ q =>
      refine ⟨pre.lift none,?_⟩
      dsimp only; erw [pre.node_eq]
      exact ⟨skip,q,l,Nat.lt_succ_self q,le,rate,fun c hc =>
        ih c (ok c hc) (pre.receive c) (by omega)⟩

theorem restored (h : Reach δ root P n k) (pos : 0 ≤ δ) (room : n ≤ q) :
    Reach δ (restore root q []) (fun out => ∃ a, out = some a ∧ P a) q k :=
  follow h pos ⟨id,fun _ => rfl,fun _ _ _ => rfl⟩ room

end Reach

end ProtogaLattice.Compression.Game
