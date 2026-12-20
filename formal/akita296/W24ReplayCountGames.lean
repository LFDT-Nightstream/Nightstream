import W24ReplayCount

/-! Exact counts for successful games. Based on SuperNeo #296, 68b0b0d,
`Replay.JoinCount.DrawsLe` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section

namespace DrawCount

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]

theorem tree {γ : Type} (leaf μ : ℕ) (w : Table)
    (last : ℕ → (ℕ → E) → List E → E → Game (Option γ)) {count : ℕ}
    (ends : ∀ n weights point v, Success (last n weights point v) count) :
    ∀ (arities : List ℕ) (nodes : ℕ) (weights : ℕ → E) (point : List E) (v : E),
      Success (rangeTree leaf μ w last arities nodes weights point v) (treeDraws μ count arities)
  | [], _, _, _, _ => ends _ _ _ _
  | a :: rest, _, _, point, v => by
    rw [rangeTree, treeDraws, Nat.add_comm]
    refine allBind (equality _ _ _ point μ [] v) (fun _ _ => ?_)
    exact branch ⟨Nat.succ_pos _, fun _ => tree leaf μ w last ends rest _ _ _ _⟩ reject

theorem leaf (degree μ : ℕ) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (nodes : ℕ) (weights : ℕ → E) (point : List E) (v : E) :
    Success (leafStage degree μ support w nodes weights point v) μ := by
  unfold leafStage
  exact allBind (m := 0) (equality _ _ _ point μ [] v) fun _ _ => branch (pure _) reject

theorem range (b μ : ℕ) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (point : List E) : Success (rangeCheck b μ support w point) (rangeDraws μ b) :=
  tree _ μ w _ (leaf _ μ support w) _ _ _ _ _

theorem normLeaf (degree μ limit : ℕ) (kernel : ℕ → ℕ → Zq) (support : ℕ → Prop)
    [DecidablePred support] (w : Table) (nodes : ℕ) (weights : ℕ → E) (point : List E) (v : E) :
    Success (normLeafStage degree μ limit kernel support w nodes weights point v) (μ + 1) := by
  unfold normLeafStage
  refine fun _ => branch ⟨Nat.succ_pos _, fun _ => ?_⟩ reject
  exact successBind (m := 0) (extra _ _ _ μ [] _) rfl fun _ _ => branch (pure _) reject

theorem fused (μ : ℕ) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (weight : ℕ → E) (target : E) (r : List E) (v ζ γ : E) :
    Success (fusedCheck μ support w weight target r v ζ γ) μ := by
  unfold fusedCheck
  exact successBind (m := 0) (plain _ _ μ [] _) rfl fun _ _ => branch (pure _) reject

omit [DecidableEq E] [Algebra Zq E] in
theorem binary {γ : Type} (bin : Bool) (bad : Finset E) {next : E → Game (Option γ)} {n : ℕ}
    (ends : ∀ ζ, Success (next ζ) n) : Success (drawBin bin bad next) (n + binDraws bin) := by
  cases bin
  · exact ends 0
  · exact ⟨Nat.succ_pos _, fun ζ => ends ζ⟩

theorem fold (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (w : Table) : Success (foldCheck R b support bin w) (foldDraws R.vars b bin) := by
  unfold foldCheck foldDraws
  rw [zero_add, Nat.add_comm (R.vars + 1 + binDraws bin)]
  refine ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ?_⟩⟩⟩
  refine successBind (m := R.vars + 1 + binDraws bin) (range b R.vars support w _) rfl ?_
  exact fun _ => binary bin _ fun _ => ⟨Nat.succ_pos _, fun _ => fused _ _ _ _ _ _ _ _ _⟩

theorem foldSq (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (limit : ℕ) (kernel : ℕ → ℕ → Zq) (w : Table) :
    Success (foldCheckSq R b support bin limit kernel w) (foldDrawsSq R.vars b bin) := by
  unfold foldCheckSq foldDrawsSq
  rw [zero_add, Nat.add_comm (R.vars + 1 + binDraws bin + 1)]
  refine ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ?_⟩⟩⟩
  refine successBind (m := R.vars + 1 + binDraws bin + 1)
    (tree _ R.vars w _ (normLeaf _ R.vars limit kernel support w) _ _ _ _ _) rfl ?_
  exact fun _ => ⟨Nat.succ_pos _, fun _ => binary bin _ fun _ =>
    ⟨Nat.succ_pos _, fun _ => fused _ _ _ _ _ _ _ _ _⟩⟩

theorem setup (ν : ℕ) (flat : Table) (weight : ℕ → E) (σ : E) :
    Success (setupCheck ν flat weight σ) ν := by
  unfold setupCheck
  exact successBind (m := 0) (plain _ _ ν [] _) rfl fun _ _ => branch (pure _) reject

theorem root (R : Reduction E) (b : ℕ) (support : ℕ → Prop) [DecidablePred support]
    (bin : Bool) (w : Table) (ν : ℕ) (flat : Table) (scan : SetupScan R ν flat) :
    Success (offloadCheck R b support bin w ν flat scan) (foldDraws R.vars b bin + ν) := by
  have size : foldDraws R.vars b bin + ν =
      rangeDraws R.vars b + (R.vars + ν + 1 + binDraws bin) + 1 + 1 + 1 := by unfold foldDraws; omega
  rw [size]
  unfold offloadCheck
  refine ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ⟨Nat.succ_pos _, fun _ => ?_⟩⟩⟩
  refine successBind (m := R.vars + ν + 1 + binDraws bin) (range b R.vars support w _) rfl ?_
  refine fun _ => binary bin _ fun _ => ⟨Nat.succ_pos _, fun _ => ?_⟩
  refine successBind (m := ν) (plain _ _ R.vars [] _) rfl fun _ _ _ => branch ?_ reject
  exact successBind (m := 0) (setup ν flat _ _) rfl fun _ => pure _

theorem tensor [Degree2 E] (ν : ℕ) (w : Table) :
    ∀ (point : List E) (v : E), Success (tensorCheck ν w point v) (ν + 1)
  | [], _ => reject
  | _ :: _, _ => branch (fun _ => branch ⟨Nat.succ_pos _, fun _ =>
      successBind (m := 0) (plain _ _ ν [] _) rfl fun _ _ => branch (pure _) reject⟩ reject) reject

theorem joined [Degree2 E] {g : Game (Option (List E × E))} {n : ℕ}
    (first : Success g n) (ν : ℕ) (w : Table) :
    Success (g.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck ν w r2 v) (n + (ν + 1)) :=
  successBind first rfl fun _ => tensor ν w _ _

end DrawCount

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.tree
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.leaf
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.range
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.normLeaf
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.fused
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.binary
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.fold
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.foldSq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.setup
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.root
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.tensor
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.DrawCount.joined

end
end ProtogaLattice.Akita.Fresh24.W24Link
