import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Complete
import tests.Meta.AxiomAudit

/-!
# A small instance of the compiled accumulation step

The compiled step of `ProtogaLattice.Protocols.HashAccumulation.CompiledStep` over the field of
five elements as its own extension, with binary trees of height one, words of length two, the
repetition code, one equation, one fresh pair, one shift query and no out-of-domain query.

* `toyStep l₂ h`: the step for `l₂` old accumulators.
* `toy_first_accepts`: with no old accumulator the verifier accepts the honest proof on every
  permutation, and the new accumulator is in the accumulation relation of the tree.
* `toy_second_accepts`: the same with one old accumulator in the accumulation relation.
* `toy_chain`: two steps in a row, the second on the first's accumulator.
-/

namespace ProtogaLattice.Tests.AccumulationCompiled

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec

instance : Fact (Nat.Prime 5) := ⟨by norm_num⟩

/-- A binary tree with leaves of one element, digests of one element, and the capacities `1` for
leaves and `2` for nodes. -/
def toyTree : SpongeTree (ZMod 5) 1 where
  arity := 2
  width := 1
  digest := 1
  leafRoot _ := 1
  nodeRoot _ := 2

/-- The repetition code of length two. -/
def toyCode : Code.LinearCode (ZMod 5) 1 (2 ^ 1) where
  enc :=
    { toFun := fun w _ => w 0
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  dec f _ := f 0
  dec_enc w := by
    funext i
    rw [Subsingleton.elim i 0]
    rfl

/-- The system of the two equations `0 = 0`. -/
noncomputable def toySystem : EquationSystem (ZMod 5) 1 1 1 where
  poly _ := 0

/-- The compiled step for one fresh pair and `l₂` old accumulators, with the transcript's
capacity `3`. -/
noncomputable def toyStep (l₂ : ℕ) (h : 1 + l₂ ≤ 2 ^ 1) :
    CompiledStep (ZMod 5) (ZMod 5) 1 1 1 1 1 1 l₂ 0 1 1 where
  fresh := toyTree
  acc := toyTree
  step :=
    { code := (toyCode.extend (ZMod 5)).onCube
      system := toySystem
      degree := 0
      radius := 0
      fits := h
      points := by norm_num }
  tag _ := 3
  freshHeight := 1
  accHeight := 1
  coords := (LinearEquiv.funUnique (Fin 1) (ZMod 5) (ZMod 5)).symm
  val := ZMod.val

theorem toySystem_degree : toySystem.degree ≤ 0 := by
  simp [EquationSystem.degree, toySystem]

theorem toySystem_familySat {l : ℕ} (xs : Fin l → Fin 1 → ZMod 5) (ws : Fin l → Fin 1 → ZMod 5) :
    toySystem.FamilySat xs ws := by
  intro j i
  simp [EquationSystem.rowVal, toySystem]

variable {r : ℕ} (O : Block (ZMod 5) r 1 → Block (ZMod 5) r 1)

theorem toy_second_accepts (l₂ : ℕ) (h : 1 + l₂ ≤ 2 ^ 1) (xs ws : Fin 1 → Fin 1 → ZMod 5)
    (olds : Fin l₂ → AccInstance toyTree.Digest (ZMod 5) 1 1 1)
    (oldWs : Fin l₂ → AccWitness (ZMod 5) 1 1)
    (hold : ∀ j, treeAccRelation toyTree O 1 (toyStep l₂ h).coords (toyCode.extend (ZMod 5))
      toySystem (olds j) (oldWs j)) :
    ∃ (new : AccInstance toyTree.Digest (ZMod 5) 1 1 1) (π : (toyStep l₂ h).Proof)
      (W : AccWitness (ZMod 5) 1 1),
      ((toyStep l₂ h).verify ⟨xs, freshCommit toyTree O 1 toyCode ws, olds⟩ new π).run O = true ∧
        treeAccRelation toyTree O 1 (toyStep l₂ h).coords (toyCode.extend (ZMod 5)) toySystem
          new W :=
  (toyStep l₂ h).verify_complete O toyCode rfl toySystem_degree le_rfl le_rfl xs ws
    (toySystem_familySat xs ws) olds oldWs hold

theorem toy_first_accepts (xs ws : Fin 1 → Fin 1 → ZMod 5) :
    ∃ (new : AccInstance toyTree.Digest (ZMod 5) 1 1 1)
      (π : (toyStep 0 (by norm_num)).Proof) (W : AccWitness (ZMod 5) 1 1),
      ((toyStep 0 (by norm_num)).verify ⟨xs, freshCommit toyTree O 1 toyCode ws, Fin.elim0⟩
        new π).run O = true ∧
        treeAccRelation toyTree O 1 (toyStep 0 (by norm_num)).coords (toyCode.extend (ZMod 5))
          toySystem new W :=
  toy_second_accepts O 0 (by norm_num) xs ws Fin.elim0 Fin.elim0 fun j => j.elim0

theorem toy_chain (xs ws xs' ws' : Fin 1 → Fin 1 → ZMod 5) :
    ∃ (acc₁ acc₂ : AccInstance toyTree.Digest (ZMod 5) 1 1 1)
      (π₁ : (toyStep 0 (by norm_num)).Proof) (π₂ : (toyStep 1 (by norm_num)).Proof),
      ((toyStep 0 (by norm_num)).verify ⟨xs, freshCommit toyTree O 1 toyCode ws, Fin.elim0⟩
        acc₁ π₁).run O = true ∧
      ((toyStep 1 (by norm_num)).verify ⟨xs', freshCommit toyTree O 1 toyCode ws', fun _ => acc₁⟩
        acc₂ π₂).run O = true := by
  obtain ⟨acc₁, π₁, W₁, h₁, hrel⟩ := toy_first_accepts O xs ws
  obtain ⟨acc₂, π₂, -, h₂, -⟩ := toy_second_accepts O 1 (by norm_num) xs' ws'
    (fun _ => acc₁) (fun _ => W₁) fun _ => hrel
  exact ⟨acc₁, acc₂, π₁, π₂, h₁, h₂⟩

end ProtogaLattice.Tests.AccumulationCompiled

#audit_axioms ProtogaLattice.Tests.AccumulationCompiled.toySystem_degree
#audit_axioms ProtogaLattice.Tests.AccumulationCompiled.toySystem_familySat
#audit_axioms ProtogaLattice.Tests.AccumulationCompiled.toy_second_accepts
#audit_axioms ProtogaLattice.Tests.AccumulationCompiled.toy_first_accepts
#audit_axioms ProtogaLattice.Tests.AccumulationCompiled.toy_chain
