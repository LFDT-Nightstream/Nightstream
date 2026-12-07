import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.Comparison

/-!
# The five terminal source blocks and the checked trace equation
Akita Proposition 10.29 (ePrint 2026/1983).
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSources

open AkitaTerminalComparison AkitaTerminalCheck AkitaTerminalFork AkitaTerminalBinding

abbrev Family := Fin 5 → Siblings

def anchor (f : Family) := (f 0).left

structure Shared (f : Family) : Prop where
  position : ∀ k, (f k).left.prepared.position = (anchor f).prepared.position
  tPrefix : ∀ k, (f k).left.pre.tPrefix = (anchor f).pre.tPrefix
  tDigest : ∀ k, (f k).left.pre.tDigest = (anchor f).pre.tDigest
  ePrefix : ∀ k, (f k).left.reply.ePrefix = (anchor f).reply.ePrefix
  eDigest : ∀ k, (f k).left.reply.eDigest = (anchor f).reply.eDigest

def familyCollision (f : Family) (A : Matrix) : Prop :=
  ∃ k, (f k).digestCollision A ∨ collision ((f k).left.t A) ((anchor f).t A) ∨
    collision (f k).left.e (anchor f).e

def sourceTrace (p : Prepared) (blocks : Fin 5 → Z) : CompressedArgument.E :=
  p.scale * ∑ k, p.block k * innerEval (eTarget p (blocks k)) p.packedInner

theorem common_openings (f : Family) (budget : Nat) (ok : ∀ k, (f k).Checked budget k) (shared : Shared f) :
    ∃ A, loadMatrix budget = some A ∧ (familyCollision f A ∨
      (∀ k i, matVec A ((f k).block k) i = fullT (anchor f).pre A (anchor f).reply (anchor f).z i k) ∧
      (∀ k, eTarget (anchor f).prepared ((f k).block k) = fullE (anchor f).prepared (anchor f).reply (anchor f).z k) ∧
      sourceTrace (anchor f).prepared (fun k => (f k).block k) = (anchor f).prepared.target) := by
  obtain ⟨_,A,key,base⟩ := (anchor f).checked_facts budget (ok 0).left
  refine ⟨A,key,?_⟩
  by_cases bad : familyCollision f A
  · exact Or.inl bad
  right
  have block (k : Fin 5) :
      (∀ i, matVec A ((f k).block k) i = fullT (anchor f).pre A (anchor f).reply (anchor f).z i k) ∧
      eTarget (anchor f).prepared ((f k).block k) = fullE (anchor f).prepared (anchor f).reply (anchor f).z k := by
    obtain ⟨B,load,h⟩ := (f k).checked_opening budget k (ok k)
    cases Option.some.inj (load.symm.trans key)
    obtain ⟨rows,eval⟩ := h.resolve_left fun hit => bad ⟨k,Or.inl hit⟩
    obtain ⟨_,B,load,terms⟩ := (f k).left.checked_facts budget (ok k).left
    cases Option.some.inj (load.symm.trans key)
    have tb : (f k).left.t A = (anchor f).t A := by
      by_contra ne
      exact bad ⟨k,Or.inr (Or.inl ⟨ne,terms.2.2.2.2.1.trans ((shared.tDigest k).trans base.2.2.2.2.1.symm)⟩)⟩
    have eb : (f k).left.e = (anchor f).e := by
      by_contra ne
      exact bad ⟨k,Or.inr (Or.inr ⟨ne,terms.2.2.2.1.trans ((shared.eDigest k).trans base.2.2.2.1.symm)⟩)⟩
    have ee := congrArg (RqC.decode (q := Params.v1Modulus) (N := 64)) eb
    simp only [Child.e,bytes,RqC.decode_encode (by decide : Params.v1Modulus ≤ 2^64),Option.some.injEq] at ee
    constructor
    · intro i
      rw [rows i]
      unfold fullT
      rw [shared.tPrefix k,congrFun (row_bytes_injective tb) i]
    · have ep : eTarget (anchor f).prepared ((f k).block k) = eTarget (f k).left.prepared ((f k).block k) := by
        unfold eTarget; rw [shared.position k]
      rw [ep,eval]
      unfold fullE
      rw [shared.ePrefix k,ee]
  refine ⟨fun k => (block k).1,fun k => (block k).2,?_⟩
  unfold sourceTrace
  simp_rw [fun k => (block k).2]
  exact base.2.2.2.2.2

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSources
