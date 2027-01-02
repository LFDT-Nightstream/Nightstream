import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.Tape

/-!
# Stage encodings exist for schemes of countable types

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 6.
The theorems on machine classes take stage encodings `base : StageWire T`. This module shows
that such encodings exist whenever the scheme's types are countable, so a statement over every
`base` is not over an empty type.

* `Encoding.ofInjective`, `Encoding.ofCountable`: the encoding of an injective map to bit
  strings, and of a countable type by each value's number in unary.
* `exists_stageWire`: stage encodings for a scheme of countable types, with tapes encoded by
  their index.

The encodings are chosen and not computed. They say that the classes are stated over a
nonempty type, and nothing about a serializer.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Protocols.IVC

open Classical in
/-- The encoding of an injective map to bit strings: a string decodes to the value it encodes. -/
noncomputable def Encoding.ofInjective {α : Type} (encode : α → List Bool)
    (injective : Function.Injective encode) : Encoding α where
  encode := encode
  decode bs := if h : ∃ x, encode x = bs then some h.choose else none
  canonical bs x := by
    split
    · rename_i h
      exact ⟨fun eq => Option.some.inj eq ▸ h.choose_spec,
        fun eq => congrArg some (injective (h.choose_spec.trans eq.symm))⟩
    · rename_i h
      exact ⟨nofun, fun eq => (h ⟨x, eq⟩).elim⟩

/-- An encoding of a countable type: each value's number in unary. -/
noncomputable def Encoding.ofCountable (α : Type) [Countable α] : Encoding α :=
  .ofInjective (fun x => List.replicate ((Countable.exists_injective_nat α).choose x) true)
    fun x y same => (Countable.exists_injective_nat α).choose_spec
      (by simpa using congrArg List.length same)

/-- **Stage encodings exist for a scheme of countable types.** -/
theorem exists_stageWire (T : Types) [Countable T.Key] [Countable T.State] [Countable T.Witness]
    [Countable T.Running] [Countable T.Fresh] [Countable T.Proof] [Countable T.RunningWitness]
    [Countable T.FreshWitness] [Countable T.Break] : Nonempty (StageWire T) := by
  have final : Countable (FinalProof T T.RunningWitness) :=
    Function.Injective.countable (f := fun p => (p.running, p.fresh, p.proof, p.decider))
      fun a b same => by
        cases a
        cases b
        simp_all
  have claim : Countable (Claim T T.RunningWitness) :=
    Function.Injective.countable (f := fun c => (c.steps, c.z0, c.zn, c.proof))
      fun a b same => by
        cases a
        cases b
        simp_all
  have fold : Countable (FoldClaim T) :=
    Function.Injective.countable
      (f := fun c => (c.folds, c.running, c.fresh, c.proof, c.folded, c.witness))
      fun a b same => by
        cases a
        cases b
        simp_all
  have hash : Countable (HashInput T) :=
    Function.Injective.countable (f := fun h => (h.key, h.iteration, h.z0, h.current, h.running))
      fun a b same => by
        cases a
        cases b
        simp_all
  have extraction : Countable (Extraction T) :=
    Function.Injective.countable
      (f := fun e : Extraction T => match e with
        | .history ws => Sum.inl ws
        | .collision a b => Sum.inr (Sum.inl (a, b))
        | .broken b => Sum.inr (Sum.inr b))
      fun a b same => by cases a <;> cases b <;> simp_all
  have pending : Countable (Pending T) :=
    Function.Injective.countable
      (f := fun p : Pending T => match p with
        | .fold i z0 zi ws c => Sum.inl (i, z0, zi, ws, c)
        | .done e => Sum.inr e)
      fun a b same => by cases a <;> cases b <;> simp_all
  exact ⟨⟨fun τ _ => StageIndexedTape.codec τ, .ofCountable _, .ofCountable _, .ofCountable _⟩⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
