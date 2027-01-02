import ProtogaLattice.Spec.Transcript.Duplex.GameCompile
import ProtogaLattice.Proofs.Security.Oracle.Trace
import Mathlib.Order.ConditionallyCompleteLattice.Finset

/-!
# The compiled verifier's permutation calls

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The compiled verifier of `Spec.Transcript.Duplex.GameCompile` calls the permutation at most
`Game.calls g cod r` times on every proof and every answer, as
`Protocols.HashAccumulation.CompiledStep.verify_queryBound` does for the accumulation step. The
count is taken on the sponge positions alone, which depend on the lengths of the codec.

* `Codec.finite_recv`: a message type with an injective encoding into finitely many vectors is
  finite.
* `compiledRun_queryBound`, `compiledVerify_queryBound`: the bound from any sponge state, and
  from the tag.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK

variable {α : Type} {F : Type} {r c : ℕ}

/-- A message type with an injective encoding into vectors over a finite type is finite. -/
theorem Codec.finite_recv [Finite F] {M : Type} {len : ℕ}
    (enc : {enc : M → Fin len → F // Function.Injective enc}) : Finite M :=
  Finite.of_injective enc.1 enc.2

variable [Add F] [Zero F] [Finite F]

/-- The compiled verifier from the state `st` calls the permutation at most
`cod.callsFrom r g st.pos` times. -/
theorem compiledRun_queryBound :
    ∀ (g : Game α) (cod : Codec F g) (st : DState F r c) (proof : List F),
      (compiledRun g cod st proof).QueryBound (cod.callsFrom r g st.pos) := by
  intro g
  induction g with
  | pure a => exact fun _ _ _ => .pure _ _
  | recv M next ih =>
    rintro ⟨len, enc, cods⟩ st proof
    have : Finite M := Codec.finite_recv enc
    simp only [compiledRun, Codec.callsFrom]
    split
    next h =>
      have hlen : (proof.take len).length = len := by
        rw [← h.choose_spec, List.length_ofFn]
      have hab := Duplex.absorb_queryBound st (proof.take len)
      have hen := Duplex.absorb_ensures st (proof.take len)
      rw [hlen] at hab hen
      refine hab.bind hen fun st' hst' => ?_
      refine (ih h.choose (cods h.choose) st' (proof.drop len)).mono ?_
      rw [hst']
      exact le_ciSup (f := fun m => Codec.callsFrom r (next m) (cods m)
        ((Duplex.absorbCalls st.absorbPos len).1, Fin.last r)) (Set.finite_range _).bddAbove
        h.choose
    next => exact .pure _ _
  | draw C bad next ih =>
    rintro ⟨len, dec, cods⟩ st proof
    simp only [compiledRun, Codec.callsFrom]
    refine (Duplex.squeeze_queryBound len st).bind (Duplex.squeeze_ensures len st) fun p hp => ?_
    refine (ih _ (cods _) p.2 proof).mono ?_
    rw [hp]
    exact le_ciSup (f := fun c => Codec.callsFrom r (next c) (cods c)
      (Duplex.squeezeCalls st.pos len).1) (Set.finite_range _).bddAbove _

/-- **The compiled verifier's query bound.** On every proof it calls the permutation at most
`Game.calls g cod r` times. -/
theorem compiledVerify_queryBound (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (proof : List F) :
    (compiledVerify (r := r) g tag cod proof).QueryBound (calls g cod r) :=
  (compiledRun_queryBound g cod (Duplex.init tag) proof).mapQuery Sum.inl

end ProtogaLattice.Compression.Game
