import WRoot
import tests.Whiteout.BoundResult

/-! # The two root openings at the public completion points -/

namespace Whiteout.WRows
open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument (E Chunk)
open ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `WRoot `Whiteout.WRoot
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev v1Algebra : Algebra Zq E :=
  inferInstanceAs (Algebra (ZMod ProtogaLattice.Params.v1Modulus) E)

attribute [local instance] v1Algebra

private def Placed (st : root.Statement E) (points : Fin 2 → Chunk 21) : Prop :=
  ∀ g, let r := List.ofFn (points g)
       let p := ![3, 2] g
       let s := ![6, 9] g
       st.point g = Point.ofSegments (root.opening g) (r.drop (p + 7 + s))
         ((r.drop (p + 7)).take s) (r.take p) ((r.drop p).take 7)

private theorem fold_agrees (point : List E) (table : ℕ → E) :
    fold point table = NightstreamFPrime.Spec.Compression.Lib.fold point table := by
  induction point generalizing table with
  | nil => rfl
  | cons r rest ih => exact ih _

private theorem weighted {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E}
    {st : root.Statement E} {ω : root.Weak} {factorBound sourceBound : Fin 2 → ℕ}
    {tables : Fin 2 → Table} {points : Fin 2 → Chunk 21}
    (opened : ω.Opens β factorBound sourceBound st tables) (placed : Placed st points) :
    (∑ g, st.weight g * mle (List.ofFn (points g))
      (fun j => algebraMap (ZMod ProtogaLattice.Params.v1Modulus) E (tables g j))) = st.value := by
  refine Eq.trans ?_ opened.value
  unfold Batch.scalar
  refine Finset.sum_congr rfl fun g _ => ?_
  let r := List.ofFn (points g)
  let p := ![3, 2] g
  let s := ![6, 9] g
  have widths : (root.shape g).blocks ≤ 2 ^ (r.drop (p + 7 + s)).length ∧
      (root.shape g).blockLength = 2 ^ ((r.drop (p + 7)).take s).length ∧
      (root.opening g).stride = 2 ^ (r.take p).length ∧
      (root.opening g).carrierDegree = 2 ^ ((r.drop p).take 7).length := by
    simp only [r, p, s, List.length_drop, List.length_take, List.length_ofFn]
    fin_cases g <;> decide
  have planes : (root.opening g).partialPlane (fun column => ω.partials ⟨g, column⟩) =
      fun i t => contract (β g) (st.point g) t
        (gadget (root.shape g).sourceBase ((ω.certified g).source i)) :=
    funext fun i => funext fun t => (opened.groups g).planes i t
  have decoded : tables g = (root.shape g).decode (ω.certified g).source :=
    (opened.groups g).certified.source.decodes
  have listed : r.take p ++ ((r.drop p).take 7 ++
      ((r.drop (p + 7)).take s ++ r.drop (p + 7 + s))) = r := by
    rw [← List.drop_drop (i := s), List.take_append_drop, ← List.drop_drop, List.take_append_drop,
      List.take_append_drop]
  rw [decoded, planes, placed g, scalar_contract_eq_mle (β g) _ _ _ _
    widths.1 widths.2.1 widths.2.2.1 widths.2.2.2, listed]
  unfold mle
  rw [fold_agrees]
  rfl

end Whiteout.WRows
