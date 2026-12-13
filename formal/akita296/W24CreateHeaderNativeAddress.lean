import W24CreateHeaderNativeCells
import W24CreateHeaderNativeWitness

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 700000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Factored.Small.Ideal
open W24Link
open W24Link.PrefixLaw (K)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

namespace HeaderCells

variable {l : Ledger} (r : Registration l) (o : Opening l) (i : Fin 75)

def atHeader := Short.header (o.typed r) i (PrefixLaw.expected o.challenges)

def cell := firstCell o.body ((bindSession r).protocol.registry o.packet.entry).rows o.challenges

theorem atHeader_eq (u : PrefixLaw.Y)
    (before : ∀ j : Fin 75, j.val < i.val → u j = PrefixLaw.expected o.challenges j) :
    Short.header (o.typed r) i u = atHeader r o i := by
  let x := o.typed r
  let y := Classical.arbitrary Coupling.Y
  apply congrArg (fun k => Short.masked k 0 0)
  apply Raw.request_eq
  intro j le
  exact (x.initial_eq u o.challenges y j (by omega)
    (fun k hk => before k (by omega))).trans
    (x.initial_eq _ o.challenges y j (by omega) (fun _ _ => rfl)).symm

private theorem page_cell {Id : Type} (pages : ℕ → Starstream.Message Id) (j : ℕ)
    (le : j ≤ i.val) :
    (Short.page (Short.masked (Pages.request 568 pages i.val) 0 0).base j).cells 0 =
      (pages j).cells 0 := by
  have bound : i.val ≤ 568 := by omega
  rw [Short.masked, Short.page_mapKey _ _ (by rw [Pages.rank pages bound]; exact le),
    Short.page_request pages bound le]
  rfl

private theorem atHeader_cell (j : ℕ) (le : j ≤ i.val) :
    (Short.page (atHeader r o i).base j).cells 0 = cell r o j := by
  unfold atHeader Short.header Raw.Input.firstKey request
  rw [page_cell i _ j le]
  simp only [Raw.Input.initialPages, PrefixLaw.decode_expected]
  rfl

variable {r o i} {o' : Opening l}

theorem recover (eq : atHeader r o i = atHeader r o' i) :
    o.packet.entry = o'.packet.entry ∧ o.body.witness.payload = o'.body.witness.payload ∧
    ∀ j ≤ i.val, cell r o j = cell r o' j := by
  refine ⟨congrArg (fun p => p.base.first.data.1.1) eq,
    witness_eq o.body.canonical o'.body.canonical (congrArg (fun p => p.base.first.data.1.2) eq), ?_⟩
  intro j hj
  rw [← atHeader_cell r o i j hj, ← atHeader_cell r o' i j hj, eq]

end HeaderCells
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderCells.atHeader_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderCells.recover
