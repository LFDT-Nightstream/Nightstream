import W24CreateHeaderNativeConsistent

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

open HeaderCells

variable {l : Ledger} (r : Registration l) {raw : ByteArray} {o : Opening l}

theorem header_consistent {o' : Opening l} {i : Fin 75} {u u' : PrefixLaw.Y}
    (prior : ∀ j : Fin 75, j.val < i.val → u j = PrefixLaw.expected o.challenges j)
    (prior' : ∀ j : Fin 75, j.val < i.val → u' j = PrefixLaw.expected o'.challenges j)
    (eq : Short.header (o.typed r) i u = Short.header (o'.typed r) i u') :
    PrefixLaw.expected o.challenges i = PrefixLaw.expected o'.challenges i := by
  rw [atHeader_eq r o i u prior, atHeader_eq r o' i u' prior'] at eq
  exact consistent eq

private def Reached (p : Short.Point (Entry l)) (i : Fin 75) (a : Opening l) : Prop :=
  (∃ bytes, readOpening l bytes = some a) ∧ atHeader r a i = p

open Classical in
def headerOracle (p : Short.Point (Entry l)) : PrefixLaw.Y := fun i =>
  if h : ∃ a, Reached r p i a then PrefixLaw.expected h.choose.challenges i else fun _ => (0, 0)

theorem headerOracle_read (read : readOpening l raw = some o) (i : Fin 75) :
    headerOracle r (atHeader r o i) i = PrefixLaw.expected o.challenges i := by
  have h : ∃ a, Reached r (atHeader r o i) i a := ⟨o, ⟨raw, read⟩, rfl⟩
  rw [headerOracle, dite_eq_left h]
  exact consistent h.choose_spec.2

theorem first_headerOracle (fs : Short.Oracle (Entry l))
    (h : ∀ p, (fs p).1 = headerOracle r p) (read : readOpening l raw = some o) :
    (Short.first (o.typed r)).run fs = PrefixLaw.expected o.challenges := by
  funext i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    obtain ⟨u, earlier, reply⟩ := Adaptive.Run.gather_reads (Short.header (o.typed r))
      (fun j _ (w : Padded.Block) => w.1 j) (fun _ _ => (0, 0)) fs i
    have prior (j : Fin 75) (lt : j.val < i.val) : u j = PrefixLaw.expected o.challenges j :=
      (earlier j lt).trans (ih j lt)
    refine reply.trans ?_
    rw [h, atHeader_eq r o i u prior, headerOracle_read r read]

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.header_consistent
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.headerOracle_read
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.first_headerOracle
