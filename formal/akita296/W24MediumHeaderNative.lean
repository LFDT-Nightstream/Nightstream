import W24MediumHeaderNativeAddress

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

open Factored.Small.Ideal
open Pieces.V2.Linked
open Pieces.V2.Linked.Verifier (header first)
open W24Link.PrefixLaw (R)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {l : Ledger} (r : Registration l)

private def Represents (p : Short.Point (Entry l)) (z : R) : Prop :=
  ∃ raw, ∃ o : Opening l, readOpening l raw = some o ∧
    ∃ i : Fin 75, header (o.typed r) i (Law.expected o.challenges) = p ∧
      z = Law.representative i (Law.expected o.challenges i)

def oracle (p : Short.Point (Entry l)) : R := by
  classical
  exact if h : ∃ z, Represents r p z then h.choose else Classical.arbitrary _

private theorem rank_eq (o : Opening l) (i : Fin 75) :
    (header (o.typed r) i (Law.expected o.challenges)).base.rest.length = i.val := by
  simp only [header, Short.masked, Short.mapKey_length]
  exact rank _ (by omega)

variable {raw : ByteArray} {o : Opening l}

theorem read_eq (read : readOpening l raw = some o) (i : Fin 75) :
    Law.read i (oracle r (header (o.typed r) i (Law.expected o.challenges))) =
      Law.expected o.challenges i := by
  have h : ∃ z, Represents r (header (o.typed r) i (Law.expected o.challenges)) z :=
    ⟨_, raw, o, read, i, rfl, rfl⟩
  unfold oracle
  rw [dite_eq_left h]
  obtain ⟨_, o', _, j, same, value⟩ := h.choose_spec
  have index : j = i := Fin.ext <| (rank_eq r o' j).symm.trans
    ((congrArg (fun p => p.base.rest.length) same).trans (rank_eq r o i))
  subst j
  rw [value, Law.read_representative]
  exact consistent r i same

theorem fields (read : readOpening l raw = some o) (fs : Pieces.V2.Linked.Verifier.Oracle (Entry l))
    (same : ∀ p, (fs p).1 = oracle r p) :
    (first (o.typed r)).run fs = Law.expected o.challenges := by
  funext i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    obtain ⟨u, prior, value⟩ := Adaptive.Run.gather_reads (header (o.typed r))
      (fun i _ (v : Paired.Block) => Law.read i v.1) (fun _ _ => (0, 0)) fs i
    have eq := prior_eq (o.typed r) i u (Law.expected o.challenges)
      (fun j hj => (prior j hj).trans (ih j hj))
    refine value.trans ?_
    rw [same, eq]
    exact read_eq r read i

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header.oracle
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header.read_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header.fields
