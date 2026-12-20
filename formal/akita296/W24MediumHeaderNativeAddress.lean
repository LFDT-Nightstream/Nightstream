import W24MediumHeaderNativeDraws
import W24CreateHeaderNativeWitness

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

open Factored.Small.Ideal
open Pieces.V2.Linked
open Pieces.V2.Linked.Verifier (header)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {Id : Type} {cfg : Pieces.V2.Linked.Verifier.Protocol Id}

theorem prior_eq (x : Pieces.V2.Linked.Verifier.Packet cfg) (i : Fin 75) (u v : Law.Y)
    (prior : ∀ j : Fin 75, j.val < i.val → u j = v j) : header x i u = header x i v := by
  unfold header
  apply congrArg (fun k => Short.masked k 0 0)
  apply Raw.request_eq
  intro j le
  have cells := Law.cells_congr x.body (cfg.registry x.entry) (Law.decode u) (Law.decode v)
    j (by omega) (by rw [Law.expected_decode, Law.expected_decode]
                     exact fun k hk => prior k (hk.trans_le le))
  simp only [Short.Job.initialPages, Pieces.V2.Linked.Verifier.Packet.job, cells]
  rfl

private theorem page_eq (x : Pieces.V2.Linked.Verifier.Packet cfg) (i : Fin 75) (d : Draws)
    (j : ℕ) (le : j ≤ i.val) :
    Short.page (header x i (Law.expected d)).base j =
      Short.erase j ((x.job d).initialPages.pages j) := by
  simp only [header, Law.decode_expected, Short.masked]
  rw [Short.page_mapKey _ _ (by rw [rank _ (by omega)]; exact le)]
  exact congrArg (Short.erase j) (Short.page_request _ (by omega : i.val ≤ 568) le)

variable {l : Ledger} (r : Registration l)

theorem consistent {o o' : Opening l} (i : Fin 75)
    (same : header (o.typed r) i (Law.expected o.challenges) =
      header (o'.typed r) i (Law.expected o'.challenges)) :
    Law.expected o.challenges i = Law.expected o'.challenges i := by
  have pages (j : ℕ) (le : j ≤ i.val) :=
    (page_eq (o.typed r) i o.challenges j le).symm.trans
      ((congrArg (fun p => Short.page p.base j) same).trans
        (page_eq (o'.typed r) i o'.challenges j le))
  have entry : o.packet.entry = o'.packet.entry :=
    congrArg (fun w => w.data.1.1) (pages 0 (Nat.zero_le _))
  have witness := Wire.Native.witness_eq o.body.canonical o'.body.canonical
    (congrArg (fun w => w.data.1.2) (pages 0 (Nat.zero_le _)))
  have h := visible o.body o'.body ((bindSession r).protocol.registry o.packet.entry)
    ((bindSession r).protocol.registry o'.packet.entry) o.challenges o'.challenges i
    (fun j le => congrArg (fun w => w.cells) (pages j le))
  unfold Opening.challenges at h ⊢
  rw [entry] at h ⊢
  exact response_eq _ _ _ witness _ h

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header.prior_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Header.consistent
