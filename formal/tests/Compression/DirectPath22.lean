import W22DirectPath

/-! # Direct prefix reply and cell boundaries -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Tests.DirectPath22

open Akita.Automatic.Authorized.DirectReplay
open Akita.Fresh24.W24Link.PrefixLaw (scalar vector)
open NightstreamFPrime.Spec.Compression.Akita.Extract

example (r : Replies) :
    (ofReplies r).alpha 0 = vector 21 (r 0) ∧
    (ofReplies r).alpha 1 = vector 20 (r 24) ∧
    (ofReplies r).fresh 1 (19 : Fin 20) = scalar (r 46) ∧
    (ofReplies r).omega = scalar (r 47) ∧
    (ofReplies r).main 21 = scalar (r 70) :=
  ⟨alpha_zero r, alpha_one r, rfl, rfl, rfl⟩

example (f : File) (h : f.main.1.val = 22) (r : Replies) :
    cells f h r 47 0 = cellFor f.named := rfl

example (f : File) (h : f.main.1.val = 22) (r s : Replies)
    (same : ∀ i, i < 70 → r i = s i) :
    cells f h r 70 = cells f h s 70 := cells_causal f h 70 same

example (f : File) (h : f.main.1.val = 22) (r : Replies) :
    priorCells f h 70 (fun j => r (j.castLT (by omega))) 0 =
      cellFor ((scalarBatch f (ofReplies r) h).1 21) := by
  rw [priorCells_eq]
  exact cells_main f h r 21

end ProtogaLattice.Tests.DirectPath22
