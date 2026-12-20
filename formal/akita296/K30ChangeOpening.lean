import K30ChangeOpeningSchedule

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)

noncomputable section

def page (x : Front × Tail) (k : ℕ) : Page :=
  match recover x with
  | none => pack blank 0
  | some r => pack (slot x.1 x.2 r k) (nonce x.1 x.2 r k)

theorem page_eq {x : Front × Tail} {r : Recovered} (ok : recover x = some r) (k : ℕ) :
    page x k = pack (slot x.1 x.2 r k) (nonce x.1 x.2 r k) := by
  unfold page
  rw [ok]

structure Presented {M : Type} (read : Reader M) (w : ℕ → M) (x : Front × Tail)
    (r : Recovered) : Prop where
  nonce_at : ∀ k, 166 ≤ k → k ≤ 734 → read.nonce (w k) = (nonce x.1 x.2 r k).val
  message_at : ∀ k, 166 ≤ k → k ≤ 734 → ∀ i v, slot x.1 x.2 r k i = some v →
    read.message v.Ty (w k) i = v.value

theorem presented {M : Type} (read : Reader M) (w : ℕ → M) {x : Front × Tail} {r : Recovered}
    (ok : recover x = some r)
    (hn : ∀ k, 166 ≤ k → k ≤ 734 → read.nonce (w k) = reader.nonce (page x k))
    (hm : ∀ k, 166 ≤ k → k ≤ 734 → ∀ (A : Type) [Nonempty A] (i : Fin 3),
      read.message A (w k) i = reader.message A (page x k) i) :
    Presented read w x r := by
  constructor
  · intro k lo hi
    rw [hn k lo hi, page_eq ok, nonce_pack]
  · intro k lo hi i v h
    rw [hm k lo hi v.Ty i, page_eq ok]
    exact message_pack h _

theorem of_decode {d : Deployment} {key : CompressedTranscript.Key} {budget : ℕ}
    {ends : Ends} {f : File ends} {x : Front × Tail} (ok : decode d key budget f = some x) :
    front key f.draws.sessionBytes (requests d key f) f.arg.opening.2.val = some x.1 ∧
      tail x.1 budget = some x.2 ∧ ∃ r, recover x = some r := by
  obtain ⟨t,ht,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨u,hu,done⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj done
  exact ⟨ht,hu,recover_of_tail hu⟩

theorem of_verified (d : Deployment) {e : ℕ} {data : Fin 4 → RegisteredReplay.LaneData e}
    {key : CompressedTranscript.Key} {budget : ℕ} {ends : Ends} {bs : Bytes} {f : File ends}
    (ok : RegisteredReplay.verify (statements ends) data key budget bs = some f) :
    ∃ x r, decode d key budget f = some x ∧ x.2.Checked ∧ recover x = some r ∧
      Presented reader (page x) x r := by
  obtain ⟨t,u,dec,_,good⟩ := decode_of_registered d (verify_iff.mp ok).1
  obtain ⟨r,hr⟩ := (of_decode dec).2.2
  exact ⟨(t,u),r,dec,good,hr,presented _ _ hr (fun _ _ _ => rfl) (fun _ _ _ _ _ _ => rfl)⟩

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.page
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.page_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Presented
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.presented
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.of_decode
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.of_verified
