import K30ChangeOpeningMessage
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentGiven

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression.Akita
open Extract (Cell Reader cellFor cellFor_message)

noncomputable section

abbrev Page := (Fin 3 → Cell E 8 3050574770) × Fin 4096

def reader : Reader Page where
  message M _ p i := if h : i < 3 then (p.1 ⟨i,h⟩).message M else Classical.arbitrary M
  nonce p := p.2.val

theorem nonce_bound (p : Page) : reader.nonce p < 4096 := by
  change p.2.val < 4096
  exact p.2.isLt

inductive Send where
  | scalar (x : E)
  | pair (x y : E)
  | vector {n : ℕ} (v : Fin n → E) (wide : n ≤ 8)
  | energy (n : ℕ) (fits : n ≤ 3050574770)

def Send.Ty : Send → Type
  | .scalar _ => E
  | .pair _ _ => E × E
  | .vector (n := n) _ _ => Fin n → E
  | .energy _ _ => ℕ

def Send.value : (v : Send) → v.Ty
  | .scalar x => x
  | .pair x y => (x,y)
  | .vector v _ => v
  | .energy n _ => n

instance (v : Send) : Nonempty v.Ty := ⟨v.value⟩

theorem Send.fits (v : Send) : Cell.Sendable E 8 3050574770 v.Ty v.value := by
  have sends := Extract.Page.sends (E := E) (width := 8) (cap := 3050574770) (by decide)
  cases v with
  | scalar x => exact sends.scalar x
  | pair x y => exact sends.pair (x,y)
  | vector v h => exact sends.vector _ v h
  | energy n h => exact sends.count n h

abbrev Slot := Fin 3 → Option Send

def pack (slot : Slot) (nonce : Fin 4096) : Page :=
  (fun i => match slot i with
    | some v => cellFor v.value
    | none => (0,0), nonce)

theorem message_pack {slot : Slot} {v : Send} {i : Fin 3} (atSlot : slot i = some v)
    (nonce : Fin 4096) : reader.message v.Ty (pack slot nonce) i = v.value := by
  simp only [reader, pack, dite_eq_left i.isLt, atSlot]
  exact cellFor_message v.fits

theorem nonce_pack (slot : Slot) (nonce : Fin 4096) :
    reader.nonce (pack slot nonce) = nonce.val := rfl

theorem dimensions :
    K30V29W29.norm₃.limit ≤ 3050574770 ∧ K30V29W29.norm₄.limit ≤ 3050574770 ∧
    K30V29W29.norm₅.limit ≤ 3050574770 ∧ K30V29W29.norm₆.limit = 3050574770 ∧
    Replay.productStages 6 = [(2,2),(4,8)] := by decide

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.reader
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.nonce_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Send
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Send.Ty
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Send.value
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Send.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.pack
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.message_pack
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.nonce_pack
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.dimensions
