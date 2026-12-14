import W22Presentation
import W24FactoredRunLayout

set_option autoImplicit false

namespace ProtogaLattice.Akita.W22.BodyCodec

open Exec
open Fresh24.DirectBytes.Argument (bytesOfField)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Public (Body)

abbrev E := Fq2 Memory.fieldModulus 2
abbrev StageCell := Cell E 33 3029804899

theorem norm_bounds : norm₃.limit ≤ 3029804899 ∧ norm₄.limit ≤ 3029804899 ∧
    norm₅.limit = 3029804899 ∧ normTerminal.limit ≤ 3029804899 := by decide

structure Frame where
  cells : Fin 4 → StageCell
  nonce : Fin (2 ^ 32)

private abbrev cellWidth := 33 * 16 + 4
abbrev width := 4 * cellWidth + 4

private def join {n m : ℕ} (f : Fin n → Body m) (i : Fin (n * m)) : UInt8 :=
  let p := finProdFinEquiv.symm i
  f p.1 p.2

private def block {n m : ℕ} (b : Body (n * m)) (i : Fin n) : Body m :=
  fun j => b (finProdFinEquiv (i, j))

private theorem block_join {n m : ℕ} (f : Fin n → Body m) (i : Fin n) :
    block (join f) i = f i := by
  funext j
  simp only [block, join, Equiv.symm_apply_apply]

private def word4 {n : ℕ} (v : Fin n) : Body 4 := fun i => (wordBytes 4 v.val).getD i 0

private def read4 (n : ℕ) [NeZero n] (b : Body 4) : Fin n :=
  Fin.ofNat n (wordValue (List.ofFn b))

private theorem read4_word4 {n : ℕ} [NeZero n] (v : Fin n) (fits : n ≤ 256 ^ 4) :
    read4 n (word4 v) = v := by
  apply Fin.ext
  unfold read4 word4
  rw [ofFn_getD (length_wordBytes 4 v.val), wordValue_wordBytes,
    Nat.mod_eq_of_lt (v.isLt.trans_le fits), Fin.val_ofNat, Nat.mod_eq_of_lt v.isLt]

private def field (x : E) : Body 16 := fun i => (bytesOfField x).getD i 0

private def readField (b : Body 16) : E := sampleE Memory.fieldModulus 2 (List.ofFn b)

private theorem readField_field (x : E) : readField (field x) = x := by
  have len : (bytesOfField x).length = 16 := by simp [bytesOfField, length_wordBytes]
  unfold readField field
  rw [ofFn_getD len]
  exact sampleE_wordBytes (by decide) x.re x.im

private def packCell (c : StageCell) : Body cellWidth :=
  Fin.append (join (fun i => field (c.1 i))) (word4 c.2)

private def unpackCell (b : Body cellWidth) : StageCell :=
  (fun i => readField (block (fun j => b (j.castAdd 4)) i),
    read4 _ (fun j => b (j.natAdd (33 * 16))))

private theorem unpackCell_packCell (c : StageCell) : unpackCell (packCell c) = c := by
  simp only [unpackCell, packCell, Fin.append_left, Fin.append_right, block_join,
    readField_field, read4_word4 _ (by decide : 3029804899 + 1 ≤ 256 ^ 4)]

def pack (f : Frame) : Body width :=
  Fin.append (join (fun i => packCell (f.cells i))) (word4 f.nonce)

def unpack (b : Body width) : Frame where
  cells i := unpackCell (block (fun j => b (j.castAdd 4)) i)
  nonce := read4 _ (fun j => b (j.natAdd (4 * cellWidth)))

theorem unpack_pack (f : Frame) : unpack (pack f) = f := by
  simp only [unpack, pack, Fin.append_left, Fin.append_right, block_join,
    unpackCell_packCell, read4_word4 _ (by decide : 2 ^ 32 ≤ 256 ^ 4)]

theorem pack_injective : Function.Injective pack := Function.LeftInverse.injective unpack_pack

private def page (f : Frame) : Page Unit E 4 33 3029804899 :=
  ⟨(), f.cells, f.nonce, fun _ => none⟩

noncomputable def reader : Reader (Body width) where
  message M _ b := Page.read.message M (page (unpack b))
  nonce b := (unpack b).nonce

theorem message_pack (f : Frame) (M : Type) [Nonempty M] (i : Fin 4) :
    reader.message M (pack f) i = (f.cells i).message M := by
  simp only [reader, unpack_pack, Page.read, page, dite_eq_left i.isLt]

theorem nonce_pack (f : Frame) : reader.nonce (pack f) = f.nonce := by
  simp only [reader, unpack_pack]

variable {D : Type} (p : Page D E 4 33 3029804899)

def packPage : Body width := pack ⟨p.cells, p.nonce⟩

theorem message_packPage (M : Type) [Nonempty M] (i : ℕ) :
    reader.message M (packPage p) i = Page.read.message M p i := by
  simp only [reader, packPage, unpack_pack, Page.read, page]

theorem nonce_packPage : reader.nonce (packPage p) = Page.read.nonce p :=
  nonce_pack ⟨p.cells, p.nonce⟩

def packVector {n : ℕ} (v : Fin n → E) (_ : n ≤ 33) : StageCell :=
  (fun i => if h : i.val < n then v ⟨i.val, h⟩ else 0, 0)

def readVector {n : ℕ} (c : StageCell) (fits : n ≤ 33) (i : Fin n) : E :=
  c.1 (i.castLE fits)

theorem readVector_packVector {n : ℕ} (v : Fin n → E) (fits : n ≤ 33) :
    readVector (packVector v fits) fits = v := by
  funext i
  exact dite_eq_left i.isLt

def packNamed (v : Fin 3 → Fin 5 → E) : StageCell :=
  packVector (fun i : Fin (3 * 5) =>
    let p := finProdFinEquiv.symm i
    v p.1 p.2) (by decide)

def readNamed (c : StageCell) (i : Fin 3) (j : Fin 5) : E :=
  readVector c (by decide : 3 * 5 ≤ 33) (finProdFinEquiv (i, j))

theorem readNamed_packNamed (v : Fin 3 → Fin 5 → E) : readNamed (packNamed v) = v := by
  funext i j
  simp only [readNamed, packNamed, readVector_packVector, Equiv.symm_apply_apply]

theorem message_vector (f : Frame) (i : Fin 4) {n : ℕ} (v : Fin n → E) (fits : n ≤ 33)
    (sent : f.cells i = cellFor v) : reader.message (Fin n → E) (pack f) i = v := by
  rw [message_pack, sent]
  exact cellFor_message ((Page.sends (E := E) (width := 33) (cap := 3029804899)
    (by decide)).vector _ _ fits)

theorem message_named (f : Frame) (i : Fin 4) (v : Fin 3 → Fin 5 → E)
    (sent : f.cells i = cellFor v) : reader.message (Fin 3 → Fin 5 → E) (pack f) i = v := by
  rw [message_pack, sent]
  exact cellFor_message (Fresh24.Factored.named_fits v)

end ProtogaLattice.Akita.W22.BodyCodec
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.norm_bounds
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.unpack_pack
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.pack_injective
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.message_pack
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.nonce_pack
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.message_packPage
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.nonce_packPage
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.readVector_packVector
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.readNamed_packNamed
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.message_vector
#audit_axioms ProtogaLattice.Akita.W22.BodyCodec.message_named
