import W22Body

/-! # W22 body round trips and nonce boundaries -/

namespace ProtogaLattice.Tests.W22Body

open Akita.W22.BodyCodec
open NightstreamFPrime.Spec.Compression.Akita.Extract

def sample : Frame where
  cells i := (fun j => ⟨⟨i.val + j.val, by change _ < 18446744073709551557; omega⟩,
    ⟨Exec.Memory.fieldModulus - 1, by decide⟩⟩, ⟨3029804899 - i.val, by omega⟩)
  nonce := ⟨4294967295, by decide⟩

#guard width == 2132
#guard pack sample 0 == 0
#guard pack sample 8 == 196
#guard pack sample 532 == 1
#guard pack sample 2128 == 255
#guard (unpack (pack sample)).nonce.val == 4294967295
#guard ((unpack (pack sample)).cells 3).2.val == 3029804896
#guard (((unpack (pack sample)).cells 3).1 32).re.val == 35
#guard (((unpack (pack sample)).cells 3).1 32).im.val == Exec.Memory.fieldModulus - 1

example {D M : Type} [Nonempty M] (p : Page D E 4 33 3029804899) :
    reader.message M (packPage p) 4 = Page.read.message M p 4 :=
  message_packPage p M 4

def named (i : Fin 3) (j : Fin 5) : E :=
  ⟨Fin.ofNat _ i.val, Fin.ofNat _ j.val⟩

#guard (readNamed ((unpack (pack ⟨fun _ => packNamed named, 0⟩)).cells 2) 2 4).re.val == 2
#guard (readNamed ((unpack (pack ⟨fun _ => packNamed named, 0⟩)).cells 2) 2 4).im.val == 4

example (f : Frame) (i : Fin 4) (v : Fin 3 → E) (h : f.cells i = cellFor v) :
    reader.message (Fin 3 → E) (pack f) i = v :=
  message_vector f i v (by decide) h

example (f : Frame) (i : Fin 4) (v : Fin 9 → E) (h : f.cells i = cellFor v) :
    reader.message (Fin 9 → E) (pack f) i = v :=
  message_vector f i v (by decide) h

end ProtogaLattice.Tests.W22Body
