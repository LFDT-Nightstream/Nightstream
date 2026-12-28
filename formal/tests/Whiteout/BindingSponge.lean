import tests.Whiteout.LinearResponse
import ProtogaLattice.Implementation.Compression.Akita.Ordinary.Child

/-! # The Akita verifier's Keccak transcript and Q64 challenge tape -/

namespace Whiteout.BindingSponge
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1

-- Spongefish 0.8.0, duplex_sponge.rs::DuplexSponge, KeccakF1600 with a 136-byte rate.
private structure Sponge where
  cursor : AkitaOrdinaryChild.Cursor
  next : ℕ

private def append (bytes : Bytes) (s : Sponge) : Sponge :=
  let data := bytes.toArray
  if data.size = 0 then s else
  ⟨(List.range ((data.size + 7) / 8)).foldl
    (fun c i => c.word (Keccak.loadLane data (8*i))) s.cursor,17⟩

private def channelStart (domain : ByteArray) :=
  append (AkitaRootSponge.sessionId ++ AkitaRootSponge.frame domain.toList)
    ⟨⟨Array.replicate 25 0,0⟩,17⟩

private def fields (xs : List E) := append (xs.flatMap element.encode)

private def pull (s : Sponge) : Bytes × Sponge :=
  let (state,i) := if s.next = 17 then (Keccak.keccakF s.cursor.state,0)
    else (s.cursor.state,s.next)
  (wordBytes 8 state[i]!.toNat,⟨⟨state,0⟩,i+1⟩)

private def squeezeWords : ℕ → Sponge → List Bytes × Sponge :=
  Nat.rec (motive := fun _ => Sponge → List Bytes × Sponge)
    (fun s => ([],s)) fun _ rest s =>
      let (w,s) := pull s
      let (ws,s) := rest s
      (w :: ws,s)

-- jolt-transcript/src/{pow.rs::SpongePow,transcript.rs::check_public_grind}.
private def grind (bits : ℕ) (nonce : Opening.Octets 8) (s : Sponge) : Option Sponge := do
  guard (1 ≤ bits ∧ bits ≤ 57 ∧ wordValue nonce.val < 2^(bits + 7))
  let (w,s) := pull (append nonce.val s)
  guard (wordValue w % 2^bits = 0)
  return s

private def draw (n : ℕ) (s : Sponge) : Option (Chunk n × Sponge) := do
  let k ← AkitaRingSwitch.poolWords n
  let (ws,s) := squeezeWords k s
  return (← Transcript.sample n ws,s)

private def squeeze (s : Sponge) : Option (Reply × Sponge) := do
  let (ws,s) := squeezeWords 3 s
  return (← (byteVector 24).decode ws.flatten,s)

private theorem pool_widths :
    [1,2,11,21,37,160].map AkitaRingSwitch.poolWords =
      [some 4,some 6,some 25,some 45,some 77,some 323] := by decide

private theorem after_grind {bits : ℕ} {nonce : Opening.Octets 8} {s t : Sponge}
    (h : grind bits nonce s = some t) :
    wordValue nonce.val < 2^(bits+7) ∧
      wordValue (pull (append nonce.val s)).1 % 2^bits = 0 ∧ t = (pull (append nonce.val s)).2 := by
  unfold grind at h
  obtain ⟨_,valid,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,passed,h⟩ := Option.bind_eq_some_iff.mp h
  simp only [guard, Option.ite_none_right_eq_some, pure, failure] at valid passed
  exact ⟨valid.1.2.2,passed.1,(Option.some.inj h).symm⟩

end Whiteout.BindingSponge
