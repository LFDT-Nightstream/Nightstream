import ProtogaLattice.Implementation.Transcript.Hash.Keccak
import ProtogaLattice.Proofs.Compression.Akita.Root.Payload

/-!
# Akita's first root evaluation-batch draw

Akita d50f700 `proof_stream::new_verifier_channel` and `bind_instance`, Spongefish
0.8.0 `DuplexSponge<KeccakF1600, 200, 136>`, and Jolt 25d87ba `check_grind` and
`decode_pool`. Diagnostic site records contribute no absorbed bytes.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootSponge

open CompressedArgument

def padded (width : ℕ) (bs : Bytes) : Bytes := bs ++ List.replicate (width - bs.length) 0

def tag (name : String) : Bytes := padded 32 name.toUTF8.toList

def frame (bs : Bytes) : Bytes :=
  wordBytes 8 bs.length ++ bs ++ List.replicate ((8 - bs.length % 8) % 8) 0

def sessionId : Bytes :=
  shake128 (padded 168 "irtf-cfrg-fiat-shamir/session-id".toUTF8.toList ++
    tag "akita-pcs/standalone-session/v8") 32

def preamble (session descriptor : Bytes) : Bytes :=
  sessionId ++ frame session ++ tag "akita-pcs/transcript/v8/sha3" ++ frame descriptor

/-- The root transcript through its proof-of-work nonce is a whole number of 8-byte
words. Spongefish overwrites the low lanes, then permutes on the next absorb or squeeze. -/
def squeezeState (bytes : Bytes) : Option (Array UInt64) := do
  guard (bytes.length % 8 = 0 ∧ 0 < bytes.length)
  let data := bytes.toArray
  let words := data.size / 8
  return (List.range ((words + 16) / 17)).foldl (fun state b =>
    let filled := (List.range (min 17 (words - 17*b))).foldl (fun s i =>
      s.set! i (Keccak.loadLane data (8*(17*b+i)))) state
    Keccak.keccakF filled) (Array.replicate 25 0)

def nonceBytes (n : Fin 512) : Bytes :=
  if n.val < 128 then [n.val.toUInt8] else [(128 + n.val % 128).toUInt8, (n.val / 128).toUInt8]

def readNonce : Bytes → Option (Fin 512 × Bytes)
  | [] => none
  | b :: rest =>
    if b.toNat < 128 then some (⟨b.toNat, b.toNat_lt.trans (by decide)⟩,rest)
    else match rest with
      | [] => none
      | c :: tail =>
        if h : 0 < c.toNat ∧ c.toNat < 4 then
          some (⟨b.toNat % 128 + 128*c.toNat, by omega⟩,tail)
        else none

theorem readNonce_iff (bs : Bytes) (n : Fin 512) (tail : Bytes) :
    readNonce bs = some (n,tail) ↔ bs = nonceBytes n ++ tail := by
  constructor
  · cases bs with
    | nil => simp [readNonce]
    | cons b rest =>
      simp only [readNonce]
      split
      next small =>
        rintro eq
        cases eq
        simp [nonceBytes,small]
      next large =>
        cases rest with
        | nil => simp
        | cons c rest =>
          simp only
          split
          next range =>
            intro eq
            cases eq
            have hb := b.toNat_lt
            have long : ¬ b.toNat % 128 + 128*c.toNat < 128 := by omega
            have lo : 128 + (b.toNat % 128 + 128*c.toNat) % 128 = b.toNat := by omega
            have hi : (b.toNat % 128 + 128*c.toNat) / 128 = c.toNat := by omega
            simp only [nonceBytes,ite_eq_right long,List.cons_append,List.nil_append,lo,hi]
            simp
          next => simp
  · rintro rfl
    have hn := n.isLt
    by_cases short : n.val < 128
    · have h : n.val % 256 = n.val := Nat.mod_eq_of_lt (by omega)
      simp [nonceBytes,readNonce,short,h]
    · have h1 : (128 + n.val % 128) % 256 = 128 + n.val % 128 := Nat.mod_eq_of_lt (by omega)
      have h2 : (n.val / 128) % 256 = n.val / 128 := Nat.mod_eq_of_lt (by omega)
      simp only [nonceBytes,ite_eq_right short,List.cons_append,List.nil_append,readNonce,UInt8.toNat_ofNat',h1,h2]
      split
      · omega
      · split
        next => congr 3; omega
        next => omega

theorem root_grind_bits :
    2 * Params.v1Modulus^2 < 3 * 2^128 ∧ 3 * 2^128 ≤ 4 * Params.v1Modulus^2 := by decide

def pool (bs : Bytes) : Option (Fin 3 → E) := do
  guard (bs.length = 64)
  let words := (List.range 8).filterMap fun i =>
    let n := wordValue ((bs.drop (8*i)).take 8)
    if h : n < Params.v1Modulus then some (⟨n,h⟩ : Fin Params.v1Modulus) else none
  match words with
  | ar :: ai :: br :: bi :: cr :: ci :: _ => some ![⟨ar,ai⟩, ⟨br,bi⟩, ⟨cr,ci⟩]
  | _ => none

/-- After the proof-of-work check and the pooled draw, the next squeeze starts at byte
72 of this state. As in Spongefish, the next nonempty absorb starts at byte zero. -/
structure Draw where
  weights : Fin 3 → E
  nonce : Fin 512
  remaining : Bytes
  state : Array UInt64

/-- `publicBytes` comprises the three commitment digests, the ordered point vectors,
the three evaluations, and the 32 canonical payload coefficients. `suffix` begins at the nonce. -/
def replay (session descriptor publicBytes suffix : Bytes) : Option Draw := do
  let (nonce,remaining) ← readNonce suffix
  let state ← squeezeState (preamble session descriptor ++ publicBytes ++ wordBytes 8 nonce.val)
  let bytes := Keccak.rateBytes 72 state
  guard (wordValue (bytes.take 8) % 4 = 0)
  let weights ← pool (bytes.drop 8)
  return ⟨weights,nonce,remaining,state⟩

attribute [local irreducible] squeezeState preamble Keccak.rateBytes pool wordValue readNonce

/-- A successful replay both checks the canonical nonce and returns the precise
extension-field coefficients squeezed immediately after its eight-byte check. -/
theorem replay_iff (session descriptor publicBytes suffix : Bytes) (d : Draw) :
    replay session descriptor publicBytes suffix = some d ↔
      suffix = nonceBytes d.nonce ++ d.remaining ∧
      squeezeState (preamble session descriptor ++ publicBytes ++ wordBytes 8 d.nonce.val) = some d.state ∧
      wordValue ((Keccak.rateBytes 72 d.state).take 8) % 4 = 0 ∧
      pool ((Keccak.rateBytes 72 d.state).drop 8) = some d.weights := by
  rcases d with ⟨weights,nonce,remaining,state⟩
  constructor
  · intro ok
    obtain ⟨⟨n,tail⟩,read,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨s,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,pass,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨γ,decoded,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    exact ⟨(readNonce_iff _ _ _).mp read,hs,by by_contra bad; simp [guard,bad] at pass,decoded⟩
  · rintro ⟨encoded,hs,pass,decoded⟩
    simp only [replay, (readNonce_iff _ _ _).mpr encoded, Option.bind_eq_bind, Option.bind_some, hs,
      guard, ite_eq_left pass, pure, decoded]

theorem replay_nonce (session descriptor publicBytes suffix : Bytes) (d : Draw)
    (ok : replay session descriptor publicBytes suffix = some d) :
    suffix = nonceBytes d.nonce ++ d.remaining :=
  ((replay_iff session descriptor publicBytes suffix d).mp ok).1

end ProtogaLattice.Exec.IVC.Lane.AkitaRootSponge
