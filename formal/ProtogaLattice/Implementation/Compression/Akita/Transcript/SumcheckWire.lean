import ProtogaLattice.Spec.Compression.Akita.RingSwitch.Protocol

/-!
# Canonical root sumcheck message and challenge replay

Akita d50f700 `akita-sumcheck/src/proof_stream.rs` uses the same extension-group and
work-challenge transport for ordinary and equality-factored rounds. In the first round,
two lanes hold the public input claim. Each subsequent round restarts absorption at zero.
The 136-byte rate used by the root sponge holds 17 lanes, including the nonce.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSumcheckWire

open CompressedArgument CompressedPrefix

structure Format where
  width : ℕ
  nonceBound : ℕ
  workBits : ℕ
  absorbZeroClaim : Bool
  fitsRate : 2 + 2 * width < 17
  fitsNonce : nonceBound ≤ 128^3

abbrev Body (f : Format) := Fin f.width → E

def bodyCodec (f : Format) := element.vector f.width

def absorbElement (state : Array UInt64) (lane : ℕ) (x : E) :=
  (state.set! lane x.re.val.toUInt64).set! (lane+1) x.im.val.toUInt64

def roundState (f : Format) (first : Bool) (state : Array UInt64) (b : Body f) (nonce : Fin f.nonceBound) : Array UInt64 :=
  let start := if first && f.absorbZeroClaim then absorbElement state 0 0 else state
  let offset := if first then 2 else 0
  let absorbed := (List.finRange f.width).foldl (fun s i => absorbElement s (offset+2*i.val) (b i)) start
  Keccak.keccakF (absorbed.set! (offset+2*f.width) nonce.val.toUInt64)

structure Round (f : Format) where
  body : Body f
  nonce : Fin f.nonceBound
  challenge : E
  remaining : Bytes
  state : Array UInt64

def readRound (f : Format) (first : Bool) (state : Array UInt64) (proof : Bytes) : Option (Round f) := do
  guard (state.size = 25)
  let (b,rest) ← readFixed (bodyCodec f) proof
  let (n,tail) ← AkitaFoldResponseNonce.read f.nonceBound rest
  let work := roundState f first state b n
  guard (AkitaRingSwitch.workPasses f.workBits work)
  let r ← AkitaSuccessor.alphaAt work
  return ⟨b,n,r,tail,work⟩

attribute [local irreducible] roundState AkitaSuccessor.alphaAt AkitaRingSwitch.workPasses AkitaFoldResponseNonce.read readFixed

theorem readRound_iff (f : Format) (first : Bool) (state : Array UInt64) (proof : Bytes) (r : Round f) :
    readRound f first state proof = some r ↔ state.size = 25 ∧
      proof = (bodyCodec f).encode r.body ++ (AkitaFoldResponseNonce.leb 3 r.nonce.val ++ r.remaining) ∧
      roundState f first state r.body r.nonce = r.state ∧ AkitaRingSwitch.workPasses f.workBits r.state = true ∧
      AkitaSuccessor.alphaAt r.state = some r.challenge := by
  rcases r with ⟨b,n,ch,tail,work⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,ready,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,body,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,nonce,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,passed,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,decoded,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have size : state.size = 25 := by by_contra h; simp [guard,h] at ready
    have pass : AkitaRingSwitch.workPasses f.workBits (roundState f first state b n) = true := by by_contra h; simp [guard,h] at passed
    exact ⟨size,((readFixed_iff ..).mp body).trans (congrArg ((bodyCodec f).encode b ++ ·)
      ((AkitaFoldResponseNonce.read_iff _ f.fitsNonce ..).mp nonce)),rfl,pass,decoded⟩
  · rintro ⟨size,eq,rfl,pass,decoded⟩
    have body := (readFixed_iff (bodyCodec f) proof _ b).mpr eq
    have nonce := (AkitaFoldResponseNonce.read_iff f.nonceBound f.fitsNonce _ tail n).mpr rfl
    simp only [readRound,guard,ite_eq_left size,pure,Option.bind_eq_bind,Option.bind_some,body,nonce,pass,
      ite_true,decoded]

structure Trace (f : Format) where
  rounds : List (Round f)
  remaining : Bytes
  state : Array UInt64

def readRounds (f : Format) : ℕ → Bool → Array UInt64 → Bytes → Option (Trace f)
  | 0, _, state, raw => some ⟨[],raw,state⟩
  | n+1, first, state, raw => do
    let r ← readRound f first state raw
    let rest ← readRounds f n false r.state r.remaining
    return {rest with rounds := r :: rest.rounds}

def Replayed (f : Format) : Bool → Array UInt64 → Bytes → List (Round f) → Array UInt64 → Bytes → Prop
  | _,state,raw,[],last,tail => last = state ∧ tail = raw
  | first,state,raw,r::rs,last,tail => readRound f first state raw = some r ∧
    Replayed f false r.state r.remaining rs last tail

theorem readRounds_iff (f : Format) (n : ℕ) (first : Bool) (state : Array UInt64) (raw : Bytes) (t : Trace f) :
    readRounds f n first state raw = some t ↔ t.rounds.length = n ∧
      Replayed f first state raw t.rounds t.state t.remaining := by
  rcases t with ⟨rounds,tail,last⟩
  induction n generalizing first state raw rounds tail last with
  | zero =>
    cases rounds <;> simp [readRounds,Replayed,and_comm,eq_comm]
  | succ n ih =>
    constructor
    · intro ok
      obtain ⟨r,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨rs,_,_⟩,rest,ok⟩ := Option.bind_eq_some_iff.mp ok
      cases ok
      obtain ⟨len,rec⟩ := (ih ..).mp rest
      exact ⟨by simp [len],hr,rec⟩
    · rintro ⟨len,chain⟩
      cases rounds with
      | nil => simp at len
      | cons r rs =>
        obtain ⟨one,more⟩ := chain
        have rest : readRounds f n false r.state r.remaining = some ⟨rs,tail,last⟩ :=
          (ih ..).mpr ⟨by simpa using len,more⟩
        simp [readRounds,one,rest]

end ProtogaLattice.Exec.IVC.Lane.AkitaSumcheckWire
