import ProtogaLattice.Proofs.Compression.Opening.Verifier

/-!
# The opening verifier's transcript: Keccak in overwrite mode

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 12.

`OpeningVerifier.Channel` at the transcript that the pinned verifier runs. Read from source
(spongefish 0.8.0, Akita `d50f700`, Jolt `25d87ba`, paths under each crate's `src/`):

* the sponge, `spongefish/duplex_sponge.rs`, `DuplexSponge<KeccakF1600, 200, 136>`: a nonempty
  absorb overwrites the rate from the absorb position, permuting when the rate is full, and
  ends a run of squeezes; a nonempty squeeze restarts the absorb position, and permutes
  before it reads where the rate is used up;
* every absorb and every squeeze covers whole 8-byte words
  (`akita-transcript/proof_stream.rs`, `PROTOCOL_VERSION`), so the sponge is modelled on
  words of 64 bits;
* an item's absorbed form: field elements as their words (`proof_stream.rs`, `receive_atoms`),
  a byte string padded with zeros to a word (`receive_byte_group`), a bounded payload as the
  word of its length and then its padded bytes (`receive_bounded_bytes`), a nonce as one word
  (`proof_stream/nonce.rs`, `NonceAtom::word`; Jolt `jolt-transcript/pow.rs`, `nonce_word`);
* a proof of work squeezes 8 bytes after the nonce's word, and the challenge after it
  continues the same run of squeezes (Jolt `jolt-transcript/verifier.rs:100-121`);
* a public string is absorbed padded to a word and writes no proof byte
  (`proof_stream/channel.rs`, `public`).

The public strings that the verifier absorbs between the items are the parameter `between`:
a function of the transcript so far. The verifier derives them from the statement, the
items and the challenges.

* `Sponge`, `Sponge.absorb`, `Sponge.squeeze`: the duplex sponge on words.
* `wordsOf`, `itemWords`, `tapeOf`: the absorbed form of an item and the bytes of a challenge.
* `Event`, `State`, `channel`, `start`: **the transcript as a channel.**
* `squeeze_fst`, `work_fst`, `absorb_events`: what the channel returns is what the sponge
  squeezes, and the transcript so far is recorded in order.
* `Bound`, `boundChannel`, `boundStart`, `replay_bound`, `verify_bound`: **one channel for
  every statement**, whose state carries the statement's public strings, and whose verifier
  is that of the statement's channel.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningKeccak

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier CompressedArgument

/-- The words of the rate of `DuplexSponge<KeccakF1600, 200, 136>`. -/
def rate : ℕ := 17

/-- **The duplex sponge**: the 25 lanes, the words absorbed into the rate since the last
permutation and the words squeezed from it (`spongefish/duplex_sponge.rs`, `DuplexSponge`). -/
structure Sponge where
  lanes : Array UInt64
  absorbed : ℕ
  squeezed : ℕ

/-- The sponge before any absorb (`DuplexSponge::with_permutation`). -/
def Sponge.empty : Sponge := ⟨Array.replicate 25 0, 0, rate⟩

/-- Overwrite the rate with `words` from the absorb position, permuting when it is full. -/
def Sponge.write (s : Sponge) : List UInt64 → Sponge
  | [] => s
  | w :: rest =>
    let lanes := if s.absorbed = rate then Keccak.keccakF s.lanes else s.lanes
    let position := if s.absorbed = rate then 0 else s.absorbed
    Sponge.write ⟨lanes.set! position w, position + 1, s.squeezed⟩ rest

/-- **Absorb**: the empty string changes nothing; another string ends the run of squeezes
(`DuplexSpongeInterface::absorb`). -/
def Sponge.absorb (s : Sponge) (words : List UInt64) : Sponge :=
  if words.isEmpty then s else Sponge.write { s with squeezed := rate } words

/-- Read `count` words of the rate from the squeeze position, permuting when it is used up. -/
def Sponge.read (s : Sponge) : ℕ → List UInt64 × Sponge
  | 0 => ([], s)
  | count + 1 =>
    let lanes := if s.squeezed = rate then Keccak.keccakF s.lanes else s.lanes
    let position := if s.squeezed = rate then 0 else s.squeezed
    let rest := Sponge.read ⟨lanes, s.absorbed, position + 1⟩ count
    (lanes[position]! :: rest.1, rest.2)

/-- **Squeeze**: no word changes nothing; otherwise the absorb position restarts
(`DuplexSpongeInterface::squeeze`). -/
def Sponge.squeeze (s : Sponge) (count : ℕ) : List UInt64 × Sponge :=
  if count = 0 then ([], s) else Sponge.read { s with absorbed := 0 } count

/-- The little-endian word of at most 8 bytes. -/
def wordOf (bs : Bytes) : UInt64 :=
  bs.foldr (fun b w => b.toUInt64 ||| (w <<< 8)) 0

/-- **A byte string as words**, padded with zeros to a whole word (`proof_stream.rs`,
`word_padded`). -/
def wordsOf (bs : Bytes) : List UInt64 :=
  (List.range ((bs.length + 7) / 8)).map fun i => wordOf ((bs.drop (8 * i)).take 8)

/-- The 8 little-endian bytes of a word. -/
def bytesOf (w : UInt64) : Bytes :=
  (List.range 8).map fun i => (w >>> (8 * i).toUInt64).toUInt8

/-- **The absorbed form of an item.** -/
def itemWords : (s : Slot) → s.Val → List UInt64
  | .fields count, v => (List.finRange count).map fun i => (v i).val.toUInt64
  | .bytes _, v => wordsOf v.val
  | .bounded _ _, v => v.val.length.toUInt64 :: wordsOf v.val
  | .nonce _ _ _ _ _, v => [v.val.toUInt64]

/-- The first `bytes` bytes of squeezed words as a challenge message. -/
def tapeOf (bytes : ℕ) (words : List UInt64) : Tape bytes :=
  let squeezed := (words.flatMap bytesOf).toArray
  fun i => ⟨(squeezed[i.val]!).toNat, UInt8.toNat_lt _⟩

/-- **One event of the transcript**: an item, a challenge message, or the word of a proof of
work. -/
inductive Event where
  | item (s : Slot) (value : s.Val)
  | challenge (bytes : ℕ) (tape : Tape bytes)
  | work (word : ℕ)

/-- **The transcript's state**: the sponge and the events so far, the latest first. -/
structure State where
  sponge : Sponge
  events : List Event

/-- Record an event, then absorb the public strings that follow it. -/
def record (between : List Event → List Bytes) (st : State) (sponge : Sponge) (e : Event) :
    State :=
  ⟨(between (e :: st.events)).foldl (fun s string => s.absorb (wordsOf string)) sponge,
    e :: st.events⟩

/-- **The pinned verifier's transcript as a channel**, with the public strings that follow a
transcript as `between`. A challenge of `bytes` bytes squeezes the words that hold them; the
verifier squeezes whole words only. -/
def channel (between : List Event → List Bytes) : Channel State where
  absorb st s v := record between st (st.sponge.absorb (itemWords s v)) (.item s v)
  squeeze st bytes :=
    let squeezed := st.sponge.squeeze ((bytes + 7) / 8)
    (tapeOf bytes squeezed.1, record between st squeezed.2 (.challenge bytes (tapeOf bytes squeezed.1)))
  work st :=
    let squeezed := st.sponge.squeeze 1
    ((squeezed.1.headD 0).toNat, record between st squeezed.2 (.work (squeezed.1.headD 0).toNat))

/-- **The first state**: the preamble (`OpeningVerifier.openingPreamble`) and the public
strings before the first item. -/
def start (between : List Event → List Bytes) (preamble : Bytes) : State :=
  ⟨(between []).foldl (fun s string => s.absorb (wordsOf string))
    (Sponge.empty.absorb (wordsOf preamble)), []⟩

theorem squeeze_fst (between : List Event → List Bytes) (st : State) (bytes : ℕ) :
    ((channel between).squeeze st bytes).1 =
      tapeOf bytes (st.sponge.squeeze ((bytes + 7) / 8)).1 := rfl

theorem work_fst (between : List Event → List Bytes) (st : State) :
    ((channel between).work st).1 = ((st.sponge.squeeze 1).1.headD 0).toNat := rfl

/-- **The channel records the transcript in order.** -/
theorem absorb_events (between : List Event → List Bytes) (st : State) (s : Slot) (v : s.Val) :
    ((channel between).absorb st s v).events = .item s v :: st.events ∧
      ((channel between).squeeze st 0).2.events.tail = st.events ∧
      ((channel between).work st).2.events.tail = st.events :=
  ⟨rfl, rfl, rfl⟩

/-- **A transcript's state with its statement's public strings.** The strings depend on the
statement, and the channel of a row does not: the state carries them from the first state. -/
structure Bound where
  between : List Event → List Bytes
  state : State

/-- **The pinned verifier's transcript as one channel for every statement.** -/
def boundChannel : Channel Bound where
  absorb b s v := ⟨b.between, (channel b.between).absorb b.state s v⟩
  squeeze b bytes :=
    (((channel b.between).squeeze b.state bytes).1,
      ⟨b.between, ((channel b.between).squeeze b.state bytes).2⟩)
  work b := (((channel b.between).work b.state).1, ⟨b.between, ((channel b.between).work b.state).2⟩)

def boundStart (between : List Event → List Bytes) (preamble : Bytes) : Bound :=
  ⟨between, start between preamble⟩

/-- **The replay on the one channel is the replay on the statement's channel.** -/
theorem replay_bound (between : List Event → List Bytes) :
    ∀ (steps : List Step) (st : State) (v : Values (slots steps)),
      replay boundChannel steps ⟨between, st⟩ v = replay (channel between) steps st v
  | [], _, _ => rfl
  | .recv s :: rest, st, v => by
    unfold replay
    exact congrArg _ (replay_bound between rest _ v.2)
  | .grind bits s :: rest, st, v => by
    unfold replay
    show (if grindAccepts bits ((channel between).work ((channel between).absorb st s v.1)).1 then _
      else _) = _
    split
    · exact congrArg _ (replay_bound between rest _ v.2)
    · rfl
  | .draw bytes :: rest, st, v => by
    unfold replay
    exact congrArg _ (replay_bound between rest _ v)

/-- **The verifier on the one channel is the verifier on the statement's channel.** -/
theorem verify_bound (between : List Event → List Bytes) (steps : List Step)
    (check : Trace steps → Bool) (preamble proof : Bytes) :
    verify boundChannel steps check (boundStart between preamble) proof =
      verify (channel between) steps check (start between preamble) proof := by
  unfold verify boundStart
  split
  · rfl
  · rw [replay_bound]

end ProtogaLattice.Exec.IVC.Lane.OpeningKeccak
