import tests.AkitaVectors
import NightstreamFPrime.Spec.Compression.Akita.Replay.Commit30

/-! The run check of the verification key `crates/ns-compress/artifacts/key30.vk` with
`keyCheck30` (`Replay/Commit30.lean`; Akita revision `d50f700`). This is an executed test, not a
theorem.

- The test reads the tag, the block count and the two parts of the key (`SPEC.md` section 4.5).
  The seed is the bytes 1 to 32 of the setup prefixes of the key, and the setup rows are their
  last 32 words.
- The seed and the rows are those of the runs on the proof vectors
  `tests/vectors/akita/key30-opening-26-26.json` and `key30-opening-27-26.json`
  (`AkitaVectors.publicOf`).
- `keyCheck30` is true for the seed and the rows of the key: it expands the seed to `2^23` elements
  and commits to them with the Lean algorithm. `registered30_of_check` gives the premises of the
  claims for `key30.aks` on the key from it.
- `keyCheck30` is false when one bit of one word of the rows changes.

Lake does not track the files that the run reads, so `scripts/validate.sh` runs this file
again. -/

namespace AkitaKey30Run

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open AkitaVectors

/-- A part of a key after its byte count, and the place after it. -/
def part (key : ByteArray) (start : ℕ) : ByteArray × ℕ :=
  let stop := start + 8 + (Setup.word key start).toNat
  (key.extract (start + 8) stop, stop)

#eval show IO Unit from do
  let key ← IO.FS.readBinFile "../../crates/ns-compress/artifacts/key30.vk"
  unless (key.extract 0 16).data == "NS-COMPRESS-VK-1".toUTF8.data do fail "the tag of the key"
  unless Setup.word key 16 == 2 ^ 19 do fail "the block count of the key"
  let (_, next) := part key 24
  let (prefixes, stop) := part key next
  unless stop == key.size ∧ prefixes.size == 548 do fail "the parts of the key"
  let seed := prefixes.extract 1 33
  let rows := Array.ofFn fun j : Fin 32 =>
    (⟨Setup.word prefixes (prefixes.size - 256 + 8 * j)⟩ : Fq)
  unless seed.data == Setup.sampleSeed.data do fail "the seed of the key is not the sample seed"
  for name in ["key30-opening-26-26.json", "key30-opening-27-26.json"] do
    let (v, o) ← load name
    let pub ← publicOf v o (layout30 Key30.w26 0 0)
    unless pub.seed.data == seed.data ∧ pub.setupRows == rows do
      fail s!"{name}: the seed or the setup rows are not those of the key"
  let start ← IO.monoMsNow
  unless keyCheck30 seed rows do fail "keyCheck30 is false for key30.vk"
  let found ← IO.monoMsNow
  IO.println s!"key30.vk: keyCheck30 is true for the seed and the 32 setup rows of the key \
    ({found - start} ms)"
  if keyCheck30 seed (rows.modify 17 fun a => ⟨a.word ^^^ 1⟩) then
    fail "keyCheck30 is true with a changed word"
  IO.println "key30.vk: keyCheck30 is false with one changed bit of the word 17 of the setup rows"

end AkitaKey30Run
