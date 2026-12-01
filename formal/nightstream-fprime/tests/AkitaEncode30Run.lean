import tests.AkitaVectors
import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodeFit
import NightstreamFPrime.Spec.Compression.Akita.Replay.EncodePlace

/-! The run check of the byte encoder of an Akita opening proof (`Replay/EncodeProof.lean`,
`Replay/EncodeGolomb.lean`) on the real openings `tests/vectors/akita/key30-opening-26-26.json` and
`key30-opening-27-26.json` (Akita revision `d50f700`). This is an executed test, not a theorem.

- `decode` gives the messages of each proof with no byte left. They fit the script
  (`Encode.fitsFrom`; `fit_of_decode` proves this for each decoded proof), and `encodeProof` of the
  messages is the proof, byte for byte (`encode_of_decode_zero` proves this for each proof that
  decodes with no byte left).
- The data of the messages are in their honest form (`Encode.DataFit`: canonical nonces in their
  shortest form), and `Encode.place` gives the offsets and the sizes of the messages.
- The payload of the terminal response decodes (`Golomb.decode`), its values fit `Golomb.Fits`,
  and `Golomb.encode` of the values is the payload, byte for byte.
- The byte budget of the payload does not take each response of the cap of the norm: 16,374
  values 384 and 10 values 512 have a squared norm below `response_l2_sq_cap` and a payload of
  24,578 bytes, above `z_payload_bytes`; `Golomb.decode` rejects it.

Lake does not track the files that the run reads, so `scripts/validate.sh` runs this file
again. -/

namespace AkitaEncode30Run

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open AkitaVectors

/-- The row of `key30.aks` of a vector. -/
def rowOf (v : Vector) : Key30.Row :=
  match v.shape with
  | (_, 27, _) => Key30.w27
  | _ => Key30.w26

#eval show IO Unit from do
  for name in ["key30-opening-26-26.json", "key30-opening-27-26.json"] do
    let (v, o) ← load name
    unless v.schedule == "crates/ns-compress/artifacts/key30.aks" do fail "the schedule"
    let file ← terminalNumbers v
    let pub ← publicOf v o (layout30 (rowOf v) file.zMax file.rice)
    let ops ← IO.ofExcept (script pub.layout pub.plan)
    let .ok (messages, rest) := decode ops v.proof | fail s!"{name}: decode fails"
    unless rest == 0 do fail s!"{name}: {rest} bytes after the last message"
    unless Encode.fitsFrom ops.toList 0 messages.toList do
      fail s!"{name}: the messages do not fit the script"
    unless (encodeProof ops messages).data == v.proof.data do
      fail s!"{name}: encodeProof does not give the proof back"
    let data := messages.toList.map (·.data)
    unless Encode.dataFitsFrom ops.toList data do
      fail s!"{name}: the data are not in their honest form (Encode.DataFit)"
    unless ((Encode.place ops.toList 0 data).map fun m => (m.offset, m.size)) ==
        messages.toList.map fun m => (m.offset, m.size) do
      fail s!"{name}: Encode.place does not give the offsets and sizes of the messages"
    let payloads := ((Encode.readers ops.toList).zip messages.toList).filterMap fun (op, m) =>
      match op, m.data with
      | .bounded .., .bytes b => some b
      | _, _ => none
    let [payload] := payloads | fail s!"{name}: {payloads.length} payloads, not one"
    let P := pub.layout.terminal.params
    let some z := Golomb.decode P payload | fail s!"{name}: the payload does not decode"
    unless Golomb.Fits P z do fail s!"{name}: the values do not fit Golomb.Fits"
    unless (Golomb.encode P z).data == payload.data do
      fail s!"{name}: Golomb.encode does not give the payload back"
    IO.println s!"{name}: {messages.size} messages in {v.proof.size} bytes; encodeProof gives \
      the proof back; the payload of z has {z.size} values in {payload.size} bytes \
      (budget {P.maxBytes}) and Golomb.encode gives it back"
    let worst : Array ℤ := Array.replicate (P.count - 10) 384 ++ Array.replicate 10 512
    let limit := pub.layout.terminal.limit
    unless centeredNormSq worst ≤ limit do fail s!"{name}: the large response is above the cap"
    let large := Golomb.encode P worst
    unless P.maxBytes < large.size ∧ (Golomb.decode P large).isNone do
      fail s!"{name}: the large response fits the byte budget"
    IO.println s!"{name}: a response of squared norm {centeredNormSq worst} ≤ {limit} has a \
      payload of {large.size} bytes, above the budget {P.maxBytes}: Golomb.decode rejects it"

end AkitaEncode30Run
