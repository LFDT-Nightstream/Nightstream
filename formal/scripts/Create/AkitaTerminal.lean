import scripts.Create.AkitaTerminalResponse

namespace CreateHistory.Akita

open ProtogaLattice.Exec IVC.Lane Native Prover

private def sendWithDigest (words : Array UInt64) (count : Nat) : Write Unit := do
  emitWords (words.extract 0 count)
  emitDigest (words.extract count words.size)

def commitTerminal (witness : ByteArray) : Write (Array UInt64) := do
  let input ← commitProjected 7 witness
  let t := input.inner.flatMap (·.image)
  sendWithDigest t AkitaTerminalCheck.tFieldElems
  return t

-- AkitaTerminalCheck.readRice reads a unary quotient followed by eight low bits.
private def rice (z : Array UInt64) : IO ByteArray := do
  let mut out := ByteArray.empty
  let mut bits := 0
  let mut pending := 0
  for word in z do
    let x := word.toNat
    let u := if x ≤ P/2 then 2*x else 2*(P-x)-1
    let q := u / 256
    if q > 255 then throw (IO.userError "terminal Rice quotient overflow")
    let code := (1 <<< q)-1 + ((u%256) <<< (q+1))
    bits := bits + (code <<< pending)
    pending := pending + q + 9
    while pending ≥ 8 do
      out := out.push bits.toUInt8
      bits := bits >>> 8
      pending := pending - 8
  if pending != 0 then out := out.push bits.toUInt8
  unless out.size ≤ AkitaTerminalCheck.zPayloadLimit do throw (IO.userError "terminal frame too large")
  return (encodeWords #[out.size.toUInt64]).extract 0 4 ++ out

def terminal (witness : ByteArray) (t : Array UInt64) (point : Table) (claim : E) : Write Unit := do
  let s := witnessShape 7
  unless t.size == s.rank*s.d*s.blocks && witness.size == AkitaTerminalCheck.witnessLength do
    throw (IO.userError "invalid Akita terminal dimensions")
  let eval ← evaluation s witness point claim
  sendWithDigest eval.e AkitaTerminalCheck.eFieldElems
  let folded ← foldProjected 7 witness
  let payload ← rice folded.z
  modify fun c => {c with proof := c.proof ++ payload}

end CreateHistory.Akita
