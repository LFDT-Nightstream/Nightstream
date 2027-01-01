import scripts.Create.FPrime
import scripts.Create.Prove
import ProtogaLattice.Proofs.Compression.Algebra.Ring
import ProtogaLattice.Spec.Compression.Transcript.Schedule

namespace CreateHistory.Compress

open ProtogaLattice ProtogaLattice.Exec IVC.Lane
open CompressedPrefix CompressedTranscript
open CompressedArgument (Chunk)
open Prover
attribute [local instance] Circuit.fact_nonSquare_v1

structure Fresh where
  rounds : Fin 25 → Chunk 9
  rho : Chunk 25
  running : Fin 5 → Chunk 64
  fresh : Fin 5 → Chunk 64
  sponge : Duplex.State Q

private def named (w : Witness) (cells : Matrices) (point : Table) : Vector (Vector CompressedArgument.E 64) 5 :=
  let claims := w.claims cells point
  let low := equality (point.extract 0 6) 64
  let conj := Compression.Algebra.conjugate 64 fun j => ofWord low[j]!
  let evalK := Compression.Algebra.mul 64 conj fun j => ofWord ((claims[0]!)[j]!)
  Vector.ofFn fun i => Vector.ofFn fun t =>
    if i.val == 0 then evalK t.val else ofWord ((claims[i.val]!)[t.val]!)

def proveFresh (assembly : Assembly) (acc : Running) (running : Array Nat)
    (digits : ByteArray) (input output : State) (start : Duplex.State Q) : IO Fresh := do
  let count := ((assembly.spans.foldl (· + ·) 0 + 63) / 64) * 64
  unless assembly.cells.size == 4 && count ≤ 2^25 &&
      count ≤ digits.size && count ≤ running.size do
    throw (IO.userError "wrong final lane dimensions")
  let zero := Array.replicate 64 (0 : UInt64)
  let words := arrayOf 256 fun b => if b == 255 then (Native.P - 1).toUInt64 else b.toUInt64
  let bases := words.map base
  let fr : Witness := ⟨arrayOf count (fun i => words[digits[i]!.toNat]!), zero, assembly.spans⟩
  let fresh := arrayOf count fun i => bases[digits[i]!.toNat]!
  let state := (Array.ofFn (Fin.append input output)).map (·.val.toUInt64)
  let mut tables : Tables := ⟨fresh, fr.matrixRows assembly.cells state, #[]⟩
  let ([aw, [gr, gi]], init) := runFrom start
    [.squeezeE "compress/alpha" 25, .squeezeE "compress/gamma" 1]
    | throw (IO.userError "missing fresh challenges")
  let some draws := extensionValues aw | throw (IO.userError "invalid fresh challenge pair")
  let alpha := draws.toArray.map toWord
  let gamma := toWord ⟨gr, gi⟩
  let mut sponge := init
  let mut scale : Prover.E := 1
  let mut rounds : Array (Chunk 9) := #[]
  let mut rho : Table := #[]
  for i in [:25] do
    let coeffs := tables.round (alpha.extract i alpha.size) scale gamma
    let round := withTab (fun j : Fin 9 => ofWord coeffs[j.val]!) id
    let ([[real, imag]], next) := runFrom sponge
      [.absorb "compress/fresh_round" (chunkWords round), .squeezeE "compress/fresh_rho" 1]
      | throw (IO.userError "missing fresh sum-check challenge")
    let r := toWord ⟨real, imag⟩
    scale := scale * (((1 : Prover.E) - alpha[i]!) * ((1 : Prover.E) - r) + alpha[i]! * r)
    tables := tables.advance r
    sponge := next
    rounds := rounds.push round
    rho := rho.push r
  let old : Witness := ⟨arrayOf count (fun i => running[i]!.toUInt64), zero, assembly.spans⟩
  let carried := named old assembly.cells ((Array.ofFn acc.r).map toWord)
  let final := named fr assembly.cells rho
  if h : rounds.size = 25 then
    return {
      rounds := fun i => rounds[i.val]'(by omega)
      rho := fun i => ofWord rho[i.val]!
      running := fun i j => carried[i][j]
      fresh := fun i j => final[i][j]
      sponge }
  throw (IO.userError "incomplete fresh sum-check")

end CreateHistory.Compress
