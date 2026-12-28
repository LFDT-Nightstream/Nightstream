import scripts.Create.AkitaFold

namespace CreateHistory.Akita

open Prover
open ProtogaLattice.Exec IVC.Lane

structure Relation where
  level : Nat
  groups : Array PackedFold
  payload : Payload
  coefficients : Table

def Relation.images (r : Relation) : Array (Array UInt64) :=
  (r.groups.map fun f => f.input.cm.last.image).push r.payload.last.image

def Relation.compression (r : Relation) : Array Payload :=
  (r.groups.map fun f =>
    let c := f.input.cm
    let product := (⟨c.outer.flatMap (·.image), #[]⟩ : Product)
    (⟨product,c.first,c.last⟩ : Payload)).push r.payload

private def Relation.witnessFor (r : Relation) (capacity align : Nat) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity capacity
  for f in r.groups do out := out ++ f.z ++ f.input.e ++ f.input.t
  for f in r.groups do out := out ++ f.quotient
  let g := r.groups[0]!.input.layout
  let ordinary := r.payload.ordinary
  out := out ++ digitRows ordinary.image.size g.shape.width g.digits ordinary.quotient
  let rows := r.compression
  for y in rows do out := out ++ binaryRows y.ordinary.image
  for y in rows do out := out ++ digitRows 64 g.shape.width g.digits y.first.quotient
  for y in rows do out := out ++ binaryRows y.first.image
  for y in rows do out := out ++ digitRows 32 g.shape.width g.digits y.last.quotient
  while out.size % align != 0 do out := out.push 0
  return out

def Relation.witness (r : Relation) : ByteArray :=
  r.witnessFor #[235169792,19263488,2561408][r.level]! #[2048,1024,64][r.level]!

def packedRelation (level : Nat) (cms : Array Committed) (points : Array Table) (claims : Table) :
    Write Relation := do
  let mut groups := #[]
  for i in [:cms.size] do
    let p ← preparePacked ((layouts level)[i]!) cms[i]! points[i]! claims[i]!
    groups := groups.push p
  for xs in points do for x in xs do absorbE x
  for x in claims do absorbE x
  let y := openingPayload groups
  emitWords y.last.image
  let coeff ← if level == 2 then pure #[1] else draw .evaluate groups.size
  let folds ← foldPacked groups
  return ⟨level,lastGroupFirst folds,y,lastGroupFirst coeff⟩

abbrev Requests := Fin 3 → CompressedArgument.OpeningRequest

def rootChannel (requests : Requests) (session : List UInt8) : IO Channel := do
  let some desc := AkitaRootDescriptor.descriptor row | throw <| IO.userError "missing Akita descriptor"
  let bytes := AkitaRootSponge.preamble session desc ++
    (List.ofFn requests).flatMap (fun r => AkitaCommitmentDigest.digest r.commitment)
  start ⟨bytes.toArray⟩

def prepareRoot (data : Fin 3 → Committed) (requests : Requests) : Write Relation := do
  for i in List.finRange 3 do
    unless (requests i).commitment == (data i).bytes do throw <| IO.userError "Akita commitment mismatch"
  let toWord := fun x : CompressedArgument.E => (⟨x.re.val.toUInt64,x.im.val.toUInt64⟩ : E)
  packedRelation 0 (Array.ofFn data) (Array.ofFn fun i => (requests i).point.toArray.map toWord)
    (Array.ofFn fun i => toWord (requests i).value)

end CreateHistory.Akita
