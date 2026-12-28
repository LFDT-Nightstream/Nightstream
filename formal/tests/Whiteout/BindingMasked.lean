import tests.Whiteout.BindingSponge
import ProtogaLattice.Implementation.Compression.Akita.Transcript.CommitmentDigest

/-! # Public messages, canonical work nonces and the three masked layers at cut two -/

namespace Whiteout.BindingMasked
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.Native Whiteout.FiatShamir LaneAccCodec
attribute [local instance] Circuit.fact_nonSquare_v1
run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingSponge `Whiteout.BindingSponge
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-config/src/transcript_binding.rs::transcript_instance_descriptor,
-- adapter/src/setup.rs::build and adapter/src/support/dense-2-256.json.
private def maskedDescriptor : Bytes :=
  let words := fun xs : List ℕ => xs.flatMap (wordBytes 8)
  let digest := fun d : BitVec 256 => (wordBytes 32 d.toNat).reverse
  let seed := [1] ++ wordBytes 8 0xDEADBEEFCAFEBABE ++ List.replicate 24 0
  let row := digest 0x5a1b0ad609dac88ef65fa4115886234e56c77560be2da7db66ca3043f03da141
  let schedule := digest 0x892b6645e7a2945f202f1d79aba9a9881066f4e57f09f6ad31547f042c052461
  let plan := digest 0xbd493c4115e1ac0bfddbbd45274227bbcaec225bc511ebc4cec91331a1a697b2
  words [6] ++ (wordBytes 32 ProtogaLattice.Params.v1Modulus).reverse ++
    words [1,2,3,64,0,1,4] ++ AkitaCommitmentDigest.sha3_256 seed ++ words [1] ++
    row ++ schedule ++ plan ++ words [1,1,22,1,1,0] ++
    AkitaCommitmentDigest.sha3_256 (words [1,22,1])

private structure Reader where
  sponge : Sponge
  rest : Bytes
  pos : ℕ
  windows : Windows

private def publicPoint (pt : List E) (s : Reader) :=
  {s with sponge := fields pt s.sponge}

private def receiveBase (s : Reader) : Option ((Fin 32 → CompressedPrefix.Field) × Reader) := do
  let (v,rest) ← (fixed (word.vector 32)).read s.rest
  return (v,{s with sponge := append ((word.vector 32).encode v) s.sponge,rest,pos := s.pos+256})

private def receive (w : ℕ) (s : Reader) : Option (Chunk w × Reader) := do
  let (v,rest) ← (fixed (element.vector w)).read s.rest
  return (v,⟨fields (List.ofFn v) s.sponge,rest,s.pos+16*w,(s.pos,w) :: s.windows⟩)

-- jolt-transcript/src/pow.rs::SpongePow::read_nonce. The largest request is eleven bits.
private def varint : ℕ → Bytes → Option (ℕ × Bytes) :=
  Nat.rec (motive := fun _ => Bytes → Option (ℕ × Bytes)) (fun _ => none)
    fun _ rest bytes => do
      let x :: xs := bytes | none
      if x.toNat < 128 then return (x.toNat,xs)
      let (hi,tail) ← rest xs
      guard (hi ≠ 0)
      return (x.toNat - 128 + 128*hi,tail)

private def work (bits : ℕ) (s : Reader) : Option Reader := do
  let (v,rest) ← varint 3 s.rest
  let nonce ← (byteVector 8).decode (wordBytes 8 v)
  let channel ← grind bits nonce s.sponge
  return ⟨channel,rest,s.pos + (s.rest.length-rest.length),s.windows⟩

private def challengeVector (bits n : ℕ) (s : Reader) : Option (Chunk n × Reader) := do
  let s ← work bits s
  let (v,channel) ← draw n s.sponge
  return (v,{s with sponge := channel})

private def readRounds (width bits : ℕ) : (n : ℕ) → Reader →
    Option ((Fin n → Chunk width) × Chunk n × Reader) :=
  Nat.rec (motive := fun n => Reader → Option ((Fin n → Chunk width) × Chunk n × Reader))
    (fun s => some (Fin.elim0,Fin.elim0,s)) fun _ rest s => do
      let (msg,s) ← receive width s
      let (r,s) ← challengeVector bits 1 s
      let (msgs,rs,s) ← rest s
      return (Fin.cons msg msgs,Fin.cons (r 0) rs,s)

private structure LayerWire (n : ℕ) where
  opening : Fin 32 → CompressedPrefix.Field
  foldTape : Bytes
  child : Fin 32 → CompressedPrefix.Field
  childStart : ℕ
  alpha : E
  tau : Chunk n
  relations : Chunk 4
  rangeMsgs : Fin n → Chunk 4
  rangePoint : Chunk n
  image : E
  binary : E
  batch : E
  evalMsgs : Fin n → Chunk 3
  evalPoint : Chunk n
  value : E

-- akita-params/src/transcript_grinding/plan.rs::append_nonterminal and fold_challenge_runs.
private def readLayer (n foldBits words alphaBits : ℕ) (s : Reader) :
    Option (LayerWire n × Reader) := do
  let (opening,s) ← receiveBase s
  let s ← work foldBits s
  let (tape,channel) := squeezeWords words s.sponge
  let start := s.pos
  let (child,s) ← receiveBase {s with sponge := channel}
  let (alpha,s) ← challengeVector alphaBits 1 s
  let (tau,s) ← challengeVector 5 n s
  let (relations,s) ← challengeVector 3 4 s
  let (ms,r,s) ← readRounds 4 3 n s
  let (image,s) ← receive 1 s
  let (binary,s) ← challengeVector 1 1 s
  let (batch,s) ← challengeVector 1 1 s
  let (es,q,s) ← readRounds 3 2 n s
  let (value,s) ← receive 1 s
  return (⟨opening,tape.flatten,child,start,alpha 0,tau,relations,ms,r,image 0,binary 0,
    batch 0,es,q,value 0⟩,s)

private structure PathWire where
  root : LayerWire 23
  middle : LayerWire 21
  cut : LayerWire 20
  windows : Windows

private def readPath (witness : Bytes) (pt : Chunk 22) (raw : Bytes) (s : Sponge) :
    Option (PathWire × Sponge) := do
  let s := append (AkitaRootSponge.tag "akita-pcs/transcript/v8/sha3" ++
    AkitaRootSponge.frame maskedDescriptor) s
  let s := append (AkitaCommitmentDigest.digest witness) s
  let (a,s) ← readLayer 23 5 129 11 ⟨fields (List.ofFn pt) s,raw,0,[]⟩
  let (b,s) ← readLayer 21 4 41 11 (publicPoint (List.ofFn a.evalPoint) s)
  let (c,s) ← readLayer 20 5 52 8 (publicPoint (List.ofFn b.evalPoint) s)
  guard (s.rest = [] ∧ s.pos = raw.length)
  return (⟨a,b,c,s.windows.reverse⟩,s.sponge)

private structure Weights where
  packed : E
  parent : E
  binary : E
  linear : E

private def slot (i : ℕ) : Fin 816 := ⟨i % 816,Nat.mod_lt _ (by decide)⟩

-- akita-types/src/proof/stage1.rs::from_column_then_ring_challenges.
private def rangeHints {n : ℕ} (l : LayerWire n) (ring first : ℕ) : List RangeHint :=
  List.ofFn fun j : Fin n =>
    let k : Fin n := ⟨(j.val + (n-ring)) % n,Nat.mod_lt _ (Nat.zero_lt_of_lt j.isLt)⟩
    ⟨l.rangeMsgs j,fun i => slot (first+4*j.val+i.val),l.tau k,l.rangePoint j⟩

private def evalHints {n : ℕ} (l : LayerWire n) (first : ℕ) : List Hint :=
  List.ofFn fun j : Fin n =>
    ⟨l.evalMsgs j,fun i => slot (first+3*j.val+i.val),l.evalPoint j⟩

private def leaf : Chunk 5 := ![0,-144,108,-20,1]

private def stage {n : ℕ} (l : LayerWire n) (ring : ℕ) (i : Fin 3)
    (parent : Fin 816) (value square : E) (w : Weights) : Stage :=
  let initial := (((masked l.image (rangeSlot i)).mul l.batch).plus ⟨w.packed,[]⟩).plus
    ((masked value parent).mul w.parent)
  ⟨l.image,square,l.value,leaf,w.binary,w.linear,
    rangeOutput (rangeHints l ring (parent.val+1)),
    (evalHints l ((rangeSlot i).val+1)).foldl Hint.next initial⟩

private def stages (path : PathWire) (value : E) (aux : Chunk 3) (weights : Fin 3 → Weights) :
    Fin 3 → Stage :=
  ![stage path.root 7 0 358 value (aux 0) (weights 0),
    stage path.middle 7 1 521 path.root.value (aux 1) (weights 1),
    stage path.cut 6 2 670 path.middle.value (aux 2) (weights 2)]

private theorem points {n : ℕ} (l : LayerWire n) (first : ℕ) :
    (evalHints l first).map Hint.r = List.ofFn l.evalPoint := by
  simp [evalHints,List.map_ofFn,Function.comp_def]

private theorem selected (path : PathWire) (value : E) (aux : Chunk 3)
    (weights : Fin 3 → Weights) (i : Fin 3) :
    (stages path value aux weights i).squareMasked = aux i := by
  fin_cases i <;> rfl

end Whiteout.BindingMasked
