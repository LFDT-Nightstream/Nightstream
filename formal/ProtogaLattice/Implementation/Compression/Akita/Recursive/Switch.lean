import ProtogaLattice.Implementation.Compression.Akita.Recursive.Opening

/-!
# Successor payload and ring-switch draws at the recursive key30 folds

Akita d50f700 `fold/mod.rs::receive_next_witness` and
`stages/ring_switch.rs::ring_switch_verifier_with_challenges`. Levels 1–5 receive
the next outer commitment. Level 6 receives the sent terminal T fields and its last-block
digest. The verifier draws alpha, tau0, then tau1 from the resulting transcript.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSwitch

open CompressedArgument CompressedPrefix AkitaRingSwitch

inductive Successor where
  | outer32 | outer192 | terminalT
  deriving DecidableEq, Repr

def Successor.words : Successor → Nat
  | .outer32 => 32
  | .outer192 => 192
  | .terminalT => 2048

def Successor.digestBytes : Successor → Field
  | .terminalT => 32
  | _ => 0

structure Shape where
  successor : Successor
  alphaBits : Nat
  tau0Vars : Nat
  tau1Vars : Nat
  deriving DecidableEq, Repr

def shapes (row : Nat × Nat) : Option (List Shape) := do
  let (first,second,third,fourth) ← match row with
    | (26,27) => some (⟨.outer32,9,24,5⟩,⟨.outer32,8,21,4⟩,⟨.outer32,8,19,4⟩,⟨.outer192,8,18,4⟩)
    | (27,28) | (29,30) | (30,30) =>
      some (⟨.outer32,10,24,5⟩,⟨.outer32,8,21,4⟩,⟨.outer32,8,19,4⟩,⟨.outer192,8,18,4⟩)
    | (28,29) | (29,29) =>
      some (⟨.outer32,11,25,4⟩,⟨.outer32,8,22,4⟩,⟨.outer32,8,19,4⟩,⟨.outer192,7,18,5⟩)
    | _ => none
  return [first,second,third,fourth,⟨.outer192,7,17,4⟩,⟨.terminalT,7,17,4⟩]

def Shape.forLevel (row : Nat × Nat) : Nat → Option Shape
  | 0 => none
  | i+1 => (shapes row).bind fun levels => levels[i]?

abbrev Payload (kind : Successor) := (Fin kind.words → Field) × List.Vector UInt8 kind.digestBytes.val

def payloadCodec (kind : Successor) : Codec (Payload kind) :=
  (fixed (word.vector kind.words)).pair (fixed (byteVector kind.digestBytes))

def fieldWords (kind : Successor) (p : Payload kind) := List.ofFn fun i => (p.1 i).val.toUInt64

def digestWords (kind : Successor) (p : Payload kind) :=
  (List.range (kind.digestBytes.val/8)).map fun i => Keccak.loadLane p.2.val.toArray (8*i)

def payloadWords (kind : Successor) (p : Payload kind) := fieldWords kind p ++ digestWords kind p

def absorb (state : Array UInt64) (kind : Successor) (p : Payload kind) : AkitaOrdinaryChild.Cursor :=
  (payloadWords kind p).foldl AkitaOrdinaryChild.Cursor.word ⟨state,0⟩

structure Checkpoint (g : Shape) where
  payload : Payload g.successor
  alphaNonce : Fin (2^(g.alphaBits+7))
  alpha : E
  tau0 : Site 4096
  tau1 : Site 1024

def alphaState (s : Array UInt64) (g : Shape) (p : Payload g.successor) (nonce : Fin (2^(g.alphaBits+7))) :=
  Keccak.keccakF ((absorb s g.successor p).word nonce.val.toUInt64).state

def read (g : Shape) (response : AkitaRecursiveFold.Checkpoint) : Option (Checkpoint g) := do
  guard (response.continuation.state.size = 25)
  let (p,rest) ← (payloadCodec g.successor).read response.remaining
  let (n,tail) ← AkitaFoldResponseNonce.read (2^(g.alphaBits+7)) rest
  let s := alphaState response.continuation.state g p n
  guard (workPasses g.alphaBits s)
  let a ← AkitaSuccessor.alphaAt s
  let t ← draw 4096 5 g.tau0Vars s tail
  let u ← draw 1024 3 g.tau1Vars t.continuation.state t.remaining
  return ⟨p,n,a,t,u⟩

def readAt (row : Nat × Nat) (level : Nat) (response : AkitaRecursiveFold.Checkpoint) :
    Option ((g : Shape) × Checkpoint g) := do
  let g ← Shape.forLevel row level
  return ⟨g,← read g response⟩

theorem readAt_iff (row : Nat × Nat) (level : Nat) (r : AkitaRecursiveFold.Checkpoint)
    (g : Shape) (c : Checkpoint g) : readAt row level r = some ⟨g,c⟩ ↔
      Shape.forLevel row level = some g ∧ read g r = some c := by
  constructor
  · intro h
    obtain ⟨shape,registered,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,ok,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact ⟨registered,ok⟩
  · rintro ⟨registered,ok⟩
    simp [readAt,registered,ok]

def child (row : Nat × Nat) (c : AkitaOrdinaryChild.Checkpoint) := do
  readAt row 1 (← AkitaRecursiveFold.child row c)

theorem child_iff (row : Nat × Nat) (c : AkitaOrdinaryChild.Checkpoint) (out : (g : Shape) × Checkpoint g) :
    child row c = some out ↔ ∃ r, AkitaRecursiveFold.child row c = some r ∧ readAt row 1 r = some out :=
  Option.bind_eq_some_iff

attribute [local irreducible] AkitaFoldResponseNonce.read AkitaSuccessor.alphaAt draw alphaState workPasses payloadCodec

theorem read_iff (g : Shape) (response : AkitaRecursiveFold.Checkpoint) (c : Checkpoint g)
    (width : 2^(g.alphaBits+7) ≤ 128^3) :
    read g response = some c ↔ response.continuation.state.size = 25 ∧ ∃ tail,
      response.remaining = (payloadCodec g.successor).encode c.payload ++
        (AkitaFoldResponseNonce.leb 3 c.alphaNonce.val ++ tail) ∧
      let s := alphaState response.continuation.state g c.payload c.alphaNonce
      workPasses g.alphaBits s = true ∧ AkitaSuccessor.alphaAt s = some c.alpha ∧
      draw 4096 5 g.tau0Vars s tail = some c.tau0 ∧
      draw 1024 3 g.tau1Vars c.tau0.continuation.state c.tau0.remaining = some c.tau1 := by
  rcases c with ⟨p,n,a,t,u⟩
  dsimp only
  constructor
  · intro h
    obtain ⟨_,valid,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨_,mid⟩,hp,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨_,tail⟩,hn,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,pass,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,ha,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,ht,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,hu,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    refine ⟨?_,tail,((payloadCodec _).canonical ..).mp hp |>.trans (congrArg (_ ++ ·)
      ((AkitaFoldResponseNonce.read_iff _ width ..).mp hn)),?_,ha,ht,hu⟩
    · by_contra h
      simp_all [guard]
    · by_contra h
      simp_all [guard]
  · rintro ⟨size,tail,bytes,pass,ha,ht,hu⟩
    have hp := ((payloadCodec _).canonical ..).mpr bytes
    have hn := (AkitaFoldResponseNonce.read_iff _ width (AkitaFoldResponseNonce.leb 3 n.val ++ tail) tail n).mpr rfl
    simp only [read,guard,ite_eq_left size,pure,Option.bind_eq_bind,Option.bind_some,hp,hn,pass,ite_true,ha,ht,hu]

theorem selected_width (row : Nat × Nat) (i : Nat) (g : Shape) (found : Shape.forLevel row (i+1) = some g) :
    2^(g.alphaBits+7) ≤ 128^3 := by
  obtain ⟨levels,registered,atLevel⟩ := Option.bind_eq_some_iff.mp found
  have h : levels.all (fun s => decide (s.alphaBits ≤ 11)) = true := by
    unfold shapes at registered
    split at registered <;> first | (cases registered; decide) | contradiction
  have bound : g.alphaBits ≤ 11 := of_decide_eq_true (List.all_eq_true.mp h g (List.mem_of_getElem? atLevel))
  exact (Nat.pow_le_pow_right (by decide) (show g.alphaBits+7 ≤ 18 by omega)).trans (by decide)

theorem transcript (row : Nat × Nat) (i : Nat) (g : Shape) (r : AkitaRecursiveFold.Checkpoint) (c : Checkpoint g)
    (found : Shape.forLevel row (i+1) = some g) (ok : read g r = some c) :
    r.remaining = (payloadCodec g.successor).encode c.payload ++
      (AkitaFoldResponseNonce.leb 3 c.alphaNonce.val ++ (AkitaFoldResponseNonce.leb 3 c.tau0.nonce.val ++
        (AkitaFoldResponseNonce.leb 3 c.tau1.nonce.val ++ c.tau1.remaining))) ∧
    c.tau0.point.length = g.tau0Vars ∧ c.tau1.point.length = g.tau1Vars := by
  obtain ⟨_,tail,bytes,_,_,ht,hu⟩ := (read_iff _ _ _ (selected_width _ _ _ found)).mp ok
  obtain ⟨_,b0,_,_,_,d0,_⟩ := (draw_iff _ _ _ (by decide) ..).mp ht
  obtain ⟨_,b1,_,_,_,d1,_⟩ := (draw_iff _ _ _ (by decide) ..).mp hu
  refine ⟨by rw [bytes,b0,b1],?_,?_⟩
  · simp [(decodePoint_iff ..).mp d0 |>.2.2]
  · simp [(decodePoint_iff ..).mp d1 |>.2.2]

abbrev Next := CompressedTranscript.Key → (Nat × Nat) → AkitaOrdinaryChild.Checkpoint →
  AkitaRecursiveFold.Checkpoint → ((g : Shape) × Checkpoint g) → Bool

def afterResponse (next : Next) : AkitaRecursiveOpening.Next :=
  fun key row batch response => (readAt row 1 response).any (next key row batch response)

def verify (next : Next) : CompressedVerifiedFile.VerifyOpening := AkitaRecursiveOpening.verify (afterResponse next)

theorem child_switch (next : Next) (key : CompressedTranscript.Key) (row : Nat × Nat) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (value : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch (afterResponse next))
      key row s t two) key row d s t two = some value) :
    ∃ three batch response out, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      readAt row 1 response = some out ∧ next key row batch response out = true := by
  obtain ⟨three,batch,response,_,_,setup,child,fold,_,_,_,_,_,cont⟩ :=
    AkitaRecursiveOpening.child_response (afterResponse next) key row d s t two value resolved
  change (readAt row 1 response).any (next key row batch response) = true at cont
  cases h : readAt row 1 response with
  | none => simp [h] at cont
  | some out => exact ⟨three,batch,response,out,setup,child,fold,h,by simpa [h] using cont⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSwitch
