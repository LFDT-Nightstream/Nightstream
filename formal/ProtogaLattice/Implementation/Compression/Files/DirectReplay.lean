import ProtogaLattice.Implementation.Compression.Files.Direct

/-!
# Poseidon2 replay of the DR-034 factored one-step sum-checks

`compress/transcript.rs::fresh_only` and `compress/verifier.rs::verify_fresh_only`.
Use the full restored messages for the transcript. The verifier still has to
check the final values against the registered matrices and the Akita opening.
-/

namespace ProtogaLattice.Exec.IVC.Lane.DirectFile

open Circuit CompressedArgument CompressedTranscript
attribute [local instance] fact_nonSquare_v1

abbrev Sponge := Duplex.State Params.v1Modulus

def Profile.counts (p : Profile) (k : ℕ) : List ℕ :=
  [k, p.commitmentBytes, p.rounds.length, p.witnessVars] ++
    p.rounds.flatMap (fun n => [n, 9]) ++ List.replicate k 10

def pattern (p : Profile) (k : ℕ) : List Operation :=
  (p.rounds.flatMap fun n =>
    [.squeezeE "compress/alpha" n, .squeezeE "compress/gamma" 1, .squeezeE "compress/fresh_beta" 1] ++
    (List.replicate n [.absorb "compress/fresh_round" (List.replicate 18 0),
      .squeezeE "compress/fresh_rho" 1]).flatten) ++
  List.replicate k (.absorb "compress/claim" (List.replicate 10 0)) ++
  [.squeezeE "compress/omega" 1, .squeezeE "compress/mu" 1] ++
  (List.replicate p.witnessVars [.absorb "compress/round" (List.replicate 6 0),
    .squeezeE "compress/rho" 1]).flatten ++
  [.absorb "compress/value" [0,0], .squeezeF "compress/session" 4]

def start (p : Profile) (key : Key) (runs : List (List Word)) (commitment : Bytes) : Sponge :=
  let ops := [.absorb "compress/key" (byteWords key.bytes)] ++
    runs.map (Operation.absorb "compress/run") ++ [.absorb "compress/W" (byteWords commitment)]
  let root := Duplex.tag (q := Params.v1Modulus) "ProtogaLattice/v1/compress/fresh/poseidon2"
    (p.counts runs.length) ((ops ++ pattern p runs.length).map Operation.pattern)
  (runFrom (Duplex.init root) ops).2

def squeeze (state : Sponge) (n : ℕ) : List Word × Sponge :=
  match n with
  | 0 => ([], state)
  | m+1 =>
    let (x, s) := squeezeV state
    let (xs, t) := squeeze s m
    (x :: xs, t)

theorem squeeze_eq (state : Sponge) (n : ℕ) : squeeze state n = squeezeVs state n := by
  induction n generalizing state with
  | zero => rfl
  | succ m ih => simp only [squeeze, squeezeVs, ih]

def draw (s : Sponge) : E × Sponge :=
  let (x,t) := squeezeV s
  let (y,u) := squeezeV t
  (⟨x,y⟩,u)

/-- The constant term follows from the previous claim, even at alpha zero or one.
See `ProtogaLattice.Compression.Lib.factoredRound_restore`. -/
def restore (tail : Chunk 7) (alpha claim : E) : List E :=
  let t := List.ofFn tail
  let q := (claim - alpha * t.sum) :: t
  let a := 1 - alpha
  let b := alpha - a
  List.zipWith (fun x y => a*x + b*y) (q ++ [0]) (0 :: q)

def evaluate (coeffs : List E) (x : E) : E :=
  coeffs.foldr (fun c value => c + x * value) 0

def round (s : Sponge) (claim : E) (coeffs : List E) : Option (E × E × Sponge) := do
  guard (evaluate coeffs 0 + evaluate coeffs 1 = claim)
  let (r,t) := draw (absorbS s (coeffs.flatMap eElems))
  return (r, evaluate coeffs r,t)

structure Batch where
  alpha : List E
  gamma : E
  beta : E
  rho : List E
  value : E

structure Replay where
  fresh : List Batch
  omega : E
  mu : E
  rho : List E
  mainValue : E
  session : Bytes

variable {k : ℕ} {p : Profile} {valid : Bytes → Bool}

def replayWords (key : Key) (runs : Fin k → List Word) (f : File k p valid) : Option Replay := do
  let mut s := start p key (List.ofFn runs) f.witnessCommitment.val.2.val
  let mut batches := #[]
  let mut messages := List.ofFn f.fresh
  for n in p.rounds do
    let (words,t) := squeeze s (2*n)
    let alpha ← extensionValues words
    let (gamma,u) := draw t
    let (beta,v) := draw u
    s := v
    let mut value := (0 : E)
    let mut rho := #[]
    for x in alpha do
      let m :: tail := messages | none
      messages := tail
      let (r,y,state) ← round s value (restore m x value)
      rho := rho.push r
      value := y
      s := state
    batches := batches.push (Batch.mk alpha gamma beta rho.toList value)
  guard messages.isEmpty
  let claims := (List.ofFn f.named).map List.ofFn
  for c in claims do
    s := absorbS s (c.flatMap eElems)
  let (omega,t) := draw s
  let (mu,u) := draw t
  s := u
  let mut value := evaluate (claims.map (evaluate · omega)) mu
  let mut rho := #[]
  for m in List.ofFn f.main.2 do
    let (r,y,state) ← round s value [m 0, value - (m 0 + m 0) - m 1, m 1]
    rho := rho.push r
    value := y
    s := state
  let words := (squeeze (absorbS s (eElems f.witnessValue)) 4).1
  let session := "ProtogaLattice/v1/compress/akita".toUTF8.data.toList ++
    words.flatMap (fun x => wordBytes 8 x.val)
  return ⟨batches.toList,omega,mu,rho.toList,value,session⟩

def replay (key : Key) (pp : Fin k → CompressedPrefix.State)
    (st : Fin k → CompressedPrefix.Statement) (f : File k p valid) : Option Replay :=
  replayWords key (fun i => runWords (pp i) (st i) (f.input i)) f

/-- The terminal check must verify the registered batches at their replayed points,
the matrix evaluation at the aggregate point and the opening against this session. -/
def verify (layout : Profile) (canonicalCommit : Bytes → Bool)
    (st : Fin k → CompressedPrefix.Statement) (key : Key) (pp : Fin k → CompressedPrefix.State)
    (terminal : File k layout canonicalCommit → Replay → Bool)
    (bs : Bytes) : Option (File k layout canonicalCommit × Replay) := do
  let f ← read layout canonicalCommit st bs
  let d ← replay key pp st f
  guard (terminal f d)
  return (f,d)

theorem verified (layout : Profile) (canonicalCommit : Bytes → Bool)
    (st : Fin k → CompressedPrefix.Statement) (key : Key) (pp : Fin k → CompressedPrefix.State)
    (terminal : File k layout canonicalCommit → Replay → Bool)
    (bs : Bytes) (f : File k layout canonicalCommit) (d : Replay)
    (ok : verify layout canonicalCommit st key pp terminal bs = some (f,d)) :
    read layout canonicalCommit st bs = some f ∧ replay key pp st f = some d ∧ terminal f d = true := by
  obtain ⟨_,decoded,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,replayed,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,checked,ok⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj ok
  simp only [guard,Option.ite_none_right_eq_some,pure,failure] at checked
  exact ⟨decoded,replayed,checked.1⟩

end ProtogaLattice.Exec.IVC.Lane.DirectFile
