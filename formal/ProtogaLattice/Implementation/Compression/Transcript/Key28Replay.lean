import ProtogaLattice.Implementation.Compression.Files.Key28File
import ProtogaLattice.Implementation.Compression.Files.Key28Schedule
import ProtogaLattice.Proofs.IVC.Scheme.Key28Bridge

/-! # Rank-16 kind-15 replay in `compress/claim.rs` and `compress/transcript.rs` -/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.IVC.Lane.Key28Transcript

open Circuit CompressedArgument CompressionKey Key28File
open CompressedTranscript (Word Operation byteWords chunkWords namedWords roundOps weightDraws run run_lengths)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

def key28StateHash (pp : State) (steps : ℕ) (z0 zn : State) (acc : Running) : State :=
  let hash : LaneHash Params.v1Modulus 2 64 16 6 18 4 3 1 :=
    laneHash Duplex.v1 Params.v2Key28.words 64 16 6 18 (mergedKh 4 7) 4 3 1 4
  let domain := Duplex.tag (q := Params.v1Modulus) StackIVC.ivcDomainLabel Params.v2Key28.words
    (StackIVC.statePattern 4 4)
  let words := List.ofFn pp ++ [Fin.ofNat Params.v1Modulus steps] ++ List.ofFn z0 ++ List.ofFn zn ++
    Duplex.elemsOfBytes (hash.digest acc)
  fun j => (Duplex.hash Duplex.v1 domain words 4).getD j.val 0

theorem key28StateHash_eq {e : ℕ} (h8 : 4+4 < 2^e) (seed : Bytes) (B : Block Params.v1Modulus 4)
    (spans : List Span) (pp : State) (steps : ℕ) (z0 zn : State) (acc : Running) :
    key28StateHash pp steps z0 zn acc =
      (v2Key28LaneIVC h8 seed B spans).stateHash ⟨pp, steps, z0, zn, acc⟩ := rfl

def prefixWords (pp : State) (steps : ℕ) : List Word :=
  List.ofFn pp ++ [Fin.ofNat Params.v1Modulus steps, 2^18, 4]

def registeredParts (pp : State) (s : Statement) (p : Part s.steps) : List Word :=
  prefixWords pp s.steps ++ (if 2 ≤ s.steps then laneAccElems 2 p.running else []) ++
    vecElems p.commitment ++ List.ofFn (Fin.append p.input (key28StateHash pp s.steps s.z0 s.zn p.running))

def counts {k : ℕ} (steps : Fin k → ℕ) (wBytes vBytes span witnessVars : ℕ) : List ℕ :=
  [claimCount steps, wBytes, vBytes, k, span, witnessVars, 24] ++
  (List.replicate k [24,9]).flatten ++ List.replicate (claimCount steps) 640

def freshOps24 (rounds : Fin 24 → Chunk 9) : List Operation :=
  [.squeezeE "compress/alpha" 24, .squeezeE "compress/gamma" 1] ++
  roundOps "compress/fresh_round" "compress/fresh_rho" rounds

variable {k : ℕ} {st : Fin k → Statement}
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)

def operations (vkBytes : Bytes) (runs : Fin k → List Word) (span : ℕ) (f : File st) : List Operation :=
  [.absorb "compress/key" (byteWords vkBytes)] ++
  (List.ofFn fun c => Operation.absorb "compress/run" (runs c)) ++
  [.absorb "compress/W" (byteWords f.witness.2.val)] ++
  (List.ofFn f.fresh).flatMap freshOps24 ++
  (List.ofFn fun i => Operation.absorb "compress/claim" (namedWords (f.named i))) ++
  [.squeezeF "compress/tau" 4, .absorb "compress/V" (byteWords f.inverse.2.val)] ++
  weightDraws (claimCount ns) span ++ roundOps "compress/round" "compress/rho" f.main.2 ++
  [.absorb "compress/value" (Circuit.eElems f.witnessValue), .absorb "compress/inverses" (chunkWords f.inverseValues),
   .absorb "compress/key_part" (Circuit.eElems f.keyPart), .squeezeE "compress/column" 2] ++
  roundOps "compress/key_round" "compress/zeta" f.keyRounds.2 ++
  [.absorb "compress/key_value" (Circuit.eElems f.keyValue), .squeezeF "compress/session" 4]

structure FreshDraws24 where
  alpha : Fin 24 → E
  gamma : E
  rho : Fin 24 → E

def FreshDraws24.output
    (d : FreshDraws24) (v : E) : Compress.Lane.FreshOut E 24 :=
  (d.alpha, d.gamma, List.ofFn d.rho, v)

private abbrev Chunks := List (List Word)

private structure Reader (α : Type) where
  widths : List ℕ
  parse : Chunks → Option (α × Chunks)
  consumes : ∀ input suffix, input.map List.length = widths ++ suffix →
    ∃ value tail, parse input = some (value,tail) ∧ tail.map List.length = suffix

private def Reader.pure {α : Type} (x : α) : Reader α where
  widths := []
  parse input := some (x,input)
  consumes input _ size := ⟨x,input,rfl,size⟩

private def Reader.apply {α β : Type} (f : Reader (α → β)) (r : Reader α) : Reader β where
  widths := f.widths ++ r.widths
  parse input := do
    let (g,mid) ← f.parse input
    let (a,tail) ← r.parse mid
    return (g a,tail)
  consumes input suffix size := by
    obtain ⟨g,mid,hg,hm⟩ := f.consumes input (r.widths ++ suffix) (List.append_assoc .. ▸ size)
    obtain ⟨a,tail,ha,ht⟩ := r.consumes mid suffix hm
    exact ⟨g a,tail,by simp [hg,ha],ht⟩

private instance : Applicative Reader where
  pure := Reader.pure
  seq f r := f.apply (r ())

private def chunk (n : ℕ) : Reader (Fin n → Word) where
  widths := [n]
  parse input := do
    let words :: rest := input | none
    if h : words.length = n then return (fun i => words[i.val]'(h ▸ i.isLt), rest) else none
  consumes input suffix size := by
    cases input with
    | nil => simp at size
    | cons ws rest =>
      obtain ⟨length,tail⟩ := List.cons.inj size
      exact ⟨_,rest,dite_eq_left length,tail⟩

private def elements (n : ℕ) : Reader (Fin n → E) :=
  (fun (ws : Fin (2*n) → Word) (i : Fin n) => (⟨ws ⟨2*i.val,by omega⟩,ws ⟨2*i.val+1,by omega⟩⟩ : E)) <$> chunk (2*n)

private def element : Reader E := (fun values => values 0) <$> elements 1

private def repeatReads {α : Type} (read : Reader α) : (n : ℕ) → Reader (Fin n → α)
  | 0 => pure Fin.elim0
  | n+1 => Fin.cons <$> read <*> repeatReads read n

private def freshDraws : Reader FreshDraws24 :=
  FreshDraws24.mk <$> elements 24 <*> element <*> repeatReads element 24

structure Draws (runs claims span main key : ℕ) where
  fresh : Fin runs → FreshDraws24
  tau : Fin 4 → Word
  omega : E
  delta : E
  mu : E
  psi : Fin 4 → E
  xi : Fin claims → E
  lambda : Fin claims → E
  beta : Fin span → E
  rho : Fin main → E
  column : Fin 2 → E
  zeta : Fin key → E
  session : Fin 4 → Word

private def drawReader (k claims span main key : ℕ) : Reader (Draws k claims span main key) :=
  Draws.mk <$> repeatReads freshDraws k <*> chunk 4 <*> element <*> element <*> element <*>
    elements 4 <*> elements claims <*> elements claims <*> elements span <*> repeatReads element main <*>
    elements 2 <*> repeatReads element key <*> chunk 4

def readDraws (k claims span main key : ℕ) (chunks : List (List Word)) :
    Option (Draws k claims span main key) := do
  let (d,[]) ← (drawReader k claims span main key).parse chunks | none
  return d

def freshWidths : List ℕ := [48,2] ++ List.replicate 24 2

def drawWidths (k claims span main key : ℕ) : List ℕ :=
  (List.replicate k freshWidths).flatten ++ [4,2,2,2,8,2*claims,2*claims,2*span] ++
    List.replicate main 2 ++ [4] ++ List.replicate key 2 ++ [4]

theorem readDraws_of_widths (k claims span main key : ℕ) (chunks : List (List Word))
    (size : chunks.map List.length = drawWidths k claims span main key) :
    (readDraws k claims span main key chunks).isSome := by
  have repeat_widths {α : Type} (r : Reader α) (n : ℕ) :
      (repeatReads r n).widths = (List.replicate n r.widths).flatten := by
    induction n with
    | zero => rfl
    | succ n ih =>
      change r.widths ++ (repeatReads r n).widths = _
      rw [ih,List.replicate_succ,List.flatten_cons]
  have mapped {α β : Type} (f : α → β) (r : Reader α) : (f <$> r).widths = r.widths := rfl
  have seq {α β : Type} (f : Reader (α → β)) (r : Reader α) : (f <*> r).widths = f.widths ++ r.widths := rfl
  have es (n : ℕ) : (elements n).widths = [2*n] := rfl
  have e : element.widths = [2] := rfl
  have fr : freshDraws.widths = freshWidths := by
    simp only [freshDraws,freshWidths,seq,mapped,repeat_widths,es,e,List.flatten_replicate_singleton]
    rfl
  have seqSize : (drawReader k claims span main key).widths = drawWidths k claims span main key := by
    simp only [drawReader,drawWidths,seq,mapped,repeat_widths,es,e,fr,chunk,List.flatten_replicate_singleton,
      List.append_assoc,List.cons_append,List.nil_append]
  obtain ⟨d,tail,hd,ht⟩ := (drawReader k claims span main key).consumes chunks [] (by simpa only [List.append_nil,seqSize] using size)
  cases tail with
  | nil => simp [readDraws,hd]
  | cons w ws => contradiction

def Draws.sessionBytes {k claims span main key : ℕ} (d : Draws k claims span main key) : Bytes :=
  "ProtogaLattice/v1/compress/akita".toUTF8.data.toList ++ (List.ofFn d.session).flatMap (fun w => wordBytes 8 w.val)

theorem operations_widths (key : Bytes) (runs : Fin k → List Word) (span : ℕ) (a : File st) :
    (operations key runs span a).filterMap Operation.squeezeWords =
      drawWidths k (claimCount ns) span a.main.1.val a.keyRounds.1.val := by
  have rounds {n w : ℕ} (xs : Fin n → Chunk w) (msg draw : String) :
      (roundOps msg draw xs).filterMap Operation.squeezeWords = List.replicate n 2 := by
    rw [roundOps,List.filterMap_flatMap]
    change (List.ofFn xs).flatMap (fun _ => [2]) = _
    simp [List.flatMap_def,List.map_ofFn,Function.comp_def,List.ofFn_const]
  have fresh (xs : Fin 24 → Chunk 9) : (freshOps24 xs).filterMap Operation.squeezeWords = freshWidths := by
    simp [freshOps24, freshWidths, Operation.squeezeWords, rounds]
  have absorbs {n : ℕ} (f : Fin n → List Word) (label : String) :
      (List.ofFn fun i => Operation.absorb label (f i)).filterMap Operation.squeezeWords = [] := by
    simp [List.filterMap_eq_nil_iff,Operation.squeezeWords]
  simp only [operations,List.filterMap_append,absorbs,List.filterMap_flatMap,fresh,
    rounds,weightDraws,List.filterMap_cons,Operation.squeezeWords,List.filterMap_nil,
    drawWidths,
    List.nil_append,List.cons_append,List.append_assoc]
  simp [List.flatMap_def,List.map_ofFn,Function.comp_def,List.ofFn_const]

/-- The typed reader succeeds on the squeeze chunks produced by this argument. -/
theorem readDraws_run (key : Bytes) (runs : Fin k → List Word) (span witnessVars : ℕ) (a : File st) :
    (readDraws k (claimCount ns) span a.main.1.val a.keyRounds.1.val
      (run (counts ns a.witness.2.val.length a.inverse.2.val.length span witnessVars) (operations key runs span a))).isSome := by
  apply readDraws_of_widths
  rw [run_lengths,operations_widths]

def replay (key : Key) (runWords : Fin k → List Word) (row : ℕ × ℕ) (f : File st) :
    Option (Draws k (claimCount ns) (Key28Schedule.tableSpan (List.ofFn ns)) f.main.1.val f.keyRounds.1.val) := do
  guard (Key28Schedule.pick (List.ofFn ns) == some row)
  guard (f.main.1.val == row.1 && f.keyRounds.1.val == 24)
  guard (f.witness.2.val.length == key.commitmentBytes && f.inverse.2.val.length == key.commitmentBytes)
  let span := Key28Schedule.tableSpan (List.ofFn ns)
  readDraws k (claimCount ns) span f.main.1.val f.keyRounds.1.val
    (run (counts ns f.witness.2.val.length f.inverse.2.val.length span row.1)
      (operations (encodeVK2 key.record) runWords span f))

theorem replay_available (key : Key) (runWords : Fin k → List Word) (row : ℕ × ℕ) (f : File st)
    (selected : Key28Schedule.pick (List.ofFn ns) = some row)
    (rounds : f.main.1.val = row.1 ∧ f.keyRounds.1.val = 24)
    (sizes : f.witness.2.val.length = key.commitmentBytes ∧ f.inverse.2.val.length = key.commitmentBytes) :
    (replay key runWords row f).isSome := by
  simpa only [replay,selected,beq_self_eq_true,rounds.1,rounds.2,sizes.1,sizes.2,Bool.and_self,
    guard,decide_true,ite_true,Option.bind_eq_bind,Option.bind_some,pure,Bind.bind] using
    readDraws_run (encodeVK2 key.record) runWords (Key28Schedule.tableSpan (List.ofFn ns)) row.1 f

end ProtogaLattice.Exec.IVC.Lane.Key28Transcript
