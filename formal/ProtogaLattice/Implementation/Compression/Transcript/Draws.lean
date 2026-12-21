import ProtogaLattice.Implementation.Compression.Transcript.Prefix
import ProtogaLattice.Implementation.Compression.Argument.Clear

/-!
# Reading the challenges and opening session of a kind-15 transcript

`compress/verifier.rs::draws` and `compress/transcript.rs::Key::value`.
Each squeeze produces one chunk. Extension elements use real then imaginary coordinates.
-/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

open CompressedArgument
abbrev Word := CompressedPrefix.Field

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

private def freshDraws : Reader FreshDraws :=
  FreshDraws.mk <$> elements 25 <*> element <*> repeatReads element 25

structure Draws (runs claims span main key : ℕ) where
  fresh : Fin runs → FreshDraws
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

def freshWidths : List ℕ := [50,2] ++ List.replicate 25 2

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

open Compression.Verifier
attribute [local instance] Circuit.fact_nonSquare_v1

variable {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool} (a : Argument steps valid)
  (P : Compression.Verifier.Params Base E) (four : P.lookups = 4)

/-- The v1 aggregate has zero public cells in every claim. Its model-only public-cell challenge
is set to zero, as in `compress/weights.rs::Challenges`, which omits this draw. -/
def Draws.aggregate (d : Draws k P.claims P.spanVars a.rounds.1.val a.keyRounds.1.val) : AggregateDraws a P where
  tau i := ((d.tau (Fin.cast four i)).val : Base)
  challenges := ((d.mu,d.omega,d.delta,0), (fun i => d.psi (Fin.cast four i)),(d.xi,d.lambda),d.beta)
  rho := d.rho
  column := d.column
  zeta := d.zeta

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript
