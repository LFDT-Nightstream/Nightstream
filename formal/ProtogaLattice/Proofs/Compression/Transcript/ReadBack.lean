import ProtogaLattice.Proofs.Compression.Transcript.Total
import Batteries.Tactic.OpenPrivate

/-! # Reading back the prover's kind-15 challenges in verifier order -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

open CompressedArgument (FreshDraws E)
open Circuit
open private Reader Reader.parse chunk elements element repeatReads freshDraws drawReader
  from ProtogaLattice.Implementation.Compression.Transcript.Draws

def singles {n : ℕ} (xs : Fin n → E) : List (List Word) :=
  (List.ofFn xs).flatMap fun x => [eElems x]

def freshChunks (x : FreshDraws) : List (List Word) :=
  chunkWords x.alpha :: eElems x.gamma :: singles x.rho

def Draws.chunks {k c s m l : ℕ} (d : Draws k c s m l) : List (List Word) :=
  (List.ofFn d.fresh).flatMap freshChunks ++
    [List.ofFn d.tau, eElems d.omega, eElems d.delta, eElems d.mu, chunkWords d.psi,
     chunkWords d.xi, chunkWords d.lambda, chunkWords d.beta] ++
    singles d.rho ++ [chunkWords d.column] ++ singles d.zeta ++ [List.ofFn d.session]

private theorem map_parse {α β : Type} (f : α → β) (r : Reader α) (input : List (List Word)) :
    Reader.parse (f <$> r) input = (Reader.parse r input).map (fun p => (f p.1,p.2)) := by
  change (do let (a,t) ← Reader.parse r input; pure (f a,t)) = _
  cases Reader.parse r input <;> rfl

private theorem seq_parse {α β : Type} (r : Reader (α → β)) (s : Reader α) (input : List (List Word)) :
    Reader.parse (r <*> s) input =
      (Reader.parse r input).bind fun p => (Reader.parse s p.2).map (fun a => (p.1 a.1,a.2)) := by
  change (do let (f,t) ← Reader.parse r input; let (a,u) ← Reader.parse s t; pure (f a,u)) = _
  cases Reader.parse r input with
  | none => rfl
  | some p => simp only [Option.bind_eq_bind,Option.bind_some]; cases Reader.parse s p.2 <;> rfl

private theorem repeat_parse {α : Type} (r : Reader α) (encode : α → List (List Word))
    (ok : ∀ a t, Reader.parse r (encode a ++ t) = some (a,t)) {n : ℕ} (v : Fin n → α) (t : List (List Word)) :
    Reader.parse (repeatReads r n) ((List.ofFn v).flatMap encode ++ t) = some (v,t) := by
  induction n with
  | zero =>
    change some (Fin.elim0,t) = some (v,t)
    rw [show (Fin.elim0 : Fin 0 → α) = v by funext i; exact i.elim0]
  | succ n ih =>
    rw [repeatReads,List.ofFn_succ,List.flatMap_cons,List.append_assoc,seq_parse,map_parse,ok]
    simp only [Option.map_some,Option.bind_some]
    rw [ih,Option.map_some]
    exact congrArg (fun w => some (w,t)) (Fin.cons_self_tail v)

private theorem chunk_parse {n : ℕ} (v : Fin n → Word) (t : List (List Word)) :
    Reader.parse (chunk n) (List.ofFn v :: t) = some (v,t) := by
  simp [chunk,List.getElem_ofFn]

private theorem elemPair {n : ℕ} (v : Fin n → E) (i : Fin n) :
    pairE (r := 2) (chunkWords v) i.val = v i := by
  induction n with
  | zero => exact i.elim0
  | succ n ih =>
    cases i using Fin.cases with
    | zero =>
      rw [chunkWords,List.ofFn_succ,List.flatMap_cons]
      rfl
    | succ i =>
      rw [pairE,chunkWords,List.ofFn_succ,List.flatMap_cons,Fin.val_succ,Nat.mul_succ]
      exact ih (fun j => v j.succ) i

private theorem elements_parse {n : ℕ} (v : Fin n → E) (t : List (List Word)) :
    Reader.parse (elements n) (chunkWords v :: t) = some (v,t) := by
  rw [elements,map_parse]
  simp only [chunk,chunkWords_length,dite_true,Option.pure_def,Option.map_some]
  congr 2
  funext i
  have h := elemPair v i
  simp only [pairE,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem
    (show 2*i.val < (chunkWords v).length by rw [chunkWords_length]; omega),
    List.getElem?_eq_getElem (show 2*i.val+1 < (chunkWords v).length by rw [chunkWords_length]; omega),
    Option.getD_some] at h
  exact h

private theorem element_parse (x : E) (t : List (List Word)) :
    Reader.parse element (eElems x :: t) = some (x,t) := by
  have eq : chunkWords (fun _ : Fin 1 => x) = eElems x := by simp [chunkWords]
  rw [element,map_parse,← eq,elements_parse]
  rfl

private theorem singles_parse {n : ℕ} (v : Fin n → E) (t : List (List Word)) :
    Reader.parse (repeatReads element n) (singles v ++ t) = some (v,t) := by
  exact
    repeat_parse element (fun x => [eElems x]) element_parse v t

private theorem fresh_parse (v : FreshDraws) (t : List (List Word)) :
    Reader.parse freshDraws (freshChunks v ++ t) = some (v,t) := by
  simp only [freshDraws,freshChunks,List.cons_append,seq_parse,map_parse,elements_parse,
    Option.map_some,Option.bind_some,element_parse,singles_parse]

theorem readDraws_chunks {k c s m l : ℕ} (d : Draws k c s m l) :
    readDraws k c s m l d.chunks = some d := by
  simp only [readDraws,drawReader,Draws.chunks,List.append_assoc,List.cons_append,List.nil_append,
    seq_parse,map_parse,repeat_parse freshDraws freshChunks fresh_parse,Option.map_some,Option.bind_some,
    chunk_parse,element_parse,elements_parse,singles_parse]
  rfl

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript
