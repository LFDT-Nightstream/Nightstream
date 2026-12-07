import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Words
import ProtogaLattice.Spec.Security.StateHash.Ideal

/-!
# Computing both fixed DR-008 hashes from canonical little-endian field bytes
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.StateHashMachine

open Protocols.IVC BytePipeline ByteTime ByteProgram CompilerModel AdaptiveFoldGame

def control (n m : ℕ) := 257 + (n+2)*257 + 4*n + 2 + 2*m

theorem replace {α : Type} (head : List UInt8) {n : ℕ} (front tail : α → List UInt8)
    (width : ∀ x, (front x).length = n) :
    Feasible (control n head.length) 1 (fun x => front x ++ tail x) (fun x => head ++ tail x) := by
  apply feasible (head.map (Expr.const (n := n))) _ front tail (fun _ => head) width
  · intro x
    simp [List.map_map,Function.comp_def,eval]
  · rw [control_size,List.map_map]
    simp [Function.comp_def,nodes,control,Nat.mul_comm]

def header := List.replicate 16 (0 : UInt8)

def raw (d : HashDomain) (x : Fin d.words → F) := Duplex.bytesOfElems (List.ofFn x)

def root (d : HashDomain) := KeyFieldProgram.encode (KeyDigestRate.state (0, Duplex.rootOf d.tag))

def composeControl (left right : ℕ) := left+right+6

noncomputable def hashControl := composeControl (control 0 16+9000+6+control 16 1024+6)
  (KeyDigestHash.foldControl+268869+6)

def steps : HashDomain → ℕ | .state => 4122 | .accumulator => 338598

theorem nonzero_words (d : HashDomain) : d.words ≠ 0 := by cases d <;> decide

theorem time_sum (d : HashDomain) :
    1 + (9*(8*d.words+KeyDigestWire.pad (8*d.words))+4)+2+1+2+
      (max 1 ((d.words+11)/12)*1188+6)+2 = steps d := by cases d <;> decide

def expanded (d : HashDomain) (x : Fin d.words → F) :=
  (raw d x).flatMap KeyDigestWire.bits ++ KeyDigestWire.fill (raw d x)

theorem prepare (d : HashDomain) : Timed (control 0 16+9000+6+control 16 1024+6)
    (fun x => 1+(9*((raw d x).length+KeyDigestWire.pad (raw d x).length)+4)+2+1+2)
    (raw d) (fun x => root d ++ expanded d x) := by
  have a : Timed (control 0 16) (fun _ => 1) (raw d) (fun x => header ++ raw d x) :=
    constant (replace header (fun _ => []) (raw d) (fun _ => rfl))
  have b : Timed 9000 (fun x => 9*((raw d x).length+KeyDigestWire.pad (raw d x).length)+4)
      (fun x => header ++ raw d x) (fun x => header ++ expanded d x) :=
    ⟨⟨KeyDigestWire.program⟩,KeyDigestWire.cost,fun x => KeyDigestWire.time header (raw d x) (by simp [header])⟩
  have c := constant (replace (root d) (fun _ => header) (expanded d) (n := 16) (fun _ => by simp [header]))
  have prep := (a.thenRun b).thenRun c
  have rootLen : (root d).length = 1024 := List.length_ofFn
  rw [rootLen] at prep
  exact prep

theorem hash_blocks (d : HashDomain) : Timed (KeyDigestHash.foldControl+268869+6) (fun x : Fin d.words → F => (KeyDigestChunks.blocks (List.ofFn x)).length*1188+6)
      (fun x => root d ++ expanded d x) (fun x => Duplex.bytesOfElems (Duplex.hash Duplex.v1 d.tag (List.ofFn x) 4)) := by
  obtain ⟨p,bound,exec⟩ := KeyDigestHash.prepared_time
  refine ⟨p,bound,fun x => ?_⟩
  have ne : List.ofFn x ≠ [] := by
    intro eq
    have n := congrArg List.length eq
    simp only [List.length_ofFn,List.length_nil] at n
    exact nonzero_words d n
  have same : expanded d x = _ := KeyDigestWords.field_payload (List.ofFn x) ne
  dsimp only
  rw [same]
  exact exec ⟨d.tag,List.ofFn x⟩

theorem compose {α : Type} {c e : ℕ} {t u v : α → ℕ} {src mid dst : α → List UInt8}
    (one : Timed c t src mid) (two : Timed e u mid dst) (time : ∀ x, t x+u x+2 ≤ v x) :
    Timed (composeControl c e) v src dst := (one.thenRun two).enlarge time

theorem run (d : HashDomain) : Timed hashControl (fun _ => steps d) (raw d)
    (fun x => Duplex.bytesOfElems (Duplex.hash Duplex.v1 d.tag (List.ofFn x) 4)) := by
  unfold hashControl
  apply compose (prepare d) (hash_blocks d)
  intro x
  have size : (raw d x).length = 8*d.words := by
    simp only [raw,Duplex.bytesOfElems,SeededKeyMatrix.uniform_length _ _ 8 (fun _ => length_wordBytes ..),List.length_ofFn,Nat.mul_comm]
  simp only [size,KeyDigestHash.block_count,List.length_ofFn]
  exact (time_sum d).le

theorem accumulator : Timed hashControl (fun _ => 338598)
    (fun a : FramedStateHash.Running => laneAccBytes a)
    (fun a => Duplex.bytesOfElems (Circuit.laneAccDigest 2 Params.v1.words a)) := by
  obtain ⟨machine,bound,exec⟩ := run .accumulator
  refine ⟨machine,bound,fun a => ?_⟩
  let xs := Circuit.laneAccElems 2 a
  have len : xs.length = HashDomain.accumulator.words := acc_words a
  let vec := StateHashIdeal.atWidth HashDomain.accumulator.words xs len
  have restore : List.ofFn vec = xs := by
    exact StateHashIdeal.atWidth_list _ xs len
  have h := exec vec
  simp only [raw,restore] at h
  dsimp only
  rw [Circuit.laneAccBytes_eq]
  exact h

end ProtogaLattice.Exec.IVC.LaneCost.StateHashMachine
