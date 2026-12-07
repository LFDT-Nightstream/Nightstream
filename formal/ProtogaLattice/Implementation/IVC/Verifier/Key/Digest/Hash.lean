import ProtogaLattice.Implementation.IVC.Verifier.Key.Digest.Chunks
import ProtogaLattice.Implementation.Machines.Bytecode.ByteTime
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockFold

/-!
# Hashing the tagged rate blocks to the actual DR-011 parameter digest
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestHash

open Protocols.IVC BytePipeline CompilerModel Turing KeyDigestChunks KeyDigestRate
open KeyFieldProgram (encode)

def rates (s : KeyInput) := blocks ((KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus))

def src (s : KeyInput) := encode (state (initial s)) ++ (rates s).flatMap encode

def result (s : KeyInput) := (rates s).foldl absorbBlock (initial s)

noncomputable def foldControl := KeyDigestRate.cost+4*768+8*1024+1042

noncomputable def control := foldControl+268869+6

structure Prepared where
  tag : Fin Params.v1Modulus × Fin Params.v1Modulus
  words : List F

def Prepared.input (x : Prepared) :=
  encode (state (0, Duplex.rootOf x.tag)) ++ (blocks x.words).flatMap encode

def Prepared.digest (x : Prepared) :=
  Duplex.bytesOfElems (Duplex.hash Duplex.v1 x.tag x.words 4)

theorem block_count (xs : List F) : (blocks xs).length = max 1 ((xs.length+11)/12) := by
  rw [blocks]
  split
  next small => simp only [List.length_cons,List.length_nil]; omega
  next large =>
    rw [List.length_cons,block_count,List.length_drop]
    omega
termination_by xs.length
decreasing_by simp; omega

def Prepared.finalBlock (s : Prepared) := (blocks s.words).foldl absorbBlock (0, Duplex.rootOf s.tag)

theorem prepared_digest (s : Prepared) :
    Duplex.bytesOfElems (List.ofFn fun i : Fin 4 => state s.finalBlock ⟨i.val,by omega⟩) = s.digest := by
  simp only [Prepared.finalBlock,state,KeyDigestOutput.state_rate,← finish_blocks,Prepared.digest,Circuit.hash_eq]
  rfl

def Prepared.encodedState (s : Prepared) := encode (state s.finalBlock)

theorem fold_time :
    ByteTime.Timed foldControl (fun s => (blocks s.words).length*1188+3)
      Prepared.input Prepared.encodedState := by
  obtain ⟨a,bound,exec⟩ := rate_block
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  let fold := BlockFold.program a.program 768 1024
  refine ⟨⟨fold⟩,?_,fun s => ?_⟩
  · change controlSize fold.tm ≤ _
    rw [BlockFold.control]
    change controlSize a.program.tm ≤ KeyDigestRate.cost at bound
    unfold foldControl
    omega
  · exact BlockFold.fold_time a.program 768 1024 1186 encode (fun b => encode (state b)) absorbBlock
      (fun _ => List.length_ofFn) (by decide) (fun _ => List.length_ofFn) (fun b x => exec (x,b))
      (blocks s.words) (0, Duplex.rootOf s.tag)

theorem serialize : ByteTime.Timed 268869 (fun _ => 1) Prepared.encodedState Prepared.digest := by
  obtain ⟨p,bound,exec⟩ := KeyDigestOutput.serialize
  refine ⟨p,bound,fun s => ?_⟩
  have h := exec (state s.finalBlock)
  change Nonempty (TM2OutputsInTime p.machine (encode (state s.finalBlock))
    (some (Duplex.bytesOfElems (List.ofFn fun i : Fin 4 => state s.finalBlock ⟨i.val,by omega⟩))) 1) at h
  rw [prepared_digest] at h
  exact h

theorem finish_time {α : Type} {c : ℕ} {src mid dst : α → List UInt8} (count : α → ℕ)
    (fold : ByteTime.Timed c (fun x => count x*1188+3) src mid)
    (out : ByteTime.Timed 268869 (fun _ => 1) mid dst) :
    ByteTime.Timed (c+268869+6) (fun x => count x*1188+6) src dst :=
  (fold.thenRun out).enlarge (fun _ => by omega)

theorem prepared_time : ByteTime.Timed (foldControl+268869+6) (fun (x : Prepared) => (blocks x.words).length*1188+6)
    Prepared.input Prepared.digest :=
  @finish_time Prepared foldControl Prepared.input Prepared.encodedState Prepared.digest
    (fun x => (blocks x.words).length) fold_time serialize

theorem run : ByteTime.Timed control (fun s => (rates s).length*1188+6) src (fun s => s.lane.pp) := by
  obtain ⟨p,cost,exec⟩ := prepared_time
  refine ⟨p,cost,fun s => ?_⟩
  have h := exec ⟨KeyDigestInput.tag s,(KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus)⟩
  change Nonempty (TM2OutputsInTime p.machine (src s) (some s.lane.pp) ((rates s).length*1188+6))
  rw [KeyDigestInput.digest]
  exact h

theorem machine : computesWithin control src (fun s => s.lane.pp) (fun s => (rates s).length*1188+6) := run.realizes

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestHash
