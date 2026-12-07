import ProtogaLattice.Proofs.IVC.Verifier.Key.Tag.Root
import ProtogaLattice.Implementation.Machines.Bytecode.ByteFixedPrefix

/-!
# Computing DR-011's tag and digest together from counts and padded field words
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestPrepared

open Protocols.IVC BytePipeline ByteTime

def payload (s : KeyInput) := (KeyDigestHash.rates s).flatMap KeyFieldProgram.encode

def src (s : KeyInput) := KeyTagFrames.src s ++ payload s

noncomputable def control := 3044295+KeyDigestHash.control+6

theorem run : Timed control (fun s => 74+((KeyDigestHash.rates s).length*1188+6)+2) src (fun s => s.lane.pp) := by
  have p := FixedPrefix.feasible KeyTagRoot.root (w:=16) (z:=1024)
    (by intro s; simp only [KeyTagFrames.src,List.length_append,length_wordBytes])
    (fun _ => List.length_ofFn) payload
  have pre : Timed 3044295 (fun _ => 74) src KeyDigestHash.src := constant p
  exact pre.thenRun KeyDigestHash.run

theorem machine : computesWithin control src (fun s => s.lane.pp) (fun s => (KeyDigestHash.rates s).length*1188+82) := by
  have h (s : KeyInput) : 74+((KeyDigestHash.rates s).length*1188+6)+2 = (KeyDigestHash.rates s).length*1188+82 := by omega
  simpa only [h] using run.realizes

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestPrepared
