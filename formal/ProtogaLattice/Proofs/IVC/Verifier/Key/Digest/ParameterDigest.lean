import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Words

/-!
# Computing the DR-011 parameter digest from the counts and canonical field bytes
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyParameterDigest

open Protocols.IVC ByteTime

def payload (s : KeyInput) := KeyDigestInput.encoded (KeyDigestInput.words s)

def src (s : KeyInput) := KeyTagFrames.src s ++ payload s

noncomputable def control := 9000+KeyDigestPrepared.control+6

theorem prepare : Timed 9000 (fun s => 9*((payload s).length+KeyDigestWire.pad (payload s).length)+4) src KeyDigestPrepared.src := by
  refine ⟨⟨KeyDigestWire.program⟩,KeyDigestWire.cost,fun s => ?_⟩
  have r := KeyDigestWire.time (KeyTagFrames.src s) (payload s) (by simp only [KeyTagFrames.src,List.length_append,length_wordBytes])
  have eq := KeyDigestWords.payload s
  change (payload s).flatMap KeyDigestWire.bits ++ KeyDigestWire.fill (payload s) = KeyDigestPrepared.payload s at eq
  rw [eq] at r
  exact r

theorem run : Timed control (fun s => 9*((payload s).length+KeyDigestWire.pad (payload s).length)+4 +
    (74+((KeyDigestHash.rates s).length*1188+6)+2)+2) src (fun s => s.lane.pp) :=
  prepare.thenRun KeyDigestPrepared.run

theorem block_count (xs : List CompilerModel.F) : (KeyDigestChunks.blocks xs).length ≤ (xs.length + 11)/12 + 1 := by
  rw [KeyDigestHash.block_count]
  omega

theorem linear : Timed control (fun s => 22*(src s).length+3200) src (fun s => s.lane.pp) := by
  apply Timed.enlarge run
  intro s
  have rate := block_count ((KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus))
  change (KeyDigestHash.rates s).length ≤ (((KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus)).length+11)/12+1 at rate
  simp only [List.length_map] at rate
  have hp : (payload s).length=8*(KeyDigestInput.words s).length := by
    simp only [payload,KeyDigestInput.encoded,Duplex.bytesOfElems,SeededKeyMatrix.uniform_length _ _ 8 (fun _ => length_wordBytes ..),List.length_map,Nat.mul_comm 8]
  have pad := Nat.mod_lt (96-(payload s).length%96) (by decide : 0<96)
  change KeyDigestWire.pad (payload s).length < 96 at pad
  simp only [src,List.length_append,KeyTagFrames.src,length_wordBytes,hp]
  rw [hp] at pad
  omega

theorem machine : computesWithin control src (fun s => s.lane.pp) (fun s => 22*(src s).length+3200) := linear.realizes

end ProtogaLattice.Exec.IVC.LaneCost.KeyParameterDigest
