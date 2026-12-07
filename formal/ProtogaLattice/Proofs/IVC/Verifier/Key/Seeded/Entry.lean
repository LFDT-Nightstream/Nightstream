import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Sponge

/-!
# Computing a serialized DR-011 key entry from its seed and indices
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.SeededKeyEntry

open Protocols.IVC BytePipeline ByteProgram KeccakMachine Turing

abbrev Index := KeyInput × Fin 17 × Fin (2^19)

def address (x : Index) := List.ofFn x.1.seed ++ wordBytes 4 x.2.1.val ++ wordBytes 8 x.2.2.val

def raw (x : Index) := keyInput (List.ofFn x.1.seed) x.2.1.val x.2.2.val

def state (x : Index) := fill (padded (raw x)) 21

theorem domain_length : setupId.toUTF8.toList.length = 41 := by
  rw [ByteArray.toList,byteArray_length]; rfl

theorem raw_length (x : Index) : (raw x).length = 85 := by
  simp only [raw,keyInput,List.length_append,List.length_ofFn,length_wordBytes,domain_length]

def headerProgram : List (Expr 0) := setupId.toUTF8.toList.map Expr.const

theorem header_cost : controlSize (machine headerProgram) = 855 := by
  rw [control_size,headerProgram,List.map_map]
  change 257 + (0+2)*257 + 4*0 + 2 + (setupId.toUTF8.toList.map (fun _ => 2)).sum = _
  rw [List.map_const',List.sum_replicate_nat,domain_length]

theorem header : Feasible 855 1 address raw := by
  have h := feasible headerProgram header_cost.le (fun _ : Index => []) address
    (fun _ => setupId.toUTF8.toList) (fun _ => rfl) (by
      intro x
      rw [headerProgram,List.map_map]
      exact List.map_id _)
  change Feasible 855 1 (fun x => address x) (fun x => raw x)
  simpa only [List.nil_append,raw,keyInput,address,List.append_assoc] using h

theorem address_padding {α : Type} (raw : α → List UInt8) (len : ∀ x, (raw x).length = 85) :
    Feasible 23358 1 raw (fun x => Keccak.rateBytes 200 (fill (padded (raw x)) 21)) := by
  have h := feasible padProgram pad_cost.le raw (fun _ => []) (fun x => Keccak.rateBytes 200 (fill (padded (raw x)) 21)) len (by
    intro x
    rw [padProgram,List.map_ofFn]
    let r := registers (raw x) (len x)
    have eqn := congrArg List.ofFn (funext (pad_correct r))
    rw [stateBytes] at eqn
    convert eqn using 1
    · exact congrArg List.ofFn (funext fun _ => rfl)
    · simp only [r,registers_bytes])
  simpa only [List.append_nil] using h

theorem padding : Feasible 23358 1 raw (fun x => Keccak.rateBytes 200 (state x)) :=
  address_padding raw raw_length

theorem sample : Feasible 3560 662
    (fun x : Index => KeySampler.shakeBytes x.1 x.2.1 x.2.2) (fun x => RqC.encode (x.1.lane.key x.2.1 x.2.2)) := by
  let m := KeySampler.machine 64
  let routine : Routine := ⟨(⟨false,some ⟨64,by decide⟩,(false,0),m.m⟩ :
    Program Bool (KeySampler.Label 64) KeySampler.State)⟩
  exact ⟨routine,KeySampler.machine_control.le,fun x => KeySampler.valid_key_element_run x.1 x.2.1 x.2.2⟩

theorem stream : Feasible 11657335 124 address (fun x => KeySampler.shakeBytes x.1 x.2.1 x.2.2) := by
  have perm := KeySponge.permute state (fun _ => [])
  simp only [List.append_nil] at perm
  have squeeze := KeySponge.four_blocks.reindex (fun x => Keccak.keccakF (state x))
  have h := ((header.thenRun padding).thenRun perm).thenRun squeeze
  have eqn (x : Index) : KeySampler.shakeBytes x.1 x.2.1 x.2.2 = Keccak.squeeze 168 4 (Keccak.keccakF (state x)) :=
    shake_input x.1 x.2.1 x.2.2
  simpa only [Function.comp_apply,Function.comp_def,eqn] using h

theorem entry : Feasible 11660901 788 address (fun x => RqC.encode (x.1.lane.key x.2.1 x.2.2)) :=
  stream.thenRun sample

theorem serialized_entry_machine : computesWithin 11660901 address
    (fun x => (x.1.keyBytes.drop (KeySampler.entryOffset x.1 x.2.1 x.2.2)).take 512) (fun _ => 788) := by
  simpa only [KeySampler.serialized_entry] using realizes entry

end ProtogaLattice.Exec.IVC.LaneCost.SeededKeyEntry
