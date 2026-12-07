import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Comparison
import ProtogaLattice.Implementation.Transcript.Keccak.Machine.KeyPadding

/-!
# The carried T witness at the level-six ring-switch alpha input
Akita d50f700, `fold/mod.rs::receive_next_witness` and `fold/terminal.rs::verify_terminal_suffix`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalWitness

open AkitaTerminalCheck AkitaOrdinaryChild AkitaAbsorbedWords CompressedPrefix AkitaRecursiveSwitch

abbrev lastSwitch : AkitaRecursiveSwitch.Shape := ⟨.terminalT,7,17,4⟩
abbrev Payload := AkitaRecursiveSwitch.Payload .terminalT
abbrev Checkpoint := AkitaRecursiveSwitch.Checkpoint lastSwitch

def words (c : Checkpoint) := payloadWords .terminalT c.payload ++ [c.alphaNonce.val.toUInt64]

def trace (state : Array UInt64) (c : Checkpoint) := AkitaAbsorbedWords.absorb ⟨state,0⟩ (words c)

def alphaInput (state : Array UInt64) (c : Checkpoint) :=
  ((AkitaRecursiveSwitch.absorb state .terminalT c.payload).word c.alphaNonce.val.toUInt64).state

attribute [local irreducible] fieldWords digestWords payloadWords Cursor.word

theorem trace_nonce (s : Array UInt64) (xs : List UInt64) (n : UInt64) :
    (AkitaAbsorbedWords.absorb ⟨s,0⟩ (xs++[n])).cursor.state =
    (((xs.foldl Cursor.word ⟨s,0⟩).word n).state) := by
  unfold AkitaAbsorbedWords.absorb
  rw [cursor_fold,List.foldl_append]
  rfl

set_option maxRecDepth 8192 in
theorem trace_input (s : Array UInt64) (c : Checkpoint) : (trace s c).cursor.state = alphaInput s c :=
  trace_nonce s (payloadWords .terminalT c.payload) c.alphaNonce.val.toUInt64

theorem payload_equal (p q : Payload) (f : fieldWords .terminalT p=fieldWords .terminalT q)
    (d : digestWords .terminalT p=digestWords .terminalT q) : p=q := by
  apply Prod.ext
  · funext i
    unfold fieldWords at f
    have h := congrFun (List.ofFn_inj.mp f) i
    apply Fin.ext
    have small (x : Field) : x.val < 2^64 := lt_of_lt_of_le x.isLt (by decide : Params.v1Modulus ≤ 2^64)
    simpa only [UInt64.toNat_ofNat',Nat.mod_eq_of_lt (small _)] using congrArg UInt64.toNat h
  · apply Subtype.ext
    change p.2.val=q.2.val
    apply List.ext_getElem (p.2.property.trans q.2.property.symm)
    intro j lo hi
    have plen : p.2.val.length=32 := p.2.property
    have bound : j<32 := plen ▸ lo
    let k : Fin 8 := ⟨j%8,Nat.mod_lt _ (by decide)⟩
    have sz (r : Payload) : (digestWords .terminalT r).length=4 := by
      unfold digestWords
      rw [List.length_map,List.length_range]
      rfl
    have eqn := List.getElem_of_eq d (show j/8 < (digestWords .terminalT p).length by rw [sz]; omega)
    simp only [digestWords,List.getElem_map,List.getElem_range] at eqn
    have bytes := congrArg (fun w => LaneCost.KeccakMachine.laneByte w k) eqn
    change LaneCost.KeccakMachine.laneByte _ k = LaneCost.KeccakMachine.laneByte _ k at bytes
    rw [LaneCost.KeccakMachine.loadLane_byte,LaneCost.KeccakMachine.loadLane_byte,
      show 8*(j/8)+k.val=j by dsimp [k]; omega] at bytes
    rw [getElem!_pos p.2.val.toArray j (by simpa using lo),getElem!_pos q.2.val.toArray j (by simpa using hi)] at bytes
    exact bytes

theorem alpha_binding (row other : ℕ × ℕ) (r s : AkitaRecursiveFold.Checkpoint) (u v : Checkpoint)
    (left : readAt row 6 r=some ⟨lastSwitch,u⟩) (right : readAt other 6 s=some ⟨lastSwitch,v⟩)
    (input : AkitaTerminalPoolGrinding.stateBytes (alphaInput r.continuation.state u) =
      AkitaTerminalPoolGrinding.stateBytes (alphaInput s.continuation.state v)) :
    Collides (trace r.continuation.state u) (trace s.continuation.state v) ∨ u.payload=v.payload := by
  have size (c : Checkpoint) : (words c).length=2053 := by
    simp only [words,payloadWords,fieldWords,digestWords,List.length_append,List.length_map,List.length_ofFn,List.length_range,List.length_cons,List.length_nil]
    decide
  have sz (a : AkitaRecursiveFold.Checkpoint) (c : Checkpoint) (row : ℕ × ℕ) (h : readAt row 6 a=some ⟨lastSwitch,c⟩) :=
    ((AkitaRecursiveSwitch.read_iff lastSwitch a c (by decide)).mp ((readAt_iff ..).mp h).2).1
  have same := same_transcript ⟨r.continuation.state,0⟩ ⟨s.continuation.state,0⟩ (words u) (words v)
    ⟨sz r u row left,show 0≤17 by decide⟩ ⟨sz s v other right,show 0≤17 by decide⟩ rfl ((size u).trans (size v).symm)
    (by simpa only [←trace_input,trace,AkitaAbsorbedWords.absorb,cursor_fold] using input)
  apply same.imp_right
  intro equal
  unfold words payloadWords at equal
  have parts := (List.append_inj equal (by simp only [fieldWords,digestWords,List.length_map,List.length_append,List.length_range,List.length_ofFn])).1
  exact payload_equal _ _ (List.append_inj parts (by simp only [fieldWords,List.length_ofFn])).1
    (List.append_inj parts (by simp only [fieldWords,List.length_ofFn])).2

def rows (p : Payload) (block : Fin 4) (row : Fin 8) : Ring := RqC.ofFn fun k : Fin 64 =>
  p.1 ⟨(block.val*8+row.val)*64+k.val,by
    change (block.val*8+row.val)*64+k.val < 2048
    have := block.isLt
    have := row.isLt
    have := k.isLt
    omega⟩

open AkitaTerminalFileFork in
def carry (b : Boundary) (c : Checkpoint) : Boundary :=
  { b with entry := {b.entry with predecessor := {b.entry.predecessor with tPrefix := rows c.payload,tDigest := c.payload.2.val}} }

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalWitness
