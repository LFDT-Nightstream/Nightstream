import ProtogaLattice.Proofs.IVC.Verifier.Key.Poseidon.Permutation
import ProtogaLattice.Implementation.Circuits.Gadgets.Sponge

/-!
# The final Poseidon2 squeeze and 32 output bytes of the DR-011 parameter digest
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestOutput

open Protocols.IVC BytePipeline ByteProgram CompilerModel

abbrev Block := Duplex.Block Params.v1Modulus

def consBit (lo hi : UInt8) : UInt8 := (if lo == 49 then (1 : UInt8) else 0) ||| (hi <<< 1)

def pack {n : ℕ} (get : Fin 8 → Fin n) :=
  (List.finRange 8).foldr (fun j e => Expr.binary consBit (.reg (get j)) e) (.const 0)

set_option maxRecDepth 2048 in
theorem pack_byte (b : UInt8) : (List.finRange 8).foldr
    (fun (i : Fin 8) hi => consBit (CompilerAig.ascii (b.toNat.testBit i.val)) hi) 0 = b := by
  have truth : ∀ n : Fin 256, (List.finRange 8).foldr
      (fun (i : Fin 8) hi => consBit (CompilerAig.ascii (n.val.testBit i.val)) hi) 0 = UInt8.ofNat n.val := by decide
  simpa only [UInt8.ofNat_toNat] using truth ⟨b.toNat,b.toNat_lt⟩

theorem pack_eval {n : ℕ} (r : Fin n → UInt8) (get : Fin 8 → Fin n) (b : UInt8)
    (h : ∀ i, r (get i) = CompilerAig.ascii (b.toNat.testBit i.val)) : eval r (pack get) = b := by
  refine Eq.trans ?_ (pack_byte b)
  unfold pack
  generalize List.finRange 8 = is
  induction is with
  | nil => rfl
  | cons j is ih => simp only [List.foldr_cons,eval,ih,h]

def indexes (i : Fin 32) (j : Fin 8) : Fin 1024 := ⟨8*i.val+j.val,by omega⟩

def program := List.ofFn (fun i : Fin 32 => pack (indexes i))

def raw (r : KeyFieldProgram.Lanes) (i : Fin 32) :=
  UInt8.ofNat ((r ⟨i.val/8, by omega⟩).val / 256^(i.val%8))

theorem raw_bits (r : KeyFieldProgram.Lanes) (i : Fin 32) (j : Fin 8) :
    CompilerAig.ascii (KeyFieldProgram.input r (indexes i j)) = CompilerAig.ascii ((raw r i).toNat.testBit j.val) := by
  apply congrArg CompilerAig.ascii
  simp only [raw,UInt8.toNat_ofNat',show (256 : ℕ) = 2^8 by rfl,← pow_mul,Nat.testBit_mod_two_pow,
    j.isLt,decide_true,Bool.true_and,Nat.testBit_div_two_pow,KeyFieldProgram.input,indexes]
  have lane : (⟨(8*i.val+j.val)/64,by omega⟩ : Fin 16) = ⟨i.val/8,by omega⟩ := Fin.ext (by dsimp; omega)
  rw [lane,show (8*i.val+j.val)%64 = j.val + 8*(i.val%8) by omega]

theorem words (r : KeyFieldProgram.Lanes) : List.ofFn (raw r) =
    Duplex.bytesOfElems (List.ofFn fun i : Fin 4 => r ⟨i.val,by omega⟩) := by
  unfold Duplex.bytesOfElems
  rw [List.flatMap_def,List.map_ofFn]
  let bs (i : Fin 4) := wordBytes 8 (r ⟨i.val,by omega⟩).val
  change List.ofFn (raw r) = (List.ofFn bs).flatten
  apply List.ext_getElem?
  intro k
  by_cases hk : k < 32
  · let j : Fin 4 := ⟨k/8,by omega⟩
    have idx : j.val*8+k%8=k := by dsimp only [j]; omega
    have found := getElem?_flatten_ofFn bs (fun _ => length_wordBytes ..) j (Nat.mod_lt k (by decide : 0<8))
    rw [idx] at found
    rw [List.getElem?_ofFn,dite_eq_left hk,found,getElem?_wordBytes _ (Nat.mod_lt _ (by decide))]
    rfl
  · apply Eq.trans (List.getElem?_eq_none (by rw [List.length_ofFn]; omega))
    exact (List.getElem?_eq_none (length_flatten_ofFn bs (fun _ => length_wordBytes ..) ▸ (by omega : 4*8 ≤ k))).symm

theorem cost : controlSize (machine program) = 268869 := by
  rw [control_size,program,List.map_ofFn]
  have c (i : Fin 32) : (nodes (pack (indexes i)) + 1) = 26 := by rfl
  rw [show (fun e => nodes e + 1) ∘ (fun i => pack (indexes i)) = fun _ => 26 by funext i; exact c i,List.ofFn_const,List.sum_replicate_nat]

theorem serialize : Feasible 268869 1 (fun r : KeyFieldProgram.Lanes => KeyFieldProgram.encode r)
    (fun r => Duplex.bytesOfElems (List.ofFn fun i : Fin 4 => r ⟨i.val,by omega⟩)) := by
  let reg (r : KeyFieldProgram.Lanes) (i : Fin 1024) := CompilerAig.ascii (KeyFieldProgram.input r i)
  have h := feasible program cost.le (fun r => List.ofFn (reg r)) (fun _ => []) (fun r => List.ofFn (raw r))
    (fun _ => List.length_ofFn) (by intro r; rw [program,List.map_ofFn]; apply congrArg List.ofFn; funext i; apply pack_eval; intro j; simpa only [registers,List.getElem_ofFn] using raw_bits r i j)
  simpa only [List.append_nil,words,KeyFieldProgram.encode,reg,KeyFieldProgram.input] using h

def absorbed (s : KeyInput) := ((KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus)).foldl Circuit.absorbV
  (RoK.Duplex.init (Duplex.rootOf (KeyDigestInput.tag s)))

theorem digest (s : KeyInput) : s.lane.pp = Duplex.bytesOfElems (List.ofFn fun i : Fin 4 =>
    (Duplex.v1.permute (absorbed s).block).1 ⟨i.val,by change i.val < 12; omega⟩) := by
  rw [KeyDigestInput.digest,Circuit.hash_eq]
  rfl

theorem state_rate (b : Block) (i : Fin 4) : KeyPoseidonRound.state (Duplex.ofBlock b) ⟨i.val,by omega⟩ = b.1 ⟨i.val,by change i.val < 12; omega⟩ := by
  simp only [KeyPoseidonRound.state,Duplex.ofBlock,List.getD_eq_getElem?_getD,List.getElem?_ofFn,
    dite_eq_left (show i.val < Duplex.rate+Duplex.capacity by change i.val<16; omega),Option.getD_some,dite_eq_left (show i.val<Duplex.rate by change i.val<12; omega)]

theorem digest_machine : computesWithin (KeyPoseidon.permutationCost+268869+6)
    (fun s : KeyInput => KeyFieldProgram.encode (KeyPoseidonRound.state (Duplex.ofBlock (absorbed s).block)))
    (fun s => s.lane.pp) (fun _ => 94) := by
  have p := KeyPoseidon.duplex_feasible.reindex (fun s : KeyInput => (absorbed s).block)
  have sr := serialize.reindex (fun s : KeyInput => KeyPoseidonRound.state (Duplex.ofBlock (Duplex.v1.permute (absorbed s).block)))
  simpa only [Function.comp_def,state_rate,← digest] using ByteProgram.realizes (p.thenRun sr)

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestOutput
