import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.OrbitLoss
import ProtogaLattice.Proofs.Compression.Akita.Extension.Sampler
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Nonce.Inputs

/-! # Native extension challenges on terminal rate and capacity histories
Akita d50f700, `stages/{physical_l2_norm,stage2}.rs` and `akita-sumcheck/src/proof_stream.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaExtensionPermutation
open AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalNonceInputs

theorem word_bytes (w : UInt64) : List.ofFn (byteWord w) = wordBytes 8 w.toNat := by
  apply List.ext_getElem
  · simp [length_wordBytes]
  · intro i h₁ h₂
    have hi : i < 8 := by simpa using h₁
    have byte := getElem?_wordBytes w.toNat hi
    rw [List.getElem?_eq_getElem h₂] at byte
    rw [List.getElem_ofFn,Option.some.inj byte,← UInt8.toNat_inj]
    simp only [byteWord,UInt64.toNat_toUInt8,UInt64.toNat_shiftRight,UInt64.toNat_ofNat',UInt8.toNat_ofNat']
    have small : 8*i < 64 := by omega
    rw [Nat.mod_eq_of_lt (by omega : 8*i < 2^64),Nat.mod_eq_of_lt small,Nat.shiftRight_eq_div_pow,
      pow_mul,show (2:Nat)^8 = 256 by decide]

theorem bytes_injective : Function.Injective byteWord := by
  intro a b same
  have eqn := congrArg (fun f : Fin 8 → UInt8 => wordValue (List.ofFn f)) same
  simp only [word_bytes,wordValue_wordBytes,show 256^8=(2:Nat)^64 by decide,Nat.mod_eq_of_lt a.toNat_lt,Nat.mod_eq_of_lt b.toNat_lt] at eqn
  exact UInt64.toNat_inj.mp eqn

def fullByte (s : State) (i : Fin 200) : UInt8 :=
  if h : i < 136 then s.1 ⟨i,h⟩ else s.2 ⟨i-136,by have := i.isLt; omega⟩

theorem full_byte (s : Array UInt64) (i : Fin 200) :
    fullByte (stateBytes s) i = (Keccak.rateBytes 200 s)[i.val]'(by simp [Keccak.rateBytes]) := by
  unfold fullByte stateBytes
  split
  · rfl
  · rename_i h
    have idx : 136+(i.val-136) = i.val := by omega
    simp only [idx]

theorem state_word (s : Array UInt64) (i : Fin 25) (j : Fin 8) :
    fullByte (stateBytes s) ⟨j.val+8*i.val,by have := i.isLt; have := j.isLt; omega⟩ =
      byteWord s[i.val]! j := by
  rw [full_byte]
  simp only [Keccak.rateBytes,List.getElem_map,List.getElem_range,byteWord]
  have := j.isLt
  rw [show (j.val+8*i.val)/8=i.val by omega,show (j.val+8*i.val)%8=j.val by omega]

theorem stateBytes_injective (s t : Array UInt64) (slen : s.size = 25) (tlen : t.size = 25)
    (same : stateBytes s = stateBytes t) : s = t := by
  apply Array.ext (slen.trans tlen.symm)
  intro i hs ht
  rw [← getElem!_pos s i hs,← getElem!_pos t i ht]
  apply bytes_injective
  funext j
  let k : Fin 25 := ⟨i,slen ▸ hs⟩
  rw [← state_word s k j,← state_word t k j,same]

def encode (s : AkitaExtensionSampler.State) := stateBytes (AkitaExtensionSampler.array s)

theorem encode_injective : Function.Injective encode := by
  intro s t same
  have eqn := stateBytes_injective _ _ (by simp [AkitaExtensionSampler.array]) (by simp [AkitaExtensionSampler.array])
    (show stateBytes (AkitaExtensionSampler.array s) = stateBytes (AkitaExtensionSampler.array t) from same)
  simpa only [AkitaExtensionSampler.observe_array] using congrArg AkitaExtensionSampler.observe eqn

def embedding : AkitaExtensionSampler.State ↪ State := ⟨encode,encode_injective⟩

noncomputable def targets (bits : Nat) (roots : Finset CompressedArgument.E) : Finset State :=
  (AkitaExtensionSampler.outputs bits roots).map embedding

open CompressedArgument in
theorem target_card (bits : Nat) (fits : bits ≤ 64) (roots : Finset E) :
    (targets bits roots).card = AkitaExtensionSampler.hitCount bits roots.card := by
  rw [targets,Finset.card_map,AkitaExtensionSampler.counted bits fits]
  rfl

open CompressedArgument in
theorem target_native (state : Array UInt64) (width : state.size=25) (bits : Nat) (roots : Finset E) :
    stateBytes state ∈ targets bits roots ↔ AkitaRingSwitch.workPasses bits state = true ∧
      ∃ x ∈ roots, AkitaSuccessor.alphaAt state = some x := by
  have eqn : stateBytes state = embedding (AkitaExtensionSampler.observe state) := by
    change stateBytes state = stateBytes (AkitaExtensionSampler.array (AkitaExtensionSampler.observe state))
    rw [AkitaExtensionSampler.array_observe state width]
  rw [eqn,targets,Finset.mem_map']
  exact AkitaExtensionSampler.native state bits roots

inductive Site where
  | batching | fused | cubic
  deriving DecidableEq

def Site.bits : Site → Nat
  | .batching => 1
  | .fused => 3
  | .cubic => 2

def Site.degree : Site → Nat
  | .batching => 1
  | .fused => 5
  | .cubic => 3

structure Pick where
  site : Site
  roots : Finset CompressedArgument.E
  bound : roots.card ≤ site.degree

theorem price (p : Pick) : AkitaExtensionSampler.hitCount p.site.bits p.roots.card ≤ AkitaExtensionSampler.hitCount 2 3 := by
  obtain ⟨site,roots,bd⟩ := p
  have monotone (b d k : Nat) (h : d ≤ k) : AkitaExtensionSampler.hitCount b d ≤ AkitaExtensionSampler.hitCount b k :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ h))
  refine (monotone _ _ _ bd).trans ?_
  change AkitaExtensionSampler.hitCount site.bits site.degree ≤ AkitaExtensionSampler.hitCount 2 3
  cases site <;> decide

open RoK RoK.PermQuery in
noncomputable def escape (predict : History → State → Option Pick) (h : History) : PermQuery State → Finset State
  | .inl x => ((predict h x).map fun p => targets p.site.bits p.roots).getD ∅
  | .inr _ => ∅

open RoK RoK.PermQuery Finset in
theorem adaptive {α : Type} (predict : History → State → Option Pick)
    (a : OracleComp (PermQuery State) State α) (h : History) (Q : Nat) (budget : a.QueryBound Q)
    (room : (dom h).card + Q ≤ 2^1600) :
    (#{σ : Equiv.Perm State | Agrees σ h ∧ PermEscapes (escape predict) a h σ} : ℚ) ≤
      ((Q : ℚ) * AkitaExtensionSampler.hitCount 2 3 / ((2^1600-(dom h).card-Q+1 : Nat) : ℚ)) *
      #{σ : Equiv.Perm State | Agrees σ h} := by
  have prices (history : History) (query : PermQuery State) (_fresh : ¬ Known history query) :
      (escape predict history query).card ≤ (fun _ : Nat => AkitaExtensionSampler.hitCount 2 3) (dom history).card := by
    cases query with
    | inr => simp [escape]
    | inl x =>
      cases chosen : predict history x with
      | none => simp [escape,chosen]
      | some pick =>
        simp only [escape,chosen,Option.map_some,Option.getD_some]
        rw [target_card _ (by cases pick.site <;> decide)]
        exact price pick
  have bound := card_permEscapes_le_of_agrees (escape predict) (fun _ => AkitaExtensionSampler.hitCount 2 3) prices budget h
  rw [AkitaTerminalPoolOrbit.state_dimensions.2] at bound
  exact bound.trans (mul_le_mul_of_nonneg_right (AkitaExtensionSampler.fraction 2 3 _ Q room) (Nat.cast_nonneg _))

end ProtogaLattice.Exec.IVC.Lane.AkitaExtensionPermutation
