import tests.Whiteout.Rounds
import tests.Whiteout.Lane

/-! # Packing and decoding the masked application slots -/

namespace Whiteout

@[ext] structure Values (K : Type) where
  wasm : Fin 21 → Tail K
  interleaving : Fin 20 → Tail K
  named : Fin 3 → Named K
  quadratic : Fin 22 → Pair K
  evaluation : K

abbrev Slots (K : Type) := Fin 359 → K

variable {K : Type}

def decode (s : Slots K) : Values K where
  wasm i j := s ⟨7 * i.val + j.val, by omega⟩
  interleaving i j := s ⟨147 + 7 * i.val + j.val, by omega⟩
  named i j := s ⟨287 + 5 * i.val + j.val, by omega⟩
  quadratic i j := s ⟨302 + 2 * i.val + j.val, by omega⟩
  evaluation := s 358

def decodeAux (s : Slots K) : Fin 3 → Aux K :=
  fun i j => s ⟨346 + 4 * i.val + j.val, by omega⟩

def pack (v : Values K) (z : Fin 3 → Aux K) : Slots K := fun i =>
  if _ : i.val < 147 then
    v.wasm ⟨i.val / 7, by omega⟩ ⟨i.val % 7, by omega⟩
  else if _ : i.val < 287 then
    v.interleaving ⟨(i.val - 147) / 7, by omega⟩ ⟨(i.val - 147) % 7, by omega⟩
  else if _ : i.val < 302 then
    v.named ⟨(i.val - 287) / 5, by omega⟩ ⟨(i.val - 287) % 5, by omega⟩
  else if _ : i.val < 346 then
    v.quadratic ⟨(i.val - 302) / 2, by omega⟩ ⟨(i.val - 302) % 2, by omega⟩
  else if _ : i.val < 358 then
    z ⟨(i.val - 346) / 4, by omega⟩ ⟨(i.val - 346) % 4, by omega⟩
  else
    v.evaluation

theorem decode_pack (v : Values K) (z : Fin 3 → Aux K) : decode (pack v z) = v := by
  apply Values.ext
  case evaluation => rfl
  all_goals
    funext i j
    simp only [decode, pack]
    split_ifs <;> try omega
    apply congrArg₂ <;> apply Fin.ext <;> dsimp <;> omega

theorem decodeAux_pack (v : Values K) (z : Fin 3 → Aux K) : decodeAux (pack v z) = z := by
  funext i j
  simp only [decodeAux, pack]
  split_ifs <;> try omega
  apply congrArg₂ <;> apply Fin.ext <;> dsimp <;> omega

theorem pack_decode (s : Slots K) : pack (decode s) (decodeAux s) = s := by
  funext i
  unfold pack
  split_ifs <;> simp only [decode, decodeAux] <;> apply congrArg s <;> apply Fin.ext <;>
    dsimp <;> omega

end Whiteout
