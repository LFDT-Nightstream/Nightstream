import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Replay
import ProtogaLattice.Implementation.IVC.Verifier.Key.Tag.Keccak
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Data.Fin.Tuple.Basic

/-!
# Cardinality of the permutation inputs allowed by the terminal work nonce

Akita d50f700 writes the ten-bit work nonce as one little-endian rate word immediately
before permuting. A full rate causes a permutation followed by a write to word zero.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalNonceInputs

open AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalNonceSupport Finset

abbrev Block := Fin 8 → UInt8

abbrev laneIndex : Fin 17 × Fin 8 ≃ Fin 136 := finProdFinEquiv

def rows : Rate ≃ (Fin 17 → Block) where
  toFun r i j := r (laneIndex (i,j))
  invFun f k := f (laneIndex.symm k).1 (laneIndex.symm k).2
  left_inv r := funext fun k => congrArg r (laneIndex.apply_symm_apply k)
  right_inv f := by
    funext i j
    exact congrArg (Function.uncurry f) (laneIndex.symm_apply_apply (i,j))

def byteWord (w : UInt64) (j : Fin 8) : UInt8 := (w >>> (8*j.val).toUInt64).toUInt8

def Tagged (x : State) : Prop := ∃ i : Fin 17, ∃ w : Fin 1024, rows x.1 i = byteWord w.val.toUInt64

open scoped Classical in
noncomputable def menu := univ.filter Tagged

theorem word_at (s : Array UInt64) (i : Fin 17) :
    rows (stateBytes s).1 i = byteWord s[i.val]! := by
  funext j
  have index : (laneIndex (i,j)).val = j.val+8*i.val := rfl
  simp only [rows,stateBytes,Keccak.rateBytes,Equiv.coe_fn_mk,List.getElem_map,List.getElem_range,index,byteWord]
  have bound := j.isLt
  rw [show (j.val+8*i.val)/8=i.val by omega,show (j.val+8*i.val)%8=j.val by omega]

theorem wrote (c : AkitaOrdinaryChild.Cursor) (size : c.state.size=25) (room : c.lane ≤ 17) (w : UInt64) :
    (c.word w).state.size=25 ∧ (c.word w).lane ≤ 17 ∧
      ∃ i : Fin 17, rows (stateBytes (c.word w).state).1 i = byteWord w := by
  have last (s : Array UInt64) (hs : s.size=25) (i : Fin 17) :
      rows (stateBytes (s.set! i.val w)).1 i = byteWord w := by
    have hi := i.isLt
    have len : (s.set! i.val w).size=25 := by simpa [Array.set!] using hs
    rw [word_at,getElem!_pos _ _ (by omega)]
    simp [Array.set!]
  unfold AkitaOrdinaryChild.Cursor.word
  split
  next yes =>
    have hs := LaneCost.KeyTagKeccak.keccak_size _ size
    exact ⟨by simpa [Array.set!] using hs,by change 1 ≤ 17; decide,0,last _ hs 0⟩
  next no =>
    let i : Fin 17 := ⟨c.lane,by omega⟩
    exact ⟨by simpa [Array.set!] using size,by dsimp; omega,i,last _ size i⟩

theorem nonce_tag (start : AkitaOrdinaryChild.Cursor) (size : start.state.size=25)
    (room : start.lane ≤ 17) (n : Nonces) : Tagged (input start n) := by
  obtain ⟨hs,hl,_⟩ := wrote start size room n.1.val.toUInt64
  obtain ⟨_,_,i,tag⟩ := wrote _ hs hl n.2.val.toUInt64
  exact ⟨i,n.2,tag⟩

abbrev Parts := Fin 1024 × (Fin 16 → Block) × Capacity

def assemble (i : Fin 17) (a : Parts) : State :=
  (rows.symm (i.insertNth (α := fun _ => Block) (byteWord a.1.val.toUInt64) a.2.1),a.2.2)

theorem covers (s : State) (tag : Tagged s) : ∃ i a, assemble i a = s := by
  obtain ⟨i,w,h⟩ := tag
  refine ⟨i,⟨w,fun j => rows s.1 (i.succAbove j),s.2⟩,Prod.ext ?_ rfl⟩
  apply rows.injective
  rw [show rows (assemble i (w,(fun j => rows s.1 (i.succAbove j)),s.2)).1 =
    i.insertNth (α := fun _ => Block) (byteWord w.val.toUInt64) (fun j => rows s.1 (i.succAbove j)) from rows.apply_symm_apply _]
  rw [← h]
  exact (Fin.insertNthEquiv (fun _ : Fin 17 => Block) i).apply_symm_apply _

attribute [local irreducible] assemble rows Tagged

theorem image_bound {A B : Type*} [Fintype B] (s : Finset A) (f : B → A)
    (hit : ∀ a ∈ s, ∃ b, f b=a) : s.card ≤ Fintype.card B := by
  classical
  apply (card_le_card (t := univ.image f) _).trans (card_image_le.trans (card_univ : (univ : Finset B).card = _).le)
  intro a member
  obtain ⟨b,eqn⟩ := hit a member
  exact mem_image.mpr ⟨b,mem_univ _,eqn⟩

theorem mem_menu (s : State) : s ∈ menu ↔ Tagged s := by classical simp only [menu,mem_filter,mem_univ,true_and]

attribute [local irreducible] menu

theorem tag_count : menu.card ≤ 17*2^1546 := by
  apply (image_bound menu (fun a : Fin 17 × Parts => assemble a.1 a.2) _).trans_eq
  swap
  · intro s mem
    obtain ⟨i,a,eqn⟩ := covers s ((mem_menu s).mp mem)
    exact ⟨(i,a),eqn⟩
  have byte : Fintype.card UInt8 = 2^8 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp,fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
  simp only [Parts,Block,Capacity,Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,byte,← pow_mul]
  rw [← pow_add,show 1024=2^10 by decide,← pow_add]

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalNonceInputs
