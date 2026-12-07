import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Chain
import ProtogaLattice.Proofs.Folding.Stack.Reads
import Mathlib.Data.Nat.Log

/-!
# Indexed tape encodings for finite reverse-extraction chains

HyperNova Lemma 18 and `Stage.next`. Each product tape is indexed by its own finite
enumeration. Its binary width depends only on the number of possible tapes.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageIndexedTape

open Protocols Protocols.IVC

noncomputable def encode (τ : Type) [Fintype τ] (t : τ) : List Bool :=
  List.ofFn (binBits (Nat.le_pow_clog (by decide : 1 < 2) (Fintype.card τ)) (Fintype.equivFin τ t))

theorem injective (τ : Type) [Fintype τ] : Function.Injective (encode τ) := by
  intro t u h
  apply (Fintype.equivFin τ).injective
  exact (binBits (Nat.le_pow_clog (by decide : 1 < 2) (Fintype.card τ))).injective
    (List.ofFn_injective h)

open Classical in
noncomputable def codec (τ : Type) [Fintype τ] : Encoding τ where
  encode := encode τ
  decode bs := if h : ∃ t, encode τ t = bs then some h.choose else none
  canonical bs t := by
    split
    · rename_i h
      constructor
      · intro eq
        exact (Option.some.inj eq) ▸ h.choose_spec
      · intro eq
        exact congrArg some (injective τ (h.choose_spec.trans eq.symm))
    · rename_i h
      constructor
      · intro eq; cases eq
      · intro eq; exact (h ⟨t,eq⟩).elim

theorem length_eq (τ : Type) [Fintype τ] (t : τ) :
    ((codec τ).encode t).length = Nat.clog 2 (Fintype.card τ) := List.length_ofFn

noncomputable def wire {T : Types} (base : StageWire T) : StageWire T :=
  { base with tape := codec }

variable {T : Types} {S : Scheme T} {R : Relations T} {st : Stage T T.RunningWitness} {k : ℕ}

theorem coins_le (p : MachineProfile) (base : StageWire T) {A : NifsAdversary T}
    (E : NifsExtractor A) (eff : extractorEfficient p base A E) :
    Fintype.card E.Coins ≤ 2 ^ p.tape.eval 0 := by
  obtain ⟨j,coins,run,adm,_⟩ := eff
  rw [← Fintype.card_congr coins,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
  exact Nat.pow_le_pow_right (by decide) (adm.1 0)

theorem card_at (p : MachineProfile) (base : StageWire T) (ch : Chain S R st k)
    (eff : ch.Efficient (extractorEfficient p base)) (B : ℕ) (root : Fintype.card st.Tape ≤ 2^B)
    (i : Fin (k+1)) : Fintype.card (FiniteStageChain.stageAt ch i).Tape ≤ 2^(B+i.val*p.tape.eval 0) := by
  induction ch generalizing B with
  | nil st =>
    change Fintype.card st.Tape ≤ 2^(B+i.val*p.tape.eval 0)
    simpa only [Fin.val_eq_zero, Nat.zero_mul, Nat.add_zero] using root
  | cons st E rest ih =>
    refine Fin.cases (motive := fun j => Fintype.card (FiniteStageChain.stageAt (.cons st E rest) j).Tape ≤
      2^(B+j.val*p.tape.eval 0)) ?_ ?_ i
    · change Fintype.card st.Tape ≤ 2^(B+0*p.tape.eval 0)
      simpa only [Nat.zero_mul,Nat.add_zero] using root
    intro j
    have child : Fintype.card (st.next S R E).Tape ≤ 2^(B+p.tape.eval 0) := by
      change Fintype.card (st.Tape × E.Coins) ≤ _
      rw [Fintype.card_prod,pow_add]
      exact Nat.mul_le_mul root (coins_le p base E eff.1)
    change Fintype.card (FiniteStageChain.stageAt rest j).Tape ≤ 2^(B+(j.val+1)*p.tape.eval 0)
    simpa only [Nat.add_one_mul,Nat.add_assoc,Nat.add_comm (p.tape.eval 0)] using ih eff.2 _ child j

theorem width_at (p : MachineProfile) (base : StageWire T) (ch : Chain S R st k)
    (eff : ch.Efficient (extractorEfficient p base)) (B : ℕ) (root : Fintype.card st.Tape ≤ 2^B)
    (i : Fin (k+1)) (t : (FiniteStageChain.stageAt ch i).Tape) :
    (((wire base).tape _).encode t).length ≤ B+i.val*p.tape.eval 0 := by
  rw [wire,length_eq]
  exact Nat.clog_le_of_le_pow (card_at p base ch eff B root i)

theorem width_le (p : MachineProfile) (base : StageWire T) (ch : Chain S R st k)
    (eff : ch.Efficient (extractorEfficient p base)) (B : ℕ) (root : Fintype.card st.Tape ≤ 2^B)
    (depth : ℕ) (fits : k ≤ depth) (i : Fin (k+1)) (t : (FiniteStageChain.stageAt ch i).Tape) :
    (((wire base).tape _).encode t).length ≤ B+depth*p.tape.eval 0 :=
  (width_at p base ch eff B root i t).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ ((Nat.le_of_lt_succ i.isLt).trans fits)) B)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageIndexedTape
