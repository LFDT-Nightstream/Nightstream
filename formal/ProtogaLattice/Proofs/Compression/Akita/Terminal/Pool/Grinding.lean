import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Uniform
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Nonce.Support

/-!
# Nonce selection over a fixed set of fresh ideal permutation inputs

Akita d50f700 `transcript_grinding/replay.rs::read_fold_response` and `fold/challenges.rs`.
The target tuples and the nonce candidates are fixed given the earlier history. Selection
among those candidates can depend on their resulting challenges.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolGrinding

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolFields AkitaTerminalPoolUniform RoK Finset

abbrev Tuple := Vector Choice 5
abbrev World := Equiv.Perm State

def Hit (h : History) (x : State) (targets : Finset Tuple) (p : World) : Prop :=
  Agrees p h ∧ workPasses (work (tape p x)) ∧
    ∃ t ∈ targets, decodeRing (message (tape p x)) = some (t.map ring)

noncomputable def cost (h : History) (targets : Finset Tuple) : ℚ :=
  targets.card / (alphabet.card : ℚ)^5 + ((1444+76*(dom h).card : ℕ) : ℚ) / (2^512-1 : ℕ)

theorem union_count {α β : Type*} [Fintype α] (choices : Finset β) (test : β → α → Prop) :
    (Nat.card {a // ∃ b ∈ choices, test b a} : ℚ) ≤ ∑ b ∈ choices, (Nat.card {a // test b a} : ℚ) := by
  classical
  simp only [Nat.card_eq_fintype_card,Fintype.card_subtype,← Nat.cast_sum,Nat.cast_le]
  apply (card_le_card _).trans card_biUnion_le
  intro a ha
  obtain ⟨b,hb,ok⟩ := (mem_filter.mp ha).2
  exact mem_biUnion.mpr ⟨b,hb,mem_filter.mpr ⟨mem_univ _,ok⟩⟩

theorem clean_target (p : World) (h : History) (old : Agrees p h) (x : State) (t : Tuple) :
    (Nat.card {q // Accepts h x workPasses (fun m => decodeRing m = some (t.map ring)) q} : ℚ) ≤
      (Nat.card {q : World // Agrees q h} : ℚ) / (alphabet.card : ℚ)^5 := by
  classical
  have pos : 0 < alphabet.card := by
    exact card_pos.mpr ⟨ring t[0],mem_image.mpr ⟨_,mem_univ _,rfl⟩⟩
  apply (le_div_iff₀ (pow_pos (by exact_mod_cast pos) 5)).mpr
  exact_mod_cast (show _ * alphabet.card^5 ≤ Nat.card {q : World // Agrees q h} by
    rw [Nat.mul_comm,← uniform_group p h old x t]
    exact Nat.card_le_card_of_injective (fun q => ⟨q.val,q.property.1⟩) (by
      intro a b eqn
      exact Subtype.ext (congrArg (fun z : {q : World // Agrees q h} => z.val) eqn)))

theorem split_count {α : Type*} [Fintype α] (a b c : α → Prop) (cover : ∀ x, a x → b x ∨ c x) :
    Nat.card {x // a x} ≤ Nat.card {x // b x} + Nat.card {x // c x} := by
  classical
  simp only [Nat.card_eq_fintype_card,Fintype.card_subtype]
  apply (card_le_card (t := (univ.filter b) ∪ (univ.filter c)) _).trans (card_union_le _ _)
  intro x hx
  simpa only [mem_union,mem_filter,mem_univ,true_and] using cover x (mem_filter.mp hx).2

theorem trial (p : World) (h : History) (old : Agrees p h) (x : State) (unseen : x ∉ h.map Prod.fst)
    (room : (dom h).card+38 ≤ 2^1088) (targets : Finset Tuple) :
    (Nat.card {q // Hit h x targets q} : ℚ) ≤ cost h targets * Nat.card {q : World // Agrees q h} := by
  classical
  let T := fun (t : Tuple) (q : World) => Accepts h x workPasses (fun m => decodeRing m = some (t.map ring)) q
  let dirty := fun (q : World) => Agrees q h ∧ ¬ Clean h x (profile q x)
  let clean := fun q => ∃ t ∈ targets, T t q
  have split : Nat.card {q // Hit h x targets q} ≤ Nat.card {q // clean q} + Nat.card {q // dirty q} := by
    apply split_count
    rintro q ⟨ag,w,t,mem,ok⟩
    by_cases good : Clean h x (profile q x)
    · exact Or.inl ⟨t,mem,ag,good,w,ok⟩
    · exact Or.inr ⟨ag,good⟩
  let N : ℚ := Nat.card {q : World // Agrees q h}
  have main : (Nat.card {q // clean q} : ℚ) ≤ targets.card * (N / (alphabet.card : ℚ)^5) := by
    apply (union_count targets T).trans
    simpa only [sum_const,nsmul_eq_mul] using sum_le_sum (s := targets) (fun t _ => clean_target p h old x t)
  have bound := add_le_add main (history_loss h x unseen room)
  calc
    _ ≤ (Nat.card {q // clean q} : ℚ) + Nat.card {q // dirty q} := by exact_mod_cast split
    _ ≤ _ := bound
    _ = _ := by
      have algebra (a b n l : ℚ) : a*(n/b)+l*n=(a/b+l)*n := by ring
      exact algebra _ _ _ _

def stateBytes (s : Array UInt64) : State :=
  (fun i => (Keccak.rateBytes 200 s)[i.val]'(by simp [Keccak.rateBytes]; have := i.isLt; omega),
   fun i => (Keccak.rateBytes 200 s)[136+i.val]'(by simp [Keccak.rateBytes]; have := i.isLt; omega))

def input (start : AkitaOrdinaryChild.Cursor) (n : AkitaTerminalNonceSupport.Nonces) : State :=
  stateBytes ((start.word n.1.val.toUInt64).word n.2.val.toUInt64).state

theorem direct_input (start : AkitaOrdinaryChild.Cursor) (room : start.lane+2 ≤ 17) (n : AkitaTerminalNonceSupport.Nonces) :
    input start n = stateBytes ((start.state.set! start.lane n.1.val.toUInt64).set! (start.lane+1) n.2.val.toUInt64) := by
  simp [input,AkitaOrdinaryChild.Cursor.word,show start.lane ≠ 17 by omega,show start.lane+1 ≠ 17 by omega]

theorem nonce_menu (p : World) (h : History) (old : Agrees p h) (start : AkitaOrdinaryChild.Cursor)
    (room : start.lane+2 ≤ 17) (nonces : Finset AkitaTerminalNonceSupport.Nonces)
    (unseen : ∀ n ∈ nonces, input start n ∉ h.map Prod.fst) (size : (dom h).card+38 ≤ 2^1088)
    (targets : Finset Tuple) :
    (∀ n ∈ nonces, input start n =
      stateBytes ((start.state.set! start.lane n.1.val.toUInt64).set! (start.lane+1) n.2.val.toUInt64)) ∧
    (Nat.card {q : World // ∃ n ∈ nonces, Hit h (input start n) targets q} : ℚ) ≤
      nonces.card * (cost h targets * Nat.card {q : World // Agrees q h}) := by
  refine ⟨fun n _ => direct_input start room n,?_⟩
  apply (union_count nonces (fun n q => Hit h (input start n) targets q)).trans
  simpa only [sum_const,nsmul_eq_mul] using sum_le_sum (s := nonces)
    (fun n hn => trial p h old (input start n) (unseen n hn) size targets)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolGrinding
