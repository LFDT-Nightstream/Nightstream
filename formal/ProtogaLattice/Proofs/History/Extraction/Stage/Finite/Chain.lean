import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance
import Mathlib.Data.Fintype.Prod

/-!
# A shared machine profile along a given finite extraction chain

HyperNova Lemma 18 and `Stage.next`. The maxima range over the stages, their actual
tapes, and the serialized parent and opening at each edge. Every realization uses the
given wire, including its encoder for each nested product tape.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageChain

open Protocols.IVC FiniteStageAdvance

variable {T : Types} {S : Scheme T} {R : Relations T} {st : Stage T T.RunningWitness} {k : ℕ}

def stageAt : {st : Stage T T.RunningWitness} → {k : ℕ} → Chain S R st k → Fin (k+1) → Stage T T.RunningWitness
  | st, _, .nil _, _ => st
  | st, _, .cons _ _ rest, i => Fin.cases st (stageAt rest) i

structure Edge (T : Types) where
  parent : Stage T T.RunningWitness
  extractor : NifsExtractor parent.nifs

def edgeAt : {st : Stage T T.RunningWitness} → {k : ℕ} → Chain S R st k → Fin k → Edge T
  | _, _, .nil _, i => Fin.elim0 i
  | st, _, .cons _ e rest, i => Fin.cases ⟨st,e⟩ (edgeAt rest) i

theorem parent_at (ch : Chain S R st k) (i : Fin k) : (edgeAt ch i).parent = stageAt ch i.castSucc := by
  induction ch with
  | nil => exact Fin.elim0 i
  | cons st e rest ih => exact Fin.cases rfl (fun j => ih j) i

theorem child_at (ch : Chain S R st k) (i : Fin k) :
    (edgeAt ch i).parent.next S R (edgeAt ch i).extractor = stageAt ch i.succ := by
  induction ch with
  | nil => exact Fin.elim0 i
  | cons st e rest ih =>
    refine Fin.cases ?_ (fun j => ih j) i
    change st.next S R e = stageAt rest 0
    cases rest <;> rfl

theorem efficient_at (eff : (A : NifsAdversary T) → NifsExtractor A → Prop)
    (ch : Chain S R st k) (efficient : ch.Efficient eff) (i : Fin k) :
    eff (edgeAt ch i).parent.nifs (edgeAt ch i).extractor := by
  induction ch with
  | nil => exact Fin.elim0 i
  | cons st e rest ih => exact Fin.cases efficient.1 (fun j => ih efficient.2 j) i

theorem last_at (ch : Chain S R st k) : stageAt ch (Fin.last k) = ch.last := by
  induction ch with
  | nil => rfl
  | cons _ _ _ ih => exact ih

def maxLength {α : Type} [Fintype α] (f : α → List Bool) : ℕ := Finset.univ.sup fun x => (f x).length

theorem length_le_max {α : Type} [Fintype α] (f : α → List Bool) (x : α) : (f x).length ≤ maxLength f :=
  Finset.le_sup (f := fun x => (f x).length) (Finset.mem_univ x)

variable (wire : StageWire T)

def stageInput (a : Stage T T.RunningWitness) : ℕ := maxLength (wire.tape a.Tape).encode

def stageOutput (a : Stage T T.RunningWitness) : ℕ :=
  max (maxLength fun t => wire.stage.encode (a.claim t,a.pending t))
    (maxLength fun t => wire.fold.encode (a.nifs.claim t))

def edgeOutput (e : Edge T) : ℕ :=
  max (maxLength (wire.tape e.parent.Tape).encode)
    (maxLength fun p : e.parent.Tape × e.extractor.Coins => wire.opening.encode (e.extractor.run p.1 p.2))

def inputWidth (ch : Chain S R st k) : ℕ := Finset.univ.sup fun i => stageInput wire (stageAt ch i)

def outputWidth (ch : Chain S R st k) : ℕ :=
  max (Finset.univ.sup fun i => stageOutput wire (stageAt ch i))
    (Finset.univ.sup fun i => edgeOutput wire (edgeAt ch i))

noncomputable def budget (ch : Chain S R st k) : MachineProfile :=
  boundedProfile (inputWidth wire ch) (outputWidth wire ch)

def prefixEquiv (n : ℕ) : Prefix (n+1) ≃ Option (Bool × Prefix n) where
  toFun p := match p with
    | ⟨[],_⟩ => none
    | ⟨b :: bs,h⟩ => some (b,⟨bs,by simpa only [List.length_cons,Nat.add_le_add_iff_right] using h⟩)
  invFun x := match x with
    | none => ⟨[],by simp⟩
    | some (b,p) => ⟨b :: p.val,by simpa using p.property⟩
  left_inv := by rintro ⟨_ | ⟨_,_⟩,_⟩ <;> rfl
  right_inv := by rintro (_ | ⟨_,⟨_,_⟩⟩) <;> rfl

theorem prefix_count (n : ℕ) : Fintype.card (Prefix n) + 1 = 2^(n+1) := by
  induction n with
  | zero =>
    have one : Fintype.card (Prefix 0) = 1 := Fintype.card_eq_one_iff.mpr
      ⟨⟨[],by simp⟩,fun x => Subtype.ext (List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero x.property))⟩
    rw [one]; decide
  | succ n ih =>
    rw [Fintype.card_congr (prefixEquiv n),Fintype.card_option,Fintype.card_prod,Fintype.card_bool,pow_succ]
    omega

theorem budget_eq (ch : Chain S R st k) :
    budget wire ch = ⟨10+(outputWidth wire ch+5)*(2^(inputWidth wire ch+1)-1),0,Polynomial.X+1⟩ := by
  have count := prefix_count (inputWidth wire ch)
  have eq : Fintype.card (Prefix (inputWidth wire ch)) = 2^(inputWidth wire ch+1)-1 := by omega
  unfold budget boundedProfile
  rw [eq]

structure AdmitsChain (p : MachineProfile) (ch : Chain S R st k) : Prop where
  stage : ∀ i, stageAdmitted p wire (stageAt ch i)
  nifs : ∀ i, foldAdmitted p wire (stageAt ch i).nifs
  parent : ∀ i, let e := edgeAt ch i
    realizes p (wire.tape (e.parent.next S R e.extractor).Tape) (wire.tape e.parent.Tape) Prod.fst
  opening : ∀ i, let e := edgeAt ch i
    realizes p (wire.tape (e.parent.next S R e.extractor).Tape) wire.opening (fun t => e.extractor.run t.1 t.2)

/-- For the supplied chain, one control bound and the polynomial `X+1` realize every
stage, pending fold, parent-tape projection and paired-tape opening. This is finite
tabulation: the control bound depends on the chain's encoded inputs and outputs. -/
theorem calibrated (ch : Chain S R st k) : AdmitsChain wire (budget wire ch) ch := by
  have inputs (i : Fin (k+1)) : stageInput wire (stageAt ch i) ≤ inputWidth wire ch :=
    Finset.le_sup (f := fun j => stageInput wire (stageAt ch j)) (Finset.mem_univ i)
  have stageOut (i : Fin (k+1)) : stageOutput wire (stageAt ch i) ≤ outputWidth wire ch :=
    (Finset.le_sup (f := fun j => stageOutput wire (stageAt ch j)) (Finset.mem_univ i)).trans (Nat.le_max_left ..)
  have edgeOut (i : Fin k) : edgeOutput wire (edgeAt ch i) ≤ outputWidth wire ch :=
    (Finset.le_sup (f := fun j => edgeOutput wire (edgeAt ch j)) (Finset.mem_univ i)).trans (Nat.le_max_right ..)
  have edgeIn (i : Fin k) :
      stageInput wire ((edgeAt ch i).parent.next S R (edgeAt ch i).extractor) ≤ inputWidth wire ch := by
    rw [child_at ch i]
    exact inputs i.succ
  constructor
  · intro i
    apply realizes_with_bounds
    · exact fun t => (length_le_max _ t).trans (inputs i)
    · exact fun t => (length_le_max _ t).trans ((Nat.le_max_left ..).trans (stageOut i))
  · intro i
    apply realizes_with_bounds
    · exact fun t => (length_le_max _ t).trans (inputs i)
    · exact fun t => (length_le_max _ t).trans ((Nat.le_max_right ..).trans (stageOut i))
  · intro i
    apply realizes_with_bounds
    · exact fun t => (length_le_max _ t).trans (edgeIn i)
    · exact fun t => (length_le_max _ t.1).trans ((Nat.le_max_left ..).trans (edgeOut i))
  · intro i
    apply realizes_with_bounds
    · exact fun t => (length_le_max _ t).trans (edgeIn i)
    · exact fun t => (length_le_max _ t).trans ((Nat.le_max_right ..).trans (edgeOut i))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageChain
