import W24ReportEvent

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24.Sampler
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => CodeSlot E

noncomputable section

abbrev Bits (n : ℕ) := Fin n → Fin 2

private abbrev Blocks := ((Fin 4 → Bits 64) × (Fin 4 → Bits 64)) ×
  Bits 131 × (Fin 4096 → Bits filtered64.candidateBits) × (Fin 4096 → Bits filtered128.candidateBits)

private def fromBlocks : Blocks ≃ Raw.Word :=
  let block (m n : ℕ) := (Equiv.refl (Fin m)).arrowCongr (finFunctionFinEquiv (m := 2) (n := n))
  ((block 4 64).prodCongr (block 4 64)).prodCongr
    (finFunctionFinEquiv.prodCongr ((block 4096 _).prodCongr (block 4096 _)))

def wordBits := 2 * (4 * 64) + 131 + 4096 * (filtered64.candidateBits + filtered128.candidateBits)
def slotBits := 2 * 64 + 131 + filtered64.candidateBits + filtered128.candidateBits

private def block (m n : ℕ) : (Fin m → Bits n) ≃ Bits (m * n) :=
  (Equiv.curry _ _ _).symm.trans (finProdFinEquiv.arrowCongr (Equiv.refl _))

private def combine {A B : Type} {m n : ℕ} (a : A ≃ Bits m) (b : B ≃ Bits n) :
    (A × B) ≃ Bits (m + n) := (a.prodCongr b).trans (Fin.appendEquiv _ _)

private def flat : Blocks ≃ Bits wordBits :=
  let e := combine (combine (block 4 64) (block 4 64))
    (combine (Equiv.refl (Bits 131))
      (combine (block 4096 filtered64.candidateBits) (block 4096 filtered128.candidateBits)))
  e

abbrev Coins := Bits wordBits

def word : Coins ≃ Raw.Word := flat.symm.trans fromBlocks

theorem widths : filtered64.candidateBits = 131 ∧ filtered128.candidateBits = 130 ∧
    wordBits = 1069699 ∧ slotBits = 520 := by decide

private def pack (g : FoldGroup) [NeZero g.degree] : Fill g → Fin (2 ^ g.candidateBits)
  | .inl a => a.val
  | .inr _ => 0

private theorem pack_inj (g : FoldGroup) [NeZero g.degree] : Function.Injective (pack g) := by
  rintro (a|a) (b|b) h
  · exact congrArg Sum.inl (Subtype.ext h)
  · exact (b.property.false a).elim
  · exact (a.property.false b).elim
  · exact congrArg Sum.inr (Subsingleton.elim _ _)

private def payload (x : Slot) :=
  ((Fin.castLE (by decide : Memory.fieldModulus ≤ 2 ^ 64) x.1.re,
    Fin.castLE (by decide : Memory.fieldModulus ≤ 2 ^ 64) x.1.im),
    x.2.1, pack filtered64 x.2.2.1, pack filtered128 x.2.2.2)

private theorem payload_injective : Function.Injective payload := by
  rintro ⟨⟨a,b⟩,c,d,e⟩ ⟨⟨u,v⟩,w,x,y⟩ h
  simp only [payload, Prod.mk.injEq] at h
  obtain ⟨⟨ha,hb⟩,hc,hd,he⟩ := h
  have : a = u := Fin.ext (congrArg (@Fin.val (2 ^ 64)) ha)
  have : b = v := Fin.ext (congrArg (@Fin.val (2 ^ 64)) hb)
  have := pack_inj _ hd
  have := pack_inj _ he
  subst_vars
  rfl

private def binary (n : ℕ) : Fin (2 ^ n) ≃ Bits n := finFunctionFinEquiv.symm

private def payloadBits :=
  combine (combine (binary 64) (binary 64)) (combine (binary 131)
    (combine (binary filtered64.candidateBits) (binary filtered128.candidateBits)))

def encode (x : Slot) : Bits slotBits := payloadBits (payload x)

theorem encode_injective : Function.Injective encode := payloadBits.injective.comp payload_injective

private def scan {A : Type} (good : A → Prop) [DecidablePred good] :
    (n : ℕ) → (Fin n → A) → Option {a // good a} × ℕ
  | 0, _ => (none, 0)
  | n + 1, tape =>
    if h : good (tape 0) then (some ⟨tape 0, h⟩, 1)
    else
      let tail := scan good n (Fin.tail tape)
      (tail.1, tail.2 + 1)

private theorem scanned {A : Type} (good : A → Prop) [DecidablePred good]
    (n : ℕ) (tape : Fin n → A) :
    (scan good n tape).1 = Raw.pick good n tape ∧ (scan good n tape).2 ≤ n := by
  induction n with
  | zero => exact ⟨rfl, le_rfl⟩
  | succ n ih =>
    rw [scan, Raw.pick]
    split
    · exact ⟨rfl, Nat.succ_le_succ (Nat.zero_le _)⟩
    exact ⟨(ih _).1, Nat.succ_le_succ (ih _).2⟩

structure Sample where
  value : Option Slot
  limbs : ℕ
  checks64 : ℕ
  checks128 : ℕ

def sample (w : Raw.Word) : Sample :=
  let limb := fun a : Raw.Limb => a.val < Memory.fieldModulus
  let field := fun a : {a // limb a} => (⟨a.val.val, a.property⟩ : Fin Memory.fieldModulus)
  let a := scan limb 4 w.1.1
  let b := scan limb 4 w.1.2
  let c := scan (fun x => (slotDecode filtered64 x).isSome = true) 4096 w.2.2.1
  let d := scan (fun x => (slotDecode filtered128 x).isSome = true) 4096 w.2.2.2
  let z := ((a.1.map field).bind fun x => (b.1.map field).map fun y => (x,y)).map
    (fun p => (⟨p.1,p.2⟩ : E))
  let f := (c.1.map Sum.inl).bind fun x => (d.1.map Sum.inl).map fun y => (x,y)
  ⟨z.bind (fun v => (f.map (fun t => (w.2.1, t))).map (fun t => (v, t))), a.2 + b.2, c.2, d.2⟩

theorem sample_value (w : Raw.Word) : (sample w).value = Raw.slot w := by
  simp only [sample, (scanned _ _ _).1]
  rfl

theorem attempts (w : Raw.Word) : (sample w).limbs ≤ 8 ∧
    (sample w).checks64 ≤ 4096 ∧ (sample w).checks128 ≤ 4096 :=
  ⟨Nat.add_le_add (scanned _ _ _).2 (scanned _ _ _).2, (scanned _ _ _).2, (scanned _ _ _).2⟩
end
end ProtogaLattice.Akita.Fresh24.W24.Sampler

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.widths
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.encode_injective
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.sample_value
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Sampler.attempts
