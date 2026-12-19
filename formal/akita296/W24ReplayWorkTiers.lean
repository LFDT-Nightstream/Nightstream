import W24ReplayWorkTable

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open NightstreamFPrime.Spec.Compression.Game (Move)

noncomputable section

namespace Work

variable {E Wire Result : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak : Type}
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table)
  (p : Path E Wire)

def Schedule (a b : ℕ) : Prop :=
  (∃ j : Fin 6, start j.castSucc = a) ∧ 75 ≤ a ∧ a < b ∧ b ≤ 568 ∧
  (tierWork.flatten.drop (a - 75)).take (b - a) = T.foldBits :: T.bits

structure Slice (a b : ℕ) (c : (i : Block) → Ring i) (path : List Move) : Prop where
  decoded : ∃ reply, p.reply a = some reply ∧
    ∀ i, T.decode i (reply (T.block i)) = some (c i)
  presented : pathOf T.read (T.check (p.wire a) c (fun _ => 0)) (p.wire (a + 1)) 0
    (Factored.inputs ((p.rest.drop (a + 1)).take (b - (a + 1)))) = path

structure PathMatch (a b : ℕ) (c : (i : Block) → Ring i) (path : List Move)
    (wireValue replayValue : Result) : Prop where
  slice : Slice T p a b c path
  result : wireValue = replayValue

variable {T p} {a b : ℕ} {pub : Public} {proof : ByteArray} {messages : Array Message}
  {full : Array Fq} {z : Array ℤ} {zMax rice : ℕ}

omit [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E] in
private theorem scheduleAt (h : Schedule T a b) (lo : 75 ≤ a) (k : ℕ) (lt : k < b - a) :
    bits (a + k) = (T.foldBits :: T.bits).getD k 0 := by
  rw [← h.2.2.2.2]
  simp [List.getD, bits, List.getElem?_drop, lt, show a + k - 75 = a - 75 + k by omega]

theorem Slice.presents {c : (i : Block) → Ring i} {path : List Move}
    (slice : Slice T p a b c path)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) (h : Match T.read p pub proof messages)
    (complete : p.rest.length = 568) (schedule : Schedule T a b) :
    PresentsFold T p a b c path := by
  obtain ⟨j, pos⟩ := schedule.1
  have lo := schedule.2.1
  have before := schedule.2.2.1
  have hi := schedule.2.2.2.1
  obtain ⟨reply, answered, decoded⟩ := slice.decoded
  refine ⟨pos ▸ h.response_lt layout scripted cp j, ?_, ⟨reply, answered, ?_, decoded⟩, slice.presented⟩
  · intro i lt
    have inside : a + 1 + i < p.rest.length := by omega
    have found : p.reply (a + 1 + i) = some (p.rest[a + 1 + i].1) := by simp [Prefix.reply, inside]
    have paid := h.paid layout scripted cp (by omega : 75 ≤ a + 1 + i) (by omega) found
    have at_ := scheduleAt schedule lo (i+1) (by omega)
    rw [show a + (i+1) = a + 1 + i by omega] at at_
    rw [at_] at paid
    exact ⟨_, found, paid⟩
  · have paid := h.paid layout scripted cp lo (by omega) answered
    have first : bits a = T.foldBits := scheduleAt schedule lo 0 (by omega)
    rw [first] at paid
    exact paid

theorem PathMatch.toPresentedPath {c : (i : Block) → Ring i} {path : List Move}
    {wireValue replayValue : Result} (m : PathMatch T p a b c path wireValue replayValue)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) (h : Match T.read p pub proof messages)
    (complete : p.rest.length = 568) (schedule : Schedule T a b)
    (count : Factored.count path = b - (a + 1)) :
    PresentedPath T p a b c path wireValue replayValue :=
  ⟨m.slice.presents layout scripted cp h complete schedule, count, m.result⟩

variable (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)

theorem schedule₀ : Schedule (tier₀ s read d payload) 75 149 := by
  dsimp only [Schedule, tier₀, offBatch]
  decide +kernel

theorem schedule₁ : Schedule (tier₁ s read d) 150 223 := by
  dsimp only [Schedule, tier₁, Tier.pinned, liftBatch]
  decide +kernel

theorem schedule₂ : Schedule (tier₂ s read d) 223 310 := by
  dsimp only [Schedule, tier₂, Tier.tensored, liftFold]
  decide +kernel

theorem schedule₃ : Schedule (tier₃ s read d) 310 395 := by
  dsimp only [Schedule, tier₃, Tier.tensored, committedTraceSq]
  decide +kernel

theorem schedule₄ : Schedule (tier₄ s read d) 395 473 := by
  dsimp only [Schedule, tier₄, Tier.tensored, committedTrace]
  decide +kernel

theorem schedule₅ : Schedule (tier₅ s read d) 473 567 := by
  dsimp only [Schedule, tier₅, Tier.tensored, committedTraceSq]
  decide +kernel

theorem weight : bits 149 = Root.rootBits 2 := by decide +kernel

theorem terminal : bits 567 = foldWorkBits 6 (setBits true 64) := by decide +kernel

variable {read}

theorem Match.weight_paid (h : Match read p pub proof messages)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    {reply : Reply (CodeSlot E)} (answered : p.reply 149 = some reply) :
    reply none ∈ workZeros (CodeSlot E) (Root.rootBits 2) := by
  rw [← weight]
  exact h.paid layout scripted cp (by decide) (by decide) answered

theorem Match.terminal_paid (h : Match read p pub proof messages)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    {reply : Reply (CodeSlot E)} (answered : p.reply 567 = some reply) :
    reply none ∈ workZeros (CodeSlot E) (foldWorkBits 6 (setBits true 64)) := by
  rw [← terminal]
  exact h.paid layout scripted cp (by decide) (by decide) answered

end Work

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Slice.presents
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.PathMatch.toPresentedPath
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.schedule₀
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.schedule₁
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.schedule₂
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.schedule₃
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.schedule₄
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.schedule₅
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.weight
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.terminal
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Match.weight_paid
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Match.terminal_paid

end
end ProtogaLattice.Akita.Fresh24.W24Link
