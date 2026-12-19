import W24LinkBatch
import W24ErrorSeeds

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section


open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)
open NightstreamFPrime.Spec.Compression.Game

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {s : Supply} {read : Reader Wire} {d : Wire → Data E}
  {payload : Wire → (g : Fin 1) → (root.shape g).Payload}
  {x : Wire} {w : Table} {r : Reply (Replay.CodeSlot E)}



theorem legalReply (E : Type) [Field E] [Fintype E] :
    ∃ reply : Reply (Replay.CodeSlot E), Usable reply := by
  refine usable ?_ ?_
  · exact (Nat.card_pos_iff.mp ((by decide : 0 < 2 ^ 38).trans_le Filter.filtered64)).1
  · exact (Nat.card_pos_iff.mp ((by decide : 0 < 2 ^ 42).trans_le Filter.filtered128)).1

/-- Extend an honest application prefix with Akita's Figure 4 checks.
The path is existential and the response-fit hypothesis is explicit. -/
theorem extend (carries : CanSend read d) (s : Supply) (w : Table)
    (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
    (value : Wire → Fin 1 → E) (point : Wire → Fin 1 → List E) (p : Path E Wire)
    (length : p.rest.length = 75)
    (nonce : read.nonce (p.wire 75) < responseTries)
    (committed : payload (p.wire 75) = fun g => (commit (keys s g) w).1)
    (placed : point (p.wire 75) 0 = (d (p.wire 75)).row₀.coords)
    (claimed : value (p.wire 75) 0 = (d (p.wire 75)).row₀.value)
    (valued : (d (p.wire 75)).row₀.value = mle (d (p.wire 75)).row₀.coords (lifted E w))
    (opened : (d (p.wire 75)).opening₀ = openRoot s w (d (p.wire 75)).row₀)
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : Fits E s w) :
    ∃ q : Path E Wire, q.take 75 = p ∧ Checks s read d payload value point q := by
  obtain ⟨r, use⟩ := legalReply E
  obtain ⟨x₁, w₁, n₁, f₁, h₁, p₀⟩ := send₀ carries use nonce fits committed opened valued live
  obtain ⟨x₂, w₂, n₂, f₂, h₂, p₁⟩ := send₁ carries use n₁ f₁ h₁
  obtain ⟨x₃, w₃, n₃, f₃, l₃, h₃, p₂⟩ := send₂ carries use n₂ f₂ h₂
  obtain ⟨x₄, w₄, n₄, f₄, l₄, h₄, p₃⟩ := send₃ carries use n₃ f₃ l₃ h₃
  obtain ⟨x₅, w₅, n₅, f₅, l₅, h₅, p₄⟩ := send₄ carries use n₄ f₄ l₄ h₄
  obtain ⟨xL, wL, nL, fL, lL, hL, p₅⟩ := send₅ carries use n₅ f₅ l₅ h₅
  obtain ⟨_, terminal⟩ := sendLast carries use nL fL lL hL
  have pass := p₀.join (p₁.join (p₂.join (p₃.join (p₄.join (p₅.join terminal)))))
  obtain ⟨q, len, kept, ⟨a, reply, ans, work, weight⟩, b, c, e, f, g, endRun⟩ :=
    pass.extend p length rfl
  have first := (Prefix.wire_take le_rfl q : (q.take 75).wire 75 = q.wire 75)
  rw [kept] at first
  rw [first] at placed claimed
  exact ⟨q, kept, len, placed, claimed, a.1, a.2, ⟨reply, ans, work, congrArg Data.weight weight⟩,
    by rw [weight], by rw [weight],
    by rw [weight], by rw [weight],
    b.1, b.2, c.1, c.2, e.1, e.2, f.1, f.2, g.1, g.2, endRun⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.extend
end
end ProtogaLattice.Akita.Fresh24.W24Link
