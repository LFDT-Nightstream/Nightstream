import W22Levels
import W22Tower
import W24LinkRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open Fresh24.W24Link (drive drive_sound Reply)

section Fold

variable {Wire Slot Result : Type} [Fintype Slot]
variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak : Type}
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option Result) Table)
  (p : Prefix Wire (Reply Slot) 507)

/-- Akita Figure 4. Check the fold nonce and its indexed answer, then execute
the public checks with a zero placeholder for the table. Each subsequent
answer has a separate work slot. The table affects only the bad sets. -/
def verifyFold (start stop : ℕ) (output : Result) : Prop :=
  T.read.nonce (p.wire start) < responseTries ∧
  (∀ i < stop - (start + 1), ∃ reply, p.reply (start + 1 + i) = some reply ∧
    reply none ∈ workZeros Slot (T.bits.getD i 0)) ∧
  ∃ reply, p.reply start = some reply ∧ reply none ∈ workZeros Slot T.foldBits ∧
    ∃ c : (b : Block) → Ring b, (∀ b, T.decode b (reply (T.block b)) = some (c b)) ∧
      drive T.read ((p.rest.drop (start + 1)).take (stop - (start + 1)))
        (settle T.read (p.wire (start + 1)) (T.check (p.wire start) c (fun _ => 0)) 0) =
          some (some output)

theorem verifyFold_sound {start stop : ℕ} {output : Result} (a : start = T.start)
    (b : stop = T.finish) (ok : verifyFold T p start stop output) :
    T.Decodes p ∧ T.game (fun _ => 0) p = .pure (some output) := by
  subst start stop
  obtain ⟨nonce, work, reply, answer, zero, c, decoded, run⟩ := ok
  have width : T.finish - (T.start + 1) = T.costs.length := Nat.add_sub_cancel_left _ _
  rw [width] at work
  have challenge : T.challenge p = c := by
    funext i
    simp only [Tier.challenge, challengeAt, answer, Option.bind_some, decoded, Option.getD_some]
  refine ⟨⟨⟨reply, answer, zero, fun i => by rw [decoded]; rfl⟩, ?_, nonce⟩, ?_⟩
  · intro i inside r found
    obtain ⟨r', eq, passed⟩ := work i inside
    exact Option.some.inj (eq.symm.trans found) ▸ passed
  · unfold Tier.game position
    rw [challenge, List.drop_take]
    exact drive_sound T.read run

end Fold

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (value : Wire → Fin 1 → E) (point : Wire → Fin 1 → List E)


def terminalChecks (p : Path E Wire) : Prop :=
  let st := finalStatement s d (p.wire 506)
  let e := (d (p.wire 506)).partials
  let z := (d (p.wire 507)).response
  read.nonce (p.wire 506) < responseTries ∧
    vecNormSq z ≤ normTerminal.limit ∧
    ∃ reply, p.reply 506 = some reply ∧
      reply none ∈ workZeros (Replay.CodeSlot E) (foldWorkBits 5 (setBits true 64)) ∧
      ∃ c : Fin terminal.blocks → Rq terminal.innerDegree,
        (∀ i, Replay.CodeSlot.kept64 (reply (some (indexL i))) = some (c i)) ∧
        st.matrix.mulVec z = ∑ i, c i • st.state i ∧
        ∑ i, c i * e i = traceContract st.subfield st.position (gadget terminal.sourceBase z) ∧
        st.scale * ∑ i, st.block i * st.functional (e i) = st.value

structure Checks (p : Path E Wire) : Prop where
  complete : p.rest.length = 507
  rootPoint : point (p.wire 71) 0 = (d (p.wire 71)).row₀.coords
  rootValue : value (p.wire 71) 0 = (d (p.wire 71)).row₀.value
  rootFold : verifyFold (tier₀ s read d payload) p 71 123 (d (p.wire 123)).row₁.result
  firstHandle : (d (p.wire 123)).commit₁ = (d (p.wire 72)).commit₁
  firstFold : verifyFold (tier₁ s read d) p 123 171 (d (p.wire 171)).row₂.result
  secondHandle : (d (p.wire 171)).commit₂ = (d (p.wire 124)).commit₂
  packingFold : verifyFold (tier₂ s read d) p 171 237
    ((d (p.wire 237)).row₃.tensor (d (p.wire 237)).scale₃)
  thirdHandle : (d (p.wire 237)).commit₃ = (d (p.wire 172)).commit₃
  traceFold₃ : verifyFold (tier₃ s read d) p 237 318
    ((d (p.wire 318)).row₄.tensor (d (p.wire 318)).scale₄)
  fourthHandle : (d (p.wire 318)).commit₄ = (d (p.wire 238)).commit₄
  traceFold₄ : verifyFold (tier₄ s read d) p 318 412
    ((d (p.wire 412)).row₅.tensor (d (p.wire 412)).scale₅)
  fifthHandle : (d (p.wire 412)).commit₅ = (d (p.wire 319)).commit₅
  traceFold₅ : verifyFold (tier₅ s read d) p 412 506
    ((d (p.wire 506)).rowL.tensor (d (p.wire 506)).scaleL)
  innerState : (d (p.wire 506)).state = (d (p.wire 413)).state
  terminalRun : terminalChecks s read d p

variable {s read d payload value point} {p : Path E Wire}

omit [DecidableEq E] in
theorem terminalPassed (h : terminalChecks s read d p) : (last s read d).Passed p := by
  obtain ⟨nonce, short, reply, answered, zero, c, decoded, inner, evaluation, val⟩ := h
  have challenge : (last s read d).challenge p = c := by
    funext i
    change ((p.reply 506).bind fun r => Replay.CodeSlot.kept64 (r (some (indexL i)))).getD 0 = c i
    rw [answered, Option.bind_some, decoded]
    rfl
  have wire := Prefix.wire_take (level := 506) le_rfl p
  refine ⟨⟨reply, answered, zero, ?_⟩, ?_, short, nonce⟩
  · intro i
    change (Replay.CodeSlot.kept64 (reply (some (indexL i)))).isSome
    rw [decoded]
    rfl
  · rw [challenge]
    change (finalStatement s d ((p.take 506).wire 506)).Accepts
      (d ((p.take 506).wire 506)).partials c (d (p.wire 507)).response
    rw [wire]
    exact ⟨inner, evaluation, val⟩

theorem rejectChangedState (changed : (d (p.wire 506)).state ≠ (d (p.wire 413)).state) :
    ¬Checks s read d payload value point p := fun ok => changed ok.innerState

theorem linked (h : Checks s read d payload value point p) :
    FlatTower.links (weight₃ := 53) (weight₄ := 53) (weight₅ := 53)
      (route₃ := Route.euclidean norm₃.operator norm₃.limit)
      (route₄ := Route.euclidean norm₄.operator norm₄.limit)
      (route₅ := Route.euclidean norm₅.operator norm₅.limit)
      (m₃ := 16) (m₄ := 16) (m₅ := 16) (m₆ := 16)
      (tier₀ s read d payload) (tier₁ s read d) (tier₂ s read d) (tier₃ s read d)
      (tier₄ s read d) (tier₅ s read d) (last s read d) payload value point
      (fun w => (d w).commit₁) (fun w => (d w).commit₂) rfl rfl rfl rfl
      (fun w => (d w).commit₃) (fun w => (d w).commit₄) (fun w => (d w).commit₅)
      (fun w => (d w).state) p := by
  have through (i : ℕ) (bound : i ≤ 507) : i ≤ p.rest.length := h.complete.symm ▸ bound
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, terminalPassed h.terminalRun⟩
  · refine ⟨rfl, rfl, h.rootValue.symm, ?_⟩
    intro g
    fin_cases g
    let x := (d (p.wire 71)).row₀
    refine ⟨List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack, List.ofFn x.tail,
      ?_, ?_, ?_, ?_, rfl, h.rootPoint⟩ <;> rw [List.length_ofFn] <;> decide
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₀ s read d payload) p rfl rfl h.rootFold
    let x := (d (p.wire 123)).row₁
    refine ⟨through 123 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      List.ofFn x.tail, x.value, ran, ?_, ?_, ?_, ?_, h.firstHandle, rfl, rfl⟩ <;>
      rw [List.length_ofFn] <;> decide
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₁ s read d) p rfl rfl h.firstFold
    let x := (d (p.wire 171)).row₂
    refine ⟨through 171 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      List.ofFn x.tail, x.value, ran, ?_, ?_, ?_, ?_, h.secondHandle, rfl, rfl⟩ <;>
      rw [List.length_ofFn] <;> decide
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₂ s read d) p rfl rfl h.packingFold
    let x := (d (p.wire 237)).row₃
    refine ⟨through 237 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 237)).scale₃, x.value, (d (p.wire 237)).opening₃, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change x.trace (O := trace₃.opening) (m := 16) rfl (d (p.wire 237)).commit₃
        (d (p.wire 237)).opening₃ (d (p.wire 237)).scale₃ =
        x.trace rfl (d (p.wire 172)).commit₃ (d (p.wire 237)).opening₃ (d (p.wire 237)).scale₃
      rw [h.thirdHandle]
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₃ s read d) p rfl rfl h.traceFold₃
    let x := (d (p.wire 318)).row₄
    refine ⟨through 318 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 318)).scale₄, x.value, (d (p.wire 318)).opening₄, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change x.trace (O := trace₄.opening) (m := 16) rfl (d (p.wire 318)).commit₄
        (d (p.wire 318)).opening₄ (d (p.wire 318)).scale₄ =
        x.trace rfl (d (p.wire 238)).commit₄ (d (p.wire 318)).opening₄ (d (p.wire 318)).scale₄
      rw [h.fourthHandle]
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₄ s read d) p rfl rfl h.traceFold₄
    let x := (d (p.wire 412)).row₅
    refine ⟨through 412 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 412)).scale₅, x.value, (d (p.wire 412)).opening₅, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change x.trace (O := trace₅.opening) (m := 16) rfl (d (p.wire 412)).commit₅
        (d (p.wire 412)).opening₅ (d (p.wire 412)).scale₅ =
        x.trace rfl (d (p.wire 319)).commit₅ (d (p.wire 412)).opening₅ (d (p.wire 412)).scale₅
      rw [h.fifthHandle]
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₅ s read d) p rfl rfl h.traceFold₅
    let x := (d (p.wire 506)).rowL
    refine ⟨through 506 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 506)).scaleL, x.value, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change finalStatement s d ((p.take 506).wire 506) =
        TerminalStatement.ofPoint (S := terminal) (m := 16) rfl (Key.ofSetup s terminal).inner
          (d (p.wire 413)).state (List.ofFn x.block) (List.ofFn x.position) (List.ofFn x.pack)
          (d (p.wire 506)).scaleL x.value
      rw [Prefix.wire_take le_rfl, ← h.innerState]
      rfl

#audit_axioms ProtogaLattice.Akita.W22.verifyFold_sound
#audit_axioms ProtogaLattice.Akita.W22.terminalPassed
#audit_axioms ProtogaLattice.Akita.W22.rejectChangedState
#audit_axioms ProtogaLattice.Akita.W22.linked
end
end ProtogaLattice.Akita.W22
