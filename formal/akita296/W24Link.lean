import W24LinkChecks

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (value : Wire → Fin 1 → E) (point : Wire → Fin 1 → List E)

variable {s read d payload value point} {p : Path E Wire}

private theorem batch (h : Checks s read d payload value point p) :
    RootLinked (tier₁ s read d) 149 (commits s d) (values d) (places d)
      ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := 568)
        149 read (values d) (places d)).weights p) p := by
  obtain ⟨reply, answer, zero, weights⟩ := h.weightDraw
  have wk : ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := 568)
      149 read (values d) (places d)).weights p) = (d (p.wire 150)).weight := by
    simp only [Root.weights, claimsRoot, answer, Option.map_some, Option.getD_some, weights]
  rw [wk]
  refine ⟨?_, rfl, ?_, ?_, reply, answer, zero⟩
  · change commits s d (p.wire 150) = commits s d (p.wire 149)
    funext g
    fin_cases g
    · rfl
    · exact h.keepCommit
  · change (∑ i, (d (p.wire 150)).weight i * values d (p.wire 150) i) = _
    unfold values
    rw [h.keepPrefix, h.keepWitness]
  · intro g
    fin_cases g
    · let x := (d (p.wire 150)).prefixRow
      refine ⟨List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack, List.ofFn x.tail,
        ?_, ?_, ?_, ?_, rfl, congrArg Row.coords h.keepPrefix.symm⟩ <;> rw [List.length_ofFn] <;> decide
    · let x := (d (p.wire 150)).witnessRow
      refine ⟨List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack, List.ofFn x.tail,
        ?_, ?_, ?_, ?_, rfl, congrArg Row.coords h.keepWitness.symm⟩ <;> rw [List.length_ofFn] <;> decide

/-- Each accepted typed transcript supplies the links of Akita Proposition 10.44
for the same setup and wire-75 W claim, including the two-claim batching stage. -/
theorem linked (h : Checks s read d payload value point p) :
    FreshTower.offLinks (weight₃ := 31) (weight₄ := 31) (weight₅ := 53)
      (route₃ := Route.euclidean norm₃.operator norm₃.limit) (route₄ := Route.coefficient)
      (route₅ := Route.euclidean norm₅.operator norm₅.limit)
      (m₃ := 32) (m₄ := 32) (m₅ := 16) (m₆ := 16)
      (tier₀ s read d payload) (tier₁ s read d) (tier₂ s read d) (tier₃ s read d)
      (tier₄ s read d) (tier₅ s read d) (last s read d) read payload value point
      (commits s d) (values d) (places d) (reg s).1 (fun w => (d w).commit₁)
      (fun w => (d w).commit₂) rfl rfl rfl rfl (fun w => (d w).commit₃)
      (fun w => (d w).commit₄) (fun w => (d w).commit₅) (fun w => (d w).state) p := by
  have through (i : ℕ) (bound : i ≤ 568) : i ≤ p.rest.length := h.complete.symm ▸ bound
  refine ⟨?_, ?_, ⟨through 150 (by decide), batch h⟩, ?_, ?_, ?_, ?_, ?_, terminalPassed h.terminalRun⟩
  · refine ⟨rfl, rfl, h.rootValue.symm, ?_⟩
    intro g
    fin_cases g
    let x := (d (p.wire 75)).row₀
    refine ⟨List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack, List.ofFn x.tail,
      ?_, ?_, ?_, ?_, rfl, h.rootPoint⟩ <;> rw [List.length_ofFn] <;> decide
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₀ s read d payload) p rfl rfl h.setupFold
    let x := d (p.wire 149)
    exact ⟨through 149 (by decide), dec, x.witnessRow.coords, x.witnessRow.value,
      x.prefixRow.coords, x.prefixRow.value, ran, rfl, rfl, rfl, h.firstHandle⟩
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₁ s read d) p rfl rfl h.twoGroupFold
    let x := (d (p.wire 223)).row₂
    refine ⟨through 223 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      List.ofFn x.tail, x.value, ran, ?_, ?_, ?_, ?_, h.secondHandle, rfl, rfl⟩ <;>
      rw [List.length_ofFn] <;> decide
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₂ s read d) p rfl rfl h.packingFold
    let x := (d (p.wire 310)).row₃
    refine ⟨through 310 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 310)).scale₃, x.value, (d (p.wire 310)).opening₃, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change x.trace (O := trace₃.opening) (m := 32) rfl (d (p.wire 310)).commit₃
        (d (p.wire 310)).opening₃ (d (p.wire 310)).scale₃ =
        x.trace rfl (d (p.wire 224)).commit₃ (d (p.wire 310)).opening₃ (d (p.wire 310)).scale₃
      rw [h.thirdHandle]
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₃ s read d) p rfl rfl h.traceFold₃
    let x := (d (p.wire 395)).row₄
    refine ⟨through 395 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 395)).scale₄, x.value, (d (p.wire 395)).opening₄, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change x.trace (O := trace₄.opening) (m := 32) rfl (d (p.wire 395)).commit₄
        (d (p.wire 395)).opening₄ (d (p.wire 395)).scale₄ =
        x.trace rfl (d (p.wire 311)).commit₄ (d (p.wire 395)).opening₄ (d (p.wire 395)).scale₄
      rw [h.fourthHandle]
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₄ s read d) p rfl rfl h.traceFold₄
    let x := (d (p.wire 473)).row₅
    refine ⟨through 473 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 473)).scale₅, x.value, (d (p.wire 473)).opening₅, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change x.trace (O := trace₅.opening) (m := 16) rfl (d (p.wire 473)).commit₅
        (d (p.wire 473)).opening₅ (d (p.wire 473)).scale₅ =
        x.trace rfl (d (p.wire 396)).commit₅ (d (p.wire 473)).opening₅ (d (p.wire 473)).scale₅
      rw [h.fifthHandle]
  · obtain ⟨dec, ran⟩ := verifyFold_sound (tier₅ s read d) p rfl rfl h.traceFold₅
    let x := (d (p.wire 567)).rowL
    refine ⟨through 567 (by decide), dec, List.ofFn x.block, List.ofFn x.position, List.ofFn x.pack,
      (d (p.wire 567)).scaleL, x.value, ran, ?_, ?_, ?_, ?_⟩
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · rw [List.length_ofFn]; decide
    · change finalStatement s d ((p.take 567).wire 567) =
        TerminalStatement.ofPoint (S := terminal) (m := 16) rfl (Key.ofSetup s terminal).inner
          (d (p.wire 474)).state (List.ofFn x.block) (List.ofFn x.position) (List.ofFn x.pack)
          (d (p.wire 567)).scaleL x.value
      rw [Prefix.wire_take le_rfl, ← h.innerState]
      rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.linked
end
end ProtogaLattice.Akita.Fresh24.W24Link
