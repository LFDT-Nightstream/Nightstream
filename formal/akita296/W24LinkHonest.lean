import W24LinkFit

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open NightstreamFPrime.Spec.Compression.Lib (mle)

abbrev Send (E : Type) := Cell.Sendable E 33 3029804899

def CanSend {Wire E : Type} (read : Reader Wire) (d : Wire → Data E) : Prop :=
  Carries (Send E) 4 read d

section
variable {E Wire : Type} {read : Reader Wire} {d : Wire → Data E}

theorem pageCanSend [Zero E] {A : Type} (project : A → Data E)
    (onto : Function.Surjective project) :
    CanSend Page.read (fun w : Page A E 4 33 3029804899 => project w.data) :=
  Page.carries _ onto

theorem CanSend.one (car : CanSend read d) (v : Data E) :
    ∃ w, d w = v ∧ read.nonce w < responseTries := by
  obtain ⟨w, sent, low, _⟩ := car v [] (by decide) (by simp)
  exact ⟨w, sent, low⟩

variable [Zero E] {a b c k : ℕ}

theorem rowExists {l : List E} (length : l.length = a + (b + (c + k))) (v : E) :
    ∃ row : Row E a b c k, row.coords = l ∧ row.value = v := by
  obtain ⟨block, pos, pack, tail, la, lb, lc, lk, rfl⟩ := segments_of_length length
  refine ⟨⟨fun i => pack.getD i 0, fun i => tail.getD i 0,
    fun i => pos.getD i 0, fun i => block.getD i 0, v⟩, ?_, rfl⟩
  simp only [Row.coords, ofFn_getD la, ofFn_getD lb, ofFn_getD lc, ofFn_getD lk]

def Row.short (row : Row E a 0 c k) :=
  List.ofFn row.pack ++ (List.ofFn row.position ++ List.ofFn row.block)

theorem shortExists {l : List E} (length : l.length = a + (c + k)) (v : E) :
    ∃ row : Row E a 0 c k, row.short = l ∧ row.value = v := by
  obtain ⟨row, eq, value⟩ := rowExists (b := 0) (a := a) (c := c) (k := k)
    (by rw [Nat.zero_add]; exact length : l.length = _) v
  exact ⟨row, by simpa [Row.short, Row.coords] using eq, value⟩
end

section
variable {E : Type} [Fintype E] [Nonempty E]

structure Usable (r : Reply (Replay.CodeSlot E)) : Prop where
  work : r none ∈ workZeros (Replay.CodeSlot E) 57
  narrow : ∀ i, (Replay.CodeSlot.kept64 (r (some i))).isSome
  wide : ∀ i, (Replay.CodeSlot.kept128 (r (some i))).isSome

theorem usable (small : Nonempty (Replay.Kept Replay.filtered64))
    (big : Nonempty (Replay.Kept Replay.filtered128)) : ∃ r : Reply (Replay.CodeSlot E), Usable r := by
  let := small
  let := big
  have size : 2 ^ 57 ≤ Fintype.card (Replay.CodeSlot E) := by
    let f : Fin (2 ^ 131) → Replay.CodeSlot E := fun i =>
      (Classical.arbitrary E, i, Classical.arbitrary _, Classical.arbitrary _)
    have inj : Function.Injective f := fun _ _ h => congrArg (fun x => x.2.1) h
    have h := Fintype.card_le_of_injective _ inj
    rw [Fintype.card_fin] at h
    exact (by decide : 2 ^ 57 ≤ 2 ^ 131).trans h
  have wk : (workZeros (Replay.CodeSlot E) 57).Nonempty := by
    rw [← Finset.card_pos, workZeros_card]
    exact Nat.div_pos size (by decide)
  obtain ⟨u, h⟩ := wk
  exact ⟨fun _ => u, h, fun _ => Replay.Fill.decode_isSome _, fun _ => Replay.Fill.decode_isSome _⟩

end

section
variable {Block Stmt Brk Wit Wk X : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {E Wire : Type} [Fintype E] {x : Wire}
  {d : Wire → Data E} {r : Reply (Replay.CodeSlot E)}
  (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord (Replay.CodeSlot E) (Option X) Table)

def draw (r : Reply (Replay.CodeSlot E)) (b : Block) : Ring b :=
  (T.decode b (r (T.block b))).getD 0

theorem canDraw (work : Usable r) (dec : ∀ b, (T.decode b (r (T.block b))).isSome) :
    Ready T r (draw T r) :=
  ⟨work.work, fun b => decoded (dec b)⟩

theorem deliver {source : Table} {goal : X → Prop}
    (play : Playable T) (carries : CanSend T.read d)
    (low : T.read.nonce x < responseTries) (ready : Ready T r (draw T r))
    (wins : WinsAt (Send E) 4 (T.check x (draw T r) source) T.costs.length 0
      fun o _ _ => ∃ out, o = some out ∧ goal out)
    (initial : Data E) (outOf : Data E → X) (good : Data E → Prop)
    (encode : ∀ out, goal out → ∃ data, outOf data = out ∧ good data) :
    ∃ y, T.read.nonce y < responseTries ∧ good (d y) ∧
      Pass T.start T.finish x y (fun p =>
        verifyFold T p T.start T.finish (outOf (d (p.wire T.finish))) ∧
        d (p.wire (T.start + 1)) = initial) := by
  classical
  let select := fun out => if h : goal out then (encode out h).choose else initial
  obtain ⟨y, out, ok, sent, nonce, run⟩ :=
    passFold T carries play.pos play.capped low ready (play.strict _ _)
      (play.uniform _ _ _ _) wins initial select
  have done : outOf (d y) = out ∧ good (d y) := by
    rw [sent, show select out = _ from dite_eq_left ok]
    exact (encode out ok).choose_spec
  refine ⟨y, nonce, done.2, run.map ?_⟩
  intro p _ last h
  rw [last, done.1]
  exact h
end
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.deliver
end
end ProtogaLattice.Akita.Fresh24.W24Link
