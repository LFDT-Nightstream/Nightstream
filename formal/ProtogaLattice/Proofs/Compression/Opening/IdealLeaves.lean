import ProtogaLattice.Proofs.Compression.Opening.Transcripts

/-!
# A game that returns its own path, and the compiled verifier of a family of games of one shape

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, section 11.

The compile theorem `Game.compiled_aux_checked_sim` is for one game, fixed before the
permutation is drawn. The outer game of the verifier with two transcripts is a family: its
leaf holds the opening verifier's verdict on the opening bytes, and the adversary chooses
those bytes after its queries. The games of the family differ in their results only
(`OpeningInstance.sessionShape_eq`). So one game serves the family: the common shape with
the path as its result.

* `Game.Leaf`, `Game.leaves`, `Game.Leaf.value`, `Game.leaves_map_value`: **the game that
  returns its path**, and that a game is its shape's paths with the results read back.
* `Game.Codec.map`, `Game.Codec.leaves`: the codecs.
* `Game.compiledRun_map`, `Game.compiledRun_unerase`, `Game.compiledRun_unerase_cast`: **the
  compiled verifier of a game is the compiled verifier of its shape's paths, with the result
  read off the path.**
* `Game.runsLe_map`, `Game.runsLe_leaves`, `Game.positive_map`, `Game.positive_leaves`,
  `Game.callsFrom_map`, `Game.callsFrom_leaves`: the runs of draws, the positive draws and
  the permutation calls are those of the shape.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK

variable {α β γ : Type}

/-- **A path of a game from the root to a leaf**: the message or the challenge at each
node. -/
def Leaf : Game α → Type
  | pure _ => Unit
  | draw C _ next => (c : C) × Leaf (next c)
  | recv M next => (m : M) × Leaf (next m)

/-- **The game that returns its path.** It has the moves and the bad sets of `g`. -/
def leaves : (g : Game α) → Game (Leaf g)
  | pure _ => pure ()
  | draw C bad next => draw C bad fun c => (leaves (next c)).map fun l => ⟨c, l⟩
  | recv M next => recv M fun m => (leaves (next m)).map fun l => ⟨m, l⟩

/-- **The result of a game at a path of its shape.** -/
def Leaf.value : (g : Game α) → Leaf g.erase → α
  | pure a, _ => a
  | draw _ _ next, l => Leaf.value (next l.1) l.2
  | recv _ next, l => Leaf.value (next l.1) l.2

theorem map_map (h : α → β) (k : β → γ) : ∀ g : Game α, (g.map h).map k = g.map (k ∘ h)
  | pure _ => rfl
  | draw C bad next => congrArg (draw C bad) (funext fun c => map_map h k (next c))
  | recv M next => congrArg (recv M) (funext fun m => map_map h k (next m))

/-- **A game is the paths of its shape with the results read back.** -/
theorem leaves_map_value : ∀ g : Game α, g.erase.leaves.map (Leaf.value g) = g
  | pure _ => rfl
  | draw C bad next => congrArg (draw C bad) (funext fun c =>
      (map_map _ _ _).trans (leaves_map_value (next c)))
  | recv M next => congrArg (recv M) (funext fun m =>
      (map_map _ _ _).trans (leaves_map_value (next m)))

variable {F : Type}

/-- **A codec of a game is a codec of the game with its results relabelled.** -/
def Codec.map (h : α → β) : (g : Game α) → Codec F g → Codec F (g.map h)
  | pure _, _ => ()
  | recv _M next, ⟨len, enc, cods⟩ => ⟨len, enc, fun m => Codec.map h (next m) (cods m)⟩
  | draw _C _bad next, ⟨len, dec, cods⟩ => ⟨len, dec, fun c => Codec.map h (next c) (cods c)⟩

/-- **A codec of a game is a codec of the game that returns its path.** -/
def Codec.leaves : (g : Game α) → Codec F g → Codec F g.leaves
  | pure _, _ => ()
  | recv _M next, ⟨len, enc, cods⟩ =>
      ⟨len, enc, fun m => Codec.map _ (Game.leaves (next m)) (Codec.leaves (next m) (cods m))⟩
  | draw _C _bad next, ⟨len, dec, cods⟩ =>
      ⟨len, dec, fun c => Codec.map _ (Game.leaves (next c)) (Codec.leaves (next c) (cods c))⟩

theorem runsLe_map (h : α → β) {D : ℕ} : ∀ (g : Game α) (k : ℕ),
    RunsLe D (g.map h) k ↔ RunsLe D g k
  | pure _, _ => Iff.rfl
  | recv _M next, _ => forall_congr' fun m => runsLe_map h (next m) 0
  | draw _C _bad next, k => and_congr Iff.rfl (forall_congr' fun c => runsLe_map h (next c) (k + 1))

theorem runsLe_leaves {D : ℕ} : ∀ (g : Game α) (k : ℕ), RunsLe D g.leaves k ↔ RunsLe D g k
  | pure _, _ => Iff.rfl
  | recv _M next, _ => forall_congr' fun m => (runsLe_map _ _ 0).trans (runsLe_leaves (next m) 0)
  | draw _C _bad next, k => and_congr Iff.rfl (forall_congr' fun c =>
      (runsLe_map _ _ (k + 1)).trans (runsLe_leaves (next c) (k + 1)))

theorem positive_map (h : α → β) : ∀ (g : Game α) (cod : Codec F g),
    Codec.Positive (g.map h) (Codec.map h g cod) ↔ Codec.Positive g cod
  | pure _, _ => Iff.rfl
  | recv _M next, ⟨_, _, cods⟩ => forall_congr' fun m => positive_map h (next m) (cods m)
  | draw _C _bad next, ⟨_, _, cods⟩ =>
      and_congr Iff.rfl (forall_congr' fun c => positive_map h (next c) (cods c))

theorem positive_leaves : ∀ (g : Game α) (cod : Codec F g),
    Codec.Positive g.leaves (Codec.leaves g cod) ↔ Codec.Positive g cod
  | pure _, _ => Iff.rfl
  | recv _M next, ⟨_, _, cods⟩ => forall_congr' fun m =>
      (positive_map _ _ _).trans (positive_leaves (next m) (cods m))
  | draw _C _bad next, ⟨_, _, cods⟩ => and_congr Iff.rfl (forall_congr' fun c =>
      (positive_map _ _ _).trans (positive_leaves (next c) (cods c)))

theorem callsFrom_map (h : α → β) (r : ℕ) :
    ∀ (g : Game α) (cod : Codec F g) (p : Fin (r + 1) × Fin (r + 1)),
      (Codec.map h g cod).callsFrom r (g.map h) p = cod.callsFrom r g p
  | pure _, _, _ => rfl
  | recv _M next, ⟨len, _, cods⟩, p =>
      congrArg ((Duplex.absorbCalls p.1 len).2 + ·)
        (iSup_congr fun m => callsFrom_map h r (next m) (cods m) _)
  | draw _C _bad next, ⟨len, _, cods⟩, p =>
      congrArg ((Duplex.squeezeCalls p len).2 + ·)
        (iSup_congr fun c => callsFrom_map h r (next c) (cods c) _)

theorem callsFrom_leaves (r : ℕ) :
    ∀ (g : Game α) (cod : Codec F g) (p : Fin (r + 1) × Fin (r + 1)),
      (Codec.leaves g cod).callsFrom r g.leaves p = cod.callsFrom r g p
  | pure _, _, _ => rfl
  | recv _M next, ⟨len, _, cods⟩, p =>
      congrArg ((Duplex.absorbCalls p.1 len).2 + ·)
        (iSup_congr fun m => (callsFrom_map _ r _ _ _).trans (callsFrom_leaves r (next m) (cods m) _))
  | draw _C _bad next, ⟨len, _, cods⟩, p =>
      congrArg ((Duplex.squeezeCalls p len).2 + ·)
        (iSup_congr fun c => (callsFrom_map _ r _ _ _).trans (callsFrom_leaves r (next c) (cods c) _))

/-- **The permutation calls of the game that returns its path are those of the game.** -/
theorem calls_leaves (g : Game α) (cod : Codec F g) (r : ℕ) :
    calls g.leaves (Codec.leaves g cod) r = calls g cod r :=
  callsFrom_leaves r g cod _

section Compiled

variable [Add F] [Zero F] {r c : ℕ}

private theorem bind_bind {T U ρ₁ ρ₂ ρ₃ : Type} (A : OracleComp T U ρ₁)
    (f : ρ₁ → OracleComp T U ρ₂) (k : ρ₂ → OracleComp T U ρ₃) :
    (A.bind f).bind k = A.bind fun a => (f a).bind k := by
  induction A with
  | pure a => rfl
  | query t next ih => exact congrArg (OracleComp.query t) (funext fun u => ih u)

private theorem bind_pure_map {T U ρ₁ ρ₂ ρ₃ : Type} (A : OracleComp T U (Option ρ₁))
    (h : ρ₁ → ρ₂) (k : ρ₂ → ρ₃) :
    (A.bind fun res => OracleComp.pure (res.map h)).bind (fun res => OracleComp.pure (res.map k)) =
      A.bind fun res => OracleComp.pure (res.map (k ∘ h)) := by
  rw [bind_bind]
  exact congrArg A.bind (funext fun res => by cases res <;> rfl)

/-- **The compiled verifier of a game with its results relabelled** runs the compiled
verifier of the game and relabels its result. -/
theorem compiledRun_map (h : α → β) :
    ∀ (g : Game α) (cod : Codec F g) (st : DState F r c) (proof : List F),
      compiledRun (g.map h) (Codec.map h g cod) st proof =
        (compiledRun g cod st proof).bind fun res => .pure (res.map h)
  | pure a, _, _, proof => by
      simp only [Game.map, compiledRun, OracleComp.bind]
      split <;> rfl
  | recv _M next, ⟨len, enc, cods⟩, st, proof => by
      simp only [Game.map, Codec.map, compiledRun]
      split
      · rw [bind_bind]
        exact congrArg _ (funext fun st' => compiledRun_map h _ _ st' _)
      · rfl
  | draw _C _bad next, ⟨len, dec, cods⟩, st, proof => by
      simp only [Game.map, Codec.map, compiledRun]
      rw [bind_bind]
      exact congrArg _ (funext fun p => compiledRun_map h _ _ p.2 _)

/-- **The compiled verifier of a game is the compiled verifier of its shape's paths, with
the result read off the path.** The codec of the game is the shape's
(`Game.Codec.unerase`). -/
theorem compiledRun_unerase :
    ∀ (g : Game α) (cod : Codec F g.erase) (st : DState F r c) (proof : List F),
      compiledRun g (Codec.unerase g cod) st proof =
        (compiledRun g.erase.leaves (Codec.leaves g.erase cod) st proof).bind
          fun res => .pure (res.map (Leaf.value g))
  | pure a, _, _, proof => by
      simp only [Game.erase, Game.bind, Game.leaves, compiledRun, OracleComp.bind]
      split <;> rfl
  | recv _M next, ⟨len, enc, cods⟩, st, proof => by
      simp only [Game.erase, Game.bind, Game.leaves, Codec.leaves, Codec.unerase, compiledRun]
      split
      · rw [bind_bind]
        refine congrArg _ (funext fun st' => ?_)
        refine (compiledRun_unerase (next _) (cods _) st' _).trans ?_
        exact ((congrArg (fun X => OracleComp.bind X fun res =>
            OracleComp.pure (res.map (Leaf.value (recv _M next))))
          (compiledRun_map (fun l => (⟨_, l⟩ : Leaf (recv _M next).erase)) _ _ st' _)).trans
          (bind_pure_map _ _ _)).symm
      · rfl
  | draw _C _bad next, ⟨len, dec, cods⟩, st, proof => by
      simp only [Game.erase, Game.bind, Game.leaves, Codec.leaves, Codec.unerase, compiledRun]
      rw [bind_bind]
      refine congrArg _ (funext fun p => ?_)
      refine (compiledRun_unerase (next _) (cods _) p.2 _).trans ?_
      exact ((congrArg (fun X => OracleComp.bind X fun res =>
          OracleComp.pure (res.map (Leaf.value (draw _C _bad next))))
        (compiledRun_map (fun l => (⟨_, l⟩ : Leaf (draw _C _bad next).erase)) _ _ p.2 _)).trans
        (bind_pure_map _ _ _)).symm

/-- **The same for a shape named apart from the game.** -/
theorem compiledRun_unerase_cast (g : Game α) (G : Game Unit) (same : G = g.erase)
    (cod : Codec F G) (st : DState F r c) (proof : List F) :
    compiledRun g (Codec.unerase g (same ▸ cod)) st proof =
      (compiledRun G.leaves (Codec.leaves G cod) st proof).bind
        fun res => .pure (res.map fun l => Leaf.value g (same ▸ l)) := by
  subst same
  exact compiledRun_unerase g cod st proof

end Compiled

end ProtogaLattice.Compression.Game
