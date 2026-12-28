import ProtogaLattice.Proofs.Compression.Commit.Extraction

/-!
# A protocol with a bounded number of later commitments, and what explains an accepted path

Decision record: `paper/decisions/DR-050-final-composition.md`.

`Committed.InShape` is the shape of ePrint 2026/1983, Theorem 10.45: one commitment, in the
first message. The final proof of the two-slot scheme commits its main table after the first
coins, so it is outside that shape. This file states the wider shape, with a bound on the
messages after the first that hold a table, and the event that a proposition about that shape
bounds: tables under the commitments of an accepted path that the ideal game accepts on the
same public path, off every bad set.

* `CommitProtocol.Checkpoints`, `Committed.InShapeAt`: **the shape.** At most `k` messages
  after this point hold a table, every other message is its own clear part, and the ideal
  check is a test with no move. `Committed.inShape_iff` : the published shape is the case
  `k = 0`.
* `CommitProtocol.Relaxation`, `CommitProtocol.Relaxation.exact`: the relaxed openings of the
  commitment of every message, and the relation with no slack.
* `CommitProtocol.Tables`: a table for every message at every public path.
* `CommitProtocol.ExplainsWith`, `Committed.Explained`: **the tables explain a path of the
  committed game**: each commitment on the path opens to its table in the relaxed relation,
  each clear part is the table's, each coin is outside the ideal game's bad set, and the
  ideal check accepts.
* `CommitProtocol.explainsWith_view`: the view of an explained path is the view that the
  committed verifier returns.
* `Game.DrawsLe`, `Game.StageCostLe.of_density`: a game whose draws have density at most `ε`
  and whose paths hold at most `stages` draws has the stage densities `stages` times `ε`.
-/

namespace ProtogaLattice.Compression

open Game

variable {Key V A : Type}

namespace CommitProtocol

/-- **At most `k` messages after this point hold a table.** A message is either its own clear
part, or one of the `k`; the ideal check is a test with no move. The case `k = 0` is
`ClearAfter`, the shape of ePrint 2026/1983, Definition 10.16 and Theorem 10.45. A larger `k`
is not the shape of that theorem. -/
def Checkpoints : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → ℕ → Prop
  | _, _, close _ check _, _ => ∀ ts, ∃ r, check ts = Game.pure r
  | _, _, draw _ _ next, k => ∀ c, Checkpoints (next c) k
  | _, _, send _ _ _ clear _ next, k =>
      ((∀ ts, Function.Injective (clear ts)) ∧ ∀ x, Checkpoints (next x) k) ∨
        ∃ j, k = j + 1 ∧ ∀ x, Checkpoints (next x) j

theorem clearAfter_iff : ∀ {Ts Cs : Type} (P : CommitProtocol Key V A Ts Cs),
    P.ClearAfter ↔ P.Checkpoints 0
  | _, _, close _ _ _ => Iff.rfl
  | _, _, draw _ _ next => forall_congr' fun c => clearAfter_iff (next c)
  | _, _, send _ _ _ _ _ next =>
      ⟨fun h => Or.inl ⟨h.1, fun x => (clearAfter_iff (next x)).mp (h.2 x)⟩, fun h =>
        h.elim (fun h => ⟨h.1, fun x => (clearAfter_iff (next x)).mpr (h.2 x)⟩)
          fun ⟨_, eq, _⟩ => absurd eq (Nat.succ_ne_zero _).symm⟩

theorem Checkpoints.mono : ∀ {Ts Cs : Type} {P : CommitProtocol Key V A Ts Cs} {k k' : ℕ},
    P.Checkpoints k → k ≤ k' → P.Checkpoints k'
  | _, _, close _ _ _, _, _, h, _ => h
  | _, _, draw _ _ _, _, _, h, le => fun c => (h c).mono le
  | _, _, send _ _ _ _ _ _, _, k', h, le =>
      h.elim (fun h => Or.inl ⟨h.1, fun x => (h.2 x).mono le⟩) fun ⟨j, eq, h⟩ =>
        Or.inr ⟨k' - 1, by omega, fun x => (h x).mono (by omega)⟩

/-- **The relaxed openings of every message's commitment**: at each message, a relation
between the key, the commitment and a table. The extractor of an opening argument reaches an
opening in a relation with slack (ePrint 2026/1983, Theorem 10.46), so the relation is named
by a statement and `commit key m = com` is not asked. -/
def Relaxation : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Type
  | _, _, close _ _ _ => Unit
  | _, _, draw C _ next => ∀ c : C, Relaxation (next c)
  | _, _, send M X Com _ _ next => (Key → Com → M → Prop) × ∀ x : X, Relaxation (next x)

/-- The relation with no slack: the table has the commitment. -/
def Relaxation.exact : {Ts Cs : Type} → (P : CommitProtocol Key V A Ts Cs) → P.Relaxation
  | _, _, close _ _ _ => ()
  | _, _, draw _ _ next => fun c => Relaxation.exact (next c)
  | _, _, send _ _ _ _ commit next =>
      (fun key com m => commit key m = com, fun x => Relaxation.exact (next x))

/-- **A table for every message at every public path**: at a message, a table for each clear
part and commitment that the prover may send. The clear messages are among them. -/
def Tables : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Type
  | _, _, close _ _ _ => Unit
  | _, _, draw C _ next => ∀ c : C, Tables (next c)
  | _, _, send M X Com _ _ next => (X × Com → M) × ∀ x : X, Tables (next x)

/-- **The tables `w` explain the path `p` of the committed game, with the view and the
accepted result `y`.** Along `p`, from the tables `ts` sent before: each coin is outside the
bad set of the ideal game's draw, each message's clear part is that of its table and its
commitment opens to the table in the relaxed relation, and at the end the ideal check on the
tables is the test that returns `y.2`, at the view `y.1`. A path that stops before the end is
not explained. -/
def ExplainsWith : {Ts Cs : Type} → (P : CommitProtocol Key V A Ts Cs) → P.Relaxation →
    P.Tables → (key : Key) → Ts → (cs : Cs) → Pos (P.real key cs) → V × A → Prop
  | _, _, close view check _, _, _, _, ts, _, _, y => check ts = Game.pure (some y.2) ∧ y.1 = view
  | _, _, draw C bad next, rel, w, key, ts, cs, p, y =>
      match (show Option (Σ c : C, Pos ((next c).real key cs)) from p) with
      | none => False
      | some ⟨c, p'⟩ => c ∉ bad ts ∧ ExplainsWith (next c) (rel c) (w c) key ts cs p' y
  | _, _, send _ X Com clear _ next, rel, w, key, ts, cs, p, y =>
      match (show Option (Σ m : X × Com, Pos ((next m.1).real key (cs, m.2))) from p) with
      | none => False
      | some ⟨m, p'⟩ => clear ts (w.1 m) = m.1 ∧ rel.1 key m.2 (w.1 m) ∧
          ExplainsWith (next m.1) (rel.2 m.1) (w.2 m.1) key (ts, w.1 m) (cs, m.2) p' y

end CommitProtocol

namespace Game

variable {α β : Type}

theorem follow_bind_pair (v : β) (g : Game α) :
    ∀ (steps : List (Step (g.bind fun a => .pure (v, a))))
      (p : Pos (g.bind fun a => .pure (v, a))) (y : β × α),
      follow (g.bind fun a => .pure (v, a)) steps p = some y → y.1 = v := by
  induction g with
  | pure a =>
      intro steps p y h
      simp only [Game.bind, follow, Option.some.injEq] at h
      exact (congrArg Prod.fst h).symm
  | draw C bad next ih =>
      intro steps p y h
      match p with
      | none => simp [Game.bind, follow] at h
      | some ⟨c, p⟩ =>
          simp only [Game.bind, follow] at h
          split_ifs at h
          exact ih c _ p y h
  | recv M next ih =>
      intro steps p y h
      match p with
      | none => simp [Game.bind, follow] at h
      | some ⟨m, p⟩ =>
          simp only [Game.bind, follow] at h
          exact ih m _ p y h

end Game

namespace CommitProtocol

/-- **The view of an explained path is the committed verifier's.** If the committed verifier
returns the view `v` on the path, every explanation of the path has that view. -/
theorem explainsWith_view {Ts Cs : Type} (P : CommitProtocol Key V A Ts Cs) :
    ∀ (rel : P.Relaxation) (w : P.Tables) (key : Key) (ts : Ts) (cs : Cs)
      (steps : List (Step (P.real key cs))) (p : Pos (P.real key cs)) (y : V × A) (z : V × Bool),
      follow (P.real key cs) steps p = some z → P.ExplainsWith rel w key ts cs p y →
        y.1 = z.1 := by
  induction P with
  | close view check argue =>
      intro rel w key ts cs steps p y z followed explained
      exact explained.2.trans (follow_bind_pair view (argue key cs) steps p z followed).symm
  | draw C bad next ih =>
      intro rel w key ts cs steps p y z followed explained
      match p with
      | none => exact explained.elim
      | some ⟨c, p⟩ =>
          simp only [real, follow] at followed
          split_ifs at followed
          exact ih c (rel c) (w c) key ts cs _ p y z followed explained.2
  | send M X Com clear commit next ih =>
      intro rel w key ts cs steps p y z followed explained
      match p with
      | none => exact explained.elim
      | some ⟨m, p⟩ =>
          simp only [real, follow] at followed
          exact ih m.1 (rel.2 m.1) (w.2 m.1) key (ts, w.1 m) (cs, m.2) _ p y z followed
            explained.2.2

end CommitProtocol

namespace Committed

variable (S : Committed Key V A)

/-- **At most `k` messages after the first hold a table**, and the ideal check is a test with
no move. -/
def InShapeAt (k : ℕ) : Prop :=
  ∀ x, (S.rest x).Checkpoints k

/-- The published shape is the case of no later table. -/
theorem inShape_iff : S.InShape ↔ S.InShapeAt 0 :=
  forall_congr' fun x => CommitProtocol.clearAfter_iff (S.rest x)

theorem InShapeAt.mono {S : Committed Key V A} {k k' : ℕ} (h : S.InShapeAt k) (le : k ≤ k') :
    S.InShapeAt k' :=
  fun x => (h x).mono le

/-- **The tables `w` explain the final path of the run `r`**, with the view and the accepted
result `y` (`CommitProtocol.ExplainsWith` from no table). -/
def Explained {α : Type} (rel : S.protocol.Relaxation) (key : Key) (r : S.Run key α)
    (w : S.protocol.Tables) (y : V × A) : Prop :=
  S.protocol.ExplainsWith rel w key () () r.2.1 y

/-- The view of an explanation of an accepted run is the view that the verifier accepted. -/
theorem Explained.view {S : Committed Key V A} {α : Type} {rel : S.protocol.Relaxation}
    {key : Key} {r : S.Run key α} {w : S.protocol.Tables} {y : V × A}
    (explained : S.Explained rel key r w y) {v : V}
    (accepted : follow (S.real key) r.1 r.2.1 = some (v, true)) : y.1 = v :=
  S.protocol.explainsWith_view rel w key () () r.1 r.2.1 y (v, true) accepted explained

end Committed

namespace Game

variable {γ : Type}

/-- Every path holds at most `n` draws. -/
def DrawsLe : Game γ → ℕ → Prop
  | Game.pure _, _ => True
  | Game.draw _ _ next, n => ∃ k, n = k + 1 ∧ ∀ c, DrawsLe (next c) k
  | Game.recv _ next, n => ∀ m, DrawsLe (next m) n

theorem DrawsLe.mono : ∀ {g : Game γ} {n n' : ℕ}, g.DrawsLe n → n ≤ n' → g.DrawsLe n'
  | Game.pure _, _, _, _, _ => trivial
  | Game.draw _ _ _, _, n', ⟨_, eq, h⟩, le => ⟨n' - 1, by omega, fun c => (h c).mono (by omega)⟩
  | Game.recv _ _, _, _, h, le => fun m => (h m).mono le

theorem DrawsLe.bind {β : Type} : ∀ {g : Game γ} {f : γ → Game β} {n k : ℕ},
    g.DrawsLe n → (∀ a, (f a).DrawsLe k) → (g.bind f).DrawsLe (n + k)
  | Game.pure a, _, _, _, _, hf => (hf a).mono (Nat.le_add_left _ _)
  | Game.draw _ _ _, _, _, k, ⟨j, eq, h⟩, hf =>
      ⟨j + k, by omega, fun c => (h c).bind hf⟩
  | Game.recv _ _, _, _, _, h, hf => fun m => (h m).bind hf

theorem DrawsLe.map {β : Type} (f : γ → β) : ∀ {g : Game γ} {n : ℕ},
    g.DrawsLe n → (g.map f).DrawsLe n
  | Game.pure _, _, _ => trivial
  | Game.draw _ _ _, _, ⟨j, eq, h⟩ => ⟨j, eq, fun c => (h c).map f⟩
  | Game.recv _ _, _, h => fun m => (h m).map f

theorem DensityLe.map {β : Type} (f : γ → β) : ∀ {g : Game γ} {ε : ℝ},
    g.DensityLe ε → (g.map f).DensityLe ε
  | Game.pure _, _, _ => trivial
  | Game.draw _ _ _, _, h => ⟨h.1, fun c => (h.2 c).map f⟩
  | Game.recv _ _, _, h => fun m => (h m).map f

/-- **Draws of density at most `ε`, at most `stages` on a path, have the stage densities
`stages` times `ε`.** -/
theorem StageCostLe.of_density : ∀ {g : Game γ} {ε : ℝ} {stages : ℕ},
    g.DensityLe ε → g.DrawsLe stages → g.StageCostLe (List.replicate stages ε)
  | Game.pure _, _, _, _, _ => trivial
  | Game.draw _ _ _, _, _, density, ⟨_, eq, draws⟩ => by
      subst eq
      exact ⟨density.1, fun c => StageCostLe.of_density (density.2 c) (draws c)⟩
  | Game.recv _ _, _, _, density, draws => fun m => StageCostLe.of_density (density m) (draws m)

end Game

end ProtogaLattice.Compression
