import ProtogaLattice.Proofs.Compression.Game.CodedSumCheck

/-!
# The paths of a game to its end

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

A path of a game is one message for each `recv` and one element for each `draw`, down to a
result. `Pos` names a node of the game. `Path` names an end, so a function of a path is a
function of every message and every challenge of one play and of nothing else.

* `Path`, `Path.result`: **a path and the result at its end.**
* `Path.pos`, `Path.node_pos`: a path is a position whose node is the result.
* `Path.unbind`, `Path.result_unbind`: a path of `g.bind k` is a path of `g` and a path of
  `k` at its result.
* `Ends.result`: what every end of a game has, the result of each path has.
* `sumcheckRun`, `sumcheckRun_point`: **the messages and the challenges of a path of a coded
  sum-check**, and its final point is the start point and then the challenges.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression Polynomial

variable {α β : Type}

/-- **A path of a game to its end**: an element at each draw and a message at each `recv`. -/
def Path : Game α → Type
  | pure _ => Unit
  | draw C _ next => Σ c : C, Path (next c)
  | recv M next => Σ m : M, Path (next m)

/-- **The result at the end of a path.** -/
def Path.result : (g : Game α) → Path g → α
  | pure a, _ => a
  | draw _ _ next, ⟨c, p⟩ => Path.result (next c) p
  | recv _ next, ⟨m, p⟩ => Path.result (next m) p

/-- The position at the end of a path. -/
def Path.pos : (g : Game α) → Path g → Pos g
  | pure _, _ => ()
  | draw _ _ next, ⟨c, p⟩ => some ⟨c, Path.pos (next c) p⟩
  | recv _ next, ⟨m, p⟩ => some ⟨m, Path.pos (next m) p⟩

/-- **A path is a position of the game whose node is the path's result.** -/
theorem Path.node_pos : ∀ (g : Game α) (p : Path g),
    Pos.node g (Path.pos g p) = .pure (Path.result g p)
  | pure _, _ => rfl
  | draw _ _ next, ⟨c, p⟩ => Path.node_pos (next c) p
  | recv _ next, ⟨m, p⟩ => Path.node_pos (next m) p

/-- **A path of `g.bind k` is a path of `g` and a path of `k` at its result.** -/
def Path.unbind : (g : Game α) → (k : α → Game β) → Path (g.bind k) →
    Σ p : Path g, Path (k (Path.result g p))
  | pure _, _, p => ⟨(), p⟩
  | draw _ _ next, k, ⟨c, p⟩ =>
      ⟨⟨c, (Path.unbind (next c) k p).1⟩, (Path.unbind (next c) k p).2⟩
  | recv _ next, k, ⟨m, p⟩ =>
      ⟨⟨m, (Path.unbind (next m) k p).1⟩, (Path.unbind (next m) k p).2⟩

/-- The result of a path of `g.bind k` is the result of its path of `k`. -/
theorem Path.result_unbind : ∀ (g : Game α) (k : α → Game β) (p : Path (g.bind k)),
    Path.result (g.bind k) p =
      Path.result (k (Path.result g (Path.unbind g k p).1)) (Path.unbind g k p).2
  | pure _, _, _ => rfl
  | draw _ _ next, k, ⟨c, p⟩ => Path.result_unbind (next c) k p
  | recv _ next, k, ⟨m, p⟩ => Path.result_unbind (next m) k p

/-- **What every end of a game has, the result of each of its paths has.** -/
theorem Ends.result : ∀ {g : Game α} {P : α → Prop}, g.Ends P → ∀ p : Path g,
    P (Path.result g p)
  | pure _, _, ends, _ => ends
  | draw _ _ next, _, ends, ⟨c, p⟩ => Ends.result (g := next c) (ends c) p
  | recv _ next, _, ends, ⟨m, p⟩ => Ends.result (g := next m) (ends m) p

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

/-- **The messages and the challenges of a path of a coded sum-check**, round by round. -/
noncomputable def sumcheckRun {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X]) :
    (rounds : ℕ) → (point : List K) → (claim : K) →
      Path (codedSumcheck codec round rounds point claim) →
        (Fin rounds → codec.Msg) × (Fin rounds → K)
  | 0, _, _, _ => (Fin.elim0, Fin.elim0)
  | rounds + 1, point, claim, ⟨m, c, p⟩ =>
      (Fin.cons m (sumcheckRun codec round rounds (point ++ [c])
          ((codec.decode point claim m).eval c) p).1,
        Fin.cons c (sumcheckRun codec round rounds (point ++ [c])
          ((codec.decode point claim m).eval c) p).2)

/-- **The final point of a path of a coded sum-check is the start point and then the path's
challenges.** -/
theorem sumcheckRun_point {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X]) :
    ∀ (rounds : ℕ) (point : List K) (claim : K)
      (p : Path (codedSumcheck codec round rounds point claim)),
      (Path.result _ p).1 = point ++ List.ofFn (sumcheckRun codec round rounds point claim p).2
  | 0, point, _, _ => by simp [codedSumcheck, Path.result, sumcheckRun]
  | rounds + 1, point, claim, ⟨m, c, p⟩ => by
      have step := sumcheckRun_point codec round rounds (point ++ [c])
        ((codec.decode point claim m).eval c) p
      change (Path.result (codedSumcheck codec round rounds (point ++ [c])
        ((codec.decode point claim m).eval c)) p).1 = _
      rw [step, List.append_assoc]
      simp [sumcheckRun, List.ofFn_succ]

end ProtogaLattice.Compression.Game
