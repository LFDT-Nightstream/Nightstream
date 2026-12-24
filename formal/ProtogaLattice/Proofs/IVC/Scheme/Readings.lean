import ProtogaLattice.Spec.IVC.Scheme.Readings

/-!
# The walk through sound readings is a valid extraction

* `Scheme.walk_valid`: if the readings of steps `1, …, n` satisfy the augmented transition and
  each carries the hash of the next one's input state, the walk from a step whose reading
  carries the hash of `(vk, i, z_0, z_i, U_i)` ends in the witnesses of a valid run or in two
  different inputs with one hash.
  It reads no fold proof, no running witness and no decider.
* `Extraction.ValidWith.valid`: a result valid with collisions that are different inputs with
  one hash is valid.
* `Scheme.walk_validWith`: the same walk with a predicate `G` that the claimed running instance
  and every reading's input running instance satisfy, and collisions `Col` that hold of every
  mismatch at a running instance with `G`: the walk ends in the witnesses of a valid run or in
  two inputs that `Col` relates.
-/

namespace ProtogaLattice.Protocols.IVC

variable {T : Types} (S : Scheme T) (R : Relations T) {P : Type}

/-- **The walk is valid.** Let the readings of steps `1, …, n` satisfy the augmented transition,
and let the output that reading `j` carries be the hash of the input state of reading `j + 1`.
From step `i ≤ n`, with reading `i` carrying `hash(vk, i, z_0, z_i, U)`, the witnesses `ws` a
valid run from `z_i` to the claim's `z_n`, and `z_i = z_0` at `i = 0`, the walk's result is valid
for the claim. -/
theorem Scheme.walk_valid {wit : ℕ → Input T × Output T} {n : ℕ} (c : Claim T P)
    (sound : ∀ j, 1 ≤ j → j ≤ n → S.Transition (wit j).1 (wit j).2)
    (linked : ∀ j, 1 ≤ j → j < n → (wit j).2.x = S.hash (wit (j + 1)).1.prior) :
    ∀ (i : ℕ) (zi : T.State) (U : T.Running) (ws : List T.Witness), i ≤ n →
      (0 < i → (wit i).2.x = S.hash ⟨S.key, i, c.z0, zi, U⟩) → (i = 0 → zi = c.z0) →
      ws.length + i = c.steps → S.ValidRun zi ws → ws.foldl S.step zi = c.zn →
      (S.walk wit i c.z0 zi U ws).Valid S R c
  | 0, zi, U, ws, _, _, base, count, run, ends => by
    rw [base rfl] at run ends
    exact ⟨by simpa using count, run, ends⟩
  | i + 1, zi, U, ws, le, carried, _, count, run, ends => by
    obtain ⟨valid, next, hashed, cases⟩ := sound (i + 1) (by omega) le
    have out := carried (Nat.succ_pos i)
    unfold Scheme.walk
    split_ifs with same
    · have key : (wit (i + 1)).1.key = S.key := congrArg HashInput.key same
      have index : (wit (i + 1)).1.iteration + 1 = i + 1 := congrArg HashInput.iteration same
      have start : (wit (i + 1)).1.z0 = c.z0 := congrArg HashInput.z0 same
      have current : (wit (i + 1)).2.zNext = zi := congrArg HashInput.current same
      refine Scheme.walk_valid c sound linked i _ _ _ (by omega) (fun positive => ?_)
        (fun zero => ?_) (by simp only [List.length_cons]; omega) ⟨valid, ?_⟩ ?_
      · rw [linked i positive (by omega), Input.prior, key, start,
          show (wit (i + 1)).1.iteration = i by omega]
      · rcases cases with ⟨-, first, -⟩ | ⟨later, -, -⟩
        · rw [first, start]
        · omega
      · rw [← next, current]
        exact run
      · rw [List.foldl_cons, ← next, current]
        exact ends
    · exact ⟨same ∘ Eq.symm, out.symm.trans hashed⟩

/-- A result that is valid with collisions `Col`, each two different inputs with one hash, is
valid for every `Relations`. -/
theorem Extraction.ValidWith.valid {Col : HashInput T → HashInput T → Prop}
    (hCol : ∀ a b, Col a b → a ≠ b ∧ S.hash a = S.hash b) {c : Claim T P} {e : Extraction T}
    (h : e.ValidWith S Col c) : e.Valid S R c := by
  cases e with
  | history ws => exact h
  | collision a b => exact hCol a b h
  | broken b => exact h.elim

/-- **The walk is valid with the collisions of its mismatches.** Take the hypotheses of
`Scheme.walk_valid`, a predicate `G` on running instances that every reading's input running
instance satisfies, and a relation `Col` that holds between `(vk, j, z_0, z, U)` and the
preimage of reading `j`'s output whenever `U` satisfies `G`, the two differ and have one hash.
From a step whose running instance satisfies `G`, the walk's result is the witnesses of a valid
run or two inputs that `Col` relates. -/
theorem Scheme.walk_validWith {wit : ℕ → Input T × Output T} {n : ℕ} (c : Claim T P)
    (Col : HashInput T → HashInput T → Prop) (G : T.Running → Prop)
    (sound : ∀ j, 1 ≤ j → j ≤ n → S.Transition (wit j).1 (wit j).2)
    (linked : ∀ j, 1 ≤ j → j < n → (wit j).2.x = S.hash (wit (j + 1)).1.prior)
    (good : ∀ j, 1 ≤ j → j ≤ n → G (wit j).1.running)
    (col : ∀ j zi U, 1 ≤ j → j ≤ n → G U →
      (⟨S.key, j, c.z0, zi, U⟩ : HashInput T) ≠ (wit j).1.next (wit j).2 →
      S.hash ⟨S.key, j, c.z0, zi, U⟩ = S.hash ((wit j).1.next (wit j).2) →
      Col ⟨S.key, j, c.z0, zi, U⟩ ((wit j).1.next (wit j).2)) :
    ∀ (i : ℕ) (zi : T.State) (U : T.Running) (ws : List T.Witness), i ≤ n → G U →
      (0 < i → (wit i).2.x = S.hash ⟨S.key, i, c.z0, zi, U⟩) → (i = 0 → zi = c.z0) →
      ws.length + i = c.steps → S.ValidRun zi ws → ws.foldl S.step zi = c.zn →
      (S.walk wit i c.z0 zi U ws).ValidWith S Col c
  | 0, zi, U, ws, _, _, _, base, count, run, ends => by
    rw [base rfl] at run ends
    exact ⟨by simpa using count, run, ends⟩
  | i + 1, zi, U, ws, le, hG, carried, _, count, run, ends => by
    obtain ⟨valid, next, hashed, cases⟩ := sound (i + 1) (by omega) le
    have out := carried (Nat.succ_pos i)
    unfold Scheme.walk
    split_ifs with same
    · have key : (wit (i + 1)).1.key = S.key := congrArg HashInput.key same
      have index : (wit (i + 1)).1.iteration + 1 = i + 1 := congrArg HashInput.iteration same
      have start : (wit (i + 1)).1.z0 = c.z0 := congrArg HashInput.z0 same
      have current : (wit (i + 1)).2.zNext = zi := congrArg HashInput.current same
      refine Scheme.walk_validWith c Col G sound linked good col i _ _ _ (by omega)
        (good (i + 1) (by omega) le) (fun positive => ?_) (fun zero => ?_)
        (by simp only [List.length_cons]; omega) ⟨valid, ?_⟩ ?_
      · rw [linked i positive (by omega), Input.prior, key, start,
          show (wit (i + 1)).1.iteration = i by omega]
      · rcases cases with ⟨-, first, -⟩ | ⟨later, -, -⟩
        · rw [first, start]
        · omega
      · rw [← next, current]
        exact run
      · rw [List.foldl_cons, ← next, current]
        exact ends
    · exact col (i + 1) zi U (by omega) le hG (fun h => same h.symm) (out.symm.trans hashed)

end ProtogaLattice.Protocols.IVC
