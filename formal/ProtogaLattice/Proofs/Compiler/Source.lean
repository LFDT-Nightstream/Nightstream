import ProtogaLattice.Spec.IVC.Compiler.Model

/-!
# Inverting the source program encoding of HyperNova Definition 12
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel

instance (p : Program) : Decidable p.WellFormed := by
  unfold Program.WellFormed
  letI (i : Fin p.gates.length) : Decidable (match p.gates[i] with
      | .constant _ => True
      | .add a b | .mul a b => a < 4 + p.advice + i.val ∧ b < 4 + p.advice + i.val) := by
    cases p.gates[i] <;> dsimp <;> infer_instance
  infer_instance

def Gate.read : List ℕ → Option (Gate × List ℕ)
  | 0 :: a :: rest => if h : a < Params.v1Modulus then some (.constant ⟨a, h⟩, rest) else none
  | 1 :: a :: b :: rest => some (.add a b, rest)
  | 2 :: a :: b :: rest => some (.mul a b, rest)
  | _ => none

theorem Gate.read_words (g : Gate) (rest : List ℕ) : Gate.read (g.words ++ rest) = some (g, rest) := by
  cases g <;> simp [Gate.read, Gate.words]

def Program.readGates : ℕ → List ℕ → Option (List Gate × List ℕ)
  | 0, words => some ([], words)
  | n + 1, words => do
    let (g, more) ← Gate.read words
    let (gs, rest) ← Program.readGates n more
    return (g :: gs, rest)

theorem Program.readGates_words (gs : List Gate) (rest : List ℕ) :
    Program.readGates gs.length (gs.flatMap Gate.words ++ rest) = some (gs, rest) := by
  induction gs with
  | nil => rfl
  | cons g gs ih => simp [Program.readGates, List.append_assoc, Gate.read_words, ih]

def Program.readSource : List ℕ → Option Source
  | advice :: count :: words => do
    let (gates, [i, j, k, l]) ← Program.readGates count words | none
    let p : Program := ⟨advice, gates, ![i, j, k, l]⟩
    if h : p.WellFormed then some ⟨p, h⟩ else none
  | _ => none

theorem Program.readSource_words (p : Source) : Program.readSource p.val.words = some p := by
  obtain ⟨⟨advice, gs, outputs⟩, hwf⟩ := p
  have hvec : ![outputs 0, outputs 1, outputs 2, outputs 3] = outputs := by
    funext i
    fin_cases i <;> rfl
  simp [Program.words, Program.readSource, Program.readGates_words, List.ofFn_succ, hvec, hwf]

theorem Gate.words_of_read {ws rest : List ℕ} {g : Gate}
    (h : Gate.read ws = some (g, rest)) : g.words ++ rest = ws := by
  unfold Gate.read at h
  split at h <;> (try split at h) <;> cases h <;> rfl

theorem Program.words_of_readGates {n : ℕ} {ws rest : List ℕ} {gs : List Gate}
    (h : Program.readGates n ws = some (gs, rest)) :
    gs.length = n ∧ gs.flatMap Gate.words ++ rest = ws := by
  induction n generalizing ws rest gs with
  | zero =>
    simp only [Program.readGates, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨rfl, rfl⟩
  | succ n ih =>
    simp only [Program.readGates, Option.bind_eq_bind, Option.bind_eq_some_iff,
      Option.pure_def] at h
    obtain ⟨⟨g, more⟩, hg, ⟨gs', tail⟩, hgs, heq⟩ := h
    rcases Option.some.inj heq with ⟨⟩
    obtain ⟨hlen, hws⟩ := ih hgs
    simp [hlen, List.append_assoc, hws, Gate.words_of_read hg]

theorem Program.readSource_canonical (ws : List ℕ) (p : Source) :
    Program.readSource ws = some p ↔ ws = p.val.words := by
  refine ⟨?_, fun h => h ▸ Program.readSource_words p⟩
  intro h
  unfold Program.readSource at h
  split at h
  · rename_i advice count words
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨⟨gs, tail⟩, hread, h⟩ := h
    split at h
    · rename_i gates i j k l parts
      cases parts
      split at h
      · rcases Option.some.inj h with ⟨⟩
        obtain ⟨rfl, hws⟩ := Program.words_of_readGates hread
        unfold Program.words
        rw [← hws]
        rfl
      · contradiction
    · contradiction
  · contradiction

end ProtogaLattice.Exec.IVC.CompilerModel
