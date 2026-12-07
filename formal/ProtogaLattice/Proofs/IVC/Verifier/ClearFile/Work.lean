import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.History
import ProtogaLattice.Proofs.Cost.SeededWork

/-! # Work required for false acceptance of a clear v1 file -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Kind14Arguments Kind14History Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

def hasRun (s : Submission) (z : Seed) : Prop :=
  let X := (s.key z).lane
  ∃ (ws : List X.types.Witness) (start : X.types.State), List.ofFn start = s.start ∧ ws.length = s.steps.toNat ∧ X.scheme.ValidRun start ws ∧
    List.ofFn (ws.foldl X.scheme.step start) = s.finish

def falseFile (seed : List UInt8) (bs : List Bool) : Prop :=
  ∃ (z : Seed) (s : Submission), List.ofFn z = seed ∧ decode bs = some s ∧
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ ¬hasRun s z

theorem file_present (s : Submission) (z : Seed)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) (absent : ¬hasRun s z) :
    s.file.isSome := by
  obtain ⟨z0,zn,p,h0,hn,wire,valid⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  cases file : s.file with
  | some bs => rfl
  | none =>
    rw [file] at wire
    cases p with
    | some proof => exact False.elim wire
    | none =>
      change _ ∧ _ at valid
      exact (absent ⟨[],z0,h0,valid.1.symm,trivial,(congrArg List.ofFn valid.2.symm).trans hn⟩).elim

theorem false_acceptance_le {a e : ℕ → ℕ} (A : Run a) (E : Run e) :
    evidenceChance 32 A falseFile ≤ advantage 32 missingHistoryFile A E := by
  rw [← FoldSelection.ignores_extractor A E]
  apply advantage_mono
  rintro seed bs out ⟨z,s,hz,read,accepted,absent⟩
  refine ⟨z,s,hz,read,accepted,?_⟩
  rintro ⟨ws,start,_,beginning,length,valid,finish⟩
  exact absent ⟨ws,start,beginning,length,valid,finish⟩

/-- Least work at which an admitted machine produces a false kind-14 file that the verifier
accepts with the requested probability, or infinity when the target is unreachable.
The pricing relation specifies which machine profiles fit each amount of work. -/
noncomputable def workFactor (fits : ℕ → MachineProfile → Prop) (target : ℚ) : ℕ∞ :=
  SeededWork.minimum falseFile fits target

theorem lower_bound (fits : ℕ → MachineProfile → Prop) (target : ℚ) (upper : ℕ → ℚ)
    (sound : ∀ w profile, fits w profile → ∀ (a : ℕ → ℕ) (A : Run a), profile.Admits a A →
      ∃ (e : ℕ → ℕ) (E : Run e), advantage 32 missingHistoryFile A E ≤ upper w) :
    (⨅ w : {w : ℕ // target ≤ upper w}, (w.val : ℕ∞)) ≤ workFactor fits target := by
  apply le_iInf
  rintro ⟨w,profile,a,A,allowed,admitted,success⟩
  obtain ⟨e,E,bound⟩ := sound w profile allowed a A admitted
  exact iInf_le (fun w : {w : ℕ // target ≤ upper w} => (w.val : ℕ∞))
    ⟨w,success.trans ((false_acceptance_le A E).trans bound)⟩

theorem bits_of_envelope (fits : ℕ → MachineProfile → Prop) (target : ℚ) (upper : ℕ → ℚ) (bits : ℕ)
    (sound : ∀ w profile, fits w profile → ∀ (a : ℕ → ℕ) (A : Run a), profile.Admits a A →
      ∃ (e : ℕ → ℕ) (E : Run e), advantage 32 missingHistoryFile A E ≤ upper w)
    (below : ∀ w < 2^bits, upper w < target) : (↑(2^bits : ℕ) : ℕ∞) ≤ workFactor fits target := by
  apply le_trans _ (lower_bound fits target upper sound)
  apply le_iInf
  intro w
  exact_mod_cast Nat.le_of_not_gt (fun h => (below w.val h).not_ge w.property)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
