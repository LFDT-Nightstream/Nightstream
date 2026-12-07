import ProtogaLattice.Implementation.Compression.Files.ScheduledFile

/-!
# Fixed-statement transfer from the real acceptance and ideal recovery probabilities

DR-028 §7. The caller fixes the registered run, its step count and endpoints before the
compressed prover runs. The ideal strategy must reproduce the same public statement.
-/

namespace ProtogaLattice.Exec.IVC.Lane.ScheduledFile

open Compression.Game Protocols.IVC Circuit CompressedArgument CompressedPrefix AdaptiveFoldGame
attribute [local instance] fact_nonSquare_v1

variable {e k : ℕ} (h8 : 4+4<2^e) (seed : Fin 32 → UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → Statement) (valid : Bytes → Bool)

local notation "setup" => (List.ofFn seed)
local notation "X" => v1Runs h8 setup B spans
local notation "Proof" => Argument (Statement.steps ∘ st) valid

noncomputable def checkedBits (verify : (ℕ × ℕ) → Runs X → Proof → Bool) (input : List Bool) :=
  (readOctets input).bind (checked h8 setup B spans st valid verify)

def hasHistory (c : Fin k) : Prop := ∃ ws : List (X c).types.Witness,
  ws.length=(st c).steps ∧ (X c).scheme.ValidRun (st c).z0 ws ∧ ws.foldl (X c).scheme.step (st c).z0=(st c).zn

def recovered (c : Fin k) (res : Result X) : Prop :=
  ∃ o, res=some (some o) ∧ (o.1 c).steps=(st c).steps ∧ (o.1 c).z0=(st c).z0 ∧ (o.1 c).zn=(st c).zn

theorem real_event (verify : (ℕ × ℕ) → Runs X → Proof → Bool) (c : Fin k) (input : List Bool) :
    verifiedFalseHistory h8 setup B spans (checkedBits h8 seed B spans st valid verify) c input ↔
      (checkedBits h8 seed B spans st valid verify input).isSome ∧ ¬hasHistory h8 seed B spans st c := by
  have same (runs : Runs X) (ok : checkedBits h8 seed B spans st valid verify input=some runs) :
      (runs c).steps=(st c).steps ∧ (runs c).z0=(st c).z0 ∧ (runs c).zn=(st c).zn := by
    obtain ⟨bs,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨n,z0,zn,_⟩ := (accepted_file h8 setup B spans st valid verify bs runs ok).1 c
    exact ⟨n,z0,zn⟩
  constructor
  · rintro ⟨runs,ok,absent⟩
    obtain ⟨n,z0,zn⟩ := same runs ok
    exact ⟨ok ▸ rfl, by simpa only [hasHistory,n,z0,zn] using absent⟩
  · rintro ⟨accepted,absent⟩
    obtain ⟨runs,ok⟩ := Option.isSome_iff_exists.mp accepted
    obtain ⟨n,z0,zn⟩ := same runs ok
    exact ⟨runs,ok,by simpa only [hasHistory,n,z0,zn] using absent⟩

theorem prob_nonnegative {α : Type} (s : Strategy α) (g : Compression.Game α) (event : α → Prop) : 0 ≤ prob s g event := by
  induction g with
  | pure x => simp only [prob]; split <;> norm_num
  | draw C _ _ ih => exact Finset.expect_nonneg (fun x _ => ih x)
  | recv M next ih => exact ih _

/-- For a fixed caller statement, an ideal strategy with a matching opening at least as
often as real acceptance, up to ε, suffices for transfer. Only false statements need this estimate. -/
theorem transfer (verify : (ℕ × ℕ) → Runs X → Proof → Bool) (c : Fin k) (S : CompressSetup X)
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ) (nonneg : 0≤ε)
    (estimate : ∀ (b : ℕ → ℕ) (A : Run b), budget.Admits b A →
      ∃ s : Strategy (Result X), ¬hasHistory h8 seed B spans st c →
        chance (fun r => (checkedBits h8 seed B spans st valid verify (A (seedBits setup) r)).isSome) ≤
          prob s (restore S.game queries []) (recovered h8 seed B spans st c) + ε) :
    ∀ (b : ℕ → ℕ) (A : Run b), budget.Admits b A → ∃ s : Strategy (Result X),
      chance (fun r => verifiedFalseHistory h8 setup B spans (checkedBits h8 seed B spans st valid verify) c
        (A (seedBits setup) r)) ≤ prob s (restore S.game queries []) (FalseHistory c) + ε := by
  classical
  intro b A adm
  obtain ⟨s,bound⟩ := estimate b A adm
  refine ⟨s,?_⟩
  by_cases present : hasHistory h8 seed B spans st c
  · simp only [chance,real_event,present,not_true_eq_false,and_false,ite_false,Finset.expect_const_zero]
    exact add_nonneg (prob_nonnegative ..) nonneg
  · have limit := bound present
    have same : (fun r => verifiedFalseHistory h8 setup B spans (checkedBits h8 seed B spans st valid verify) c
        (A (seedBits setup) r)) = fun r => (checkedBits h8 seed B spans st valid verify (A (seedBits setup) r)).isSome = true :=
      funext fun r => propext ((real_event h8 seed B spans st valid verify c _).trans (and_iff_left present))
    rw [same]
    apply limit.trans (add_le_add_left (prob_mono s _ ?_) _)
    rintro _ ⟨o,eq,n,z0,zn⟩
    exact ⟨o,eq,by simpa only [hasHistory,n,z0,zn] using present⟩

end ProtogaLattice.Exec.IVC.Lane.ScheduledFile
