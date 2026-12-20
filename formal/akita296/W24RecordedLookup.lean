import NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate

open Digest.Run

variable {Fs Y Msg Dig Addr Reply Output : Type} [DecidableEq Fs] [DecidableEq Msg]
variable (resolve : List (Msg × Dig) → Fs → Option Addr) (φ : Fs → Reply × Y → Y)
  (table : Addr → Reply) (aux : Fs → Y) (hash : Msg → Dig)

theorem simulate_first (run : Digest.Run Fs Y Msg Dig Output) (fs : Fs → Y) (point : Fs)
    (cache : Cache Fs Addr) (record : List (Msg × Dig))
    (visible : fs = reads φ (simulate resolve φ table aux hash run cache record).2.1 table aux)
    (empty : cache point = none) (queried : Sum.inl point ∈ run.trace fs hash) :
    ∃ early, fs point = answer φ table aux point (resolve early point) ∧ record ⊆ early ∧
      (∀ e ∈ early, e ∈ record ∨ e.2 = hash e.1 ∧ Sum.inr e.1 ∈ run.trace fs hash) ∧
      ∀ m, Sum.inl point ∉ run.upTo fs hash m → (m, hash m) ∈ early := by
  induction run generalizing cache record with
  | done output => simp [trace] at queried
  | challenge asked next ih =>
      rw [simulate_challenge] at visible
      let slot := (cache asked).getD (resolve record asked)
      have seen := simulate_cache resolve φ table aux hash (next (answer φ table aux asked slot))
        (Function.update cache asked (some slot)) record asked slot (Function.update_self ..)
      have value : fs asked = answer φ table aux asked slot := by
        rw [visible]
        unfold reads
        rw [seen, Option.getD_some]
      by_cases same : point = asked
      · subst asked
        refine ⟨record, ?_, fun _ h => h, fun _ h => Or.inl h, ?_⟩
        · simpa only [slot, empty, Option.getD_none] using value
        · intro m before
          exact False.elim (before (by simp [upTo]))
      · rw [← value] at visible
        simp only [trace, List.mem_cons, Sum.inl.injEq, same, false_or] at queried
        obtain ⟨early, result, subset, sound, complete⟩ :=
          ih (fs asked) _ record visible (by rw [Function.update_of_ne same, empty]) queried
        refine ⟨early, result, subset, ?_, ?_⟩
        · intro e he
          simpa only [trace, List.mem_cons, reduceCtorEq, false_or] using sound e he
        · intro m before
          exact complete m (fun h => before (List.mem_cons_of_mem _ h))
  | digest msg next ih =>
      rw [simulate_digest] at visible
      simp only [trace, List.mem_cons, reduceCtorEq, false_or] at queried
      obtain ⟨early, result, subset, sound, complete⟩ :=
        ih (hash msg) cache _ visible empty queried
      refine ⟨early, result, fun _ h => subset (List.mem_cons_of_mem _ h), ?_, ?_⟩
      · intro e he
        rcases sound e he with old | ⟨correct, present⟩
        · rcases List.mem_cons.mp old with rfl | h
          · exact Or.inr ⟨rfl, List.mem_cons_self⟩
          · exact Or.inl h
        · exact Or.inr ⟨correct, List.mem_cons_of_mem _ present⟩
      · intro m before
        by_cases same : msg = m
        · subst m
          exact subset List.mem_cons_self
        · simp only [upTo, same, ite_false] at before
          exact complete m (fun h => before (List.mem_cons_of_mem _ h))

theorem oracle_first (run : Digest.Run Fs Y Msg Dig Output) (point : Fs) :
    let fs := oracle resolve φ table aux hash run []
    Sum.inl point ∈ run.trace fs hash →
    ∃ early, fs point = answer φ table aux point (resolve early point) ∧
      (∀ e ∈ early, e.2 = hash e.1 ∧ Sum.inr e.1 ∈ run.trace fs hash) ∧
      ∀ m, Sum.inl point ∉ run.upTo fs hash m → (m, hash m) ∈ early := by
  intro fs queried
  obtain ⟨early, result, _, sound, complete⟩ :=
    simulate_first resolve φ table aux hash run fs point (fun _ => none) [] rfl rfl queried
  exact ⟨early, result, fun e he => (sound e he).resolve_left (List.not_mem_nil), complete⟩

theorem oracle_lookup (run : Digest.Run Fs Y Msg Dig Output)
    (positions : Fs ⊕ Msg → List Dig) (point : Fs) (addr : Addr) :
    let fs := oracle resolve φ table aux hash run []
    Sum.inl point ∈ run.trace fs hash →
    ¬ Guessed fs positions hash run →
    (∀ record : List (Msg × Dig),
      (∀ e ∈ record, e.2 = hash e.1 ∧ Sum.inr e.1 ∈ run.trace fs hash) →
      (∀ m, Sum.inr m ∈ run.trace fs hash → hash m ∈ positions (.inl point) →
        (m, hash m) ∈ record) →
      resolve record point = some addr) →
    fs point = φ point (table addr, aux point) := by
  intro fs queried fresh resolved
  obtain ⟨early, result, sound, complete⟩ :=
    oracle_first resolve φ table aux hash run point queried
  have found := resolved early sound fun m logged hit =>
    complete m fun prior => fresh ⟨m, logged, List.mem_flatMap.mpr ⟨_, prior, hit⟩⟩
  rw [found] at result
  exact result

end NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate.simulate_first
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate.oracle_first
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate.oracle_lookup
