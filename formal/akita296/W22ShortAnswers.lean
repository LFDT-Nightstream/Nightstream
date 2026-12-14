import W22ShortCalls

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.Factored.Small.Ideal.Pages (request)
open Native
open Native.Timeline (Stage stage)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

theorem answers {r : Early.Registered} {X : Type} (cfg : Config r X)
    (p : Experiment r Block ByteArray) (hash : Hash) (table : Key r → TypedReply)
    (aux : Point r → Block) (pages : ℕ → Wire r) {v : Result X} :
    let fs := oracle resolve (fun point => project point.base) table aux hash (check cfg p) []
    (check cfg p).eval fs hash = some v →
    Clean (check cfg p) fs hash →
    (∀ (i : Fin 71) (u : PrefixLaw.Y), (∀ j, j < i → v.reading.fields j = u j) →
      cfg.header v.reading.packet i u = masked (request 507 pages i.val) v.e v.t) →
    (∀ (i : Stage) (y : Coupling.Y), (∀ j, j < i → v.reading.opening j = y j) →
      cfg.suffix v.reading.packet v.reading.fields i y =
        masked (request 507 pages (stage i)) v.e v.t) →
    (∀ j < 507, 506 ≤ j → eOf (pages j) = (v.reading.blocks cfg).1) →
    (∀ j < 507, 413 ≤ j → tOf (pages j) = (v.reading.blocks cfg).2) →
    cfg.parse (p.eval fs hash) = some v.reading.packet ∧
    (∀ i : Fin 71, v.reading.fields i = PrefixLaw.read i (table (request 507 pages i.val))) ∧
    ∀ i : Stage, Coupling.Reads i (table (request 507 pages (stage i))) (v.reading.opening i) := by
  intro fs found clean header suffix he ht
  obtain ⟨⟨_, rfl, parsed⟩, ⟨de, dt⟩, askedE, askedT, headers, suffixes⟩ :=
    trace_result cfg p fs hash found
  refine ⟨parsed, ?_, ?_⟩
  · intro i
    obtain ⟨u, same, value, asked⟩ := headers i
    rw [header i u (fun j hj => (same j hj).symm), de, dt] at value asked
    exact value.trans (lookup_prefix hash table aux (check cfg p) pages i
      (v.reading.blocks cfg).1 (v.reading.blocks cfg).2 clean askedE askedT asked)
  · intro i
    obtain ⟨y, same, value, asked⟩ := suffixes i
    rw [suffix i y (fun j hj => (same j hj).symm), de, dt] at value asked
    have hi : stage i < 507 := Nat.add_lt_add_left i.isLt 71
    rw [value]
    exact lookup_opening hash table aux (check cfg p) pages i
      (v.reading.blocks cfg).1 (v.reading.blocks cfg).2
      (fun j hj => he j (hj.trans_lt hi)) (fun j hj => ht j (hj.trans_lt hi))
      clean askedE askedT asked

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.answers
