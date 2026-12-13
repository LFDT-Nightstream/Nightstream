import W24ShortVerifier

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (expect_pos)
open W24Link
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id : Type} {cfg : Protocol Id}

theorem inspect_const (x : Raw.Input cfg) (u : PrefixLaw.Y) (y : Coupling.Y) :
    (inspect x).run (fun _ => (u, y)) = ⟨x, u, y⟩ := by
  let fs : Oracle Id := fun _ => (u, y)
  have first_eq : (first x).run fs = u := by
    funext i
    obtain ⟨_, _, value⟩ := Adaptive.Run.gather_reads (header x)
      (fun i _ (v : Padded.Block) => v.1 i) (fun _ _ => (0, 0)) fs i
    exact value
  have second_eq : (second x (PrefixLaw.decode u)).run fs = y := by
    funext i
    obtain ⟨_, _, value⟩ := Adaptive.Run.gather_reads (suffix x (PrefixLaw.decode u))
      (fun i _ (v : Padded.Block) => v.2 i) (fun _ => Classical.arbitrary _) fs i
    exact value
  rw [inspected x fs, first_eq, second_eq]

theorem inspect_support (x : Raw.Input cfg) (u : PrefixLaw.Y) (y : Coupling.Y) :
    ∃ fs : Oracle Id, (inspect x).run fs = ⟨x, u, y⟩ :=
  ⟨_, inspect_const x u y⟩

variable (v : Result cfg)

theorem verify_support (accepted : v.Accepted) (hash : Hash) (queried : v.queried hash) :
    ∃ fs : Oracle Id,
      (verify cfg ⟨v.reading.packet.entry, v.reading.packet.raw⟩).eval fs hash = some v := by
  let x := v.reading.packet
  have parsed : parse cfg ⟨x.entry, x.raw⟩ = some x := by
    have ok : compact (cfg.registry x.entry) x.raw = some x.body := by
      simpa only [Result.packet, Result.mode, x] using accepted.1
    simp only [parse, ok, Option.map_some]
  obtain ⟨fs, read⟩ := inspect_support x v.reading.fields v.reading.opening
  change (inspect x).run fs = v.reading at read
  refine ⟨fs, ?_⟩
  change (verify cfg ⟨x.entry, x.raw⟩).eval fs hash = some v
  simp only [verify, parsed, Digest.Run.eval_follow, Adaptive.Run.eval_challenges,
    read, ask, Digest.Run.eval, ← queried.1, ← queried.2]

variable [Finite Id]

theorem acceptance_pos_at (accepted : v.Accepted) (hash : Hash) (queried : v.queried hash) :
    0 < 𝔼 fs : Oracle Id,
      if ∃ out, (check cfg (.done ⟨v.reading.packet.entry, v.reading.packet.raw⟩)).eval fs hash =
        some out ∧ out.Accepted then (1 : ℝ) else 0 := by
  obtain ⟨fs, found⟩ := verify_support v accepted hash queried
  refine expect_pos (item := fs) (fun _ => by split <;> norm_num) ?_
  rw [ite_eq_left ⟨v, found, accepted⟩]
  exact zero_lt_one

theorem acceptance_pos (accepted : v.Accepted) :
    0 < 𝔼 hash : Hash, 𝔼 fs : Oracle Id,
      if ∃ out, (check cfg (.done ⟨v.reading.packet.entry, v.reading.packet.raw⟩)).eval fs hash =
        some out ∧ out.Accepted then (1 : ℝ) else 0 := by
  let hash : Hash := Sum.elim (fun _ => v.e) (fun _ => v.t)
  exact expect_pos (fun _ => Finset.expect_nonneg fun _ _ => by split <;> norm_num)
    (acceptance_pos_at v accepted hash ⟨rfl, rfl⟩)

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.inspect_const
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.inspect_support
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.verify_support
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.acceptance_pos_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.acceptance_pos

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
