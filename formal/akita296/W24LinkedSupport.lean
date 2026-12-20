import W24LinkedVerifier
import W24MaskedAddressComplete

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (expect_pos)
open W24Link
open Factored.Small.Ideal (rank)
open Factored.Small.Ideal.Paired (Block)
open Factored.Small.Ideal.Short (Hash Point mapKey_length masked)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id : Type} {cfg : Protocol Id}

def supportTable (u : Law.Y) (y : Coupling.Y) (p : Point Id) : Block :=
  let i := Fin.ofNat 75 p.base.rest.length
  (Law.representative i (u i), y)

theorem header_rank (x : Packet cfg) (i : Fin 75) (w : Law.Y) :
    (header x i w).base.rest.length = i.val := by
  simp only [header, masked, mapKey_length, rank _ (show i.val ≤ 568 by omega)]

theorem inspect_table (x : Packet cfg) (u : Law.Y) (y : Coupling.Y) :
    (inspect x).run (supportTable u y) = ⟨x, u, y⟩ := by
  let fs : Oracle Id := supportTable u y
  have first_eq : (first x).run fs = u := by
    funext i
    obtain ⟨w, _, value⟩ := Adaptive.Run.gather_reads (header x)
      (fun i _ (v : Block) => Law.read i v.1) (fun _ _ => (0, 0)) fs i
    refine value.trans ?_
    have idx : Fin.ofNat 75 (header x i w).base.rest.length = i := by
      rw [header_rank]
      exact Fin.ext (Nat.mod_eq_of_lt i.isLt)
    have rep := congrArg (fun j => Law.representative j (u j)) idx
    exact (congrArg (Law.read i) rep).trans (Law.read_representative i (u i))
  have second_eq : (second x (Law.decode u)).run fs = y := by
    funext i
    obtain ⟨_, _, value⟩ := Adaptive.Run.gather_reads (suffix x (Law.decode u))
      (fun i _ (v : Block) => v.2 i) (fun _ => Classical.arbitrary _) fs i
    exact value
  rw [inspected x fs, first_eq, second_eq]

theorem inspect_support (x : Packet cfg) (u : Law.Y) (y : Coupling.Y) :
    ∃ fs : Oracle Id, (inspect x).run fs = ⟨x, u, y⟩ :=
  ⟨_, inspect_table x u y⟩

variable (v : Result cfg)

theorem verify_support (accepted : v.Accepted) (hash : Hash) (queried : v.queried hash) :
    ∃ fs : Oracle Id,
      (verify cfg ⟨v.reading.packet.entry, v.reading.packet.raw⟩).eval fs hash = some v := by
  let x := v.reading.packet
  have parsed : parse cfg ⟨x.entry, x.raw⟩ = some x := by
    have ok : compact (cfg.registry x.entry) x.raw = some x.body := accepted.1
    simp only [parse, ok, Option.map_some]
  obtain ⟨fs, read⟩ := inspect_support x v.reading.fields v.reading.opening
  change (inspect x).run fs = v.reading at read
  refine ⟨fs, ?_⟩
  change (verify cfg ⟨x.entry, x.raw⟩).eval fs hash = some v
  simp only [verify, parsed, Digest.Run.eval_follow, Adaptive.Run.eval_challenges,
    read, ask, Digest.Run.eval, ← queried.1, ← queried.2]

variable [Finite Id]

theorem result_pos (accepted : v.Accepted) :
    0 < 𝔼 hash : Hash, 𝔼 fs : Oracle Id,
      if (check cfg (.done ⟨v.reading.packet.entry, v.reading.packet.raw⟩)).eval fs hash = some v
      then (1 : ℝ) else 0 := by
  let hash : Hash := Sum.elim (fun _ => v.e) (fun _ => v.t)
  obtain ⟨fs, found⟩ := verify_support v accepted hash ⟨rfl, rfl⟩
  refine expect_pos (item := hash) (fun _ => Finset.expect_nonneg fun _ _ => by split <;> norm_num) ?_
  refine expect_pos (item := fs) (fun _ => by split <;> norm_num) ?_
  have hit : (check cfg (.done ⟨v.reading.packet.entry, v.reading.packet.raw⟩)).eval fs hash =
      some v := found
  rw [ite_eq_left hit]
  exact zero_lt_one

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

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.header_rank
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.inspect_table
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.inspect_support
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.verify_support
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.result_pos
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.acceptance_pos_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.acceptance_pos

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
