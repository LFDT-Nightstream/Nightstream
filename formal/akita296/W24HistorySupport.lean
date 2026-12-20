import W24HistoryBundle
import W24MaskedAddressComplete

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (expect_pos)
open W24Link
open W24Link.Work.Law (Stage)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Hash Point masked mapKey_length)
open Pieces.V2.Linked.Verifier (Oracle)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id : Type} {n : ℕ} {cfg : Policy Id n}

def slot (p : Point (SlotId Id n)) : Fin n := p.base.first.data.1.1.2

def supportTable (v : Fin n → Result cfg.config) : Oracle (SlotId Id n) := fun p =>
  let k := Fin.ofNat 75 p.base.rest.length
  let r := (v (slot p)).reading
  (PrefixLaw.representative k (r.fields k), r.opening)

theorem header_slot (x : Packet cfg.config) (k : Fin 75) (u : PrefixLaw.Y) :
    slot (header x k u) = x.entry.2 := rfl

theorem suffix_slot (x : Packet cfg.config) (d : DirectBytes.Draws) (k : Stage) (u : Coupling.Y) :
    slot (suffix x d k u) = x.entry.2 := rfl

theorem header_rank (x : Packet cfg.config) (k : Fin 75) (u : PrefixLaw.Y) :
    (header x k u).base.rest.length = k.val := by
  simp only [header, masked, mapKey_length, rank _ (show k.val ≤ 568 by omega)]

theorem inspect_table (v : Fin n → Result cfg.config) (i : Fin n)
    (entry : (v i).reading.packet.entry.2 = i) :
    (inspect (v i).reading.packet).run (supportTable v) = (v i).reading := by
  let x := (v i).reading.packet
  let fs := supportTable v
  have first_eq : (first x).run fs = (v i).reading.fields := by
    funext k
    obtain ⟨w, _, value⟩ := Adaptive.Run.gather_reads (header x)
      (fun k _ (b : Paired.Block) => PrefixLaw.read k b.1) (fun _ _ => (0, 0)) fs k
    refine value.trans ?_
    have idx : Fin.ofNat 75 (header x k w).base.rest.length = k := by
      rw [header_rank]
      exact Fin.ext (Nat.mod_eq_of_lt k.isLt)
    have pos := (header_slot x k w).trans entry
    dsimp only [fs, supportTable]
    rw [idx, pos, PrefixLaw.read_representative]
  have second_eq : (second x (v i).reading.draws).run fs = (v i).reading.opening := by
    funext k
    obtain ⟨u, _, value⟩ := Adaptive.Run.gather_reads (suffix x (v i).reading.draws)
      (fun k _ (b : Paired.Block) => b.2 k) (fun _ => Classical.arbitrary _) fs k
    refine value.trans ?_
    dsimp only [fs, supportTable]
    rw [(suffix_slot x _ k u).trans entry]
  rw [inspected x fs, first_eq]
  exact congrArg (fun y => Reading.mk x (v i).reading.fields y) second_eq

variable (cfg : Policy Id n) (b : Bundle Id n) (v : Fin n → Result cfg.config)
  (entry : ∀ i, (v i).reading.packet.entry = (b.entry, i))
  (raw : ∀ i, (v i).reading.packet.raw = b.proof i)
  (accepted : ∀ i, (v i).Accepted) (hash : Hash) (queried : ∀ i, (v i).queried hash)

include entry raw accepted queried

theorem verify_table (i : Fin n) :
    (verify cfg.config (b.piece i)).eval (supportTable v) hash = some (v i) := by
  let x := (v i).reading.packet
  have parsed : parse cfg.config ⟨x.entry, x.raw⟩ = some x := by
    have ok : Factored.Small.read .compact (cfg.config.rows x.entry) x.raw = some x.body :=
      (accepted i).1
    simp only [parse, ok, Option.map_some]
  have read : (inspect x).run (supportTable v) = (v i).reading :=
    inspect_table v i (congrArg Prod.snd (entry i))
  rw [Bundle.piece, ← entry i, ← raw i]
  change (verify cfg.config ⟨x.entry, x.raw⟩).eval (supportTable v) hash = some (v i)
  simp only [verify, parsed, Digest.Run.eval_follow, Adaptive.Run.eval_challenges,
    read, ask, Digest.Run.eval, ← (queried i).1, ← (queried i).2]

theorem check_table :
    (check cfg (.done b)).eval (supportTable v) hash = ⟨b, fun i => some (v i)⟩ := by
  rw [checked]
  exact congrArg (Outcome.mk b) (funext (verify_table cfg b v entry raw accepted hash queried))

theorem check_support :
    ∃ fs : Oracle (SlotId Id n), (check cfg (.done b)).eval fs hash = ⟨b, fun i => some (v i)⟩ :=
  ⟨_, check_table cfg b v entry raw accepted hash queried⟩

variable [Finite Id]

theorem result_pos :
    0 < 𝔼 h : Hash, 𝔼 fs : Oracle (SlotId Id n),
      if (check cfg (.done b)).eval fs h = ⟨b, fun i => some (v i)⟩ then (1 : ℝ) else 0 := by
  refine expect_pos (item := hash) (fun _ => Finset.expect_nonneg fun _ _ => by split <;> norm_num) ?_
  refine expect_pos (item := supportTable v) (fun _ => by split <;> norm_num) ?_
  rw [ite_eq_left (check_table cfg b v entry raw accepted hash queried)]
  exact zero_lt_one

theorem acceptance_pos_at :
    0 < 𝔼 fs : Oracle (SlotId Id n),
      if ((check cfg (.done b)).eval fs hash).Accepted then (1 : ℝ) else 0 := by
  refine expect_pos (item := supportTable v) (fun _ => by split <;> norm_num) ?_
  rw [check_table cfg b v entry raw accepted hash queried,
    ite_eq_left (show Outcome.Accepted (cfg := cfg) ⟨b, fun i => some (v i)⟩ from
      fun i => ⟨v i, rfl, accepted i⟩)]
  exact zero_lt_one

theorem acceptance_pos :
    0 < 𝔼 h : Hash, 𝔼 fs : Oracle (SlotId Id n),
      if ((check cfg (.done b)).eval fs h).Accepted then (1 : ℝ) else 0 :=
  expect_pos (item := hash) (fun _ => Finset.expect_nonneg fun _ _ => by split <;> norm_num)
    (acceptance_pos_at cfg b v entry raw accepted hash queried)

#audit_axioms ProtogaLattice.Akita.Fresh24.History.header_slot
#audit_axioms ProtogaLattice.Akita.Fresh24.History.suffix_slot
#audit_axioms ProtogaLattice.Akita.Fresh24.History.header_rank
#audit_axioms ProtogaLattice.Akita.Fresh24.History.inspect_table
#audit_axioms ProtogaLattice.Akita.Fresh24.History.verify_table
#audit_axioms ProtogaLattice.Akita.Fresh24.History.check_table
#audit_axioms ProtogaLattice.Akita.Fresh24.History.check_support
#audit_axioms ProtogaLattice.Akita.Fresh24.History.result_pos
#audit_axioms ProtogaLattice.Akita.Fresh24.History.acceptance_pos_at
#audit_axioms ProtogaLattice.Akita.Fresh24.History.acceptance_pos

end
end ProtogaLattice.Akita.Fresh24.History
