import K30ChangeCompactVerifier
import K30ChangeCompactLookup

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1250000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Compact

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open Fresh24
open Fresh24.Factored.Small.Ideal.Pages (request)
attribute [local instance low] Classical.propDecidable
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Fresh24.Factored.Small.Ideal
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable {D : Deployment} {M Raw X : Type} (cfg : Config D M Raw X)

def projection (_ : Key D M) : TypedReply × TypedReply → TypedReply := Prod.fst

private theorem fst_fibre {U : Type} [Fintype U] (v : U) :
    Nat.card {x : U × U // x.1 = v} = Fintype.card U := by
  refine (Nat.card_congr (β := U) ?_).trans (Nat.card_eq_fintype_card)
  exact ⟨fun x => x.val.2, fun u => ⟨(v, u), rfl⟩,
    by rintro ⟨⟨a,b⟩,h⟩; dsimp at h; subst a; rfl, fun _ => rfl⟩

theorem fibres (point : Point D M) (v : TypedReply) :
    Nat.card {x // projection point.base x = v} = Fintype.card TypedReply :=
  fst_fibre v

def Consistent (v : Reading X) : Prop :=
  v.e = cfg.e v.packet ∧ v.t = cfg.t v.packet ∧
  (∀ j ≤ 734, 734 ≤ j → eOf (cfg.pages v.packet v.answers j) = (blocks cfg v.packet v.answers).1) ∧
  (∀ j ≤ 734, 641 ≤ j → tOf (cfg.pages v.packet v.answers j) = (blocks cfg v.packet v.answers).2)

variable (p : Experiment D M TypedReply Raw) (fs : Oracle D M) (hash : Hash)
  {v : Reading X}

theorem asked (chronological : Causal cfg) (found : (check cfg p).eval fs hash = some v)
    (k : Index) :
    v.answers k = fs (address cfg v.packet k v.answers) ∧
      Sum.inl (address cfg v.packet k v.answers) ∈ (check cfg p).trace fs hash := by
  have observed := (original_read cfg p fs hash found).2.1
  rw [trace_found cfg p fs hash found, observed]
  obtain ⟨u, previous, eq, mem⟩ := Adaptive.Run.gather_asked
    (Values := fun _ => TypedReply) (Output := fun _ => TypedReply)
    (address cfg v.packet) (fun _ _ y => y) (fun _ => Classical.arbitrary _) fs k
  erw [← chronological v.packet k u _ previous]
  exact ⟨eq, List.mem_append_left _ (List.mem_append_right _ (List.mem_map_of_mem mem))⟩

variable (table : Key D M → TypedReply) (aux : Oracle D M)

noncomputable def simulated : Oracle D M :=
  oracle resolve (fun point => projection point.base) table aux hash (check cfg p) []

theorem reads (chronological : Causal cfg)
    (found : (check cfg p).eval (simulated cfg p hash table aux) hash = some v)
    (clean : Clean (check cfg p) (simulated cfg p hash table aux) hash)
    (binds : Consistent cfg v) (k : Index) :
    v.answers k = table (request maxStages (cfg.pages v.packet v.answers) k.val) := by
  obtain ⟨ev, tv, es, ts⟩ := binds
  obtain ⟨returned, logged⟩ := asked cfg p _ hash chronological found k
  obtain ⟨he, ht⟩ := (original_read cfg p _ hash found).2.2
  rw [returned]
  unfold address at logged ⊢
  rw [← ev, ← tv, he, ht] at logged ⊢
  have top : k.val ≤ 734 := by omega
  refine masked_lookup hash (fun point => projection point.base) table aux (check cfg p)
    (cfg.pages v.packet v.answers) k.val (by unfold maxStages; omega)
    (blocks cfg v.packet v.answers).1 (blocks cfg v.packet v.answers).2
    (fun j h => es j (h.trans top)) (fun j h => ts j (h.trans top)) clean ?_ ?_ logged
  · erw [trace_found cfg p _ hash found]
    exact List.mem_append_right _ (by simp)
  · erw [trace_found cfg p _ hash found]
    exact List.mem_append_right _ (by simp)

theorem recorded (chronological : Causal cfg)
    (found : (check cfg p).eval (simulated cfg p hash table aux) hash = some v)
    (clean : Clean (check cfg p) (simulated cfg p hash table aux) hash)
    (binds : Consistent cfg v) (k : ℕ) (hk : k < 735) :
    (Pages.frame (cfg.pages v.packet v.answers) table).reply k = some (v.answers ⟨k,hk⟩) := by
  rw [Pages.reply _ _ (by unfold maxStages; omega), reads cfg p hash table aux chronological found clean binds]

end
end ProtogaLattice.Akita.K30.Change.Compact

#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.fibres
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.asked
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.reads
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.recorded
