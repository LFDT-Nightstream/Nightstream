import W24FactoredComplete

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Factored
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec
open Starstream (payloadFor)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

attribute [local irreducible] commit Batch.OpenKey.ofSetup
noncomputable section
variable (s : W24.SetupVector) (w : Table) (row : W24Link.Row E 3 7 7 7)

section
variable {n : ℕ} {B : Batch (Fin n)} {K : Type} [Field K] [Algebra Zq K]
  (β : ∀ g, Module.Basis (Fin (B.planes g)) Zq K) (key : (g : Fin n) → Key (B.shape g))
  (openKey : B.OpenKey) (table : Fin n → Table)
  (pt : (g : Fin n) → Point (B.opening g) K)

def honestWeak : B.Weak where
  certified g := ⟨(commit (key g) (table g)).2, fun _ => 1⟩
  partials := Batch.honestPartials β pt (fun g => (commit (key g) (table g)).2.source)
  openChain := (Batch.honestOpening openKey
    (Batch.honestPartials β pt fun g => (commit (key g) (table g)).2.source)).1

theorem honestWeak_opens (weight : Fin n → K)
    (shape : ∀ g, (B.shape g).Honest)
    (fits : PathFits B.openDegree (1 * B.openRank) B.chain)
    (bound : ∀ g, (B.shape g).sourceBase / 2 ≤ (B.fold g).sourceBound (B.shape g))
    (pad : ∀ g, (B.shape g).pad (table g) = table g) :
    (honestWeak β key openKey table pt).Opens β (fun _ => 2 * 31)
      (fun g => (B.fold g).sourceBound (B.shape g))
      ((Batch.honestClaim β key openKey table pt weight).statement key openKey) table := by
  have rows := pathCommit_rows fits openKey.chain (stack openKey.matrix fun _ : Fin 1 =>
    Batch.honestPartials β pt fun g => (commit (key g) (table g)).2.source)
  have planes (g : Fin n) :
      (B.opening g).partialPlane ((B.opening g).encode fun i t =>
        contract (β g) (pt g) t (gadget (B.shape g).sourceBase
          ((commit (key g) (table g)).2.source i))) =
        fun i t => contract (β g) (pt g) t
          (gadget (B.shape g).sourceBase ((commit (key g) (table g)).2.source i)) :=
    funext fun i => funext fun t => (B.opening g).partialPlane_encode (shape g).opening _ i t
  refine ⟨fun g => ?_, rows.1, rows.2, ?_⟩
  · refine ⟨?_, fun _ => ⟨1, isUnit_one, (map_one (embed (B.opening g).stride
        (B.opening g).stride_tower)).symm⟩,
      fun i t => congrFun (congrFun (planes g) i) t, ?_⟩
    · have cert := commit_certified (shape g) (key g) (table g) (by decide : 1 ≤ 2 * 31) (bound g)
      rw [pad] at cert
      exact cert
    · exact fun column =>
        ((decompose_balanced (shape g).opening _).mono (shape g).certified) column.2
  · exact Finset.sum_congr rfl fun g _ =>
      congrArg (fun p => weight g *
        NightstreamFPrime.Spec.Compression.Akita.scalar (O := B.opening g) (β g) (pt g) p) (planes g)

end

def actual : root.Weak :=
  honestWeak (B := root) (fun _ => Replay.basis20 E) (W24Link.keys s)
    (Batch.OpenKey.ofSetup s root) (fun _ => w) (fun g => row.segment (root.opening g))

def Opened (ω : root.Weak) (claim : root.Claim E) : Prop :=
  ω.Opens (fun _ => Replay.basis20 E) (fun _ => 2 * 31)
    (fun g => (root.fold g).sourceBound (root.shape g))
    (claim.statement (W24Link.keys s) (Batch.OpenKey.ofSetup s root)) (fun _ => w)

private theorem pad_live (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) :
    ∀ g, (root.shape g).pad w = w := by
  intro g
  fin_cases g
  funext i
  change (if i / (128 * 1024) < 128 then w i else 0) = w i
  split
  · rfl
  · exact (live i (by omega)).symm

theorem actual_opens (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) :
    Opened s w (actual s w row)
      (Batch.honestClaim (B := root) (fun _ => Replay.basis20 E)
        (W24Link.keys s) (Batch.OpenKey.ofSetup s root) (fun _ => w)
        (fun g => row.segment (root.opening g)) (fun _ => 1)) := by
  apply honestWeak_opens _ _ _ _ _ _ W24Link.rootHonest
    (pathFits_of (by decide) (by decide)) (fun _ => by decide +revert)
  exact pad_live w live

theorem actual_source (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) :
    Starstream.source (actual s w row) = w := by
  have decoded := (commit_opens (W24Link.rootHonest 0) (W24Link.keys s 0) w).decodes
  exact decoded.symm.trans (pad_live w live 0)

theorem actual_binding :
    Decommits (W24.rootKey s) (fun _ => 31) (fun _ => True)
      (payloadFor s w) (some (actual s w row)) := by
  refine ⟨_, rfl, fun g _ => ?_⟩
  have cert := commit_certified (W24Link.rootHonest g) (W24Link.keys s g) w
    (by decide : 1 ≤ 2 * 31)
    (by decide +revert :
      (root.shape g).sourceBase / 2 ≤ (root.fold g).sourceBound (root.shape g))
  rw [cert.source.decodes] at cert
  exact cert

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.honestWeak_opens
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.actual_opens
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.actual_source
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.actual_binding

end
end ProtogaLattice.Akita.Fresh24.Factored
