import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Fork
import ProtogaLattice.Proofs.History.Checkpoint.Final.Block
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.OrbitLoss
import ProtogaLattice.Proofs.Transcript.Duplex.RateSwap

/-! # The six physical permutation outputs for the initial alpha, beta and gamma draws -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialWalk
open CheckpointFinalBlock CheckpointPermutation HistoryAddressPrefixes RoK RoK.PermutationWalk Equiv Finset
local notation "Q" => Params.v1Modulus
abbrev Rate := Fin 12 → F
abbrev Cap := Fin 4 → F
abbrev History := List (Block × Block)
abbrev Profile := Fin 6 → Cap
abbrev Rates := Fin 6 → Rate

theorem widths :
    [CheckpointInitialFork.Point.alpha.request,CheckpointInitialFork.Point.beta.request,CheckpointInitialFork.Point.gamma.request].map
      (Duplex.opOf (q := Q)) = [.squeeze 50,.squeeze 12,.squeeze 2] := by rfl

def draws (st : Duplex.State Q) : BlockComp F 12 4 (List F × List F × List F) := do
  let (a,s₁) ← RoK.Duplex.squeeze st 50
  let (b,s₂) ← RoK.Duplex.squeeze s₁ 12
  let (g,_) ← RoK.Duplex.squeeze s₂ 2
  return (a,b,g)

def path {n : ℕ} (p : Block → Block) (x : Block) (i : Fin n) :=
  (walk p x n)[i.val]'(by rw [walk_length]; exact i.isLt)

def profile (p : Block → Block) (x : Block) : Profile := fun i => (path p x i).2
def rates (p : Block → Block) (x : Block) : Rates := fun i => (path p x i).1

theorem path_list {n : ℕ} (p : Block → Block) (x : Block) : List.ofFn (path (n := n) p x) = walk p x n := by
  apply List.ext_getElem
  · simp [walk_length]
  · intro i hi hi'; simp [path]

def fullState (x : Block) (i : Fin 13) : Duplex.State Q := ⟨x,i,Fin.last 12⟩

def follows (cs : Profile) (rs : Rates) : List Block := List.ofFn fun i => (rs i,cs i)

theorem observed (p : Block → Block) (x : Block) : walk p x 6 = follows (profile p x) (rates p x) :=
  (path_list p x).symm

structure FreshProfile (h : History) (x : Block) (cs : Profile) : Prop where
  distinct : Function.Injective cs
  initial : ∀ i, cs i ≠ x.2
  history : ∀ i e, e ∈ h → cs i ≠ e.1.2 ∧ cs i ≠ e.2.2

theorem separated_iff (p : Block → Block) (x : Block) (h : History) :
    Separated h x (walk p x 6) ↔ FreshProfile h x (profile p x) := by
  rw [observed]
  simp only [Separated,follows,List.map_ofFn,List.nodup_ofFn,List.mem_ofFn]
  constructor
  · rintro ⟨dist,extras⟩
    exact ⟨dist,fun i => (extras _ ⟨i,rfl⟩).1,fun i => (extras _ ⟨i,rfl⟩).2⟩
  · intro good
    refine ⟨good.distinct,?_⟩
    intro z hz
    obtain ⟨i,eq⟩ := hz
    subst z
    exact ⟨good.initial i,good.history i⟩

theorem collision_count (h : History) (x : Block)
    (fresh : x ∉ h.map Prod.fst) (room : (dom h).card+6 ≤ Q^12) :
    (Nat.card {p : Perm Block // Agrees p h ∧ ¬FreshProfile h x (profile p x)} : ℚ) ≤
      ((36+12*(dom h).card : ℕ) : ℚ)/(Q^4-1 : ℕ) * Nat.card {p : Perm Block // Agrees p h} := by
  have raw := collision_loss h x fresh 6
  have sizes : Fintype.card Rate = Q^12 := by simp
  have sizes' : Fintype.card Cap = Q^4 := by simp
  simp only [separated_iff,Fintype.card_prod,sizes,sizes'] at raw
  refine raw.trans (mul_le_mul_of_nonneg_right ?_ (Nat.cast_nonneg _))
  simpa only [show 6^2=36 by decide,show ∀ d : ℕ, 2*d*6=12*d by intro d; omega] using
    Lane.AkitaTerminalPoolOrbit.escape_bound (Q^12) (Q^4) (dom h).card 6 (by decide +kernel) (by decide +kernel) room

theorem fresh_path (h : History) (x : Block) (fresh : x ∉ h.map Prod.fst) (cs : Profile) (ok : FreshProfile h x cs) (rs : Rates) :
    Fresh h x (follows cs rs) := by
  apply fresh_of_distinct _ _ _ fresh
  · exact List.nodup_ofFn_ofInjective (fun i j eq => ok.distinct (congrArg Prod.snd eq))
  · intro mem
    obtain ⟨i,eq⟩ := List.mem_ofFn.mp mem
    exact ok.initial i (congrArg Prod.snd eq)
  · intro y mem
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
    constructor <;> intro seen <;> obtain ⟨e,he,eq⟩ := List.mem_map.mp seen
    · exact (ok.history i e he).1 (congrArg Prod.snd eq.symm)
    · exact (ok.history i e he).2 (congrArg Prod.snd eq.symm)

theorem path_count (p₀ : Perm Block) (h : History) (old : Agrees p₀ h) (x : Block)
    (fresh : x ∉ h.map Prod.fst) (cs : Profile) (ok : FreshProfile h x cs) (rs : Rates) :
    Nat.card {p : Perm Block // Agrees p h ∧ walk p x 6 = follows cs rs} =
      (Q^16-((dom h).card+6)).factorial := by
  have card : Fintype.card Block = Q^16 := by simp only [Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,←pow_add]; rfl
  simpa only [card,follows,List.length_ofFn] using history_count p₀ h old x (follows cs rs) (fresh_path h x fresh cs ok rs)

end ProtogaLattice.Exec.IVC.CheckpointInitialWalk
