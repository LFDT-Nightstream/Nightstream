import ProtogaLattice.Proofs.Compression.Transfer.SeededCheckpoint
import ProtogaLattice.Proofs.Compression.Akita.Setup.PrefixTableStream

/-! # Registered short kernel witnesses on the fixed key30 setup prefix -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFamily

open AkitaKey30Instances AkitaSetupPage ProtogaLattice.Math

abbrev Matrix (I : Instance) := Fin I.rows → Fin I.cols → RqC Params.v1Modulus I.degree
abbrev Column (I : Instance) := Fin I.cols → RqC Params.v1Modulus I.degree

/-- Akita (35), with the coefficient varying fastest in the common setup prefix. -/
def Loaded (I : Instance) (budget : ℕ) (A : Matrix I) : Prop :=
  ∀ (i : Fin I.rows) (j : Fin I.cols) (k : Fin I.degree),
    let n := (i.val * I.cols + j.val) * I.degree + k.val
    n / pageSize < 2^64 ∧ ∃ words : Vector Coefficient pageSize,
      page fixedSeed (n / pageSize).toUInt64 budget ⟨pageSize,by omega⟩ = some words ∧
      (A i j).coeff k = words.get ⟨n % pageSize,Nat.mod_lt _ (by decide)⟩

theorem Loaded.unique {I : Instance} {u v : ℕ} {A B : Matrix I}
    (a : Loaded I u A) (b : Loaded I v B) : A = B := by
  funext i j
  apply RqC.ext_coeff
  intro k
  obtain ⟨_,x,hx,xa⟩ := a i j k
  obtain ⟨_,y,hy,yb⟩ := b i j k
  rw [AkitaSetupPrefixTable.page_budget_unique hx hy] at xa
  exact xa.trans yb.symm

def Short (I : Instance) (z : Column I) : Prop :=
  if I.euclidean then (∑ j, ∑ k, cabs ((z j).zcoeff k) ^ 2) ≤ I.bound
  else ∀ j k, cabs ((z j).zcoeff k) ≤ I.bound

structure Kernel (I : Instance) where
  budget : ℕ
  A : Matrix I
  z : Column I
  loaded : Loaded I budget A
  nz : z ≠ 0
  degree_ne : I.degree ≠ 0
  kernel : letI : NeZero I.degree := ⟨degree_ne⟩
           ∀ i, ∑ j, A i j * z j = 0
  norm : Short I z

structure Witness where
  I : Instance
  mem : I ∈ allInstances
  solution : Kernel I

def terminal : Instance := ⟨64,8,256,true,70368744177664⟩

theorem terminal_indices (i : Fin 8) (j : Fin 256) (k : Fin 64) :
    let n := (i.val * 256 + j.val) * 64 + k.val
    n / pageSize = i.val * 4 + j.val / 64 ∧ n % pageSize = j.val % 64 * 64 + k.val := by
  simp only [pageSize]
  omega

theorem terminal_loaded {budget : ℕ} {A : AkitaTerminalCheck.Matrix}
    (h : AkitaTerminalCheck.loadMatrix budget = some A) : Loaded terminal budget A := by
  unfold AkitaTerminalCheck.loadMatrix AkitaTerminalCheck.loadMatrixPages at h
  obtain ⟨ps,hps,ha⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj ha
  intro i j k
  change Fin 8 at i
  change Fin 256 at j
  change Fin 64 at k
  have lt : i.val * 4 + j.val / 64 < 8 * 4 := by omega
  let ix : Fin (8*4) := ⟨i.val * 4 + j.val / 64,lt⟩
  obtain ⟨hd,hm⟩ := terminal_indices i j k
  refine ⟨?_, ps[ix], ?_, ?_⟩
  · exact hd.trans_lt (lt.trans (by decide))
  · have hp := collect_iff.mp hps ix
    simp only [Fin.getElem_fin,Vector.getElem_ofFn] at hp
    simp only [terminal, hd]
    exact hp
  · simp only [terminal,RqC.coeff_ofFn]
    exact congrArg (ps[ix].get) (Fin.ext hm.symm)

def ofTerminal (w : SeededCheckpointTransfer.TerminalMsisWitness) : Witness where
  I := terminal
  mem := by decide
  solution := {
    budget := w.budget
    A := w.A
    z := w.v
    loaded := terminal_loaded w.loaded
    nz := w.nz
    degree_ne := by decide
    kernel := w.kernel
    norm := Nat.le_trans w.energy (by decide : 61877599001600 ≤ 70368744177664)
  }

end ProtogaLattice.Exec.IVC.Lane.AkitaFamily
