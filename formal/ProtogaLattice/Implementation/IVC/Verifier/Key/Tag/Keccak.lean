import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Sponge

/-!
# Absorbing a SHAKE256 rate block into a 25-lane Keccak state
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyTagKeccak

open ByteProgram Protocols.IVC BytePipeline KeccakMachine Turing

abbrev St := {s : Array UInt64 // s.size=25}
abbrev Chunk := ℕ × Array UInt8

def byte (c : Chunk) (i : Fin 136) := c.2[c.1+i.val]!
def bytes (c : Chunk) := List.ofFn (byte c)
def state (s : St) := Keccak.rateBytes 200 s.val

def absorb (s : St) (c : Chunk) (n : ℕ) := (List.range n).foldl (fun a j => (a : Array UInt64).modify j
  (· ^^^ Keccak.loadLane c.2 (c.1+8*j))) s.val

theorem succ (s : St) (c : Chunk) (n : ℕ) : absorb s c (n+1) =
    (absorb s c n).modify n (· ^^^ Keccak.loadLane c.2 (c.1+8*n)) := by rw [absorb,List.range_succ,List.foldl_append]; rfl

theorem size (s : St) (c : Chunk) (n : ℕ) : (absorb s c n).size=25 := by
  induction n with
  | zero => exact s.property
  | succ n ih => rw [succ,Array.size_modify,ih]

theorem lane (s : St) (c : Chunk) (n j : ℕ) (hj : j<25) : (absorb s c n)[j]! =
    if j<n then s.val[j]! ^^^ Keccak.loadLane c.2 (c.1+8*j) else s.val[j]! := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [getElem!_pos (absorb s c n) j (by rw [size]; exact hj)] at ih
    rw [getElem!_pos (absorb s c (n+1)) j (by rw [size]; exact hj)]
    simp only [succ,Array.getElem_modify,ih]
    by_cases eq : n=j
    · subst j; simp
    · by_cases lt : j<n <;> simp [eq,lt,show (j<n+1) ↔ j<n by omega]

def expr (i : Fin 200) : Expr (136+200) :=
  let s := Expr.reg (Fin.natAdd 136 i)
  if h : i.val<136 then .binary (· ^^^ ·) s (.reg ((⟨i.val,h⟩ : Fin 136).castAdd 200)) else s

def regs (p : Chunk × St) : Fin (136+200) → UInt8 := Fin.addCases (byte p.1) (stateReg p.2.val)

theorem expr_at (p : Chunk × St) (i : Fin 200) : eval (regs p) (expr i) = stateReg (absorb p.2 p.1 17) i := by
  change _ = laneByte (absorb p.2 p.1 17)[i.val/8]! ⟨i.val%8,by omega⟩
  rw [lane p.2 p.1 17 _ (by omega)]
  by_cases h : i.val<136
  · simp only [expr,dite_eq_left h,eval,regs,Fin.addCases_left,Fin.addCases_right,ite_eq_left (by omega : i.val/8<17),
      laneByte_xor,loadLane_byte,stateReg,byte]
    rw [show p.1.1+8*(i.val/8)+i.val%8=p.1.1+i.val by omega]
  · simp only [expr,dite_eq_right h,eval,regs,Fin.addCases_right,ite_eq_right (by omega : ¬i.val/8<17),stateReg]

def program := List.ofFn expr

theorem xor_cost : controlSize (machine program) ≤ 89469 := by
  rw [control_size,program,List.map_ofFn]
  have le : (List.ofFn ((fun e => nodes e+1) ∘ expr)).sum ≤ (List.ofFn (fun _ : Fin 200 => 5)).sum := by
    rw [List.sum_ofFn,List.sum_ofFn]
    exact Finset.sum_le_sum fun i _ => by dsimp only [Function.comp,expr]; split <;> simp only [nodes] <;> decide
  rw [List.ofFn_const,List.sum_replicate_nat] at le; omega

theorem xor_block : Feasible 89469 1 (fun p : Chunk × St => bytes p.1 ++ state p.2)
    (fun p => Keccak.rateBytes 200 (absorb p.2 p.1 17)) := by
  refine ⟨routine program,xor_cost,fun p => ⟨{steps:=1,steps_le_m:=le_rfl,evals_in_steps:=?_}⟩⟩
  have source : List.ofFn (regs p) = bytes p.1 ++ state p.2 := by
    rw [List.ofFn_add]
    change (List.ofFn fun i : Fin 136 => regs p (i.castAdd 200)) ++ (List.ofFn fun j : Fin 200 => regs p (Fin.natAdd 136 j)) = _
    simp only [regs,Fin.addCases_left,Fin.addCases_right,bytes,state,stateBytes]
  have out : program.map (eval (regs p)) = Keccak.rateBytes 200 (absorb p.2 p.1 17) := by
    rw [program,List.map_ofFn,← stateBytes]; exact congrArg List.ofFn (funext (expr_at p))
  change (machine program).step (initList _ _) = some (haltList _ _)
  simpa only [source,out,List.append_nil] using steps program (regs p) []

theorem keccak_size (s : Array UInt64) (hs : s.size=25) : (Keccak.keccakF s).size=25 := by
  have each (rs : List UInt64) (v : Array UInt64) (hv : v.size=25) : (rs.foldl Keccak.keccakRound v).size=25 := by
    induction rs generalizing v with
    | nil => exact hv
    | cons r rs ih => apply ih; simp only [Keccak.keccakRound,Keccak.iota,Array.size_modify,Keccak.chi,Keccak.lanes,Array.size_map,Array.size_range]
  rw [Keccak.keccakF,← Array.foldl_toList]; exact each _ _ hs

def step (s : St) (c : Chunk) : St := ⟨Keccak.absorbBlock 136 s.val c.2 c.1,keccak_size _ (size s c 17)⟩

theorem block : Feasible 2910995 28 (fun p : Chunk × St => bytes p.1 ++ state p.2) (fun p => state (step p.2 p.1)) := by
  have perm := KeySponge.permute (fun p : Chunk × St => absorb p.2 p.1 17) (fun _ => [])
  simp only [List.append_nil] at perm
  exact xor_block.thenRun perm

end ProtogaLattice.Exec.IVC.LaneCost.KeyTagKeccak
