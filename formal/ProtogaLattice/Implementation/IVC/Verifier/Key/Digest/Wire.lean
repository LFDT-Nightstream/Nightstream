import ProtogaLattice.Implementation.IVC.Verifier.Key.Digest.Prepared

/-!
# Converting little-endian preimage bytes to fixed-rate Poseidon2 input bits
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestWire

open Turing Protocols.IVC ByteSubroutine BytePipeline

inductive Stack | io | saved | head deriving DecidableEq
instance : Fintype Stack := ⟨{.io,.saved,.head},by intro k; cases k <;> decide⟩
inductive Label | init | read (offset : Fin 96) | pad (remaining : Fin 96) | drain deriving DecidableEq,Fintype
abbrev State := Option UInt8
abbrev Code := ByteSubroutine.Code Stack Label State

def bits (b : UInt8) := List.ofFn fun k : Fin 8 => CompilerAig.ascii (b.toNat.testBit k.val)

def emit (b : State → UInt8) (k : Code) : Code := (List.finRange 8).foldr
  (fun i rest => .push .saved (fun v => CompilerAig.ascii ((b v).toNat.testBit i.val)) rest) k

def prefixMove (src dst : Stack) : ℕ → Code → Code
  | 0,k => k
  | n+1,k => .pop src (fun _ b => b) (.push dst (·.getD 0) (prefixMove src dst n k))

def pad (n : ℕ) := (96-n%96)%96

def program : Program Stack Label State where
  io := .io
  main := .init
  init := none
  code
    | .init => prefixMove .io .head 16 (.load (fun _ => none) (.goto fun _ => .read 0))
    | .read n => .pop .io (fun _ b => b) (.branch Option.isSome
      (emit (·.getD 0) (.goto fun _ => .read (n+1))) (.goto fun _ => .pad ⟨pad n.val,Nat.mod_lt _ (by decide)⟩))
    | .pad k => if h : k.val=0 then .goto fun _ => .drain else
        emit (fun _ => 0) (.goto fun _ => .pad ⟨k.val-1,by omega⟩)
    | .drain => .pop .saved (fun _ b => b) (.branch Option.isSome (.push .io (·.getD 0) (.goto fun _ => .drain))
      (prefixMove .head .io 16 (.load (fun _ => none) .halt)))

def mem (xs bs h : List UInt8) : Stack → List UInt8 | .io => xs | .saved => bs | .head => h

def cfg (l : Label) (v : State) (xs bs h : List UInt8) : program.tm.Cfg := ⟨some l,v,mem xs bs h⟩

theorem set_io (x y z xs : List UInt8) : Function.update (mem x y z) .io xs = mem xs y z := by funext k; cases k <;> rfl

theorem set_saved (x y z ys : List UInt8) : Function.update (mem x y z) .saved ys = mem x ys z := by funext k; cases k <;> rfl

theorem set_head (x y z zs : List UInt8) : Function.update (mem x y z) .head zs = mem x y zs := by funext k; cases k <;> rfl

theorem emit_run (b : State → UInt8) (k : Code) (v : State) (xs ys h : List UInt8) :
    TM2.stepAux (emit b k) v (mem xs ys h) = TM2.stepAux k v (mem xs ((bits (b v)).reverse++ys) h) := by
  change TM2.stepAux ((List.finRange 8).foldr _ k) v _ = _
  rw [bits,List.ofFn_eq_map]
  generalize List.finRange 8 = is
  induction is generalizing ys with
  | nil => rfl
  | cons j is ih => simp only [List.foldr_cons,TM2.stepAux,set_saved,ih,List.map_cons,List.reverse_cons,List.append_assoc,List.singleton_append]; rfl

theorem stash (xs tail saved head : List UInt8) (v : State) (k : Code) (endv : ∀ a b m, TM2.stepAux k a m=TM2.stepAux k b m) :
    TM2.stepAux (prefixMove .io .head xs.length k) v (mem (xs++tail) saved head) = TM2.stepAux k v (mem tail saved (xs.reverse++head)) := by
  induction xs generalizing head v with
  | nil => rfl
  | cons b xs ih => simp only [List.length_cons,prefixMove,TM2.stepAux,List.cons_append,mem,List.head?_cons,List.tail_cons,Option.getD_some,
      set_io,set_head,ih,List.reverse_cons,List.append_assoc]; apply endv

theorem unstash (xs head out : List UInt8) (v : State) (k : Code) (endv : ∀ a b m, TM2.stepAux k a m=TM2.stepAux k b m) :
    TM2.stepAux (prefixMove .head .io xs.length k) v (mem out [] (xs++head)) = TM2.stepAux k v (mem (xs.reverse++out) [] head) := by
  induction xs generalizing out v with
  | nil => rfl
  | cons b xs ih => simp only [List.length_cons,prefixMove,TM2.stepAux,List.cons_append,mem,List.head?_cons,List.tail_cons,Option.getD_some,
      set_head,set_io,ih,List.reverse_cons,List.append_assoc]; apply endv

def fill (bs : List UInt8) := (List.replicate (pad bs.length) (0:UInt8)).flatMap bits

theorem read_bytes (n : Fin 96) (xs prev h : List UInt8) (v : State) :
    ∃ u, BlockMap.Runs program.tm (cfg (.read n) v xs prev h)
      (cfg (.pad ⟨pad (n.val+xs.length),Nat.mod_lt _ (by decide)⟩) u [] ((xs.flatMap bits).reverse++prev) h) (xs.length+1) := by
  induction xs generalizing n prev v with
  | nil =>
    refine ⟨none,BlockMap.runs_step ?_⟩
    simp only [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,List.head?_nil,List.tail_nil,Option.isSome_none,
      Bool.cond_false,List.flatMap_nil,List.reverse_nil,List.nil_append,List.length_nil,Nat.add_zero]
    erw [set_io]; rfl
  | cons b xs ih =>
    have first : program.tm.step (cfg (.read n) v (b::xs) prev h) =
        some (cfg (.read (n+1)) (some b) xs ((bits b).reverse++prev) h) := by
      simp only [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,List.head?_cons,List.tail_cons,Option.isSome_some,
        Bool.cond_true]
      erw [set_io,emit_run]; rfl
    obtain ⟨u,r⟩ := ih (n+1) ((bits b).reverse++prev) (some b)
    have same : pad ((n+1).val+xs.length) = pad (n.val+(b::xs).length) := by
      simp only [pad,Fin.val_add,show (1:Fin 96).val=1 by rfl,List.length_cons,Nat.mod_add_mod]; omega
    refine ⟨u,?_⟩
    simpa only [same,List.flatMap_cons,List.reverse_append,List.append_assoc,List.length_cons,Nat.one_add] using
      BlockMap.runs_join (BlockMap.runs_step first) r

theorem zeros (k : ℕ) (hk : k<96) (prev h : List UInt8) (v : State) :
    ∃ u, BlockMap.Runs program.tm (cfg (.pad ⟨k,hk⟩) v [] prev h)
      (cfg .drain u [] (((List.replicate k (0:UInt8)).flatMap bits).reverse++prev) h) (k+1) := by
  induction k generalizing prev v with
  | zero => exact ⟨v,rfl⟩
  | succ n ih =>
    have first : program.tm.step (cfg (.pad ⟨n+1,hk⟩) v [] prev h) = some (cfg (.pad ⟨n,by omega⟩) v [] ((bits 0).reverse++prev) h) := by
      apply congrArg some
      change TM2.stepAux (emit (fun _ => 0) (.goto _)) v (mem [] prev h) = _
      rw [emit_run]; rfl
    obtain ⟨u,r⟩ := ih (by omega) ((bits 0).reverse++prev) v
    refine ⟨u,?_⟩
    simpa only [List.replicate_succ,List.flatMap_cons,List.reverse_append,List.append_assoc,Nat.one_add] using BlockMap.runs_join (BlockMap.runs_step first) r

theorem restore (rem out hdr : List UInt8) (len : hdr.length=16) (v : State) :
    BlockMap.Runs program.tm (cfg .drain v out rem hdr.reverse) (haltList program.tm (hdr++(rem.reverse++out))) (rem.length+1) := by
  induction rem generalizing out v with
  | nil =>
    apply BlockMap.runs_step
    apply congrArg some
    simp only [Program.tm,program,TM2.stepAux,mem,List.head?_nil,List.tail_nil,Option.isSome_none,Bool.cond_false,List.reverse_nil,List.nil_append]
    erw [set_saved]
    let k : Code := .load (fun _ => none) .halt
    have run := unstash hdr.reverse [] out none k (fun _ _ _ => rfl)
    rw [List.length_reverse,len,List.reverse_reverse,List.append_nil] at run
    refine run.trans ?_
    apply congrArg (TM2.Cfg.mk _ _); funext j; cases j <;> simp [mem]
  | cons b bs ih =>
    have first : program.tm.step (cfg .drain v out (b::bs) hdr.reverse) = some (cfg .drain (some b) (b::out) bs hdr.reverse) := by
      apply congrArg some
      change ⟨some .drain,some b,Function.update (Function.update (mem out (b::bs) hdr.reverse) .saved bs) .io (b::out)⟩ = (cfg .drain (some b) (b::out) bs hdr.reverse : program.tm.Cfg)
      erw [set_saved,set_io]; rfl
    simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons,Nat.one_add] using
      BlockMap.runs_join (BlockMap.runs_step first) (ih (b::out) (some b))

theorem time (hdr bs : List UInt8) (len : hdr.length=16) : Nonempty (TM2OutputsInTime program.tm (hdr++bs)
    (some (hdr++(bs.flatMap bits ++ fill bs))) (9*(bs.length+pad bs.length)+4)) := by
  let start : Code := .load (fun _ => none) (.goto fun _ => .read 0)
  have first := stash hdr bs [] [] none start (fun _ _ _ => rfl)
  rw [len,List.append_nil] at first
  have atStart : initList program.tm (hdr++bs) = cfg .init none (hdr++bs) [] [] := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; cases k <;> rfl
  have beginRun : program.tm.step (cfg .init none (hdr++bs) [] []) = some (cfg (.read 0) none bs [] hdr.reverse) := congrArg some first
  obtain ⟨u,readRun⟩ := read_bytes 0 bs [] hdr.reverse none
  simp only [Fin.val_zero,Nat.zero_add,List.append_nil] at readRun
  obtain ⟨v,padRun⟩ := zeros (pad bs.length) (Nat.mod_lt _ (by decide)) (bs.flatMap bits).reverse hdr.reverse u
  let rem := (fill bs).reverse ++ (bs.flatMap bits).reverse
  have last := restore rem [] hdr len v
  simp only [rem,List.reverse_append,List.reverse_reverse,List.append_nil] at last
  have all := BlockMap.runs_join (BlockMap.runs_join (BlockMap.runs_join (BlockMap.runs_step beginRun) readRun) padRun) last
  refine ⟨{steps:=1+(bs.length+1)+(pad bs.length+1)+(rem.length+1),evals_in_steps:=?_,steps_le_m:=?_}⟩
  · rw [atStart]; exact all
  · have size (xs : List UInt8) : (xs.flatMap bits).length = xs.length*8 := SeededKeyMatrix.uniform_length _ _ 8 (fun _ => List.length_ofFn)
    simp only [rem,fill,List.length_append,List.length_reverse,size,List.length_replicate]; omega

set_option maxRecDepth 8192 in
theorem cost : controlSize program.tm ≤ 9000 := by
  have stmt (j : Label) : statementSize program.tm (program.code j) ≤ 40 := by
    cases j with
    | init | drain => decide
    | read i => change 12 ≤ 40; decide
    | pad i =>
      by_cases h : i.val = 0
      · simp only [program,dite_eq_left h]; decide
      · simp only [program,dite_eq_right h]; change 9 ≤ 40; decide
  have tot := Finset.sum_le_sum (s:=Finset.univ) (fun j _ => stmt j)
  have labelCount : Fintype.card Label = 194 := by decide
  have stackCount : Fintype.card Stack = 3 := by decide
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [program_control]
  simp only [State,Fintype.card_option,bytes,labelCount,stackCount]
  simp only [Finset.sum_const,Finset.card_univ,labelCount,nsmul_eq_mul] at tot
  omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestWire
