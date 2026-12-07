import ProtogaLattice.Implementation.IVC.Verifier.Key.Columns.ColumnTerms

/-!
# Computing a local matrix coefficient from the entire serialized linear form
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyFormCoefficient

open Turing Protocols.IVC BytePipeline BytePolynomial ByteTime CompilerModel CompilerCCS

abbrev Form := Circuit.Lin Params.v1Modulus

def input (f : Form) := bits (linWords f)

def terms (f : Form) (c : ℕ) := (KeyTermHeader.records f).map (KeyColumnTerms.chosen c)

theorem selected_sum (xs : List KeyTermHeader.Pair) (c : ℕ) :
    (xs.map (KeyColumnTerms.chosen c)).sum = ((xs.filter fun t => t.1=c).map Prod.snd).sum := by
  induction xs with
  | nil => rfl
  | cons t xs ih =>
    by_cases eq : t.1=c <;> simp [eq,KeyColumnTerms.chosen,ih]

theorem value (f : Form) (c : ℕ) : (terms f c).sum = f.coeffAt c := by
  simp only [terms,KeyTermHeader.records,List.map_cons,List.sum_cons,selected_sum,Circuit.Lin.coeffAt,KeyColumnTerms.chosen]
  by_cases eq : c=0 <;> simp [eq,eq_comm]

theorem selected (c : ℕ) : Computes input (fun f => (terms f c).flatMap FieldMachine.packed) := by
  have h : Computes input (fun f => (KeyTermHeader.records f).flatMap KeyTermHeader.record) :=
    ⟨⟨KeyTermHeader.header⟩,3*Polynomial.X+3,fun f => by
      simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_ofNat]
      exact KeyTermHeader.run f⟩
  simpa only [terms,List.flatMap_map] using h.follow ((KeyColumnTerms.stream c).on KeyTermHeader.records)

def zeroBytes := (FieldMachine.packed 0).map (ByteProgram.Expr.const (n:=0))

theorem withZero : Computes (fun xs : List F => xs.flatMap FieldMachine.packed)
    (fun xs => FieldMachine.packed 0 ++ xs.flatMap FieldMachine.packed) := by
  have f := ByteProgram.feasible zeroBytes le_rfl (fun _ : List F => []) (fun xs => xs.flatMap FieldMachine.packed)
    (fun _ => FieldMachine.packed 0) (fun _ => rfl) (fun _ => by simp only [zeroBytes,List.map_map]; rfl)
  simpa only [List.nil_append] using fromFixed f

theorem sum_run : Computes (fun xs : List F => FieldMachine.packed 0 ++ xs.flatMap FieldMachine.packed)
    (fun xs => FieldMachine.packed xs.sum) := by
  obtain ⟨a,hc,run⟩ := KeyDigestRate.scalar
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨BlockFold.program a.program 64 64⟩,Polynomial.X+3,fun xs => ?_⟩
  have h := BlockFold.fold_time a.program 64 64 1 FieldMachine.packed FieldMachine.packed (fun b x => x+b)
    (fun _ => List.length_ofFn) (by decide) (fun _ => List.length_ofFn) (fun b x => run (x,b)) xs 0
  have folded (ys : List F) (v : F) : ys.foldl (fun b x => x+b) v = ys.sum+v := by
    induction ys generalizing v with
    | nil => simp
    | cons x ys ih => simp only [List.foldl_cons,ih,List.sum_cons]; ac_rfl
  rw [folded,add_zero] at h
  obtain ⟨r⟩ := h
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  have size : (xs.flatMap FieldMachine.packed).length = xs.length*64 :=
    SeededKeyMatrix.uniform_length _ _ 64 fun _ => List.length_ofFn
  simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat,List.length_append,size,FieldMachine.packed,List.length_ofFn]
  omega

theorem toWord : Computes FieldMachine.packed (fun x => MatrixReader.word x.val) := by
  refine ⟨⟨FieldCodec.program false⟩,Polynomial.C 260,fun x => ?_⟩
  have r := FieldCodec.unpack_time x []
  let run (xs ys : List UInt8) := Nonempty (TM2OutputsInTime (FieldCodec.program false).tm xs (some ys) 260)
  simp only [Polynomial.eval_C]
  change run (FieldMachine.packed x) (MatrixReader.word x.val)
  exact Eq.mp (congrArg₂ run (List.append_nil _) (List.append_nil _)) r

theorem machine (c : ℕ) : Computes input (fun f => MatrixReader.word (f.coeffAt c).val) := by
  have sum := (withZero.follow sum_run).on (fun f => terms f c)
  have result := ((selected c).follow sum).follow (toWord.on (fun f => (terms f c).sum))
  simpa only [value] using result

end ProtogaLattice.Exec.IVC.LaneCost.KeyFormCoefficient
