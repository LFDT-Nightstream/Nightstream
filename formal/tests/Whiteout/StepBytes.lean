import tests.Whiteout.LawNonce
import tests.Whiteout.BindingReplay

/-! # The sigma oracle's commitment and nonce bytes -/

namespace Whiteout.StepBytes
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.FiatShamir
noncomputable section

run_cmd do
  for m in [`PrivateInput,`LawNonce,`BindingSponge,`BindingMasked,`BindingPrefix,`BindingReplay] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `residualCommitment (ns ++ `residual) :: s.openDecls }

private abbrev Header := Blob × Opening.Pad × Slots E × Blob × Chunk 3 × Opening.Octets 8

private def addr (a : Header) (fm : Digest) (n : Nonce) : FiatShamir.Prefix :=
  (a.1,a.2.1,a.2.2.1,a.2.2.2.1,a.2.2.2.2.1,a.2.2.2.2.2,fm,n)

private def header (c : Packet.Claim) : Header :=
  let p := c.body.payload
  (c.body.outer.witnessCommitment.val,p.pads,c.body.wire,p.maskedPrefix,
    p.maskedAuxiliary,p.sigma.rhoNonce)

private theorem claim_address (c : Packet.Claim) :
    address c = addr (header c) c.body.payload.sigma.first c.body.payload.sigma.attempt := rfl

private def candidate (fm : Digest) (n : Nonce) : Bytes :=
  (word.vector 32).encode fm ++ n.val

private theorem layout (fm : Digest) (n : Nonce) :
    candidate fm n = (List.ofFn fun i => wordBytes 8 (fm i).val).flatten ++ n.val ∧
    (candidate fm n).length = 288 := by
  refine ⟨rfl,?_⟩
  rw [candidate,List.length_append,(word.vector 32).size,n.property]
  rfl

private theorem unique {f g : Digest} {m n : Nonce} :
    candidate f m = candidate g n ↔ f = g ∧ m = n := by
  let codec := (word.vector 32).pair (byteVector 32)
  constructor
  · intro h
    have a := (codec.canonical (candidate g n) (f,m)).mpr h
    have b := (codec.canonical (candidate g n) (g,n)).mpr rfl
    exact Prod.mk.inj (Option.some.inj (a.symm.trans b))
  · rintro ⟨rfl,rfl⟩
    rfl

private theorem addr_eq {a b : Header} {f g : Digest} {m n : Nonce} :
    addr a f m = addr b g n ↔ a = b ∧ candidate f m = candidate g n := by
  rcases a with ⟨_,_,_,_,_,_⟩
  rcases b with ⟨_,_,_,_,_,_⟩
  simp only [addr,unique,Prod.mk.injEq,and_assoc]

private theorem fold_eq {A : Type} {f g : A → ℕ → A} {n : ℕ} {x : A}
    (eq : ∀ i, i < n → ∀ v, f v i = g v i) :
    (List.range n).foldl f x = (List.range n).foldl g x := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [List.range_succ,List.foldl_append,List.foldl_cons,List.foldl_nil]
    rw [ih (fun i hi => eq i (by omega)),eq n (by omega)]

private theorem separate (fm : Digest) (n : Nonce) (s : Sponge) :
    append (candidate fm n) s = append n.val (append ((word.vector 32).encode fm) s) := by
  let bs := (word.vector 32).encode fm
  have hw : bs.length = 256 := (word.vector 32).size fm
  have hn : n.val.length = 32 := n.property
  have first (i : ℕ) (hi : i < 32) :
      Keccak.loadLane (bs ++ n.val).toArray (8*i) = Keccak.loadLane bs.toArray (8*i) := by
    apply fold_eq (n := 8)
    intro j hj v
    simp only [getElem!_def,List.getElem?_toArray,
      List.getElem?_append_left (show 8*i+j < bs.length by omega)]
  have last (i : ℕ) :
      Keccak.loadLane (bs ++ n.val).toArray (8*(32+i)) = Keccak.loadLane n.val.toArray (8*i) := by
    apply fold_eq (n := 8)
    intro j hj v
    simp only [getElem!_def,List.getElem?_toArray,
      List.getElem?_append_right (show bs.length ≤ 8*(32+i)+j by omega),
      show 8*(32+i)+j-bs.length = 8*i+j by omega]
  change append (bs ++ n.val) s = append n.val (append bs s)
  delta append
  norm_num only [List.size_toArray,List.length_append,hw,hn,ite_false]
  rw [show 36 = 32+4 from rfl,List.range_add,List.foldl_append,List.foldl_map]
  let step (bytes : Bytes) (c : AkitaOrdinaryChild.Cursor) (i : ℕ) :=
    c.word (Keccak.loadLane bytes.toArray (8*i))
  have eq : (List.range 32).foldl (step (bs ++ n.val)) (Sponge.cursor s) =
      (List.range 32).foldl (step bs) (Sponge.cursor s) := by
    apply fold_eq
    intro i hi c
    simp only [step,first i hi]
  dsimp only [step] at eq
  simp only [eq,last]

private def pre (a : Header) (point : Chunk 20) (cm : Digest) (s : Sponge) :
    Option (Chunk 11 × Sponge) := do
  let s := append (createSeed.val ++ wordBytes 8 25256) s
  let s := append ((word.vector 32).encode a.2.1.2 ++ (word.vector 32).encode cm) s
  let s := fields (List.ofFn point).reverse s
  let s := append (AkitaRootSponge.frame "akita/zk-sigma/v4".toUTF8.toList) s
  draw 11 (← grind 4 a.2.2.2.2.2 s)

private theorem sigma_eq (a : Header) (fm : Digest) (n : Nonce) (point : Chunk 20)
    (cm : Digest) (s : Sponge) :
    sigmaState (addr a fm n) point cm s =
      (pre a point cm s).map (Prod.map id (append (candidate fm n))) := by
  delta sigmaState pre
  simp only [Option.bind_eq_bind,Option.map_eq_bind,Option.bind_assoc,Function.comp_def]
  rfl

private def ready (p : Profile) (reg : Adapter.Registration) (a : Header) : Option Started := do
  let base := addr a 0 ⟨List.replicate 32 0,by decide⟩
  let t ← app reg base
  let witness ← group a.1.2.val
  let (cut,s) ← beforeSigma p reg base t witness
  let cm ← residualCommitment cut a.2.2.2.1.2.val
  guard (cm = LayerWire.child (PathWire.cut (Cut.path cut)))
  let (rho,s) ← pre a (Cut.point cut) cm s
  return Started.mk t witness cut cm rho s

private def commit (bs : Bytes) (u : Started) : Started :=
  Started.mk (Started.trace u) (Started.witness u) (Started.cut u) (Started.cm u) (Started.rho u)
    (append bs (Started.state u))

private theorem setup_eq (p : Profile) (bs : Bytes) (u : Started) :
    setupOf p (commit bs u) = setupOf p u := rfl

private theorem start_eq (p : Profile) (reg : Adapter.Registration) (a : Header)
    (fm : Digest) (n : Nonce) :
    start p reg (addr a fm n) = (ready p reg a).map (commit (candidate fm n)) := by
  delta start ready
  simp only [sigma_eq,Option.bind_eq_bind,Option.map_eq_bind,Option.bind_assoc,
    Function.comp_def,pure,Option.bind_some]
  rfl

private theorem failed (p : Profile) (reg : Adapter.Registration) (a : Header)
    (fm : Digest) (n : Nonce) :
    start p reg (addr a fm n) = none ↔ ready p reg a = none := by
  rw [start_eq,Option.map_eq_none_iff]

private theorem succeeded (p : Profile) (reg : Adapter.Registration) (a : Header)
    (fm : Digest) (n : Nonce) (v : Started) :
    start p reg (addr a fm n) = some v ↔
    ∃ u, ready p reg a = some u ∧ commit (candidate fm n) u = v := by
  rw [start_eq,Option.map_eq_some_iff]

private def probe (s : Sponge) (bs : Bytes) := squeeze (append bs s)

private theorem oracle_eq {p : Profile} {reg : Adapter.Registration} {a : Header} {u : Started}
    (h : ready p reg a = some u) (fm : Digest) (n : Nonce) :
    actualOracle p reg (some (addr a fm n)) =
      ((probe (Started.state u) (candidate fm n)).map Prod.fst).getD emptyReply := by
  delta actualOracle
  simp only [start_eq,h,Option.map_some,Option.bind_some]
  rfl

private theorem tape_length (k : ℕ) (s : Sponge) :
    (squeezeWords k s).1.flatten.length = 8*k := by
  induction k generalizing s with
  | zero => rfl
  | succ k ih =>
    change ((pull s).1 ++ (squeezeWords k (pull s).2).1.flatten).length = _
    have len : (pull s).1.length = 8 := length_wordBytes 8 _
    rw [List.length_append,len,ih]
    omega

private def tape (s : Sponge) : Reply :=
  ⟨(squeezeWords 3 s).1.flatten,tape_length 3 s⟩

private theorem squeezed (s : Sponge) :
    squeeze s = some (tape s,(squeezeWords 3 s).2) := by
  change ((byteVector 24).decode (squeezeWords 3 s).1.flatten).bind
    (fun r => some (r,(squeezeWords 3 s).2)) = _
  exact Option.bind_eq_some_iff.mpr ⟨tape s,((byteVector 24).canonical _ _).mpr rfl,rfl⟩

private theorem query {p : Profile} {reg : Adapter.Registration} {a : Header} {u : Started}
    (h : ready p reg a = some u) (fm : Digest) (n : Nonce) :
    let s := append n.val (append ((word.vector 32).encode fm) (Started.state u))
    actualOracle p reg (some (addr a fm n)) = tape s ∧
    (start p reg (addr a fm n)).bind sampled = some (tape s,(squeezeWords 3 s).2) := by
  dsimp only
  rw [oracle_eq h,start_eq,h,Option.map_some,Option.bind_some]
  change ((squeeze (append (candidate fm n) (Started.state u))).map Prod.fst).getD emptyReply = _ ∧
    squeeze (append (candidate fm n) (Started.state u)) = _
  rw [separate,squeezed]
  exact ⟨rfl,rfl⟩

end
end Whiteout.StepBytes
