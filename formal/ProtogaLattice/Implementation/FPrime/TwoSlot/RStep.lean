import ProtogaLattice.Implementation.FPrime.TwoSlot.Transition
import ProtogaLattice.Implementation.FPrime.TwoSlot.AccVerifier
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR

/-!
# The step circuit of variant R over a fold verifier of its kind, as a formal circuit

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
step circuit of variant R is the two-slot step circuit (`Implementation.FPrime.TwoSlot.Transition`)
with the side state of `Spec.IVC.Scheme.TwoSlotR`: its guards, its fold and its checks are the
two-slot circuit's, and its two state hashes absorb the side state's 26 elements after the
two-slot scheme's.

The circuit holds each kind's side state on 13 columns: the pending digest, the flag of the
accumulator digest, the accumulator digest and the export digest. Its bit `prev` selects the side
state of the kind of the fresh instance. Definitions only;
`Proofs.FPrime.TwoSlot.RStepGadgets` proves their meaning.

* `sidePend`, `sideFlag`, `sideHacc`, `sideExp`, `sideOf`, `sideElems`: a kind's side state on 13
  places, and both kinds' in the state hash's order.
* `RConsts`, `sideInit`: the tags of the four hashes with the digests of the empty lists, and a
  kind's side state before any fold.
* `digestFC`, `chainFC`: a hash to 4 elements, and the digest of a list by appending.
* `rStateHashFC`, `rHashCoreFC`: the state hash with the side state's elements, and the step's
  two state hashes.
* `wfFC`: the flag is a bit and an absent accumulator digest is zero.
* `StmtForms`, `SideGadget`: the statement a fold exports on forms, and what the step circuit
  asks of its kind's update of the selected side state.
* `rSideFC`: the selected side state, the pending digest with the fresh instance's public input
  appended, the kind's update, and both kinds' side state after the step.
* `rStepFC`: **the step circuit of variant R**.
* `lightMidFC`: the light kind's update, with no rows.
* `refreshCoreFC`: **the refresh kind's update without a check of a certificate**: the chain
  digest of public inputs, the digests of an old and a new accumulator, the export digest, the
  two checks of `VariantR.RefreshChecks`, and then the rows of a circuit `V`.
* `kindTag`, `kindCap`: the transcript's tag of a kind's certificates, and on forms.
* `refreshMidFC`: **the deployed refresh kind's update**: `refreshCoreFC` on a certificate's
  parts, with the compiled verifier on the certificate as `V`, at the tag of the kind that the
  circuit's bit names.
* `certRaw`, `certOf`: a certificate on columns as the compiled verifier's input.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

/-! ## A kind's side state on 13 places -/

section Side

variable {α : Type}

/-- The pending digest of a kind's side state. -/
def sidePend (v : Fin 13 → α) : Fin 4 → α :=
  fun j => v ⟨j.val, by omega⟩

/-- The flag of a kind's accumulator digest. -/
def sideFlag (v : Fin 13 → α) : α :=
  v ⟨4, by omega⟩

/-- A kind's accumulator digest. -/
def sideHacc (v : Fin 13 → α) : Fin 4 → α :=
  fun j => v ⟨5 + j.val, by omega⟩

/-- A kind's export digest. -/
def sideExp (v : Fin 13 → α) : Fin 4 → α :=
  fun j => v ⟨9 + j.val, by omega⟩

/-- A kind's side state from its parts. -/
def sideOf (pend : Fin 4 → α) (flag : α) (hacc exp : Fin 4 → α) : Fin 13 → α := fun j =>
  if h : j.val < 4 then pend ⟨j.val, h⟩
  else if j.val = 4 then flag
  else if h' : j.val < 9 then hacc ⟨j.val - 5, by omega⟩
  else exp ⟨j.val - 9, by omega⟩

/-- Both kinds' side states in the state hash's order: the pending digests, the accumulator
digests with their flags, and the export digests, each light then refresh. -/
def sideElems (L R : Fin 13 → α) : List α :=
  List.ofFn (sidePend L) ++ List.ofFn (sidePend R) ++ (sideFlag L :: List.ofFn (sideHacc L)) ++
    (sideFlag R :: List.ofFn (sideHacc R)) ++ List.ofFn (sideExp L) ++ List.ofFn (sideExp R)

end Side

/-- The tags of variant R's four hashes, the pending digest of the empty list, and each kind's
export digest of the empty list. -/
structure RConsts where
  pend : Fin Q × Fin Q
  acc : Fin Q × Fin Q
  exp : Fin Q × Fin Q
  state : Fin Q × Fin Q
  pnone : Fin 4 → Fin Q
  enone : Slots (Fin 4 → Fin Q)

/-- A kind's side state before any fold: the digests of the empty lists and no accumulator. -/
def sideInit (T : RConsts) (k : CircuitKind) : Fin 13 → Fin Q :=
  sideOf T.pnone 0 (fun _ => 0) (T.enone.get k)

/-- Constants as forms. -/
def constForms {n : ℕ} (v : Fin n → Fin Q) : Fin n → Lin Q :=
  fun j => Lin.ofConst (v j)

/-! ## Digests -/

/-- The hash of `xs` under `tag` to 4 elements. -/
def digestFC (tag : Fin Q × Fin Q) (xs : List (Lin Q)) : FormalCircuit Q (Fin 4 → Lin Q) :=
  (hashFC (rootForms tag) xs 4).mapOut fun o j => o.getD j 0

/-- The digest of a list from the digest `d` of the list before: for each member in turn, the
hash of the flag `1`, the digest so far and the member. -/
def chainFC (tag : Fin Q × Fin Q) :
    (Fin 4 → Lin Q) → List (List (Lin Q)) → FormalCircuit Q (Fin 4 → Lin Q)
  | d, [] => FormalCircuit.pureFC d
  | d, x :: xs =>
    (digestFC tag (Lin.ofConst 1 :: (List.ofFn d ++ x))).andThen fun d' => chainFC tag d' xs

/-! ## The state hash -/

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

variable (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- The state hash of variant R under `tag`: `stateHashFC`'s elements, then `side`. -/
def rStateHashFC (tag : Fin Q × Fin Q) (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q)
    (z0 z : Fin X.zw → Lin Q) (p d d' : Lin Q) (dig dig' : Fin 4 → Lin Q) (prev : Lin Q)
    (side : List (Lin Q)) : FormalCircuit Q (List (Lin Q)) :=
  (pickFC p dig dig').andThen fun gl =>
  (pickFC p dig' dig).andThen fun gr =>
  (selectCircuit p d' d).andThen fun dl =>
  (selectCircuit p d d').andThen fun dr =>
  hashFC (rootForms tag) (stateForms keys i z0 z ⟨gl, gr⟩ prev ⟨dl, dr⟩ ++ side) X.w

variable {X} {kind : CircuitKind}

variable (X) (G : FoldGadget X kind)

/-- The step's two state hashes in variant R: `hashCoreFC` with the side state's elements
`side` in `h_i` and `side'` in `x`. -/
def rHashCoreFC (tag : Fin Q × Fin Q) (inp : In G) (zf : Lin Q) (dig dig' : List (Lin Q))
    (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (side side' : List (Lin Q)) :
    FormalCircuit Q (List (Lin Q) × List (Lin Q)) :=
  (rStateHashFC X tag inp.keys inp.iter inp.z0 inp.zi inp.prev inp.depth inp.idle
    (fun j => dig.getD j 0) (fun j => dig'.getD j 0) inp.prev side).andThen fun hi =>
  (laneAccDigestFC X.params U').andThen fun dign =>
  (pickFC (Lin.ofConst 1 - zf) (initDigest X) fun j => dig'.getD j 0).andThen fun dign' =>
  (selectCircuit (Lin.ofConst 1 - zf) (G.next inp.depth) 0).andThen fun dn =>
  (selectCircuit (Lin.ofConst 1 - zf) inp.idle 0).andThen fun dn' =>
  (rStateHashFC X tag inp.keys (inp.iter + Lin.ofConst 1) inp.z0 inp.zNext inp.prev dn dn'
    (fun j => dign.getD j 0) dign'
    (Lin.smul (LaneTwoSlotIVC.kindElem kind) (Lin.ofConst 1 - zf)) side').mapOut fun xo => (hi, xo)

/-! ## The side state -/

/-- A kind's side state is well formed: its flag is a bit, and its accumulator digest is zero
when the flag is not `1`. -/
def wfFC (v : Fin 13 → Lin Q) : FormalCircuit Q Unit :=
  (bitCircuit (sideFlag v)).andThen fun _ =>
  (forFC () fun j : Fin 4 =>
    condEqCircuit (Lin.ofConst 1 - sideFlag v) (sideHacc v j) 0).mapOut fun _ => ()

/-- The statement that a fold exports, on forms: three digests. -/
structure StmtForms where
  pend : Fin 4 → Lin Q
  old : Fin 4 → Lin Q
  new : Fin 4 → Lin Q

/-- Every form of the statement depends only on the columns below `m`. -/
def StmtForms.DependsBelow (S : StmtForms) (m : ℕ) : Prop :=
  (∀ j, (S.pend j).DependsBelow m) ∧ (∀ j, (S.old j).DependsBelow m) ∧
    ∀ j, (S.new j).DependsBelow m

/-- The statement's digests at `env`. -/
def StmtForms.eval (S : StmtForms) (env : Env Q) : RStmt Q :=
  ⟨fun j => (S.pend j).eval env, fun j => (S.old j).eval env, fun j => (S.new j).eval env⟩

/-- What the step circuit of variant R asks of its kind's update of the selected side state.
`forms` are the kind's own inputs on `width` columns, with the coordinates `coord` of a value.
`fc F p e sel pa` is the update on the inputs `F`, the bit `p` of the kind of the fresh instance,
the enabling `e`, the selected side state `sel` and the pending digest `pa` with the fresh
instance's public input appended: its results are the selected side state after the fold and the
statement the fold exports. -/
structure SideGadget where
  Val : Type
  Form : Type
  width : ℕ
  coord : Val → ℕ → Fin Q
  forms : ℕ → Form
  Depends : Form → ℕ → Prop
  fc : Form → Lin Q → Lin Q → (Fin 13 → Lin Q) → (Fin 4 → Lin Q) →
    FormalCircuit Q ((Fin 13 → Lin Q) × StmtForms)
  depends : ∀ c, Depends (forms c) (c + width)
  mono : ∀ F m m', Depends F m → m ≤ m' → Depends F m'
  assumptions : ∀ {F p e sel pa m}, Depends F m → p.DependsBelow m → e.DependsBelow m →
    (∀ j, (sel j).DependsBelow m) → (∀ j, (pa j).DependsBelow m) →
      (fc F p e sel pa).Assumptions m ∧
        (∀ j, (((fc F p e sel pa).main.output m).1 j).DependsBelow
          ((fc F p e sel pa).main.next m)) ∧
        ((fc F p e sel pa).main.output m).2.DependsBelow ((fc F p e sel pa).main.next m)

/-- **The side state's rows**, for the bit `p` of the kind of the fresh instance with the public
input `xu`, the enabling `e` and both kinds' side states `sL` and `sR`: both are well formed; the
selected one; the pending digest with `xu` appended; the kind's update `M`; and each kind's side
state after the step, which is the initial one when `e = 0`. Its results are the two side states
after the step and the exported statement. -/
def rSideFC {n : ℕ} (T : RConsts) (M : SideGadget) (p e : Lin Q) (xu : Fin n → Lin Q)
    (sL sR : Fin 13 → Lin Q) (F : M.Form) :
    FormalCircuit Q ((Fin 13 → Lin Q) × (Fin 13 → Lin Q) × StmtForms) :=
  (wfFC sL).andThen fun _ =>
  (wfFC sR).andThen fun _ =>
  (pickFC p sL sR).andThen fun sel =>
  (digestFC T.pend (Lin.ofConst 1 :: (List.ofFn (sidePend sel) ++ List.ofFn xu))).andThen fun pa =>
  (M.fc F p e sel pa).andThen fun mo =>
  (pickFC p mo.1 sL).andThen fun nL =>
  (pickFC p sR mo.1).andThen fun nR =>
  (pickFC e (constForms (sideInit T .light)) nL).andThen fun oL =>
  (pickFC e (constForms (sideInit T .refresh)) nR).mapOut fun oR => (oL, oR, mo.2)

/-- **The step circuit of variant R** of `kind` over its fold verifier `G` and its update `M` of
the side state: the two-slot circuit's guards and fold, the side state's rows, the two state
hashes with the side state's elements, and the two-slot circuit's checks. Its results are the
two-slot circuit's outputs and the exported statement. -/
def rStepFC (T : RConsts) (M : SideGadget) (inp : In G) (sL sR : Fin 13 → Lin Q) (F : M.Form) :
    FormalCircuit Q (Out X × StmtForms) :=
  (guardsFC X G inp).andThen fun zf =>
  (foldFC X G inp zf).andThen fun f =>
  (rSideFC T M inp.prev (Lin.ofConst 1 - zf) inp.xu sL sR F).andThen fun sd =>
  (rHashCoreFC X G T.state inp zf f.1 f.2.1 f.2.2 (sideElems sL sR)
    (sideElems sd.1 sd.2.1)).andThen fun hx =>
  (checksFC X G inp zf hx.1 hx.2).mapOut fun _ =>
    (⟨inp.zNext, f.2.2, fun j => hx.2.getD j 0⟩, sd.2.2)

/-! ## The light kind's update -/

/-- The light kind's update of the selected side state: the pending digest takes the fresh
instance's public input and nothing else changes. It has no rows, and its statement is zero. -/
def lightMidFC (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    FormalCircuit Q ((Fin 13 → Lin Q) × StmtForms) :=
  FormalCircuit.pureFC
    (sideOf pa (sideFlag sel) (sideHacc sel) (sideExp sel), ⟨fun _ => 0, fun _ => 0, fun _ => 0⟩)

/-! ## The refresh kind's update -/

/-- **The refresh kind's update of the selected side state without a check of a certificate**,
on public inputs `xs`, an old accumulator `old` and a new one `new`: the chain digest `cd` of the
public inputs, the digests `ho` and `hn` of the two accumulators, and the export digest with the
statement `(cd, ho, hn)` appended. When `e ≠ 0`, `cd` is the pending digest `pa`, and `ho` is the
selected accumulator digest if its flag is set. The rows of `V` come last. Its results are the
side state with the empty pending digest, the accumulator digest `hn` and the new export digest,
and the statement. -/
def refreshCoreFC {w κ' d m' ν : ℕ} (T : RConsts) (xs : Fin w → Fin κ' → Lin Q)
    (old new : AccInstForms d m' κ' ν) (V : FormalCircuit Q Unit) (p e : Lin Q)
    (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    FormalCircuit Q ((Fin 13 → Lin Q) × StmtForms) :=
  (chainFC T.pend (constForms T.pnone) ((List.ofFn xs).map List.ofFn)).andThen fun cd =>
  (digestFC T.acc (List.ofFn old.root ++ old.claim.enc)).andThen fun ho =>
  (digestFC T.acc (List.ofFn new.root ++ new.claim.enc)).andThen fun hn =>
  (digestFC T.exp (Lin.ofConst 1 :: p :: (List.ofFn (sideExp sel) ++
    (List.ofFn cd ++ (List.ofFn ho ++ List.ofFn hn))))).andThen fun ex =>
  (forFC () fun j : Fin 4 => condEqCircuit e (cd j) (pa j)).andThen fun _ =>
  (selectCircuit e (sideFlag sel) 0).andThen fun ef =>
  (forFC () fun j : Fin 4 => condEqCircuit ef (ho j) (sideHacc sel j)).andThen fun _ =>
  V.mapOut fun _ =>
    (sideOf (constForms T.pnone) (Lin.ofConst 1) hn ex, ⟨cd, ho, hn⟩)

section Refresh

attribute [local instance] fact_five_lt_v1

variable [Fact (TowerNonSquare Q r)] {m' κ' k' ν lam l₂ sp tq ρ : ℕ}
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m' κ' k' ν lam l₂ sp tq ρ}

/-- **The transcript's tag of a kind's certificates**: `τ` with the kind's element `a` added to
its last capacity element. -/
def kindTag (τ : Fin 4 → ZMod Q) (a : Fin Q) : Fin 4 → ZMod Q :=
  fun j => if j = 3 then τ j + toZ a else τ j

/-- `kindTag` on forms, with the kind's element on the form `p`. It adds no row. -/
def kindCap (τ : Fin 4 → ZMod Q) (p : Lin Q) : Fin 4 → Lin Q :=
  fun j => if j = 3 then Lin.ofConst (ofZ (τ j)) + p else Lin.ofConst (ofZ (τ j))

/-- **The refresh kind's update of the selected side state**, on a certificate `I`:
`refreshCoreFC` on the certificate's public inputs, its first old and its new accumulator, with
the compiled verifier's rows on the certificate last. The verifier's transcript starts from the
tag of the kind that the bit `p` names (`kindCap`). So the compiled verifier of that kind accepts
the certificate whose statement the update exports. -/
def refreshMidFC (T : RConsts) (A : AccArities Z) (η₀ : Fq4 Q r) (hold : 0 < l₂)
    (I : AccVerifierIn Z) (p e : Lin Q) (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    FormalCircuit Q ((Fin 13 → Lin Q) × StmtForms) :=
  refreshCoreFC T I.xs (I.olds ⟨0, hold⟩) I.new (accVerifierFC (kindCap Z.tag p) A η₀ I) p e sel
    pa

/-- An element of `K` on its four coordinates' columns. -/
def kRaw : Slot (Fin 4 → Fin Q) (Fin 4 → Lin Q) :=
  linSlot.vec 4

/-- The form of `K` with the coordinates `f`. -/
def kOfVec (f : Fin 4 → Lin Q) : KLin Q :=
  ⟨⟨f 0, f 1⟩, ⟨f 2, f 3⟩⟩

/-- A claim on columns: `α`, `µ`, `τ`, `x`, `η`. -/
def claimRaw (m κ ν : ℕ) :=
  (kRaw.vec ν).pair (kRaw.pair ((kRaw.vec m).pair ((kRaw.vec κ).pair kRaw)))

/-- An accumulator's instance on columns: the root, then the claim. -/
def instRaw (d m κ ν : ℕ) :=
  (linSlot.vec d).pair (claimRaw m κ ν)

variable (Z) in
/-- **A certificate on columns**, in the order of `AccVerifierIn`: the statement, the new
accumulator's instance and the proof. -/
def certRaw :=
  ((linSlot.vec κ').vec Z.fresh.width).pair ((linSlot.vec Z.fresh.digest).pair
    (((instRaw Z.acc.digest m' κ' ν).vec l₂).pair ((instRaw Z.acc.digest m' κ' ν).pair
    ((kRaw.vec Z.fresh.width).pair (((kRaw.vec (Z.step.roundDegree + 1)).vec lam).pair
    (kRaw.pair (((kRaw.vec 3).vec ν).pair (((linSlot.vec Z.fresh.width).vec tq).pair
    (((((linSlot.vec Z.fresh.digest).vec Z.fresh.arity).vec Z.freshHeight).vec tq).pair
    ((((linSlot.vec Z.acc.width).vec l₂).vec tq).pair
    (((((linSlot.vec Z.acc.digest).vec Z.acc.arity).vec Z.accHeight).vec l₂).vec tq)))))))))))

/-- A claim's forms from its columns' forms. -/
def claimOf {m κ ν : ℕ}
    (c : (Fin ν → Fin 4 → Lin Q) × (Fin 4 → Lin Q) × (Fin m → Fin 4 → Lin Q) ×
      (Fin κ → Fin 4 → Lin Q) × (Fin 4 → Lin Q)) : AccClaimForms m κ ν :=
  ⟨fun i => kOfVec (c.1 i), kOfVec c.2.1, fun i => kOfVec (c.2.2.1 i),
    fun i => kOfVec (c.2.2.2.1 i), kOfVec c.2.2.2.2⟩

/-- An accumulator instance's forms from its columns' forms. -/
def instOf {d m κ ν : ℕ}
    (a : (Fin d → Lin Q) × (Fin ν → Fin 4 → Lin Q) × (Fin 4 → Lin Q) × (Fin m → Fin 4 → Lin Q) ×
      (Fin κ → Fin 4 → Lin Q) × (Fin 4 → Lin Q)) : AccInstForms d m κ ν :=
  ⟨a.1, claimOf a.2⟩

variable (Z) in
/-- **The compiled verifier's input from a certificate's columns**, the first at column `c`. -/
def certOf (c : ℕ) : AccVerifierIn Z :=
  let b := (certRaw Z).forms c
  ⟨b.1, b.2.1, fun i => instOf (b.2.2.1 i), instOf b.2.2.2.1,
    fun j => kOfVec (b.2.2.2.2.1 j), fun j d => kOfVec (b.2.2.2.2.2.1 j d),
    kOfVec b.2.2.2.2.2.2.1, fun j d => kOfVec (b.2.2.2.2.2.2.2.1 j d), b.2.2.2.2.2.2.2.2.1,
    b.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2.2⟩

end Refresh

end ProtogaLattice.Exec.Circuit.TwoSlotStep
