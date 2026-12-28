import scripts.Create.JointProgram

open CreateHistory.JointProgram

private def wireName (moveClock : Bool) : Wire → String
  | .active => "active"
  | .store => "store"
  | .isRam => "is_ram"
  | .localAddress => "local_address.clone()"
  | .read => "read.clone()"
  | .write => "write.clone()"
  | .stamp => if moveClock then "stamp" else "stamp.clone()"
  | .gap => if moveClock then "gap" else "gap.clone()"
  | .prior => "prior.clone()"
  | .romHigh => "pack(&local_address_bits[self.rom.len().ilog2() as usize..])"
  | .ramHigh => "pack(&local_address_bits[self.ram_words.ilog2() as usize..])"

private def expr (e : Expr) (nested := false) (moveClock := false) : String :=
  let binary := fun (x op y : String) =>
    let body := x ++ op ++ y
    if nested then "(" ++ body ++ ")" else body
  match e with
  | .one => "Affine::from(Fq::ONE)"
  | .zero => "Fq::ZERO"
  | .wire w => wireName moveClock w
  | .add x y => binary (expr x false moveClock) " + " (expr y true moveClock)
  | .sub x y => binary (expr x false moveClock) " - " (expr y true moveClock)

private def product (c : Constraint) : String :=
  s!"builder.assert_mul({expr c.a}, {expr c.b}, {expr c.c});"

private def record (r : Record) (base : String) (moveClock := false) : String :=
  s!"{base} + {expr r.stamp true moveClock} * Fq::reduce(WORD_STRIDE) + {expr r.value}"

private def slot := String.intercalate "\n" [
r#"    fn operation(
        &self,
        builder: &mut StepBuilder<Row>,
        bits: &mut impl Iterator<Item = Var>,
        prior: &Affine,
    ) -> (MemoryPort, Affine, Affine) {
        let [active, store, is_ram]: [Var; SLOT_FLAGS] =
            core::array::from_fn(|_| take_bit(builder, bits));
        let local_address_bits: Vec<_> = (0..self.local_bits())
            .map(|_| take_bit(builder, bits))
            .collect();
        let local_address = pack(&local_address_bits);
        let (read, read_bits) = take_word(builder, bits);
        let (write, write_bits) = take_word(builder, bits);
        let stamp = take_packed(builder, bits, self.stamp_bits);
        let gap = take_packed(builder, bits, self.stamp_bits);"#,
  String.intercalate "\n" (operation.map product),
r#"        let address = local_address.clone() + is_ram * Fq::reduce(self.rom.len() as u64);
        let prefix = address.clone() * Fq::reduce(self.address_stride);"#,
  s!"let target = {record target "prefix.clone()"};",
  s!"let source = {record source "prefix" true};",
r#"        (
            MemoryPort {
                active,
                store,
                is_ram,
                address,
                local_address,
                local_address_bits,
                read,
                read_bits,
                write,
                write_bits,
            },
            source,
            target,
        )
    }"#]

private def boundary :=
r#"    fn circuit_boundary(
        &self,
        builder: &mut StepBuilder<Row>,
        ram: &[Affine],
        app: &[Affine],
    ) -> [Affine; ROOT_WIDTH] {
        let commitment = circuit_digest(builder, RAM_DOMAIN, ram);
        circuit_digest(builder, COMMITTED_DOMAIN, &self.boundary_words(&commitment, app))
    }"#

private structure Code where
  text : String

private instance : Sub Code := ⟨fun a b => ⟨a.text ++ " - " ++ b.text⟩⟩
private instance : Add Code := ⟨fun a b => ⟨a.text ++ " + " ++ b.text⟩⟩

private def routingGate : String :=
  let (u, v) := switchGuard (α := Code) ⟨"a.clone()"⟩ ⟨"b.clone()"⟩ ⟨"left"⟩
  let other := switchOther (α := Code) ⟨"a"⟩ ⟨"b"⟩ ⟨"left"⟩
  s!"builder.assert_mul({u.text}, {v.text}, Fq::ZERO);\nlet right = {other.text};"

private def ordered : String :=
  let parts := linkWords #["prior.iter()"] #["initial"] "[steps]" #["terminal"]
  let args := parts[0]! ++ ".chain(" ++ parts[1]! ++ ").cloned()"
  let words := (parts.extract 2 parts.size).foldl (fun s p => s ++ ".chain(" ++ p ++ ")") args
  let (lhs, rhs) := selection (α := Code) ⟨"prior[i].clone()"⟩ ⟨"continuation[i].clone()"⟩ ⟨"input[i]"⟩
  String.intercalate "\n" [
r#"pub(super) fn link_words<T: Clone>(
    prior: &[T; ROOT_WIDTH],
    initial: &[T; ROOT_WIDTH],
    steps: T,
    terminal: [T; ROOT_WIDTH],
) -> Vec<T> {"#,
  words ++ ".collect()",
r#"}

fn ordered_output(
    builder: &mut StepBuilder<Row>,
    extra: &[Var],
    before: [Affine; ROOT_WIDTH],
    after: [Affine; ROOT_WIDTH],
) -> [Affine; ROOT_WIDTH] {
    let (prior, rest) = extra.split_at(ROOT_WIDTH);
    let (initial, bits) = rest.split_at(ROOT_WIDTH);
    let prior = core::array::from_fn(|i| Affine::from(prior[i]));
    let initial = core::array::from_fn(|i| Affine::from(initial[i]));
    for &bit in bits {
        builder.assert_mul(bit, bit, bit);
    }
    let index = pack(bits);
    let mut first = Affine::from(Fq::ONE) - bits[0];
    for &bit in &bits[1..] {
        first = builder.mul(first, Affine::from(Fq::ONE) - bit).into();
    }
    let continuation = circuit_digest(
        builder,
        LINK_DOMAIN,
        &link_words(&prior, &initial, index.clone(), before.clone()),
    );
    let input = builder.input_state();
    for i in 0..ROOT_WIDTH {"#,
  s!"builder.assert_mul(first.clone(), {lhs.text}, {rhs.text});",
r#"        builder.assert_mul(first.clone(), before[i].clone() - initial[i].clone(), Fq::ZERO);
    }
    circuit_digest(
        builder,
        LINK_DOMAIN,
        &link_words(&prior, &initial, index + Fq::ONE, after),
    )
}"#]

private def circuit :=
r#"    pub(super) fn generated_circuit(
        &self,
        application: impl FnOnce(&mut StepBuilder<Row>, &[Affine], &[Var], &[MemoryPort]) -> Vec<Affine>,
    ) -> Result<StepCircuit, JointMemoryError> {
        let mut builder = StepBuilder::new(Row, ROOT_WIDTH, self.private_inputs + ORDERED_WORDS);
        let private = builder.private_inputs();
        let (private, extra) = private.split_at(self.private_inputs);
        let (bit_inputs, fields) = private.split_at(self.bit_inputs);
        let (app_input_state, fields) = fields.split_at(self.app_state_width);
        let (app_input, route_inputs) = fields.split_at(self.app_input_width);
        let app_input_state: Vec<_> = app_input_state.iter().copied().map(Affine::from).collect();
        let mut bits = bit_inputs.iter().copied();

        let rom = self.rom.iter().map(|&value| Affine::from(word(value)));
        let initial_ram: Vec<_> = (0..self.ram_words)
            .map(|_| take_word(&mut builder, &mut bits).0)
            .collect();
        let initial = self.circuit_boundary(&mut builder, &initial_ram, &app_input_state);

        let mut sources = Vec::with_capacity(self.wires());
        let mut targets = Vec::with_capacity(self.slots + self.ram_words);
        sources.extend(
            rom.chain(initial_ram)
                .enumerate()
                .map(|(address, value)| value + self.cell_prefix(address)),
        );
        let mut ports = Vec::with_capacity(self.slots);
        let mut prior = Affine::default();
        for slot in 0..self.slots {
            let (port, source, target) = self.operation(&mut builder, &mut bits, &prior);
            if slot + 1 < self.slots {
                prior = builder.mul(prior + port.active, Fq::ONE).into();
            }
            ports.push(port);
            sources.push(source);
            targets.push(target);
        }
        let final_ram: Vec<_> = (0..self.ram_words)
            .map(|_| take_word(&mut builder, &mut bits).0)
            .collect();
        for (index, value) in final_ram.iter().cloned().enumerate() {
            let address = self.rom.len() + index;
            let stamp = take_packed(&mut builder, &mut bits, self.stamp_bits);
            targets.push(value + stamp * Fq::reduce(WORD_STRIDE) + self.cell_prefix(address));
        }
        assert!(bits.next().is_none(), "every declared bit input is checked");
        assert_routing(
            &mut builder,
            self.outputs(),
            &sources,
            targets,
            route_inputs,
        );

        let app_output = application(&mut builder, &app_input_state, app_input, &ports);
        if app_output.len() != self.app_state_width {
            return Err(JointMemoryError::AppOutputLength {
                expected: self.app_state_width,
                found: app_output.len(),
            });
        }
        let terminal = self.circuit_boundary(&mut builder, &final_ram, &app_output);
        let output = ordered_output(&mut builder, extra, initial, terminal);
        builder.finish(&output).map_err(JointMemoryError::Build)
    }"#

private def rust := String.intercalate "\n\n" [
  "// Generated by formal/scripts/joint_rust.lean from CreateHistory.JointProgram.",
  "use super::{Affine, Fq, JointMemoryError, JointMemoryShape, MemoryPort, ROOT_WIDTH, Row, SLOT_FLAGS, StepBuilder, StepCircuit, Var, Vec, WORD_BITS, WORD_STRIDE, circuit_digest, waksman, word};",
  String.intercalate "\n" [
    s!"pub(super) const ROM_DOMAIN: u64 = {Domain.rom.tag};",
    s!"pub(super) const COMMITTED_DOMAIN: u64 = {Domain.committed.tag};",
    s!"pub(super) const RAM_DOMAIN: u64 = {Domain.ram.tag};",
    s!"pub(super) const LINK_DOMAIN: u64 = {Domain.link.tag};"],
  s!"const ORDERED_WORDS: usize = {orderedWords};",
  s!"const ROUTE_TERM_CAP: usize = {routeTermCap};",
  "impl JointMemoryShape {", circuit, boundary, slot, "}", ordered,
r#"fn take_bit(builder: &mut StepBuilder<Row>, bits: &mut impl Iterator<Item = Var>) -> Var {
    let bit = bits.next().expect("shape counts each bit input");
    builder.assert_mul(bit, bit, bit);
    bit
}

fn take_word(
    builder: &mut StepBuilder<Row>,
    bits: &mut impl Iterator<Item = Var>,
) -> (Affine, [Var; WORD_BITS]) {
    let word_bits = core::array::from_fn(|_| take_bit(builder, bits));
    (pack(&word_bits), word_bits)
}

fn take_packed(
    builder: &mut StepBuilder<Row>,
    bits: &mut impl Iterator<Item = Var>,
    width: usize,
) -> Affine {
    (0..width)
        .map(|bit| (take_bit(builder, bits), Fq::reduce(1 << bit)))
        .collect()
}

fn pack(bits: &[Var]) -> Affine {
    bits.iter()
        .copied()
        .enumerate()
        .map(|(i, bit)| (bit, Fq::reduce(1 << i)))
        .collect()
}"#,
r#"fn assert_routing(
    builder: &mut StepBuilder<Row>,
    outputs: waksman::OutputMask,
    sources: &[Affine],
    targets: Vec<Affine>,
    inputs: &[Var],
) {
    let wires: Vec<_> = sources
        .iter()
        .map(|source| (builder.mul(source.clone(), Fq::ONE).into(), 1))
        .collect();
    let mut inputs = inputs.iter().copied();
    let routed = waksman::network(
        &wires,
        outputs,
        &mut |(a, a_terms): (Affine, usize), (b, b_terms), right_live| {
            let left = inputs.next().expect("shape counts each routing switch");"# ++ "\n" ++ routingGate ++ "\n" ++ r#"            let right_terms = a_terms + b_terms + 1;
            let right = if right_live && right_terms > ROUTE_TERM_CAP {
                (builder.mul(right, Fq::ONE).into(), 1)
            } else {
                (right, right_terms)
            };
            ((left.into(), 1), right)
        },
    );
    assert!(
        inputs.next().is_none(),
        "every declared routing input is checked"
    );
    assert_eq!(
        outputs.retain(&routed).count(),
        targets.len(),
        "every target has a routing output"
    );
    for ((wire, _), target) in outputs.retain(&routed).zip(targets) {
        builder.assert_eq(wire.clone(), target);
    }
}"#]

def main : IO Unit := IO.println rust
