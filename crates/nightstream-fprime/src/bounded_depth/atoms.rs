use crate::package::PackageError;

pub(crate) enum AtomValue {
    Word(u64),
    List(Vec<Self>),
}

impl AtomValue {
    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Word(word) => Some(*word),
            Self::List(_) => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&Vec<Self>> {
        match self {
            Self::Word(_) => None,
            Self::List(items) => Some(items),
        }
    }

    pub(super) fn into_json(self) -> serde_json::Value {
        enum Pending {
            Node(AtomValue),
            Array(usize),
        }

        let mut pending = vec![Pending::Node(self)];
        let mut values = Vec::new();
        while let Some(item) = pending.pop() {
            match item {
                Pending::Node(Self::Word(word)) => values.push(word.into()),
                Pending::Node(Self::List(items)) => {
                    pending.push(Pending::Array(items.len()));
                    pending.extend(items.into_iter().rev().map(Pending::Node));
                }
                Pending::Array(len) => {
                    let children = values.split_off(values.len() - len);
                    values.push(serde_json::Value::Array(children));
                }
            }
        }
        values.pop().expect("root package value")
    }

    pub(super) fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Word(word) => (*word).into(),
            Self::List(items) => serde_json::Value::Array(items.iter().map(Self::to_json).collect()),
        }
    }
}

struct Reader {
    stack: Vec<Vec<AtomValue>>,
    depth: usize,
    number: Option<u64>,
    done: Option<AtomValue>,
}

impl Reader {
    fn append(&mut self, node: AtomValue) -> Result<(), PackageError> {
        if self.depth == 0 {
            return Err(PackageError::Malformed("atom outside an array"));
        }
        self.stack[self.depth - 1].push(node);
        Ok(())
    }

    fn finish_number(&mut self) -> Result<(), PackageError> {
        match self.number.take() {
            Some(word) => self.append(AtomValue::Word(word)),
            None => Ok(()),
        }
    }

    fn open(&mut self) {
        if self.depth == self.stack.len() {
            self.stack.push(Vec::new());
        }
        self.depth += 1;
    }

    fn close(&mut self) -> Result<(), PackageError> {
        if self.depth == 0 {
            return Err(PackageError::Malformed("unbalanced array"));
        }
        self.depth -= 1;
        let mut children = Vec::new();
        std::mem::swap(&mut children, &mut self.stack[self.depth]);
        let node = AtomValue::List(children);
        if self.depth != 0 {
            self.append(node)?;
        } else if self.done.is_none() {
            self.done = Some(node);
        } else {
            return Err(PackageError::Malformed("trailing value"));
        }
        Ok(())
    }

    fn read(&mut self, byte: u8) -> Result<(), PackageError> {
        let digit = byte.wrapping_sub(b'0');
        if digit < 10 {
            let n = self.number.unwrap_or(0);
            let base = n
                .checked_mul(10)
                .ok_or(PackageError::Malformed("package atom"))?;
            self.number = Some(
                base.checked_add(u64::from(digit))
                    .ok_or(PackageError::Malformed("package atom"))?,
            );
            return Ok(());
        }
        self.finish_number()?;
        self.punctuation(byte)
    }

    fn punctuation(&mut self, byte: u8) -> Result<(), PackageError> {
        match byte {
            b'[' => self.open(),
            b']' => return self.close(),
            b',' | b' ' | b'\n' | b'\r' | b'\t' => {}
            _ => return Err(PackageError::Malformed("package byte")),
        }
        Ok(())
    }
}

pub(super) fn parse(bytes: &[u8]) -> Result<AtomValue, PackageError> {
    let mut reader = Reader {
        stack: Vec::new(),
        depth: 0,
        number: None,
        done: None,
    };
    let mut index = 0;
    while index < bytes.len() {
        reader.read(bytes[index])?;
        index += 1;
    }
    reader.finish_number()?;
    if reader.depth != 0 {
        return Err(PackageError::Malformed("unbalanced array"));
    }
    reader.done.ok_or(PackageError::Malformed("empty package"))
}
