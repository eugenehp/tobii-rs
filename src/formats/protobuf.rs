//! Just enough protobuf to read Glasses X recordings: varints, 32-bit floats
//! and nested messages, field by field. No schema compiler, no dependency —
//! the messages are small and [`super::glassesx`] names every field it reads.

use anyhow::{bail, Result};

/// One field of a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Value<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

impl<'a> Value<'a> {
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Value::Varint(v) | Value::Fixed64(v) => Some(v as i64),
            Value::Fixed32(v) => Some(i64::from(v as i32)),
            Value::Bytes(_) => None,
        }
    }

    pub fn as_bool(self) -> Option<bool> {
        self.as_i64().map(|v| v != 0)
    }

    pub fn as_f32(self) -> Option<f32> {
        match self {
            Value::Fixed32(v) => Some(f32::from_bits(v)),
            _ => None,
        }
    }

    pub fn as_message(self) -> Option<Message<'a>> {
        match self {
            Value::Bytes(b) => Some(Message(b)),
            _ => None,
        }
    }
}

/// A message's bytes, read lazily.
#[derive(Debug, Clone, Copy)]
pub struct Message<'a>(pub &'a [u8]);

impl<'a> Message<'a> {
    /// Every `(field number, value)`, in order. Stops with an error at the
    /// first malformed field.
    pub fn fields(self) -> Fields<'a> {
        Fields { data: self.0, at: 0 }
    }

    /// The last value of field `number` (protobuf's rule for repeated
    /// scalars sent as singular), if present.
    pub fn get(self, number: u32) -> Option<Value<'a>> {
        self.fields().filter_map(std::result::Result::ok).filter(|(n, _)| *n == number).map(|(_, v)| v).last()
    }

    pub fn i64(self, number: u32) -> Option<i64> {
        self.get(number)?.as_i64()
    }

    pub fn bool(self, number: u32) -> bool {
        self.get(number).and_then(Value::as_bool).unwrap_or(false)
    }

    pub fn f32(self, number: u32) -> Option<f32> {
        self.get(number)?.as_f32()
    }

    pub fn message(self, number: u32) -> Option<Self> {
        self.get(number)?.as_message()
    }

    /// Check the whole message parses.
    pub fn validate(self) -> Result<()> {
        for f in self.fields() {
            f?;
        }
        Ok(())
    }
}

pub struct Fields<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u32, Value<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.at >= self.data.len() {
            return None;
        }
        let item = (|| {
            let key = varint(self.data, &mut self.at)?;
            let (number, wire) = ((key >> 3) as u32, key & 7);
            let value = match wire {
                0 => Value::Varint(varint(self.data, &mut self.at)?),
                1 => Value::Fixed64(u64::from_le_bytes(take(self.data, &mut self.at, 8)?.try_into().unwrap())),
                2 => {
                    let len = varint(self.data, &mut self.at)? as usize;
                    Value::Bytes(take(self.data, &mut self.at, len)?)
                }
                5 => Value::Fixed32(u32::from_le_bytes(take(self.data, &mut self.at, 4)?.try_into().unwrap())),
                other => bail!("unsupported protobuf wire type {other}"),
            };
            Ok((number, value))
        })();
        if item.is_err() {
            self.at = self.data.len();
        }
        Some(item)
    }
}

fn take<'a>(data: &'a [u8], at: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = at.checked_add(len).filter(|&e| e <= data.len());
    let Some(end) = end else { bail!("protobuf field runs past the message") };
    let out = &data[*at..end];
    *at = end;
    Ok(out)
}

/// A base-128 varint, as protobuf writes them.
pub fn varint(data: &[u8], at: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let Some(&b) = data.get(*at) else { bail!("varint runs past the end") };
        *at += 1;
        value |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(value);
        }
    }
    bail!("varint longer than 64 bits")
}

/// Writing, for tests and fixtures: the inverse of the reader above.
pub mod write {
    pub fn varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }

    fn key(out: &mut Vec<u8>, number: u32, wire: u64) {
        varint(out, (u64::from(number) << 3) | wire);
    }

    pub fn int(out: &mut Vec<u8>, number: u32, v: i64) {
        key(out, number, 0);
        varint(out, v as u64);
    }

    pub fn boolean(out: &mut Vec<u8>, number: u32, v: bool) {
        int(out, number, i64::from(v));
    }

    pub fn float(out: &mut Vec<u8>, number: u32, v: f32) {
        key(out, number, 5);
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    pub fn message(out: &mut Vec<u8>, number: u32, body: &[u8]) {
        key(out, number, 2);
        varint(out, body.len() as u64);
        out.extend_from_slice(body);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let mut inner = Vec::new();
        write::float(&mut inner, 1, 0.25);
        write::float(&mut inner, 2, -1.5);
        let mut m = Vec::new();
        write::int(&mut m, 1, 1_700_000_000_123_456);
        write::message(&mut m, 2, &inner);
        write::boolean(&mut m, 9, true);
        write::int(&mut m, 3, -2);
        let msg = Message(&m);
        msg.validate().unwrap();
        assert_eq!(msg.i64(1), Some(1_700_000_000_123_456));
        let p = msg.message(2).unwrap();
        assert_eq!((p.f32(1), p.f32(2)), (Some(0.25), Some(-1.5)));
        assert!(msg.bool(9));
        assert!(!msg.bool(10), "absent bools are false");
        assert_eq!(msg.i64(3), Some(-2), "negative int64 is ten-byte two's complement");
        assert!(Message(&m[..m.len() - 1]).validate().is_err(), "truncated");
    }
}
