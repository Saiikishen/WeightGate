//! Parse a bounded SafeTensors directory before processing any tensor bytes.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read};

use serde::de::{
    Error, IntoDeserializer, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer,
};
use serde::{Deserialize, Deserializer};

use crate::{Dtype, invalid};

const MAX_HEADER: u64 = 16 * 1024 * 1024;
const MAX_TENSORS: usize = 100_000;
const MAX_METADATA: usize = 100_000;
const MAX_NAME: usize = 1024;
const MAX_RANK: usize = 32;

#[derive(Debug)]
pub(crate) struct Header {
    pub tensors: Vec<Tensor>,
    pub payload_bytes: u64,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug)]
pub(crate) struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: u64,
}

fn truncated(error: io::Error) -> io::Error {
    if error.kind() == io::ErrorKind::UnexpectedEof {
        invalid("truncated SafeTensors header")
    } else {
        error
    }
}

pub(crate) fn read<R: Read>(reader: &mut R, file_len: u64) -> io::Result<Header> {
    let mut prefix = [0; 8];
    reader.read_exact(&mut prefix).map_err(truncated)?;
    let len = u64::from_le_bytes(prefix);
    if len > MAX_HEADER {
        return Err(invalid("header exceeds 16 MiB"));
    }
    let payload_bytes = file_len
        .checked_sub(8 + len)
        .ok_or_else(|| invalid("header extends past end of file"))?;
    let mut buf = vec![0; len as usize];
    reader.read_exact(&mut buf).map_err(truncated)?;
    if buf.first() != Some(&b'{') || buf.iter().rfind(|&&b| b != b' ') != Some(&b'}') {
        return Err(invalid(
            "expected a JSON object with optional space padding",
        ));
    }

    let directory: Directory = serde_json::from_slice(&buf).map_err(|error| {
        let detail: String = error.to_string().escape_default().take(240).collect();
        invalid(format!("invalid SafeTensors header: {detail}"))
    })?;
    if directory.tensors.is_empty() {
        return Err(invalid("checkpoint contains no tensors"));
    }

    // Sorting by both endpoints puts empty tensors before a nonempty tensor
    // at the same offset. The cursor then advances exactly once per byte.
    let mut entries: Vec<_> = directory.tensors.into_iter().collect();
    entries.sort_unstable_by_key(|(_, info)| info.data_offsets);
    let mut cursor = 0;
    let mut tensors = Vec::with_capacity(entries.len());
    for (name, info) in entries {
        let [start, end] = info.data_offsets;
        if start != cursor {
            return Err(invalid("gap or overlap between tensor data ranges"));
        }
        let bytes = info
            .shape
            .iter()
            .copied()
            .try_fold(1_u64, u64::checked_mul)
            .and_then(|n| n.checked_mul(info.dtype.width() as u64))
            .ok_or_else(|| invalid("tensor size overflows u64"))?;
        if end.checked_sub(start) != Some(bytes) {
            return Err(invalid("tensor range does not match shape and dtype"));
        }
        cursor = end;
        tensors.push(Tensor {
            name,
            dtype: info.dtype,
            shape: info.shape,
            bytes,
        });
    }
    if cursor != payload_bytes {
        return Err(invalid(
            "tensor data ranges do not cover the exact file size",
        ));
    }
    Ok(Header {
        tensors,
        payload_bytes,
        metadata: directory.metadata.unwrap_or_default(),
    })
}

// A plain map deserialization would silently replace duplicate keys. Inspect
// keys after JSON escape decoding, before inserting them into either map.
#[derive(Default)]
struct Directory {
    tensors: BTreeMap<String, Descriptor>,
    metadata: Option<BTreeMap<String, String>>,
}

impl<'de> Deserialize<'de> for Directory {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        de.deserialize_map(Self::default())
    }
}

impl<'de> Visitor<'de> for Directory {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a tensor directory")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Self, A::Error> {
        while let Some(name) = map.next_key::<String>()? {
            if name == "__metadata__" {
                if self.metadata.is_some() {
                    return Err(A::Error::custom("duplicate __metadata__"));
                }
                self.metadata = Some(map.next_value::<Metadata>()?.0);
                continue;
            }
            if name.len() > MAX_NAME || self.tensors.len() >= MAX_TENSORS {
                return Err(A::Error::custom(
                    "tensor name or tensor count exceeds limit",
                ));
            }
            if self.tensors.contains_key(&name) {
                return Err(A::Error::custom("duplicate tensor name"));
            }
            self.tensors.insert(name, map.next_value::<Object>()?.0);
        }
        Ok(self)
    }
}

#[derive(Default)]
struct Metadata(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for Metadata {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        de.deserialize_map(Self::default())
    }
}

impl<'de> Visitor<'de> for Metadata {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string-to-string metadata object")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Self, A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            if self.0.len() >= MAX_METADATA {
                return Err(A::Error::custom("too many metadata entries"));
            }
            if self.0.insert(key, map.next_value()?).is_some() {
                return Err(A::Error::custom("duplicate metadata key"));
            }
        }
        Ok(self)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    #[serde(deserialize_with = "dtype")]
    dtype: Dtype,
    #[serde(deserialize_with = "shape")]
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

// Serde also accepts structs as positional arrays and unit enums as maps.
// SafeTensors requires a descriptor object and a string dtype.
struct Object(Descriptor);

impl<'de> Deserialize<'de> for Object {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct DescriptorVisitor;
        impl<'de> Visitor<'de> for DescriptorVisitor {
            type Value = Object;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a tensor descriptor object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Object, A::Error> {
                Descriptor::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }
        de.deserialize_map(DescriptorVisitor)
    }
}

fn dtype<'de, D: Deserializer<'de>>(de: D) -> Result<Dtype, D::Error> {
    Dtype::deserialize(String::deserialize(de)?.into_deserializer())
}

fn shape<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<u64>, D::Error> {
    struct Shape;
    impl<'de> Visitor<'de> for Shape {
        type Value = Vec<u64>;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a shape with at most 32 dimensions")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<u64>, A::Error> {
            let mut dims = Vec::new();
            while let Some(dim) = seq.next_element()? {
                if dims.len() >= MAX_RANK {
                    return Err(A::Error::custom("tensor rank exceeds 32"));
                }
                dims.push(dim);
            }
            Ok(dims)
        }
    }
    de.deserialize_seq(Shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind::InvalidData;

    fn prefix(json: &str) -> Vec<u8> {
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json.as_bytes());
        bytes
    }

    fn reject(json: &str, payload_len: u64) {
        let file = prefix(json);
        let error = read(&mut file.as_slice(), file.len() as u64 + payload_len).unwrap_err();
        assert_eq!(error.kind(), InvalidData);
    }

    #[test]
    fn sorts_physical_ranges_and_leaves_payload_unread() {
        let mut file = prefix(
            r#"{
            "b":{"dtype":"F32","shape":[],"data_offsets":[2,6]},
            "__metadata__":{"format":"pt"},
            "z":{"dtype":"U8","shape":[0,9],"data_offsets":[2,2]},
            "a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}
        }   "#,
        );
        file.extend_from_slice(b"abcdef");
        let mut reader = file.as_slice();
        let header = read(&mut reader, file.len() as u64).unwrap();
        assert_eq!(reader, b"abcdef");
        assert_eq!(header.metadata["format"], "pt");
        assert_eq!(header.payload_bytes, 6);
        let ranges: Vec<_> = header
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.bytes))
            .collect();
        assert_eq!(ranges, [("a", 2), ("z", 0), ("b", 4)]);
    }

    #[test]
    fn detects_duplicate_decoded_keys_at_all_levels() {
        let x = r#""x":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}"#;
        for duplicate in [
            r#""\u0078":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}"#,
            r#""__metadata__":{},"__metadata__":{}"#,
            r#""__metadata__":{"x":"a","\u0078":"b"}"#,
            r#""y":{"dtype":"U8","dtyp\u0065":"U8","shape":[0],"data_offsets":[0,0]}"#,
        ] {
            reject(&format!("{{{x},{duplicate}}}"), 0);
        }
    }

    #[test]
    fn enforces_json_schema() {
        for json in [
            r#"{}"#,
            r#"{"__metadata__":{}}"#,
            r#"{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"__metadata__":{"n":1}}"#,
            r#"{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":1}}"#,
            r#"{"x":{"dtype":{"U8":null},"shape":[0],"data_offsets":[0,0]}}"#,
            r#"{"x":{"dtype":"UNKNOWN","shape":[0],"data_offsets":[0,0]}}"#,
            r#"{"x":["U8",[0],[0,0]]}"#,
            r#" {"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#,
            "{\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}\n",
        ] {
            reject(json, 0);
        }
    }

    #[test]
    fn rejects_overflow_and_inconsistent_ranges() {
        for json in [
            r#"{"x":{"dtype":"U8","shape":[18446744073709551615,2],"data_offsets":[0,2]}}"#,
            r#"{"x":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,2]}}"#,
            r#"{"x":{"dtype":"U8","shape":[2],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}"#,
            r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
            r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},
                "y":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#,
        ] {
            reject(json, 2);
        }
    }

    #[test]
    fn enforces_limits_before_processing_payload() {
        for len in [MAX_HEADER + 1, u64::MAX] {
            let err = read(&mut len.to_le_bytes().as_slice(), u64::MAX).unwrap_err();
            assert_eq!(err.kind(), InvalidData);
            assert!(err.to_string().contains("16 MiB"));
        }
        let desc = r#"{"dtype":"U8","shape":[1],"data_offsets":[0,1]}"#;
        let name = "x".repeat(MAX_NAME + 1);
        reject(&format!(r#"{{"{name}":{desc}}}"#), 1);
        let too_many = format!("[{}1]", "1,".repeat(MAX_RANK));
        reject(&format!(r#"{{"x":{desc}}}"#).replace("[1]", &too_many), 1);
    }
}
