//! `Model::open_with_ngram`: the n-gram table taken from a standalone file
//! (a publisher's table-only GGUF, split metadata its own) instead of the
//! model's shards. Fabricated minimal GGUFs; no real model needed.
use gguf::{GgmlType, Model};
use std::path::{Path, PathBuf};

const F32: u32 = 0;
const BF16: u32 = 30;
const PLE: &str = "per_layer_token_embd.weight";

fn align_up(n: u64, a: u64) -> u64 {
    n.next_multiple_of(a)
}

/// Writes a minimal GGUF v3 file: u64 KV entries, tensors at 32-byte-aligned
/// offsets, zero padding elsewhere.
fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_str(b: &mut Vec<u8>, t: &str) {
    put_u64(b, t.len() as u64);
    b.extend_from_slice(t.as_bytes());
}

fn write_gguf(path: &Path, kv: &[(&str, u64)], tensors: &[(&str, &[u64], u32, &[u8])]) {
    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(b"GGUF");
    put_u32(&mut b, 3);
    put_u64(&mut b, tensors.len() as u64);
    put_u64(&mut b, kv.len() as u64);
    for (k, v) in kv {
        put_str(&mut b, k);
        put_u32(&mut b, 10); // U64
        put_u64(&mut b, *v);
    }
    let mut offs = Vec::new();
    let mut cur = 0u64;
    for (_, _, _, data) in tensors {
        cur = align_up(cur, 32);
        offs.push(cur);
        cur += data.len() as u64;
    }
    for ((name, dims, ty, _), off) in tensors.iter().zip(&offs) {
        put_str(&mut b, name);
        put_u32(&mut b, dims.len() as u32);
        for d in *dims {
            put_u64(&mut b, *d);
        }
        put_u32(&mut b, *ty);
        put_u64(&mut b, *off);
    }
    while !(b.len() as u64).is_multiple_of(32) {
        b.push(0);
    }
    let header_len = b.len() as u64;
    for ((_, _, _, data), off) in tensors.iter().zip(&offs) {
        let want = header_len + *off;
        while (b.len() as u64) < want {
            b.push(0);
        }
        b.extend_from_slice(data);
    }
    std::fs::write(path, b).unwrap();
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gguf-ngram-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A one-shard base model: a token embedding plus its own (F32) table.
fn base_model(d: &Path) -> PathBuf {
    let p = d.join("base.gguf");
    write_gguf(
        &p,
        &[("general.alignment", 32)],
        &[
            ("token_embd.weight", &[2, 2], F32, &[1u8; 16]),
            (PLE, &[2, 3], F32, &[2u8; 24]),
        ],
    );
    p
}

/// A standalone table file as publishers ship it: its own split metadata
/// (count 1, no 0), one BF16 tensor.
fn standalone_table(d: &Path) -> PathBuf {
    let p = d.join("table.gguf");
    write_gguf(
        &p,
        &[
            ("general.alignment", 32),
            ("split.count", 1),
            ("split.no", 0),
            ("split.tensors.count", 882),
        ],
        &[(PLE, &[2, 3], BF16, &[7u8; 12])],
    );
    p
}

#[test]
fn override_replaces_table_from_standalone_file() {
    let d = dir("replace");
    let base = base_model(&d);
    let table = standalone_table(&d);
    let m = Model::open_with_ngram(&base, Some(&table)).unwrap();
    let ple = m.tensor(PLE).unwrap();
    assert_eq!(ple.ty, GgmlType::BF16);
    assert_eq!(ple.dims, [2, 3]);
    assert_eq!(ple.shard, 1, "the table comes from the override file");
    assert_eq!(m.data(ple), &[7u8; 12]);
    let embd = m.tensor("token_embd.weight").unwrap();
    assert_eq!(embd.shard, 0);
    assert_eq!(m.data(embd), &[1u8; 16]);
    assert_eq!(m.tensors().len(), 2, "override replaces, does not add");
}

#[test]
fn no_override_keeps_the_shards_table() {
    let d = dir("plain");
    let base = base_model(&d);
    let m = Model::open_with_ngram(&base, None).unwrap();
    let ple = m.tensor(PLE).unwrap();
    assert_eq!(ple.ty, GgmlType::F32);
    assert_eq!(ple.shard, 0);
    assert_eq!(m.data(ple), &[2u8; 24]);
}

#[test]
fn override_must_hold_only_the_table() {
    let d = dir("guard");
    let base = base_model(&d);
    let wrong = d.join("wrong.gguf");
    write_gguf(
        &wrong,
        &[("general.alignment", 32)],
        &[("token_embd.weight", &[2, 3], BF16, &[7u8; 12])],
    );
    assert!(Model::open_with_ngram(&base, Some(&wrong)).is_err());
    let two = d.join("two.gguf");
    write_gguf(
        &two,
        &[("general.alignment", 32)],
        &[
            (PLE, &[2, 3], BF16, &[7u8; 12]),
            ("token_embd.weight", &[2, 2], F32, &[1u8; 16]),
        ],
    );
    assert!(Model::open_with_ngram(&base, Some(&two)).is_err());
    assert!(Model::open_with_ngram(&base, Some(d.join("absent.gguf").as_path())).is_err());
}
