//! Starter example: reading a headerless `TokenBin` and drawing deterministic
//! epoch batches with `BatchSampler`.

#![forbid(unsafe_code)]

fn main() {
    // snippet:start using_ojas_data_sampler
    use ojas_data::{BatchSampler, SamplerConfig, TokenBin};

    // Write 103 headerless u16 tokens; with seq_len = 8, that yields 12 windows per epoch.
    let path = std::env::temp_dir().join(format!("ojas-example-data-{}.bin", std::process::id()));
    let bytes: Vec<u8> = (0..103u16).flat_map(|i| i.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();

    let tokens = TokenBin::open_headerless(&path).unwrap();
    let mut sampler = BatchSampler::new(
        &tokens,
        SamplerConfig {
            seq_len: 8,
            batch: 5,
            seed: 7,
        },
    )
    .unwrap();
    assert_eq!(sampler.windows_per_epoch(), 12);

    let before = sampler.cursor(); // DataCursor { shard: epoch, token_index: ordinal }
    let batch = sampler.next_batch().unwrap(); // batch.x, batch.y: [batch, seq_len] u32
    assert_eq!((before.shard, before.token_index), (0, 0));
    assert_eq!((batch.batch, batch.seq_len), (5, 8));

    let _ = std::fs::remove_file(&path);
    // snippet:end using_ojas_data_sampler
    println!(
        "data_loading ok: windows_per_epoch={} batch={}x{}",
        sampler.windows_per_epoch(),
        batch.batch,
        batch.seq_len
    );
}
