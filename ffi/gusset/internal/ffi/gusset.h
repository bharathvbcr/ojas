#ifndef GUSSET_H
#define GUSSET_H

/* Generated C bindings for Gusset Go-Rust runtime contract. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FFI_PANIC from any call that takes a GussetHandle (a job's panic reported by
 * gusset_take, or one caught in the call itself) poisons that handle: from then
 * on gusset_submit and gusset_buf_alloc return FFI_POISONED.
 *
 * FFI_BAD_ARG means the caller's own argument was refused; correct it and call
 * again. These refusals return it, and no others do:
 *   - any export that returns a status code, given a NULL pointer it requires
 *     (a NULL status is allowed);
 *   - gusset_handle_open: pool_size above GUSSET_MAX_POOL_SIZE, a negative
 *     pipe_write_fd, or a descriptor that is not the write end of an open pipe;
 *   - gusset_submit: an inline input over GUSSET_MAX_INLINE_INPUT, a NULL
 *     input_ptr with a nonzero input_len, or CallHeader flag bits this library
 *     does not know (checked after the handle's state: a poisoned, closed or
 *     shut-down handle reports that instead);
 *   - gusset_buf_alloc: len of 0 or above GUSSET_MAX_BUFFER_BYTES.
 * Every other refusal (an unknown ticket or buffer id, a closed handle, a
 * shutting-down runtime, an engine's own error) stays FFI_ERR. Before this
 * release the pool size, descriptor, flag-bit and buffer-length refusals
 * returned FFI_ERR (DECISIONS.md 2026-10-24); a host that tested for FFI_ERR
 * there must now test for FFI_BAD_ARG.
 *
 * The exports that return nothing cannot report a refusal. Given a NULL
 * pointer they do nothing: gusset_abi_layout, gusset_alloc_stats,
 * gusset_status_free and gusset_ring_release write or free nothing, and
 * gusset_drain_logs writes nothing when out_written is NULL (with a NULL buf or
 * a len of 0 it writes 0 to out_written). gusset_abi_fields, which returns the
 * field count, skips a NULL out pointer. */
#define FFI_OK 0
#define FFI_ERR 1
#define FFI_PANIC 2
#define FFI_POISONED 3
#define FFI_BAD_ARG 4

/* CallHeader.flags bits. Bit 0 opts a submission into the built-in diagnostic
 * engine, which selects behaviour from the first input byte. Production callers
 * never set it, so untrusted payload data cannot steer a call into a panic. */
#define GUSSET_FLAG_DIAGNOSTIC_ENGINE 1u
/* Bit 1: the caller reads completion records, not bare 8-byte tickets. With it
 * set, a successful result of at most GUSSET_INLINE_RESULT_MAX bytes arrives in
 * the pipe with its ticket and is never stored for gusset_take. Every record is
 * a whole number of native-endian u64 words, written atomically:
 *   word 0: ticket, with GUSSET_INLINE_RECORD_FLAG set if a result follows
 *   word 1: result length n (only when the flag is set)
 *   then n result bytes, zero-padded to a multiple of 8
 * Without the flag in word 0 the record is that one word, a bare ticket: take
 * the outcome with gusset_take as usual. A host that leaves this bit clear on
 * every submission only ever sees bare tickets. The library may deliver a
 * bare ticket for any job, including when the pipe could not be grown to hold
 * pool_size records of GUSSET_INLINE_RECORD_MAX bytes. */
#define GUSSET_FLAG_INLINE_COMPLETION 2u
#define GUSSET_INLINE_RECORD_FLAG (1ull << 63)
#define GUSSET_INLINE_RESULT_MAX 48u
#define GUSSET_INLINE_RECORD_MAX 64u

/* Limits and encodings a C host must honour. tests/rust/constants_match.rs checks
 * each against the Rust constant and the Go constant that mirror it. */

/* Largest pool gusset_handle_open accepts; larger is refused, not clamped. The
 * completion pipe must be able to hold 8 bytes per worker (grown on Linux), and
 * GUSSET_INLINE_RECORD_MAX per worker for inline completions to be used. */
#define GUSSET_MAX_POOL_SIZE 1024u
/* Largest inline input gusset_submit copies; larger returns FFI_BAD_ARG, as
 * does a NULL input_ptr with a nonzero input_len. Use a buffer instead. */
#define GUSSET_MAX_INLINE_INPUT 4096u
/* Largest single Rust-owned buffer. */
#define GUSSET_MAX_BUFFER_BYTES 1073741824ull
/* Set on gusset_take's out_buf_id when the id is the result's own buffer,
 * which the caller frees (gusset_buf_free) once it has consumed the bytes.
 * Clear the bit before using the id. Ids are always below this bit. The bit
 * only says where the buffer came from: an id without it is a buffer too, and
 * is freed the same way (see gusset_take). */
#define GUSSET_TAKE_OWNED_FLAG (1ull << 63)

/* CallHeader. The field is named `reserved` but it is the engine dispatch opcode (0 = global handler).
 * Unknown flag bits are refused. */
typedef struct {
    uint8_t trace_id[16];
    uint8_t span_id[8];
    uint64_t timeout_ns;
    uint32_t flags;
    uint32_t reserved;
} CallHeader;

/* Every FfiStatus* parameter may be NULL; the function returns the same code
 * either way. A non-NULL status is overwritten on every call without freeing
 * what it held, so pass each failed status to gusset_status_free before
 * reusing it. msg is UTF-8, at most about 32 KiB, and may contain NUL bytes;
 * file is static and never freed. */
typedef struct {
    int32_t code;
    uint8_t* msg;
    size_t msg_len;
    const uint8_t* file;
    size_t file_len;
    uint32_t line;
} FfiStatus;

/* Sizes and aligns are ordered: CallHeader, FfiStatus, AbiLayout, AllocStats. */
typedef struct {
    uint32_t version;
    uint32_t sizes[4];
    uint32_t aligns[4];
} AbiLayout;

typedef struct {
    size_t live_bytes;
    size_t peak_bytes;
    size_t alloc_count;
    size_t device_live_bytes;
    size_t unified_device_bytes;
    size_t parked_drops;
} AllocStats;

typedef struct GussetHandle GussetHandle;

/* Shared-memory completion ring (gusset_handle_ring). Optional: a host that
 * never attaches one reads every completion from the pipe as described under
 * GUSSET_FLAG_INLINE_COMPLETION.
 *
 * Once attached, completions are published into slots instead of the pipe.
 * Slot i (at slots + i * GUSSET_RING_SLOT_BYTES) starts with a native-endian
 * u64 sequence number and is followed, at GUSSET_RING_SLOT_OFF_RECORD, by one
 * completion record in the pipe format (a bare ticket, or an inline record).
 * The single reader keeps a private position `head`, starting at 0:
 *   slot = slots[head & (capacity - 1)]
 *   if atomic_load_acquire(slot.seq) == head + 1:
 *       read the record, then atomic_store_release(slot.seq, head + capacity)
 *       and head += 1
 *   otherwise the ring is empty.
 * Before blocking on the pipe the reader must set `waiting` (u32 at
 * shared + GUSSET_RING_OFF_WAITING) to 1 with a sequentially consistent
 * store, re-check the ring, and only then block. The first worker to publish
 * after that swaps it back to 0 and writes one wake token: 8 zero bytes
 * ("ticket 0", never a real ticket), which the reader discards. If the reader
 * clears `waiting` itself with an atomic swap that returns 0, a token for it
 * is on its way and will still arrive. A record that finds the ring full goes
 * through the pipe, after which the u64 at shared + GUSSET_RING_OFF_OVERFLOW
 * is incremented. capacity is at least the pool size, so a host that holds at
 * most pool_size unread completions never overflows. */
typedef struct GussetRing GussetRing;
#define GUSSET_RING_OFF_CAPACITY 0u
#define GUSSET_RING_OFF_SLOT_BYTES 8u
#define GUSSET_RING_OFF_WAITING 64u
#define GUSSET_RING_OFF_OVERFLOW 128u
#define GUSSET_RING_SLOT_BYTES 128u
#define GUSSET_RING_SLOT_OFF_RECORD 8u

void gusset_abi_layout(AbiLayout* out);
/* Named-field offsets and sizes of the four structs above, in declaration
 * order: CallHeader, FfiStatus, AbiLayout, AllocStats. Writes min(cap, count)
 * entries into each non-null pointer and returns the full field count. */
uint32_t gusset_abi_fields(uint32_t* offsets, uint32_t* sizes, uint32_t cap);
int32_t gusset_init(void);
/* FFI_OK: drained. FFI_ERR: drain budget expired with work in flight.
 * FFI_PANIC: shutdown itself panicked; drain state unknown. */
int32_t gusset_shutdown(uint32_t drain_ms);
int32_t gusset_handle_open(uint32_t pool_size, int32_t pipe_write_fd, GussetHandle** out_handle, FfiStatus* status);
int32_t gusset_handle_close(GussetHandle* handle, FfiStatus* status);
int32_t gusset_submit(GussetHandle* handle, const CallHeader* header, const uint8_t* input_ptr, size_t input_len, uint64_t buffer_id, uint64_t* out_ticket, FfiStatus* status);
/* Takes the result of a completed ticket. On FFI_OK, *out_buf_id is 0 or the id
 * of a Rust-owned result buffer.
 * Every nonzero out_buf_id, flagged or not, is released with gusset_buf_free(id & ~GUSSET_TAKE_OWNED_FLAG).
 * A result of 4096 bytes or less comes back without the flag, in a registry buffer
 * that stays until that free or gusset_handle_close.
 * An out_buf_id of 0 with a NULL out_ptr means an empty result.
 * The out_ptr stays valid until that free. */
int32_t gusset_take(GussetHandle* handle, uint64_t ticket, uint64_t* out_buf_id, uint8_t** out_ptr, size_t* out_len, FfiStatus* status);
/* FFI_OK whether or not the ticket still had a live job: whether it was
 * found is not reported. */
int32_t gusset_cancel(GussetHandle* handle, uint64_t ticket, FfiStatus* status);
/* Attaches the completion ring. *out_ring owns the ring memory, which stays
 * valid after gusset_handle_close until gusset_ring_release(*out_ring). */
int32_t gusset_handle_ring(GussetHandle* handle, const GussetRing** out_ring, const uint8_t** out_shared, const uint8_t** out_slots, uint64_t* out_capacity, FfiStatus* status);
void gusset_ring_release(const GussetRing* ring);
/* FFI_OK; how many jobs were cancelled is not reported. */
int32_t gusset_cancel_all(GussetHandle* handle, FfiStatus* status);
void gusset_status_free(FfiStatus* status);
void gusset_alloc_stats(AllocStats* out);
/* Copies whole '\n'-terminated lines while they fit; a single line longer
 * than len is split on a UTF-8 character boundary. A partial fill does not
 * mean the ring is empty: drain until *out_written is 0. */
void gusset_drain_logs(uint8_t* buf, size_t len, size_t* out_written);
/* Commits len bytes, zero-filled, per call: any len from 1 to
 * GUSSET_MAX_BUFFER_BYTES (1 GiB) is accepted, and 0 or a larger len is refused
 * with FFI_BAD_ARG before anything is allocated. There is no cap below that and no
 * budget across calls (the Go wrapper's WithBufferBudget is opt-in and is not
 * applied here), so a C host that takes len from untrusted input must cap it
 * itself. */
int32_t gusset_buf_alloc(GussetHandle* handle, size_t len, uint64_t* out_id, uint8_t** out_ptr, FfiStatus* status);
int32_t gusset_buf_free(GussetHandle* handle, uint64_t id, FfiStatus* status);

#ifdef __cplusplus
}
#endif

#endif /* GUSSET_H */
