//go:generate go run gen.go

package ffi

/*
// Linking modes.
//
// The default resolves libgusset.a out of this checkout's target/gusset
// directory, which is how the repository's own build and tests work. `go
// generate ./internal/ffi` fills it: it copies the archive cargo built (target/
// release, else target/debug) with its LLVM bitcode sections removed, because Go
// 1.26.11 and 1.27.4 refuse a library with those sections in any local -L
// directory (GO-2026-6853), and cargo's own output directories hold several.
// Run it after every cargo build: a tree never staged fails the link with
// "library 'gusset' not found", and one staged before keeps linking the staged
// copy until the next generate. A generate that fails removes the staged copy.
// That path does not exist for
// anyone consuming Gusset as a Go module: target/ is gitignored, so it is not in
// the module zip, and the module cache is read-only anyway. An adopter building
// against the published module gets "ld: library 'gusset' not found" plus a
// "search path not found" warning naming a directory they have never heard of.
//
// Two supported ways out, both documented in docs/adoption.md:
//
//   - Build with -tags gusset_pkgconfig after `make install`, which writes
//     gusset.pc alongside the archive.
//   - Or point the linker at the archive directly:
//     CGO_LDFLAGS="-L/path/to/lib" go build ./...
//
// Under R14 an adopter links exactly one Rust staticlib, built from an umbrella
// crate pulling in both Gusset and their engine. Because the library name below is
// fixed, that umbrella crate must set [lib] name = "gusset" so its output is
// libgusset.a whatever the package is called.

#cgo CFLAGS: -I${SRCDIR}
#cgo !gusset_pkgconfig LDFLAGS: -L${SRCDIR}/../../target/gusset -lgusset -lpthread -lm -ldl
#cgo gusset_pkgconfig pkg-config: gusset
#cgo noescape gusset_abi_layout
#cgo nocallback gusset_abi_layout
#cgo noescape gusset_abi_fields
#cgo nocallback gusset_abi_fields
#cgo noescape gusset_init
#cgo nocallback gusset_init
#cgo noescape gusset_shutdown
#cgo nocallback gusset_shutdown
#cgo noescape gusset_handle_open
#cgo nocallback gusset_handle_open
#cgo noescape gusset_handle_close
#cgo nocallback gusset_handle_close
#cgo noescape gusset_submit
#cgo nocallback gusset_submit
#cgo noescape gusset_take
#cgo nocallback gusset_take
#cgo noescape gusset_cancel
#cgo nocallback gusset_cancel
#cgo noescape gusset_cancel_all
#cgo nocallback gusset_cancel_all
#cgo noescape gusset_status_free
#cgo nocallback gusset_status_free
#cgo noescape gusset_alloc_stats
#cgo nocallback gusset_alloc_stats
#cgo noescape gusset_drain_logs
#cgo nocallback gusset_drain_logs
#cgo noescape gusset_buf_alloc
#cgo nocallback gusset_buf_alloc
#cgo noescape gusset_buf_free
#cgo nocallback gusset_buf_free
#cgo noescape gusset_handle_ring
#cgo nocallback gusset_handle_ring
#cgo noescape gusset_ring_release
#cgo nocallback gusset_ring_release
#include "gusset.h"
*/
import "C"
import (
	"context"
	"errors"
	"fmt"
	"strings"
	"unsafe"
)

const (
	FFI_OK       = int(C.FFI_OK)
	FFI_ERR      = int(C.FFI_ERR)
	FFI_PANIC    = int(C.FFI_PANIC)
	FFI_POISONED = int(C.FFI_POISONED)
	FFI_BAD_ARG  = int(C.FFI_BAD_ARG)
)

// Error represents an error returned across the FFI boundary.
type Error struct {
	Code int
	Msg  string
	File string
	Line int
}

func (e *Error) Error() string {
	if e.File != "" && e.Line > 0 {
		return fmt.Sprintf("gusset error [%d]: %s (at %s:%d)", e.Code, e.Msg, e.File, e.Line)
	}
	return fmt.Sprintf("gusset error [%d]: %s", e.Code, e.Msg)
}

func (e *Error) Is(target error) bool {
	if e == nil {
		return false
	}
	if t, ok := target.(*Error); ok {
		return e.Code == t.Code
	}
	// Rust reports cooperative cancel as FFI_ERR with "cancelled: {reason}".
	// Callers already use errors.Is(..., context.DeadlineExceeded / Canceled);
	// matching only *Error by code made a correctly cancelled job look unexpected.
	switch target {
	case context.DeadlineExceeded:
		return e.Msg == "cancelled: DeadlineExceeded"
	case context.Canceled:
		return e.Msg == "cancelled: Explicit"
	case ErrShutdown:
		// Work cancelled by, or refused because of, gusset_shutdown.
		return e.Msg == "cancelled: Shutdown" || e.Msg == "gusset runtime is shutting down"
	case ErrShutdownIncomplete:
		return e.Msg == shutdownIncompleteMsg
	}
	return false
}

// ErrShutdown matches work cancelled by Shutdown, or refused after it. It is
// deliberately not context.Canceled: the caller's context was still live.
var ErrShutdown = errors.New("gusset: runtime is shutting down")

// ErrShutdownIncomplete matches a Shutdown whose drain budget expired with work
// still running (an engine that does not call JobContext::check).
var ErrShutdownIncomplete = errors.New("gusset: shutdown drain budget expired with work in flight")

const shutdownIncompleteMsg = "shutdown drain budget expired with work in flight"

// Sentinel errors for matching with errors.Is.
var (
	ErrGeneric  = &Error{Code: FFI_ERR}
	ErrPanic    = &Error{Code: FFI_PANIC}
	ErrPoisoned = &Error{Code: FFI_POISONED}
	ErrBadArg   = &Error{Code: FFI_BAD_ARG}
)

// checkStatus is the epilogue of the exports that return only an error: nil
// for FFI_OK, otherwise the error the export wrote into st. A plain function
// rather than one taking the call as a closure, so st stays on the caller's
// stack. The exports that also return values keep their own one-line check.
//
// HandleClose, Cancel, CancelAll and BufFree are therefore two lines each,
// differing only in the export they call, and stay separate on purpose. cgo
// cannot pass an export as a Go value: a closure or func-value helper moves st
// to the heap (`go build -gcflags=-m`), one allocation per large-result Wait
// through BufFree. A C trampoline in the preamble avoids the allocation but
// routes the calls around their own noescape and nocallback directives (R5),
// and DevMap pairs the trampolines just the same. The two structural clone
// groups DevMap reports here are this decision, not an unfolded duplicate
// (DECISIONS.md 2026-10-08).
func checkStatus(code C.int32_t, st *C.FfiStatus) error {
	if code != C.FFI_OK {
		return statusToError(st)
	}
	return nil
}

// ffiStatus names the C status struct for the package's tests, which cannot
// import "C".
type ffiStatus = C.FfiStatus

// statusToError turns the status an export filled in into an error. Every
// caller reaches it only because the export returned a non-OK code, so a
// status that is nil or says FFI_OK is a disagreement between the two. It used
// to return nil there, and the caller then returned a zero value (a nil
// handle, buffer or ticket) with a nil error. That is an error, and a loud
// one: the status is freed and a FFI_ERR describes the disagreement.
func statusToError(st *C.FfiStatus) error {
	if st == nil || st.code == C.FFI_OK {
		if st != nil {
			C.gusset_status_free(st)
		}
		return &Error{
			Code: FFI_ERR,
			Msg:  "export returned an error code but its status reports FFI_OK",
		}
	}

	code := int(st.code)
	var msg string
	if st.msg != nil && st.msg_len > 0 {
		msgLen := st.msg_len
		if msgLen > 65536 {
			msgLen = 65536
		}
		b := C.GoBytes(unsafe.Pointer(st.msg), C.int(msgLen))
		msg = string(b)
	}

	var file string
	if st.file != nil && st.file_len > 0 {
		fileLen := st.file_len
		if fileLen > 4096 {
			fileLen = 4096
		}
		b := C.GoBytes(unsafe.Pointer(st.file), C.int(fileLen))
		file = string(b)
	}
	line := int(st.line)

	C.gusset_status_free(st)

	return &Error{
		Code: code,
		Msg:  msg,
		File: file,
		Line: line,
	}
}

// CallHeader is the Go representation of the 40-byte CallHeader.
type CallHeader struct {
	TraceID   [16]byte
	SpanID    [8]byte
	TimeoutNS uint64
	Flags     uint32
	Reserved  uint32
}

// AbiTypeCount is the number of repr(C) types whose layout is verified at init.
// Order: CallHeader, FfiStatus, AbiLayout, AllocStats.
const AbiTypeCount = 4

// AbiFieldCount is the number of named fields across those structs, in the
// same struct order and in each struct's declaration order. It has to match
// the count Rust returns from gusset_abi_fields; a mismatch is a refused start.
const AbiFieldCount = 20

// AbiFieldNames labels AbiFieldCount for panic text. The index is the contract.
var AbiFieldNames = [AbiFieldCount]string{
	"CallHeader.trace_id",
	"CallHeader.span_id",
	"CallHeader.timeout_ns",
	"CallHeader.flags",
	"CallHeader.reserved",
	"FfiStatus.code",
	"FfiStatus.msg",
	"FfiStatus.msg_len",
	"FfiStatus.file",
	"FfiStatus.file_len",
	"FfiStatus.line",
	"AbiLayout.version",
	"AbiLayout.sizes",
	"AbiLayout.aligns",
	"AllocStats.live_bytes",
	"AllocStats.peak_bytes",
	"AllocStats.alloc_count",
	"AllocStats.device_live_bytes",
	"AllocStats.unified_device_bytes",
	"AllocStats.parked_drops",
}

// FlagDiagnosticEngine opts a submission into the built-in diagnostic engine.
// See GUSSET_FLAG_DIAGNOSTIC_ENGINE in gusset.h.
const FlagDiagnosticEngine uint32 = C.GUSSET_FLAG_DIAGNOSTIC_ENGINE

// FlagInlineCompletion asks for small successful results inside the
// completion record. See GUSSET_FLAG_INLINE_COMPLETION in gusset.h.
const FlagInlineCompletion uint32 = C.GUSSET_FLAG_INLINE_COMPLETION

// Completion record layout (gusset.h).
const (
	InlineRecordFlag uint64 = C.GUSSET_INLINE_RECORD_FLAG
	InlineResultMax         = int(C.GUSSET_INLINE_RESULT_MAX)
	InlineRecordMax         = int(C.GUSSET_INLINE_RECORD_MAX)
)

// TakeOwnedFlag marks a Take buffer id as the result's own buffer, which the
// caller frees once consumed. Taken from the header so Go and Rust share one
// definition (tests/rust/constants_match.rs checks the Rust side).
const TakeOwnedFlag uint64 = C.GUSSET_TAKE_OWNED_FLAG

// AbiLayout is the Go representation of AbiLayout.
type AbiLayout struct {
	Version uint32
	Sizes   [AbiTypeCount]uint32
	Aligns  [AbiTypeCount]uint32
}

// AllocStats is the Go representation of AllocStats.
type AllocStats struct {
	LiveBytes          uint64
	PeakBytes          uint64
	AllocCount         uint64
	DeviceLiveBytes    uint64
	UnifiedDeviceBytes uint64
	ParkedDrops        uint64
}

// AbiLayout retrieves the runtime ABI layout from Rust.
// LocalLayout reports the sizes and alignments cgo actually compiled for the four
// ABI structs, in the same order as AbiLayout.
//
// internal/ffi/gusset.h is hand-maintained, not generated, so it can drift from the
// Rust definitions. Comparing Rust's self-reported layout against this — rather than
// only against hand-typed Go constants — is what catches that drift, and it stays
// correct on any pointer width.
func LocalLayout() ([AbiTypeCount]uint32, [AbiTypeCount]uint32) {
	var (
		header C.CallHeader
		status C.FfiStatus
		layout C.AbiLayout
		stats  C.AllocStats
	)
	sizes := [AbiTypeCount]uint32{
		uint32(unsafe.Sizeof(header)),
		uint32(unsafe.Sizeof(status)),
		uint32(unsafe.Sizeof(layout)),
		uint32(unsafe.Sizeof(stats)),
	}
	aligns := [AbiTypeCount]uint32{
		uint32(unsafe.Alignof(header)),
		uint32(unsafe.Alignof(status)),
		uint32(unsafe.Alignof(layout)),
		uint32(unsafe.Alignof(stats)),
	}
	return sizes, aligns
}

// LocalFieldLayout is the offset and size of every named field, measured on the
// structs cgo compiled from gusset.h. Declaration order matches Rust's
// gusset_abi_fields table. These are compiler facts, not the Go mirror structs:
// Submit copies CallHeader field by field, so a reorder of the Go struct would
// not be the layout Rust writes.
func LocalFieldLayout() (offsets, sizes [AbiFieldCount]uint32) {
	var (
		header C.CallHeader
		status C.FfiStatus
		layout C.AbiLayout
		stats  C.AllocStats
	)
	offsets = [AbiFieldCount]uint32{
		uint32(unsafe.Offsetof(header.trace_id)),
		uint32(unsafe.Offsetof(header.span_id)),
		uint32(unsafe.Offsetof(header.timeout_ns)),
		uint32(unsafe.Offsetof(header.flags)),
		uint32(unsafe.Offsetof(header.reserved)),
		uint32(unsafe.Offsetof(status.code)),
		uint32(unsafe.Offsetof(status.msg)),
		uint32(unsafe.Offsetof(status.msg_len)),
		uint32(unsafe.Offsetof(status.file)),
		uint32(unsafe.Offsetof(status.file_len)),
		uint32(unsafe.Offsetof(status.line)),
		uint32(unsafe.Offsetof(layout.version)),
		uint32(unsafe.Offsetof(layout.sizes)),
		uint32(unsafe.Offsetof(layout.aligns)),
		uint32(unsafe.Offsetof(stats.live_bytes)),
		uint32(unsafe.Offsetof(stats.peak_bytes)),
		uint32(unsafe.Offsetof(stats.alloc_count)),
		uint32(unsafe.Offsetof(stats.device_live_bytes)),
		uint32(unsafe.Offsetof(stats.unified_device_bytes)),
		uint32(unsafe.Offsetof(stats.parked_drops)),
	}
	sizes = [AbiFieldCount]uint32{
		uint32(unsafe.Sizeof(header.trace_id)),
		uint32(unsafe.Sizeof(header.span_id)),
		uint32(unsafe.Sizeof(header.timeout_ns)),
		uint32(unsafe.Sizeof(header.flags)),
		uint32(unsafe.Sizeof(header.reserved)),
		uint32(unsafe.Sizeof(status.code)),
		uint32(unsafe.Sizeof(status.msg)),
		uint32(unsafe.Sizeof(status.msg_len)),
		uint32(unsafe.Sizeof(status.file)),
		uint32(unsafe.Sizeof(status.file_len)),
		uint32(unsafe.Sizeof(status.line)),
		uint32(unsafe.Sizeof(layout.version)),
		uint32(unsafe.Sizeof(layout.sizes)),
		uint32(unsafe.Sizeof(layout.aligns)),
		uint32(unsafe.Sizeof(stats.live_bytes)),
		uint32(unsafe.Sizeof(stats.peak_bytes)),
		uint32(unsafe.Sizeof(stats.alloc_count)),
		uint32(unsafe.Sizeof(stats.device_live_bytes)),
		uint32(unsafe.Sizeof(stats.unified_device_bytes)),
		uint32(unsafe.Sizeof(stats.parked_drops)),
	}
	return offsets, sizes
}

// RustFieldLayout asks the linked staticlib for the same table. n is the count
// Rust reports; it is AbiFieldCount only when this package and the archive
// agree on how many fields cross. A short cap is not used here: the caller
// buffer is exactly AbiFieldCount, and a larger report is returned without
// writing past it.
func RustFieldLayout() (offsets, sizes [AbiFieldCount]uint32, n uint32) {
	reported := uint32(C.gusset_abi_fields(nil, nil, 0))
	if reported != AbiFieldCount {
		return offsets, sizes, reported
	}
	C.gusset_abi_fields(
		(*C.uint32_t)(unsafe.Pointer(&offsets[0])),
		(*C.uint32_t)(unsafe.Pointer(&sizes[0])),
		C.uint32_t(AbiFieldCount),
	)
	return offsets, sizes, reported
}

// AbiTypeNames labels the entries of AbiLayout for error messages.
var AbiTypeNames = [AbiTypeCount]string{"CallHeader", "FfiStatus", "AbiLayout", "AllocStats"}

func GetAbiLayout() AbiLayout {
	var cLayout C.AbiLayout
	C.gusset_abi_layout(&cLayout)
	out := AbiLayout{Version: uint32(cLayout.version)}
	for i := 0; i < AbiTypeCount; i++ {
		out.Sizes[i] = uint32(cLayout.sizes[i])
		out.Aligns[i] = uint32(cLayout.aligns[i])
	}
	return out
}

// The two calls Init makes into Rust, as variables so a test can stand in for
// them. A panic inside gusset_init cannot be provoked in a production build,
// and no export or environment knob may exist that does it.
var (
	cInit     = func() int { return int(C.gusset_init()) }
	drainLogs = DrainLogs
)

// initLogBytes is the size of the buffer Init drains the log ring into: the
// ring's whole capacity (LOG_RING_CAPACITY, 64 KiB), so one drain returns every
// line it holds and the last one is the newest.
const initLogBytes = 64 << 10

// Init initializes the Gusset runtime. gusset_init has no status out-parameter,
// so on a non-OK code the reason exists only as a line in the Rust log ring;
// Init drains the ring once and appends its last line to the error.
func Init() error {
	code := cInit()
	if code == FFI_OK {
		return nil
	}
	msg := "initialization failed"
	buf := make([]byte, initLogBytes)
	n := drainLogs(buf)
	if n > len(buf) {
		n = len(buf)
	}
	if line := lastLogLine(buf[:n]); line != "" {
		msg += ": " + line
	}
	return &Error{Code: code, Msg: msg}
}

// lastLogLine returns the last non-empty line of drained log bytes.
func lastLogLine(b []byte) string {
	lines := strings.Split(strings.TrimRight(string(b), "\n"), "\n")
	return strings.TrimSpace(lines[len(lines)-1])
}

// Shutdown shuts down the Gusset runtime.
func Shutdown(drainMS uint32) error {
	return shutdownError(int(C.gusset_shutdown(C.uint32_t(drainMS))))
}

const shutdownPanicMsg = "shutdown panicked; drain state unknown"

// shutdownError maps gusset_shutdown's return code. Only FFI_ERR means the
// drain budget expired: every non-OK code used to become that message, so a
// panic caught inside shutdown read as ErrShutdownIncomplete.
func shutdownError(code int) error {
	switch code {
	case FFI_OK:
		return nil
	case FFI_ERR:
		return &Error{Code: code, Msg: shutdownIncompleteMsg}
	case FFI_PANIC:
		return &Error{Code: code, Msg: shutdownPanicMsg}
	default:
		return &Error{Code: code, Msg: fmt.Sprintf("shutdown failed with unexpected code %d", code)}
	}
}

// HandleOpen opens a new Rust handle.
func HandleOpen(poolSize uint32, pipeWriteFD int) (unsafe.Pointer, error) {
	var cHandle *C.GussetHandle
	var st C.FfiStatus
	code := C.gusset_handle_open(C.uint32_t(poolSize), C.int32_t(pipeWriteFD), &cHandle, &st)
	if code != C.FFI_OK {
		return nil, statusToError(&st)
	}
	return unsafe.Pointer(cHandle), nil
}

// HandleClose closes a Rust handle.
func HandleClose(h unsafe.Pointer) error {
	var st C.FfiStatus
	return checkStatus(C.gusset_handle_close((*C.GussetHandle)(h), &st), &st)
}

// Ring is an attached completion ring (gusset_handle_ring). Every pointer is
// Rust memory that stays valid until RingRelease(Owner), whatever happens to
// the handle.
type Ring struct {
	Owner    unsafe.Pointer
	Shared   unsafe.Pointer
	Slots    unsafe.Pointer
	Capacity uint64
}

// Completion ring layout (gusset.h).
const (
	RingOffCapacity   = uintptr(C.GUSSET_RING_OFF_CAPACITY)
	RingOffSlotBytes  = uintptr(C.GUSSET_RING_OFF_SLOT_BYTES)
	RingOffWaiting    = uintptr(C.GUSSET_RING_OFF_WAITING)
	RingOffOverflow   = uintptr(C.GUSSET_RING_OFF_OVERFLOW)
	RingSlotBytes     = uintptr(C.GUSSET_RING_SLOT_BYTES)
	RingSlotOffRecord = uintptr(C.GUSSET_RING_SLOT_OFF_RECORD)
)

// HandleRing attaches a completion ring to the handle.
func HandleRing(h unsafe.Pointer) (Ring, error) {
	var st C.FfiStatus
	var owner *C.GussetRing
	var shared, slots *C.uint8_t
	var capacity C.uint64_t
	code := C.gusset_handle_ring((*C.GussetHandle)(h), &owner, &shared, &slots, &capacity, &st)
	if code != C.FFI_OK {
		return Ring{}, statusToError(&st)
	}
	return Ring{
		Owner:    unsafe.Pointer(owner),
		Shared:   unsafe.Pointer(shared),
		Slots:    unsafe.Pointer(slots),
		Capacity: uint64(capacity),
	}, nil
}

// RingRelease drops the reference HandleRing returned. Nothing may read the
// ring afterwards.
func RingRelease(owner unsafe.Pointer) {
	C.gusset_ring_release((*C.GussetRing)(owner))
}

// Submit submits a task.
func Submit(h unsafe.Pointer, header CallHeader, input []byte, bufferID uint64) (uint64, error) {
	var cHeader C.CallHeader
	for i := 0; i < 16; i++ {
		cHeader.trace_id[i] = C.uint8_t(header.TraceID[i])
	}
	for i := 0; i < 8; i++ {
		cHeader.span_id[i] = C.uint8_t(header.SpanID[i])
	}
	cHeader.timeout_ns = C.uint64_t(header.TimeoutNS)
	cHeader.flags = C.uint32_t(header.Flags)
	cHeader.reserved = C.uint32_t(header.Reserved)

	var inPtr *C.uint8_t
	var inLen C.size_t
	if len(input) > 0 {
		inPtr = (*C.uint8_t)(unsafe.Pointer(&input[0]))
		inLen = C.size_t(len(input))
	}

	var ticket C.uint64_t
	var st C.FfiStatus
	code := C.gusset_submit(
		(*C.GussetHandle)(h),
		&cHeader,
		inPtr,
		inLen,
		C.uint64_t(bufferID),
		&ticket,
		&st,
	)
	if code != C.FFI_OK {
		return 0, statusToError(&st)
	}
	return uint64(ticket), nil
}

// Take retrieves a job result.
func Take(h unsafe.Pointer, ticket uint64) (uint64, []byte, error) {
	var bufID C.uint64_t
	var outPtr *C.uint8_t
	var outLen C.size_t
	var st C.FfiStatus

	code := C.gusset_take(
		(*C.GussetHandle)(h),
		C.uint64_t(ticket),
		&bufID,
		&outPtr,
		&outLen,
		&st,
	)
	if code != C.FFI_OK {
		return 0, nil, statusToError(&st)
	}

	var slice []byte
	if outLen > 0 && outPtr != nil {
		slice = unsafe.Slice((*byte)(unsafe.Pointer(outPtr)), int(outLen))
	}

	return uint64(bufID), slice, nil
}

// Cancel cancels a task by ticket. A nil error does not mean the ticket was
// live: gusset_cancel does not report whether it found one.
func Cancel(h unsafe.Pointer, ticket uint64) error {
	var st C.FfiStatus
	return checkStatus(C.gusset_cancel((*C.GussetHandle)(h), C.uint64_t(ticket), &st), &st)
}

// CancelAll cancels all tasks on handle. How many it cancelled is not reported.
func CancelAll(h unsafe.Pointer) error {
	var st C.FfiStatus
	return checkStatus(C.gusset_cancel_all((*C.GussetHandle)(h), &st), &st)
}

// GetAllocStats retrieves allocator and external device memory statistics.
func GetAllocStats() AllocStats {
	var cStats C.AllocStats
	C.gusset_alloc_stats(&cStats)
	if unsafe.Sizeof(cStats) == unsafe.Sizeof(AllocStats{}) {
		return *(*AllocStats)(unsafe.Pointer(&cStats))
	}
	return AllocStats{
		LiveBytes:          uint64(cStats.live_bytes),
		PeakBytes:          uint64(cStats.peak_bytes),
		AllocCount:         uint64(cStats.alloc_count),
		DeviceLiveBytes:    uint64(cStats.device_live_bytes),
		UnifiedDeviceBytes: uint64(cStats.unified_device_bytes),
		ParkedDrops:        uint64(cStats.parked_drops),
	}
}

// DrainLogs drains logs from the internal buffer.
func DrainLogs(buf []byte) int {
	if len(buf) == 0 {
		return 0
	}
	var written C.size_t
	C.gusset_drain_logs((*C.uint8_t)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), &written)
	return int(written)
}

// BufAlloc allocates a 64-byte aligned buffer in Rust memory.
func BufAlloc(h unsafe.Pointer, len int) (uint64, []byte, error) {
	var id C.uint64_t
	var ptr *C.uint8_t
	var st C.FfiStatus

	code := C.gusset_buf_alloc((*C.GussetHandle)(h), C.size_t(len), &id, &ptr, &st)
	if code != C.FFI_OK {
		return 0, nil, statusToError(&st)
	}

	slice := unsafe.Slice((*byte)(unsafe.Pointer(ptr)), len)
	return uint64(id), slice, nil
}

// BufFree frees a Rust-owned buffer by id.
func BufFree(h unsafe.Pointer, id uint64) error {
	var st C.FfiStatus
	return checkStatus(C.gusset_buf_free((*C.GussetHandle)(h), C.uint64_t(id), &st), &st)
}
