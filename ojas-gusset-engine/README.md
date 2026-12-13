# ojas-gusset-engine

`ojas-gusset-engine` compiles the umbrella `staticlib` archive (`libgusset.a`) consumed by the Go client package (`github.com/bharathvbcr/ojas/go`) via self-contained CGO linker flags.

---

## Build & Linking Pipeline

```mermaid
flowchart TD
    accTitle: ojas-gusset-engine static library build and Go CGO linking pipeline
    accDescr: Follows Rust crates compiling into the libgusset.a staticlib archive, staging it with LLVM bitcode stripped, and linking into Go tests via self-contained CGO LDFLAGS.
    subgraph CargoStack["Rust Compilation Stack"]
        Crates["ojas-capi and the crates it links: ojas-core, ojas-cpu, ojas-data, ojas-device, ojas-infer, ojas-io, ojas-model, ojas-wgpu, ojas-metal (macOS)"]
        Engine["ojas-gusset-engine (crate-type = ['staticlib'])"]
        Build["make -C go engine (cargo build --locked -p ojas-gusset-engine)"]
        Archive["target/gusset-stage/libgusset.a (LLVM bitcode stripped)"]
    end

    subgraph LinkConfig["Self-Contained CGO Directives (go/ffi.go)"]
        CgoMac["#cgo darwin LDFLAGS: -lobjc and Apple frameworks"]
        CgoLinux["#cgo linux LDFLAGS: -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc"]
    end

    subgraph GoBuild["Go CGO Integration"]
        GoTest["make -C go test (CGO_CFLAGS=-DOJAS_ENGINE_SHA=...)"]
    end

    Crates --> Engine
    Engine --> Build
    Build --> Archive
    Archive --> CgoMac
    Archive --> CgoLinux
    CgoMac --> GoTest
    CgoLinux --> GoTest
```

---

## Compilation Invariants & Reminders

> [!NOTE]
> **Go Build Cache Invalidation & LTO Stripping:** `make -C go test` builds `ojas-gusset-engine`, strips embedded LLVM bitcode sections via `go/stage_archive.sh` into `target/gusset-stage/libgusset.a` (required by Go 1.27.4+'s cgo LTO check), and passes the archive's SHA-256 prefix in `CGO_CFLAGS` so Go automatically relinks when `libgusset.a` changes without `-a`, `PKG_CONFIG_PATH`, or `-tags gusset_pkgconfig`.
