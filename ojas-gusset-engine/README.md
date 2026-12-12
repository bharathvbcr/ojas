# ojas-gusset-engine

`ojas-gusset-engine` compiles the umbrella `staticlib` archive (`libgusset.a`) consumed by the Go client package (`github.com/bharathvbcr/ojas/go`) via CGO and `pkg-config`.

---

## Build & Linking Pipeline

```mermaid
flowchart TD
    accTitle: ojas-gusset-engine static library build and Go CGO linking pipeline
    accDescr: Follows Rust crates compiling into the libgusset.a staticlib archive, wiring platform linker flags through macOS or Linux pkg-config files, and linking into Go tests via CGO.
    subgraph CargoStack["Rust Compilation Stack"]
        Crates["ojas-capi and the crates it links: ojas-core, ojas-cpu, ojas-data, ojas-device, ojas-infer, ojas-io, ojas-model, ojas-wgpu, ojas-metal (macOS)"]
        Engine["ojas-gusset-engine (crate-type = ['staticlib'])"]
        Build["cargo build -p ojas-gusset-engine [--release]"]
        Archive["target/[debug|release]/libgusset.a"]
    end

    subgraph LinkConfig["pkg-config Wiring"]
        PCMac["go/gusset.pc (macOS: -lobjc and frameworks incl. Metal, Accelerate, Foundation)"]
        PCLinux["go/linux/gusset.pc (Linux system libs: -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc)"]
    end

    subgraph GoBuild["Go CGO Integration"]
        GoTest["go test -a -tags gusset_pkgconfig ./..."]
    end

    Crates --> Engine
    Engine --> Build
    Build --> Archive
    Archive --> PCMac
    Archive --> PCLinux
    PCMac --> GoTest
    PCLinux --> GoTest
```

---

## Pkg-Config Specification (`go/gusset.pc`)

```ini
prefix=${pcfiledir}/..
libdir=${prefix}/target/debug
includedir=${pcfiledir}/../../../devtools/gusset/internal/ffi

Name: gusset
Description: ojas umbrella staticlib (libgusset.a)
Version: 0.0.2
Libs: -L${libdir} -lgusset -lpthread -lm -ldl -lobjc -framework Metal -framework Foundation -framework QuartzCore -framework CoreFoundation -framework CoreGraphics -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework ImageIO -framework VideoToolbox
Cflags: -I${includedir}
```

---

## Compilation Invariants & Reminders

> [!CAUTION]
> **Go Build Cache Invalidation:** Go's build caching mechanism does not monitor changes to externally built C/Rust archives like `libgusset.a`. When rebuilding `ojas-gusset-engine`, **always run `go test` with the `-a` flag** (force recompile) to avoid linking against stale object files:
> ```bash
> cargo build -p ojas-gusset-engine
> cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -v -count=1 ./...
> ```

> [!NOTE]
> On Linux machines, point `PKG_CONFIG_PATH` to `go/linux` so that macOS-specific frameworks (`-framework Accelerate`, `-framework Metal`) are omitted in favor of standard Linux runtime libraries.
