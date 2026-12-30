const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const lattice_optimize = b.option(
        std.builtin.OptimizeMode,
        "lattice-optimize",
        "Optimization mode for LatticeDB dependency (defaults to ReleaseFast so GGUF/HNSW kernels run at native speed)",
    ) orelse if (optimize == .Debug) .ReleaseFast else optimize;
    const enable_lattice = b.option(bool, "enable-lattice", "Enable the LatticeDB-backed storage adapter") orelse true;
    const explicit_include = b.option([]const u8, "lattice-include", "Optional override directory containing lattice.h") orelse
        envPath(b, "LATTICE_INCLUDE") orelse
        envPrefixPath(b, "include") orelse
        "";
    const explicit_lib = b.option([]const u8, "lattice-lib", "Optional override directory containing liblattice") orelse
        envLatticeLibPath(b) orelse
        envPrefixPath(b, "lib") orelse
        "";

    var zig_lattice_lib: ?*std.Build.Step.Compile = null;
    var zig_lattice_include: ?std.Build.LazyPath = null;
    if (enable_lattice and explicit_include.len == 0 and explicit_lib.len == 0) {
        if (b.lazyDependency("lattice", .{
            .target = target,
            .optimize = lattice_optimize,
        })) |lattice_dep| {
            zig_lattice_include = lattice_dep.path("include");
            zig_lattice_lib = b.addLibrary(.{
                .name = "lattice",
                .root_module = lattice_dep.module("lattice"),
                .linkage = .static,
            });
        }
    }

    const build_options = b.addOptions();
    build_options.addOption(bool, "enable_lattice", enable_lattice);

    const exe_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe_module.addOptions("build_options", build_options);
    const exe = b.addExecutable(.{
        .name = "quipu",
        .root_module = exe_module,
    });
    if (enable_lattice) {
        linkLattice(exe_module, zig_lattice_lib, zig_lattice_include, explicit_include, explicit_lib);
    }

    b.installArtifact(exe);

    const test_module = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_module.addOptions("build_options", build_options);
    if (enable_lattice) {
        linkLattice(test_module, zig_lattice_lib, zig_lattice_include, explicit_include, explicit_lib);
    }
    const test_filters = b.option([]const []const u8, "test-filter", "Run only tests whose names contain this text") orelse &.{};
    const unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = test_filters,
    });

    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run core unit tests");
    test_step.dependOn(&run_unit_tests.step);
}

fn linkLattice(
    mod: *std.Build.Module,
    zig_lattice_lib: ?*std.Build.Step.Compile,
    zig_lattice_include: ?std.Build.LazyPath,
    explicit_include: []const u8,
    explicit_lib: []const u8,
) void {
    if (zig_lattice_lib) |lib| {
        if (zig_lattice_include) |inc| {
            mod.addIncludePath(inc);
        }
        mod.linkLibrary(lib);
        mod.link_libc = true;
        return;
    }
    if (explicit_include.len != 0) mod.addIncludePath(.{ .cwd_relative = explicit_include });
    if (explicit_lib.len != 0) {
        mod.addLibraryPath(.{ .cwd_relative = explicit_lib });
        mod.addRPath(.{ .cwd_relative = explicit_lib });
    }
    mod.linkSystemLibrary("lattice", .{ .use_pkg_config = .no });
    mod.link_libc = true;
}

fn envPath(b: *std.Build, name: []const u8) ?[]const u8 {
    return b.graph.environ_map.get(name);
}

fn envPrefixPath(b: *std.Build, child: []const u8) ?[]const u8 {
    const prefix = envPath(b, "LATTICE_PREFIX") orelse return null;
    return b.pathJoin(&.{ prefix, child });
}

fn envLatticeLibPath(b: *std.Build) ?[]const u8 {
    if (envPath(b, "LATTICE_LIB_DIR")) |path| return path;
    if (envPath(b, "LATTICE_LIB_PATH")) |path| return std.fs.path.dirname(path) orelse path;
    return null;
}
