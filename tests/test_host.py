"""pie.imaging.host: architecture of a program file, binfmt_misc emulator detection, the per-tool execution mode, and
the missing-library check. Everything is synthetic: ELF headers, binfmt_misc entries, an emulator root filesystem and
its "dynamic loader" (a shell script) are written to tmp_path."""
import json
import os
import sys
from pathlib import Path

import pytest

from pie.imaging import host

posix = pytest.mark.skipif(os.name == "nt", reason="needs symlinks and executable scripts")

# what FEX-Emu and qemu-user-static register for x86-64 (magic and mask copied from their binfmt_misc entries)
FEX_X86_64 = ("enabled\ninterpreter /usr/bin/FEX\nflags: POCF\noffset 0\n"
              "magic 7f454c4602010100000000000000000002003e00\nmask fffffffffffefefcfffffffffffffffffeffffff\n")
QEMU_X86_64 = ("enabled\ninterpreter /usr/bin/qemu-x86_64-static\nflags: F\noffset 0\n"
               "magic 7f454c4602010100000000000000000002003e00\nmask fffffffffffefe00fffffffffffffffffeffffff\n")
WSL_INTEROP = "enabled\ninterpreter /init\nflags: PF\noffset 0\nmagic 4d5a\n"            # Windows PE files, not ELF


def _elf(path, arch, e_type=2):
    header = bytearray(host._elf_header(arch))
    header[16:18] = e_type.to_bytes(2, "little")        # 2 = executable, 3 = position-independent executable
    path.write_bytes(bytes(header) + bytes(44))
    return path


def _binfmt(tmp_path, **entries):
    d = tmp_path / "binfmt_misc"
    d.mkdir()
    (d / "register").write_text("")
    (d / "status").write_text("enabled\n")
    for name, text in entries.items():
        (d / name.replace("_", "-", 1)).write_text(text)
    return d


def test_binary_arch_reads_elf_scripts_and_rejects_the_rest(tmp_path):
    assert host.binary_arch(_elf(tmp_path / "a", "x86_64")) == "x86_64"
    assert host.binary_arch(_elf(tmp_path / "b", "aarch64", e_type=3)) == "aarch64"
    (tmp_path / "c.sh").write_text("#!/bin/tcsh -f\necho\n")
    assert host.binary_arch(tmp_path / "c.sh") == "script"
    (tmp_path / "d").write_bytes(b"\x7fELF")                              # truncated header
    (tmp_path / "e").write_text("plain text")
    assert host.binary_arch(tmp_path / "d") is None and host.binary_arch(tmp_path / "e") is None
    assert host.binary_arch(tmp_path / "absent") is None
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "a")                                       # FSL's bin/ is largely symlinks
    assert host.binary_arch(link) == "x86_64"


def test_big_endian_and_unlisted_machines_are_named_not_guessed(tmp_path):
    header = bytearray(host._elf_header("x86_64"))
    header[5] = 2                                                         # big-endian data
    header[18:20] = (22).to_bytes(2, "big")                               # s390x
    (tmp_path / "s").write_bytes(bytes(header))
    assert host.binary_arch(tmp_path / "s") == "s390x"
    header[18:20] = (999).to_bytes(2, "big")
    (tmp_path / "u").write_bytes(bytes(header))
    assert host.binary_arch(tmp_path / "u") == "elf-machine-999"


def test_emulators_match_magic_under_mask_for_both_executable_types(tmp_path):
    d = _binfmt(tmp_path, FEX_x86_64=FEX_X86_64, WSLInterop=WSL_INTEROP)
    assert host.emulators("x86_64", d) == [{"name": "FEX-x86_64", "interpreter": "/usr/bin/FEX"}]
    assert host.emulators("aarch64", d) == []                             # the x86-64 handler does not take ARM programs
    pie_header = bytearray(host._elf_header("x86_64"))
    pie_header[16] = 3                                                    # ET_DYN: the mask ignores that bit
    assert host._handles(FEX_X86_64, bytes(pie_header)) == "/usr/bin/FEX"
    assert host.emulators("x86_64", tmp_path / "nowhere") == []           # not Linux, or binfmt_misc not mounted


def test_disabled_and_extension_entries_do_not_count(tmp_path):
    d = _binfmt(tmp_path, FEX_x86_64=FEX_X86_64.replace("enabled", "disabled", 1),
                jar="enabled\ninterpreter /usr/bin/jexec\nflags: \nextension .jar\n",
                broken="enabled\ninterpreter /x\nflags: \noffset 0\nmagic zz\n")
    assert host.emulators("x86_64", d) == []


def test_probe_modes(tmp_path):
    x86, arm = _elf(tmp_path / "mri_convert", "x86_64"), _elf(tmp_path / "fslmaths", "aarch64")
    (tmp_path / "plain").mkdir()
    (tmp_path / "bridged").mkdir()
    none = _binfmt(tmp_path / "plain", WSLInterop=WSL_INTEROP)
    fex = _binfmt(tmp_path / "bridged", FEX_x86_64=FEX_X86_64, WSLInterop=WSL_INTEROP)
    assert host.probe(arm, "aarch64", none)["mode"] == "native"
    assert host.probe(x86, "x86_64", none)["mode"] == "native"
    blocked = host.probe(x86, "aarch64", none)
    assert blocked["mode"] == "blocked" and "x86_64" in blocked["note"] and "aarch64" in blocked["note"]
    emulated = host.probe(x86, "aarch64", fex)
    assert emulated["mode"] == "emulated" and "FEX-x86_64" in emulated["note"] and "GPU" not in emulated["note"]
    assert "cannot use the GPU" in host.probe(x86, "aarch64", fex, gpu=True)["note"]
    assert host.probe(tmp_path / "absent", "aarch64", none)["mode"] == "missing"
    assert host.probe(None, "aarch64", none) == {"path": None, "arch": None, "mode": "missing", "note": ""}


def test_two_handlers_for_one_architecture_are_reported(tmp_path):
    d = _binfmt(tmp_path, FEX_x86_64=FEX_X86_64, qemu_x86_64=QEMU_X86_64)
    note = host.probe(_elf(tmp_path / "p", "x86_64"), "aarch64", d)["note"]
    assert "FEX-x86_64" in note and "qemu-x86_64" in note and "several handlers" in note


def test_a_tool_given_as_a_folder_is_read_from_its_first_elf(tmp_path):
    tool = tmp_path / "CAT12"
    (tool / "standalone").mkdir(parents=True)
    (tool / "standalone" / "cat_standalone.sh").write_text("#!/bin/bash\n")
    (tool / "readme.txt").write_text("text")
    assert host.probe(tool, "aarch64", tmp_path / "nowhere")["mode"] == "unknown"       # scripts only: nothing to read
    _elf(tool / "standalone" / "spm25", "x86_64")
    assert host.first_elf(tool) == tool / "standalone" / "spm25"
    assert host.probe(tool, "aarch64", tmp_path / "nowhere")["mode"] == "blocked"
    assert host.probe(tool, "x86_64", tmp_path / "nowhere")["mode"] == "native"


def test_record_and_cli_exit_status(tmp_path, monkeypatch, capsys):
    fs, fsl = tmp_path / "freesurfer", tmp_path / "fsl"
    (fs / "bin").mkdir(parents=True)
    (fsl / "bin").mkdir(parents=True)
    _elf(fs / "bin" / "mri_convert", "x86_64")
    _elf(fsl / "bin" / "fslmaths", "aarch64")
    _elf(fsl / "bin" / "eddy_cuda", "x86_64")
    env = {"HOME": str(tmp_path), "PIE_FREESURFER_HOME": str(fs), "FSLDIR": str(fsl), "PATH": str(tmp_path / "empty")}
    monkeypatch.setattr(host, "machine", lambda: "aarch64")
    d = _binfmt(tmp_path, FEX_x86_64=FEX_X86_64)
    rec = host.record(env, d)
    assert rec["machine"] == "aarch64" and rec["emulators"] == {"x86_64": [{"name": "FEX-x86_64", "interpreter": "/usr/bin/FEX"}]}
    modes = {name: p["mode"] for name, p in rec["tools"].items()}
    assert modes["freesurfer"] == "emulated" and modes["fsl"] == "native" and modes["cat12"] == "missing"
    assert modes["fsl_eddy_cuda"] == "emulated" and "cannot use the GPU" in rec["tools"]["fsl_eddy_cuda"]["note"]
    json.dumps(rec)                                                                    # JSON-ready as promised

    monkeypatch.setattr(host, "record", lambda: rec)
    assert host.main([]) == 0 and "emulated" in capsys.readouterr().out
    blocked = dict(rec, tools=dict(rec["tools"], freesurfer=dict(rec["tools"]["freesurfer"], mode="blocked")))
    monkeypatch.setattr(host, "record", lambda: blocked)
    assert host.main(["--json"]) == 1 and json.loads(capsys.readouterr().out)["machine"] == "aarch64"


def _fex_home(tmp_path, answer="exit 0\n"):
    """A home folder with FEX-Emu's layout: Config.json naming a root filesystem that is shaped like FEX's Ubuntu image
    (``/lib64/ld-linux-x86-64.so.2`` is an ABSOLUTE symlink, valid only inside the root) and whose "loader" is a shell
    script answering ``--list <program>`` with ``answer``. Returns (environment, root)."""
    home = tmp_path / "home"
    root = home / ".local" / "share" / "fex-emu" / "RootFS" / "Ubuntu_22_04"
    real = root / "usr" / "lib" / "x86_64-linux-gnu"
    real.mkdir(parents=True)
    (root / "usr" / "lib64").mkdir()
    (root / "lib").symlink_to("usr/lib")
    (root / "lib64").symlink_to("usr/lib64")
    (root / "usr" / "lib64" / "ld-linux-x86-64.so.2").symlink_to("/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")
    loader = real / "ld-linux-x86-64.so.2"
    loader.write_text("#!/bin/sh\n" + answer)
    loader.chmod(0o755)
    (home / ".config" / "fex-emu").mkdir(parents=True)
    (home / ".config" / "fex-emu" / "Config.json").write_text(json.dumps({"Config": {"RootFS": "Ubuntu_22_04"}, "ThunksDB": {}}))
    (tmp_path / "nobin").mkdir(exist_ok=True)                              # PATH without FEXGetConfig: the config is read
    return {"HOME": str(home), "PATH": str(tmp_path / "nobin")}, root


@posix
def test_resolve_in_root_restarts_absolute_links_at_the_root(tmp_path):
    _, root = _fex_home(tmp_path)
    loader = root / "usr" / "lib" / "x86_64-linux-gnu" / "ld-linux-x86-64.so.2"
    assert host.resolve_in_root(root, "/lib64/ld-linux-x86-64.so.2") == loader         # not the host's /lib/x86_64-linux-gnu
    assert host.resolve_in_root(root, "/lib/../../../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2") == loader   # ".." stays inside
    assert host.resolve_in_root(root, "/lib64/absent.so") is None
    (root / "a").symlink_to("/b")
    (root / "b").symlink_to("/a")
    assert host.resolve_in_root(root, "/a") is None                       # a link loop ends


@posix
def test_guest_roots_come_from_fex_config_and_qemu_prefix(tmp_path):
    env, root = _fex_home(tmp_path)
    assert host.fex_rootfs(env) == root and host.guest_roots(env) == [root, Path("/")]
    fake = tmp_path / "nobin" / "FEXGetConfig"                            # FEX's own tool: silent unless its server runs
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    assert host.fex_rootfs(env) == root                                   # silence falls back to the configuration
    fake.write_text(f"#!/bin/sh\necho {tmp_path}/mounted\n")
    assert host.fex_rootfs(env) == tmp_path / "mounted"                   # an answer (a mounted image) wins
    fake.unlink()
    assert host.fex_rootfs({"HOME": str(tmp_path / "nobody"), "PATH": str(tmp_path / "nobin")}) is None
    (tmp_path / "sysroot").mkdir()
    assert host.guest_roots(dict(env, QEMU_LD_PREFIX=str(tmp_path / "sysroot"))) == [root, tmp_path / "sysroot", Path("/")]
    config = Path(env["HOME"]) / ".config" / "fex-emu" / "Config.json"
    config.write_text(json.dumps({"Config": {"RootFS": str(tmp_path / "sysroot")}}))                # an absolute path
    assert host.guest_roots(env) == [tmp_path / "sysroot", Path("/")]
    config.write_text(json.dumps({"Config": {"RootFS": "Ubuntu_22_04.sqsh"}}))                      # an image, not a folder
    assert host.guest_roots(env) == [Path("/")]
    config.write_text("not json")
    assert host.guest_roots(env) == [Path("/")]
    data = tmp_path / "data"
    (data / "fex-emu" / "RootFS" / "Fedora_40").mkdir(parents=True)
    config.write_text(json.dumps({"Config": {"RootFS": "Fedora_40"}}))
    assert host.guest_roots(dict(env, XDG_DATA_HOME=str(data))) == [data / "fex-emu" / "RootFS" / "Fedora_40", Path("/")]


@posix
def test_missing_libraries_asks_the_loader_inside_the_emulator_root(tmp_path, monkeypatch):
    program = _elf(tmp_path / "gauss_4dfp", "x86_64")
    stop = ('echo "$2: error while loading shared libraries: libquadmath.so.0: cannot open shared object file: '
            'No such file or directory" >&2\nexit 127\n')                 # the loader stops at the first one
    env, _ = _fex_home(tmp_path / "a", stop)
    assert host.missing_libraries(program, "aarch64", env) == ["libquadmath.so.0"]
    listing = ("printf '\\tlinux-vdso.so.1 (0x1)\\n\\tlibz.so.1 => not found\\n\\tlibm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x2)\\n"
               "\\tlibaec.so.0 => not found\\n'\n")
    env, _ = _fex_home(tmp_path / "b", listing)
    assert host.missing_libraries(program, "aarch64", env) == ["libaec.so.0", "libz.so.1"]
    env, _ = _fex_home(tmp_path / "c", "printf '\\tlibm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x2)\\n'\n")
    assert host.missing_libraries(program, "aarch64", env) == []
    env, _ = _fex_home(tmp_path / "d", 'printf "\\t%s => not found\\n" "$2"\n')        # the loader names the path it was given
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "gauss").symlink_to(program)                                   # FSL's and conda's bin/ are links
    assert host.missing_libraries(tmp_path / "bin" / "gauss", "aarch64", env) == [str(program.resolve())]   # $ORIGIN = the real folder
    (tmp_path / "recon-all").write_text("#!/bin/tcsh -f\n")
    assert host.missing_libraries(tmp_path / "recon-all", "aarch64", env) == []        # a script has no libraries
    assert host.missing_libraries(tmp_path / "absent", "aarch64", env) == []
    monkeypatch.setattr(host, "guest_roots", lambda env=None: [tmp_path / "nowhere"])
    assert host.missing_libraries(program, "aarch64", env) is None                     # no loader to ask: not "none missing"
    assert host.missing_libraries(_elf(tmp_path / "s390", "s390x"), "aarch64", env) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="asks this machine's own dynamic loader")
def test_a_native_program_is_asked_of_the_host_loader():
    assert host.missing_libraries(sys.executable) in ([], None)           # None: a libc whose loader is not glibc's


def test_library_report_and_cli_libs(tmp_path, monkeypatch, capsys):
    fs_bin = tmp_path / "freesurfer" / "bin"
    fs_bin.mkdir(parents=True)
    for name in ("mri_convert", "gauss_4dfp", "imgreg_4dfp", "segmentSubject"):
        _elf(fs_bin / name, "x86_64")
    (fs_bin / "recon-all").write_text("#!/bin/tcsh -f\n")                 # scripts are not asked about
    answers = {"mri_convert": [], "gauss_4dfp": ["libquadmath.so.0"], "imgreg_4dfp": ["libquadmath.so.0"], "segmentSubject": None}
    monkeypatch.setattr(host, "missing_libraries", lambda p, host=None, env=None: answers[Path(p).name])
    rep = host.library_report(fs_bin)
    assert rep == {"folder": str(fs_bin), "programs": 4, "not_checked": 1, "missing": {"libquadmath.so.0": ["gauss_4dfp", "imgreg_4dfp"]}}
    assert host.library_report(tmp_path / "absent")["programs"] == 0 and host.library_report(None)["folder"] is None

    env = {"HOME": str(tmp_path), "PIE_FREESURFER_HOME": str(tmp_path / "freesurfer")}
    assert host.tool_folders(env) == {"freesurfer": fs_bin, "fsl": tmp_path / "fsl" / "bin"}
    assert host.tool_folders({"HOME": str(tmp_path)})["freesurfer"] is None
    monkeypatch.setattr(host, "tool_folders", lambda: host_folders)
    host_folders = {"freesurfer": fs_bin, "fsl": None}
    monkeypatch.setattr(host, "record", lambda: {"machine": "aarch64", "platform": "test", "wsl": False, "emulators": {}, "tools": {}})
    assert host.main(["--libs"]) == 0
    out = capsys.readouterr().out
    assert "libquadmath.so.0" in out and "2 programs: gauss_4dfp imgreg_4dfp" in out and "1 not checked" in out
    assert "libraries, fsl: 0 programs in (not set); none missing" in out
    assert host.main(["--libs", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["libraries"]["freesurfer"]["missing"] == {"libquadmath.so.0": ["gauss_4dfp", "imgreg_4dfp"]}
    assert host.main([]) == 0 and "libraries" not in capsys.readouterr().out          # the scan runs only when asked for


@pytest.mark.parametrize("reported, expected", [("AMD64", "x86_64"), ("arm64", "aarch64"), ("x86_64", "x86_64")])
def test_machine_names_are_normalised(monkeypatch, reported, expected):
    monkeypatch.setattr(host.platform, "machine", lambda: reported)
    assert host.machine() == expected
