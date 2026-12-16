import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import dio_npu_config as cfgmod
import dio_preflight as pf

GEMMINI = {
    "type": "GemminiRocc", "dim": 32, "input_bits": 8, "array_output_bits": 20, "accumulator_bits": 32,
    "spad_banks": 4, "spad_bank_rows": 4096, "acc_banks": 2, "acc_rows": 1024, "dma_max_bytes": 64,
    "dma_bus_bits": 128, "dataflow": "ws", "host_context": 0,
}


def build_record(sdk=0x00010000, instr=1):
    return struct.pack("<8sII", b"DIOLLAMA", sdk, instr)


def npu_record(cfg, protocol=0x00010001):
    vals = [protocol] + [cfg[n] for n in cfgmod.CONFIG_FIELDS] + [0, 0, 0]
    return struct.pack("<8s" + "I" * len(vals), cfgmod.NPU_MAGIC, *vals)


def make_elf(sections):
    """Minimal ELF64-LE with the given {name: bytes} sections."""
    names = b"\0"
    offsets = {}
    for name in [*sections, ".shstrtab"]:
        offsets[name] = len(names)
        names += name.encode() + b"\0"
    body = b"\0" * 64
    placed = {}
    for name, data in {**sections, ".shstrtab": names}.items():
        placed[name] = (len(body), len(data))
        body += data
    shoff = len(body)
    body += b"\0" * 64
    for name in [*sections, ".shstrtab"]:
        off, size = placed[name]
        body += struct.pack("<IIQQQQIIQQ", offsets[name], 1, 0, 0, off, size, 0, 0, 1, 0)
    header = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
    header += struct.pack("<HHIQQQIHHHHHH", 1, 243, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(sections) + 2, len(sections) + 1)
    return header + body[64:]


class ElfCase(unittest.TestCase):
    def elf(self, sections):
        fd, path = tempfile.mkstemp(suffix=".elf")
        self.addCleanup(os.unlink, path)
        with os.fdopen(fd, "wb") as fh:
            fh.write(make_elf(sections))
        return path

    def cfg(self, **kw):
        return cfgmod.build_config(None, {**{k: v for k, v in GEMMINI.items() if k != "type"}, "isa_revision": 1,
                                          "wired_hart": 0, **kw})


class DerivedConstants(unittest.TestCase):
    def test_dim32(self):
        cfg = cfgmod.build_config(None, {**{k: v for k, v in GEMMINI.items() if k != "type"}, "isa_revision": 1,
                                         "wired_hart": 0})
        d = cfgmod.derived_layout(cfg)
        # spad 4*4096 = 16384 rows = 2^14; acc 1024 rows = 2^10; data bits = max(14, 10)
        self.assertEqual(d, {"spad_rows": 16384, "local_data_bits": 14, "local_garbage_bit": 14})
        self.assertEqual(cfg["dataflow"], 1)

    def test_acc_dominates(self):
        cfg = cfgmod.build_config(None, {**{k: v for k, v in GEMMINI.items() if k != "type"}, "isa_revision": 1,
                                         "wired_hart": 0, "acc_rows": 1 << 16})
        self.assertEqual(cfgmod.derived_layout(cfg)["local_data_bits"], 16)

    def test_gem5_json_and_header(self):
        tree = {"system": {"gemmini": {**GEMMINI, "host_context": 2}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(tree, fh)
            cfg = cfgmod.build_config(path)
            out = os.path.join(tmp, "h.h")
            self.assertEqual(cfgmod.main(["--config", path, "-o", out]), 0)
            with open(out, encoding="utf-8") as fh:
                text = fh.read()
        self.assertEqual(cfg["wired_hart"], 2)
        self.assertIn("#define DIO_NPU_WIRED_HART 2", text)
        self.assertIn("#define DIO_NPU_LOCAL_GARBAGE_BIT 14", text)
        self.assertIn("#define DIO_NPU_DATAFLOW 1", text)
        self.assertIn("#define DIO_NPU_PRECISION 0\n", text)

    def test_validation_rejects(self):
        base = {k: v for k, v in GEMMINI.items() if k != "type"}
        for bad in ({"dim": 24}, {"input_bits": 4}, {"acc_banks": 1}, {"spad_bank_rows": 16},
                    {"dma_bus_bits": 12}, {"dma_max_bytes": 16}, {"array_output_bits": 40}, {"dataflow": "x"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                cfgmod.build_config(None, {**base, "isa_revision": 1, "wired_hart": 0, **bad})
        with self.assertRaises(ValueError):
            cfgmod.build_config(None, {**base, "isa_revision": 2, "wired_hart": 0})


class Preflight(ElfCase):
    def test_float_headers(self) -> None:
        for code, name, width, flow in ((1, "fp32", 32, "both"), (2, "fp16", 16, "ws"), (3, "bf16", 16, "ws")):
            cfg = self.cfg(precision=name, input_bits=width, array_output_bits=width, dataflow=flow, dim=16)
            header = cfgmod.render_header(cfg)
            self.assertIn(f"#define DIO_NPU_PRECISION {code}\n", header)
            self.assertIn(f"#define DIO_NPU_PRECISION_{name.upper()} {code}\n", header)
            self.assertIn("#define DIO_NPU_PRECISION_INT8 0\n", header)
            self.assertIn("#define DIO_NPU_PROTOCOL_VERSION UINT32_C(0x00010001)", header)

    def test_float_widths_and_dataflow(self) -> None:
        for name in ("fp32", "fp16", "bf16"):
            with self.assertRaisesRegex(ValueError, "Floating-point precision fixes the element widths"):
                self.cfg(precision=name)
        for name in ("fp16", "bf16"):
            for flow in ("both", "os"):
                with self.assertRaisesRegex(ValueError, "FP16 and BF16 need the WS dataflow"):
                    self.cfg(precision=name, input_bits=16, array_output_bits=16, dataflow=flow)

    def test_v1_0_profile_defaults_to_int8(self) -> None:
        record = struct.pack("<8s16I", b"DIONPU\0\0", 0x10000, 1, 8, 20, 32, 32, 4, 4096, 2, 1024, 64, 128, 1, 2, 0, 0)
        path = self.elf({".diollama.npu": record * 10})
        profile = pf.read_npu_profile(path)
        if profile is None:
            self.fail("missing v1.0 NPU profile")
        self.assertEqual(profile["precision"], 0)
        pf.check(path, False, self.cfg(wired_hart=2))

    def test_same_width_precision_mismatch(self) -> None:
        cfg = self.cfg(precision="fp16", input_bits=16, array_output_bits=16)
        path = self.elf({".diollama.npu": npu_record(cfg) * 9})
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, {**cfg, "precision": 3})
        self.assertEqual((ctx.exception.field, ctx.exception.expected, ctx.exception.actual), ("precision", 2, 3))

    def test_absent_and_legacy(self):
        path = self.elf({".text": b"\0" * 4})
        self.assertIsNone(pf.read_build_info(path))
        self.assertIsNone(pf.read_npu_profile(path))
        pf.check(path, False, None)
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, True, None)
        self.assertEqual(ctx.exception.field, "instrumentation")

    def test_build_info_and_instrumentation(self):
        path = self.elf({".diollama": build_record() * 3})
        self.assertEqual(pf.read_build_info(path), {"sdk_version": 0x10000, "instrumentation": 1})
        pf.check(path, True, None)
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, None)
        self.assertEqual((ctx.exception.expected, ctx.exception.actual), ("on", "off"))

    def test_mixed_records_rejected(self):
        path = self.elf({".diollama": build_record(instr=1) + build_record(instr=0)})
        with self.assertRaisesRegex(pf.PreflightError, "differing records"):
            pf.read_build_info(path)

    def test_unsupported_major(self):
        path = self.elf({".diollama": build_record(sdk=0x00020000, instr=0)})
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, None)
        self.assertEqual(ctx.exception.field, "sdk_version major")

    def test_npu_match_and_mismatch(self):
        cfg = ElfCase.cfg(self)
        path = self.elf({".diollama.npu": npu_record(cfg) * 2})
        profile = pf.read_npu_profile(path)
        if profile is None:
            self.fail("missing NPU profile")
        self.assertEqual({k: profile[k] for k in cfgmod.CONFIG_FIELDS}, cfg)
        pf.check(path, False, cfg)
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, {**cfg, "dim": 16})
        self.assertEqual((ctx.exception.field, ctx.exception.expected, ctx.exception.actual), ("dim", 32, 16))
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, {**cfg, "wired_hart": 1})
        self.assertEqual(ctx.exception.field, "wired_hart")

    def test_npu_protocol_major(self):
        cfg = ElfCase.cfg(self)
        path = self.elf({".diollama.npu": npu_record(cfg, protocol=0x00020000)})
        with self.assertRaises(pf.PreflightError) as ctx:
            pf.check(path, False, cfg)
        self.assertEqual(ctx.exception.field, "protocol_version major")

    def test_not_elf(self):
        fd, path = tempfile.mkstemp()
        self.addCleanup(os.unlink, path)
        os.write(fd, b"hello" * 20)
        os.close(fd)
        with self.assertRaises(pf.PreflightError):
            pf.read_build_info(path)


if __name__ == "__main__":
    unittest.main()
