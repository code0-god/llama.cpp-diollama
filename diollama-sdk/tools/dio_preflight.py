#!/usr/bin/env python3
"""ELF preflight for DioLlama runs (DioLlama SDK specification, sections 6, 7.1, 9.1).

Reads the .diollama build records and the .diollama.npu profile records from
an ELF64 little-endian binary and compares them with the runner's settings.
Stdlib only.
"""

import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dio_npu_config as npu_config

SUPPORTED_SDK_MAJOR = 1
BUILD_MAGIC = b"DIOLLAMA"
BUILD_RECORD = struct.Struct("<8sII")
NPU_RECORD_V1_0 = struct.Struct("<8s14I8x")
NPU_RECORD = struct.Struct("<8s" + "I" * len(npu_config.RECORD_FIELDS) + "12x")


class PreflightError(Exception):
    def __init__(self, field, expected, actual):
        super().__init__(f"preflight mismatch: {field}: expected {expected}, actual {actual}")
        self.field, self.expected, self.actual = field, expected, actual


def _section_data(elf_path, name):
    """Concatenated bytes of every ELF64-LE section called name, or None if there is none."""
    with open(elf_path, "rb") as fh:
        blob = fh.read()
    if blob[:4] != b"\x7fELF" or len(blob) < 64 or blob[4] != 2 or blob[5] != 1:
        raise PreflightError("elf", "ELF64 little-endian", elf_path)
    (shoff,) = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    if shoff == 0 or shnum == 0:
        return None
    headers = [struct.unpack_from("<IIQQQQ", blob, shoff + i * shentsize) for i in range(shnum)]
    strtab = headers[shstrndx]
    names = blob[strtab[4] : strtab[4] + strtab[5]]
    found = []
    for sh_name, sh_type, _flags, _addr, offset, size in headers:
        end = names.find(b"\0", sh_name)
        if names[sh_name:end] == name.encode() and sh_type != 8:
            found.append(blob[offset : offset + size])
    return b"".join(found) if found else None


def _records(data, name, record):
    if data is None:
        return None
    if not data or len(data) % record.size:
        raise PreflightError(name, f"a multiple of {record.size} bytes", f"{len(data)} bytes")
    chunks = [data[i : i + record.size] for i in range(0, len(data), record.size)]
    if any(chunk != chunks[0] for chunk in chunks):
        raise PreflightError(name, "identical records in every translation unit", "differing records (mixed TUs)")
    return record.unpack(chunks[0])


def read_build_info(elf_path):
    """{'sdk_version', 'instrumentation'} from section .diollama, or None for a non-SDK binary."""
    rec = _records(_section_data(elf_path, ".diollama"), ".diollama", BUILD_RECORD)
    if rec is None:
        return None
    if rec[0] != BUILD_MAGIC:
        raise PreflightError(".diollama magic", BUILD_MAGIC, rec[0])
    if rec[2] not in (0, 1):
        raise PreflightError(".diollama instrumentation", "0 or 1", rec[2])
    return {"sdk_version": rec[1], "instrumentation": rec[2]}


def read_npu_profile(elf_path):
    """Dict of npu_config.RECORD_FIELDS from section .diollama.npu, or None."""
    data = _section_data(elf_path, ".diollama.npu")
    # Ten legacy records and nine current records have the same byte count.
    legacy = data and len(data) >= 12 and struct.unpack_from("<I", data, 8)[0] == 0x00010000
    rec = _records(data, ".diollama.npu", NPU_RECORD_V1_0 if legacy else NPU_RECORD)
    if rec is None:
        return None
    if rec[0] != npu_config.NPU_MAGIC:
        raise PreflightError(".diollama.npu magic", npu_config.NPU_MAGIC, rec[0])
    profile = dict(zip(npu_config.RECORD_FIELDS, rec[1:]))
    profile.setdefault("precision", npu_config.PRECISION_CODES["int8"])
    return profile


def check(elf_path, instrumentation, npu):
    """Raise PreflightError unless the ELF agrees with the runner.

    npu is the runner's effective profile (npu_config.CONFIG_FIELDS, ints) or
    None when the runner has no NPU to compare; protocol_version is not a
    runner value and is only checked for a supported major.
    """
    info = read_build_info(elf_path)
    elf_on = bool(info and info["instrumentation"])
    if elf_on != instrumentation:
        raise PreflightError("instrumentation", "on" if elf_on else "off", "on" if instrumentation else "off")
    if info and info["sdk_version"] >> 16 != SUPPORTED_SDK_MAJOR:
        raise PreflightError("sdk_version major", SUPPORTED_SDK_MAJOR, info["sdk_version"] >> 16)
    profile = read_npu_profile(elf_path)
    if profile is None:
        return
    if profile["protocol_version"] >> 16 != SUPPORTED_SDK_MAJOR:
        raise PreflightError("protocol_version major", SUPPORTED_SDK_MAJOR, profile["protocol_version"] >> 16)
    if npu is None:
        return
    for name in npu_config.CONFIG_FIELDS:
        actual = npu.get(name)
        if actual != profile[name]:
            raise PreflightError(name, profile[name], "missing" if actual is None else actual)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check an ELF's DioLlama records against runner settings")
    ap.add_argument("elf")
    ap.add_argument("--instrumentation", choices=("on", "off"), help="runner setting (default: the ELF's own)")
    ap.add_argument("--npu-config", help="gem5 config.json holding the runner's effective NPU profile")
    args = ap.parse_args(argv)
    try:
        if args.instrumentation:
            instrumentation = args.instrumentation == "on"
        else:
            info = read_build_info(args.elf)
            instrumentation = bool(info and info["instrumentation"])
        npu = npu_config.build_config(args.npu_config) if args.npu_config else None
        check(args.elf, instrumentation, npu)
    except (PreflightError, ValueError, OSError) as err:
        print(f"dio_preflight: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
