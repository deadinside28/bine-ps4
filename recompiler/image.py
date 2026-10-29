"""Read this project's plaintext PS4 images and DWARF unwind function ranges.

All addresses are module-relative guest addresses, never host code pointers.
Use the existing checked SELF reader and library-identity parser.
"""
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from link_modules import module  # noqa: E402
from prepare import sfo, span  # noqa: E402


class Image:
    def __init__(self, path):
        self.path = Path(path)
        self.info = module(self.path)
        self.data = self.info["elf"]
        self.loads = [p for p in self.info["ph"] if p["type"] == 1]
        self.executable = [p for p in self.loads if p["flags"] & 1]

    def offset(self, address, size=1):
        for p in self.loads:
            if p["vaddr"] <= address and address + size <= p["vaddr"] + p["filesz"]:
                return p["offset"] + address - p["vaddr"]
        raise ValueError(f"address not file-backed: {address:#x}+{size:#x}")

    def code(self, address, size):
        if not any(p["vaddr"] <= address and address + size <= p["vaddr"] + p["filesz"]
                   for p in self.executable):
            raise ValueError(f"FDE is outside executable file bytes: {address:#x}+{size:#x}")
        return span(self.data, self.offset(address, size), size)

    def reader(self, address, size):
        return Reader(self, address, address + size)

    def functions(self):
        """Decode .eh_frame_hdr search entries and their FDE/CIE encodings.

        An FDE is a code range, not proof of a complete source-level function.
        No scanning for E8 bytes and no assumption that every FDE has one CIE.
        """
        headers = [p for p in self.info["ph"] if p["type"] == 0x6474E550]
        if not headers:
            return []
        if len(headers) != 1:
            raise ValueError("multiple unwind search tables")
        ph = headers[0]
        r = self.reader(ph["vaddr"], ph["filesz"])
        version, eh_encoding, count_encoding, table_encoding = r.take("BBBB")
        if version != 1 or table_encoding == 0xFF:
            raise ValueError("unsupported .eh_frame_hdr layout")
        r.pointer(eh_encoding, ph["vaddr"])
        count = r.pointer(count_encoding, ph["vaddr"])
        if not 0 <= count <= 1_000_000:
            raise ValueError("unreasonable FDE count")
        entries = [(r.pointer(table_encoding, ph["vaddr"]),
                    r.pointer(table_encoding, ph["vaddr"])) for _ in range(count)]
        cies, result = {}, []
        for start, fde in entries:
            record = self.record(fde)
            delta = record.take("I")[0]
            cie_address = fde + 4 - delta
            if cie_address not in cies:
                cies[cie_address] = self.cie(cie_address)
            cie = cies[cie_address]
            address = record.pointer(cie["encoding"])
            size = record.pointer(cie["encoding"] & 15)
            if address != start or not 0 < size <= 16 * 1024 * 1024:
                raise ValueError(f"invalid FDE range at {fde:#x}")
            self.code(address, size)
            lsda = None
            if cie["augmentation"].startswith("z"):
                augmentation_end = record.uleb() + record.address
                if cie["lsda_encoding"] != 0xFF:
                    lsda = record.pointer(cie["lsda_encoding"])
                if record.address > augmentation_end or augmentation_end > record.end:
                    raise ValueError("bad FDE augmentation length")
            result.append(dict(address=address, size=size, fde=fde,
                               cie=cie_address, lsda=lsda))
        return sorted(result, key=lambda f: (f["address"], f["size"]))

    def record(self, address):
        length = struct.unpack("<I", span(self.data, self.offset(address, 4), 4))[0]
        if length in (0, 0xFFFFFFFF):
            raise ValueError("empty/DWARF64 unwind record is unsupported")
        self.offset(address + 4, length)
        return self.reader(address + 4, length)

    def cie(self, address):
        r = self.record(address)
        if r.take("I")[0] != 0:
            raise ValueError("FDE CIE pointer does not name a CIE")
        version = r.take("B")[0]
        if version not in (1, 3):
            raise ValueError(f"unsupported CIE version {version}")
        augmentation = r.string()
        r.uleb()  # code alignment
        r.sleb()  # data alignment
        r.take("B") if version == 1 else r.uleb()  # return-address register
        encoding, lsda_encoding = 0, 0xFF
        if augmentation.startswith("z"):
            end = r.uleb() + r.address
            for char in augmentation[1:]:
                if char == "R":
                    encoding = r.take("B")[0]
                elif char == "L":
                    lsda_encoding = r.take("B")[0]
                elif char == "P":
                    r.pointer(r.take("B")[0], allow_indirect=True)
                elif char != "S":
                    raise ValueError(f"unsupported CIE augmentation {augmentation}")
            if r.address > end or end > r.end:
                raise ValueError("bad CIE augmentation length")
        elif augmentation:
            raise ValueError(f"unsupported CIE augmentation {augmentation}")
        return dict(encoding=encoding, lsda_encoding=lsda_encoding,
                    augmentation=augmentation)


class Reader:
    def __init__(self, image, address, end):
        self.image, self.address, self.end = image, address, end

    def take(self, fmt):
        size = struct.calcsize("<" + fmt)
        if self.address + size > self.end:
            raise ValueError("truncated unwind record")
        result = struct.unpack("<" + fmt,
                               span(self.image.data, self.image.offset(self.address, size), size))
        self.address += size
        return result

    def uleb(self):
        value, shift = 0, 0
        while shift < 64:
            byte = self.take("B")[0]
            value |= (byte & 127) << shift
            if not byte & 128:
                return value
            shift += 7
        raise ValueError("oversized LEB128")

    def sleb(self):
        value, shift = 0, 0
        while shift < 64:
            byte = self.take("B")[0]
            value |= (byte & 127) << shift
            shift += 7
            if not byte & 128:
                return value - (1 << shift) if byte & 64 else value
        raise ValueError("oversized LEB128")

    def string(self):
        data = bytearray()
        while self.address < self.end:
            byte = self.take("B")[0]
            if byte == 0:
                return data.decode("ascii")
            data.append(byte)
        raise ValueError("unterminated CIE string")

    def pointer(self, encoding, data_base=None, allow_indirect=False):
        if encoding == 0xFF:
            raise ValueError("missing required unwind pointer")
        if encoding & 0x80 and not allow_indirect:
            raise ValueError("indirect unwind pointer requires memory resolution")
        address = self.address
        fmt = encoding & 15
        formats = {0: "Q", 2: "H", 3: "I", 4: "Q", 10: "h", 11: "i", 12: "q"}
        if fmt in formats:
            value = self.take(formats[fmt])[0]
        elif fmt == 1:
            value = self.uleb()
        elif fmt == 9:
            value = self.sleb()
        else:
            raise ValueError(f"unsupported DW_EH_PE format {encoding:#x}")
        application = encoding & 0x70
        if application == 0x10:
            value += address
        elif application == 0x30 and data_base is not None:
            value += data_base
        elif application:
            raise ValueError(f"unsupported DW_EH_PE base {encoding:#x}")
        return value
