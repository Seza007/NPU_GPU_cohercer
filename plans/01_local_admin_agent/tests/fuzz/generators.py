"""Seeded random generators for synthetic secrets and technical text.

All data is synthetic/invented. No real secrets, names, or identifiers.
Generators use a fixed seed for reproducibility.
"""

from __future__ import annotations
import random
import string
import struct
import base64
import uuid as _uuid_mod


class SeededGen:
    """Seeded random generator producing synthetic secrets."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    # ---- IPv4 variants ---------------------------------------------------

    def ipv4(self) -> str:
        return ".".join(str(self.rng.randint(1, 254)) for _ in range(4))

    def ipv4_decimal(self) -> str:
        """IPv4 as a single 32-bit decimal integer, e.g. 167772161."""
        octets = [self.rng.randint(1, 254) for _ in range(4)]
        val = struct.unpack("!I", bytes(octets))[0]
        return str(val)

    def ipv4_hex(self) -> str:
        """IPv4 as 0xHHHHHHHH."""
        octets = [self.rng.randint(1, 254) for _ in range(4)]
        val = struct.unpack("!I", bytes(octets))[0]
        return f"0x{val:08x}"

    def ipv4_octal(self) -> str:
        """IPv4 with octal-prefixed octets: 012.024.036.050."""
        octets = [self.rng.randint(1, 254) for _ in range(4)]
        return ".".join(f"0{o:o}" for o in octets)

    def ipv4_zero_padded(self) -> str:
        """IPv4 with zero-padded octets: 010.020.030.040."""
        octets = [self.rng.randint(1, 254) for _ in range(4)]
        return ".".join(f"{o:03d}" for o in octets)

    def ipv4_mapped_ipv6(self) -> str:
        """IPv4-mapped IPv6: ::ffff:10.20.30.40."""
        ip4 = self.ipv4()
        return f"::ffff:{ip4}"

    def ipv4_cidr(self) -> str:
        return f"{self.ipv4()}/{self.rng.randint(8, 32)}"

    # ---- IPv6 variants ---------------------------------------------------

    def ipv6_full(self) -> str:
        """Full 8-group IPv6 address."""
        groups = [f"{self.rng.randint(0, 0xffff):04x}" for _ in range(8)]
        return ":".join(groups)

    def ipv6_compressed(self) -> str:
        """IPv6 with :: compression."""
        groups = [self.rng.randint(0, 0xffff) for _ in range(8)]
        # Zero out a run of 2-4 groups for compression
        start = self.rng.randint(1, 4)
        length = self.rng.randint(2, min(4, 8 - start))
        for i in range(start, start + length):
            groups[i] = 0
        # Format with :: compression
        strs = [f"{g:x}" for g in groups]
        # Find the longest run of "0"
        best_start, best_len = -1, 0
        cur_start, cur_len = -1, 0
        for i, s in enumerate(strs):
            if s == "0":
                if cur_start == -1:
                    cur_start = i
                cur_len += 1
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
            else:
                cur_start, cur_len = -1, 0
        if best_len >= 2:
            before = strs[:best_start]
            after = strs[best_start + best_len:]
            result = ":".join(before) + "::" + ":".join(after)
            if result.startswith(":::"):
                result = "::" + ":".join(after)
            if result.endswith(":::"):
                result = ":".join(before) + "::"
            return result
        return ":".join(strs)

    def ipv6_interior_compressed(self) -> str:
        """Return a valid ``::`` IPv6 spelling that does not end in ``::``."""
        groups = [self.rng.randint(1, 0xFFFF) for _ in range(8)]
        start = self.rng.randint(1, 4)
        length = self.rng.randint(2, min(4, 7 - start))
        for index in range(start, start + length):
            groups[index] = 0
        before = ":".join(f"{group:x}" for group in groups[:start])
        after = ":".join(f"{group:x}" for group in groups[start + length:])
        return f"{before}::{after}"

    def ipv6_link_local(self) -> str:
        suffix = ":".join(f"{self.rng.randint(0, 0xffff):x}" for _ in range(4))
        return f"fe80::{suffix}"

    def ipv6_compression_cases(self) -> list[str]:
        """Return valid IPv6 spellings covering every ``::`` position.

        The values are synthetic documentation-prefix addresses.  Random
        hextets keep the corpus varied while the fixed zero runs make this a
        deterministic coverage set rather than depending on chance.
        """
        cases: list[str] = []
        for zero_start in range(8):
            groups = [self.rng.randint(1, 0xFFFF) for _ in range(8)]
            zero_len = min(2, 8 - zero_start)
            for index in range(zero_start, zero_start + zero_len):
                groups[index] = 0
            before = ":".join(f"{group:x}" for group in groups[:zero_start])
            after = ":".join(f"{group:x}" for group in groups[zero_start + zero_len:])
            if before and after:
                cases.append(f"{before}::{after}")
            elif before:
                cases.append(f"{before}::")
            else:
                cases.append(f"::{after}")
        return cases

    # ---- MAC address variants --------------------------------------------

    def mac_colon(self) -> str:
        octets = [self.rng.randint(0, 255) for _ in range(6)]
        return ":".join(f"{o:02x}" for o in octets)

    def mac_dash(self) -> str:
        octets = [self.rng.randint(0, 255) for _ in range(6)]
        return "-".join(f"{o:02x}" for o in octets)

    def mac_cisco(self) -> str:
        """Cisco format: aabb.ccdd.eeff."""
        octets = [self.rng.randint(0, 255) for _ in range(6)]
        hex_str = "".join(f"{o:02x}" for o in octets)
        return f"{hex_str[:4]}.{hex_str[4:8]}.{hex_str[8:12]}"

    # ---- Email / hostname / URL ------------------------------------------

    def _word(self, min_len: int = 3, max_len: int = 10) -> str:
        length = self.rng.randint(min_len, max_len)
        return "".join(self.rng.choice(string.ascii_lowercase) for _ in range(length))

    def _domain(self) -> str:
        tlds = ["com", "org", "net", "io", "dev", "co.uk"]
        return f"{self._word(4, 12)}.{self.rng.choice(tlds)}"

    def email(self) -> str:
        user = self._word(3, 10)
        if self.rng.random() < 0.3:
            user += f".{self._word(2, 6)}"
        return f"{user}@{self._domain()}"

    def hostname(self) -> str:
        return self._domain()

    def url(self) -> str:
        scheme = self.rng.choice(["http", "https"])
        host = self._domain()
        parts = [f"{scheme}://{host}"]
        if self.rng.random() < 0.3:
            parts[0] = f"{scheme}://{self._word(3, 8)}:{self._word(5, 15)}@{host}"
        if self.rng.random() < 0.5:
            parts[0] += f":{self.rng.randint(1024, 65535)}"
        path_parts = [self._word(2, 8) for _ in range(self.rng.randint(1, 4))]
        parts.append("/" + "/".join(path_parts))
        if self.rng.random() < 0.4:
            qs = "&".join(f"{self._word(2, 5)}={self._word(2, 8)}" for _ in range(self.rng.randint(1, 3)))
            parts.append(f"?{qs}")
        return "".join(parts)

    # ---- File paths ------------------------------------------------------

    def unix_path(self) -> str:
        parts = [self._word(2, 10) for _ in range(self.rng.randint(2, 5))]
        prefix = self.rng.choice(["/", "~/", "/home/"])
        return prefix + "/".join(parts)

    def windows_path(self) -> str:
        drive = self.rng.choice(["C", "D", "E"])
        parts = [self._word(3, 10) for _ in range(self.rng.randint(2, 4))]
        return f"{drive}:\\" + "\\".join(parts)

    def unc_path(self) -> str:
        server = self._word(4, 10)
        share = self._word(3, 8)
        parts = [self._word(3, 8) for _ in range(self.rng.randint(1, 3))]
        return f"\\\\{server}\\{share}\\" + "\\".join(parts)

    def relative_path(self) -> str:
        prefix = self.rng.choice(["./", "../"])
        parts = [self._word(2, 8) for _ in range(self.rng.randint(2, 4))]
        return prefix + "/".join(parts)

    # ---- Tokens, API keys, base64, hex, UUIDs ----------------------------

    def api_key_sk(self) -> str:
        suffix = "".join(self.rng.choice(string.ascii_letters + string.digits + "_-") for _ in range(48))
        return f"sk-{suffix}"

    def api_key_ghp(self) -> str:
        suffix = "".join(self.rng.choice(string.ascii_letters + string.digits) for _ in range(36))
        return f"ghp_{suffix}"

    def api_key_akia(self) -> str:
        suffix = "".join(self.rng.choice(string.ascii_uppercase + string.digits) for _ in range(16))
        return f"AKIA{suffix}"

    def api_key_xoxb(self) -> str:
        suffix = "".join(self.rng.choice(string.ascii_letters + string.digits + "-") for _ in range(40))
        return f"xoxb-{suffix}"

    def jwt(self) -> str:
        """Synthetic JWT-like token: eyJ... three base64 parts."""
        parts = []
        for _ in range(3):
            data = bytes(self.rng.randint(0, 255) for _ in range(self.rng.randint(20, 60)))
            parts.append(base64.urlsafe_b64encode(data).rstrip(b"=").decode())
        return ".".join(parts)

    def base64_blob(self, min_bytes: int = 24, max_bytes: int = 64) -> str:
        length = self.rng.randint(min_bytes, max_bytes)
        data = bytes(self.rng.randint(0, 255) for _ in range(length))
        return base64.b64encode(data).decode()

    def hex_string(self, min_bytes: int = 16, max_bytes: int = 32) -> str:
        length = self.rng.randint(min_bytes, max_bytes)
        return "".join(f"{self.rng.randint(0, 255):02x}" for _ in range(length))

    def uuid(self) -> str:
        """Synthetic UUID v4."""
        return str(_uuid_mod.UUID(int=self.rng.getrandbits(128), version=4))

    # ---- Part numbers ----------------------------------------------------

    def part_number(self) -> str:
        """Synthetic part numbers like XC7K-325T, MPC8572."""
        templates = [
            lambda: f"{''.join(self.rng.choice(string.ascii_uppercase) for _ in range(self.rng.randint(2,4)))}-{''.join(self.rng.choice(string.ascii_uppercase + string.digits) for _ in range(self.rng.randint(3,6)))}",
            lambda: f"{''.join(self.rng.choice(string.ascii_uppercase) for _ in range(self.rng.randint(1,3)))}{''.join(self.rng.choice(string.digits) for _ in range(self.rng.randint(4,6)))}",
            lambda: f"{''.join(self.rng.choice(string.ascii_uppercase + string.digits) for _ in range(self.rng.randint(2,4)))}-{''.join(self.rng.choice(string.ascii_uppercase + string.digits) for _ in range(self.rng.randint(2,4)))}-{''.join(self.rng.choice(string.ascii_uppercase + string.digits) for _ in range(self.rng.randint(2,4)))}",
        ]
        return self.rng.choice(templates)()

    # ---- Denylist names --------------------------------------------------

    def denylist_name(self) -> str:
        """Invented project/person names for denylist testing."""
        names = [
            "ProjectHelios", "AcmeCorp", "SynthetiCo", "JaneDoeProject",
            "InternalWidget", "RedactMePlease", "FakeCompanyXYZ",
            "SkynetCore", "MegaCorpAlpha", "QuantumLeap", "NovaTech",
            "CobaltSystems", "VortexLabs", "NexusFramework",
        ]
        return self.rng.choice(names)

    # ---- All secret types ------------------------------------------------

    def any_secret(self) -> tuple[str, str]:
        """Return (secret_string, category) for a randomly chosen type.

        This deliberately includes formats the current scrubber does not yet
        understand.  Fuzz tests split them into supported and known-gap
        properties so the generator remains an honest input catalogue.
        """
        generators = [
            (self.ipv4, "ip"),
            (self.ipv4_decimal, "ip"),
            (self.ipv4_hex, "ip"),
            (self.ipv4_octal, "ip"),
            (self.ipv4_zero_padded, "ip"),
            (self.ipv4_cidr, "cidr"),
            (self.ipv6_full, "ip6"),
            (self.ipv6_compressed, "ip6"),
            (self.ipv6_link_local, "ip6"),
            (self.ipv4_mapped_ipv6, "ip6"),
            (self.mac_colon, "mac"),
            (self.mac_dash, "mac"),
            (self.mac_cisco, "mac"),
            (self.email, "email"),
            (self.hostname, "host"),
            (self.url, "url"),
            (self.unix_path, "path"),
            (self.windows_path, "path"),
            (self.unc_path, "path"),
            (self.relative_path, "path"),
            (self.api_key_sk, "token"),
            (self.api_key_ghp, "token"),
            (self.api_key_akia, "token"),
            (self.api_key_xoxb, "token"),
            (self.jwt, "token"),
            (self.base64_blob, "token"),
            (self.hex_string, "hex"),
            (self.uuid, "uuid"),
            (self.part_number, "part"),
        ]
        gen_fn, category = self.rng.choice(generators)
        return gen_fn(), category

    # ---- Embedding in text -----------------------------------------------

    def technical_sentence(self) -> str:
        """Random technical sentence with no secrets."""
        templates = [
            "The AXI4 bus transfers data at high bandwidth",
            "Configure the FIFO depth to 512 entries for CDC crossing",
            "The I2C peripheral operates at 400 kHz in fast mode",
            "Enable PCIe Gen3 x4 for maximum throughput",
            "The DDR4-3200 timing parameter is CL22",
            "Set the baud rate to 115200 for UART debugging",
            "The register map starts at offset 0x1000",
            "Apply the constraint to the clock domain crossing",
            "The state machine transitions from IDLE to ACTIVE",
            "Use a pipelined multiplier for the DSP block",
            "The synthesis tool reports 85% utilization",
            "Check the timing closure at the STA stage",
            "The voltage regulator outputs 1.8V nominal",
            "Route the differential pair with 100 ohm impedance",
            "The watchdog timer expires after 32768 cycles",
        ]
        return self.rng.choice(templates)

    def surrounding_context(self) -> tuple[str, str]:
        """Return (before, after) random surrounding text with punctuation."""
        before_choices = [
            "", "In the config file, ", "Error at ", "Found: ", "Value is ",
            "Detected ", "Warning: ", "Note that ", "See ", "Using ",
            "Connected to ", "Running on ", "Deployed at ", "Check ",
        ]
        after_choices = [
            "", " in the log", " (see docs)", " for debugging",
            " which was unexpected", " -- verify this", ".", ";",
            " [internal]", " {confirmed}", " <check>",
        ]
        return self.rng.choice(before_choices), self.rng.choice(after_choices)

    def wrapping(self) -> tuple[str, str]:
        """Return (open, close) for random quoting/brackets."""
        pairs = [
            ("", ""),
            ("'", "'"),
            ('"', '"'),
            ("`", "`"),
            ("``", "``"),
            ("[", "]"),
            ("(", ")"),
            ("{", "}"),
            ("**", "**"),
            ("`", "` "),
            ("```\n", "\n```"),
        ]
        return self.rng.choice(pairs)

    def embed_value(self, secret: str, category: str) -> tuple[str, str, str]:
        """Embed a supplied synthetic value in randomly decorated prose.

        The wrapping choices intentionally include sentence-final locations,
        Markdown code spans, quote characters, and brackets.  Returning the
        supplied value makes failure reports independent of random state.
        """
        before_ctx, after_ctx = self.surrounding_context()
        wrap_open, wrap_close = self.wrapping()
        sentence = self.technical_sentence()
        position = self.rng.choice(["start", "middle", "end", "standalone"])
        if position == "start":
            text = f"{wrap_open}{secret}{wrap_close}{after_ctx} {sentence}"
        elif position == "middle":
            words = sentence.split()
            mid = len(words) // 2
            text = " ".join(words[:mid]) + f" {before_ctx}{wrap_open}{secret}{wrap_close}{after_ctx} " + " ".join(words[mid:])
        elif position == "end":
            text = f"{sentence} {before_ctx}{wrap_open}{secret}{wrap_close}"
        else:
            text = f"{wrap_open}{secret}{wrap_close}"
        return text, secret, category

    def embed_secret_in_text(self) -> tuple[str, str, str]:
        """Embed a random secret in random surrounding text.

        Returns (full_text, secret_value, category).
        """
        secret, cat = self.any_secret()
        return self.embed_value(secret, cat)
