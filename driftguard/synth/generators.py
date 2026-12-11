"""Constraint-aware and adversarial edge-case SQL column value synthesizers."""

from __future__ import annotations

import datetime
import decimal
import re
from typing import Any

from driftguard.core.catalog import ColumnDef, TableDef
from driftguard.core.types import DataType, TypeCategory
from driftguard.synth.prng import DeterministicRNG

_FIRST_NAMES = (
    "Aarav", "Elena", "Marcus", "Priya", "Liam", "Sophia", "Kenji", "Nadia",
    "Mateo", "Hannah", "Devon", "Yuki", "Clara", "Omar", "Zoe", "Victor",
)
_LAST_NAMES = (
    "Patel", "Kowalski", "Nakamura", "Silva", "O'Connor", "Muller", "Hassan",
    "Chen", "Rossi", "Lindqvist", "Kim", "Reyes", "Novak", "Alvarez",
)
_DOMAINS = ("example.com", "acme-corp.io", "fintech.dev", "cloud-ops.net", "retail.org")
_COUNTRIES = ("US", "IN", "DE", "GB", "JP", "CA", "BR", "SG", "FR", "AU")
_CURRENCIES = ("USD", "EUR", "INR", "GBP", "JPY", "SGD")
_STATUS_WORDS = ("pending", "active", "processing", "completed", "archived", "failed")
_TIERS = ("free", "starter", "pro", "enterprise")
_CITIES = ("Bengaluru", "Zurich", "Austin", "Tokyo", "Toronto", "London", "Berlin", "Singapore")


class MiniRegexGenerator:
    """Self-contained subset regex string generator supporting literals, classes, and quantifiers."""

    _TOKEN_RE = re.compile(r"(\[[^\]]+\]|\\d|\\w|[A-Za-z0-9_\-.@:/])(\{\d+(?:,\d+)?\}|[+*?])?")

    @classmethod
    def generate(cls, pattern: str, rng: DeterministicRNG, *, max_len: int = 64) -> str:
        """Generate a string matching a simple pattern like '[A-Z]{3}-\\d{4}'."""
        # Handle top-level alternation foo|bar|baz
        if "|" in pattern and "(" not in pattern:
            pattern = rng.choice(pattern.split("|"))

        clean = pattern.strip("^$")
        out: list[str] = []
        pos = 0
        while pos < len(clean) and len(out) < max_len:
            m = cls._TOKEN_RE.match(clean, pos)
            if not m:
                out.append(clean[pos])
                pos += 1
                continue
            atom, quant = m.group(1), m.group(2)
            pos = m.end()
            count = cls._sample_count(quant, rng)
            for _ in range(count):
                if len(out) >= max_len:
                    break
                out.append(cls._sample_atom(atom, rng))
        return "".join(out)

    @staticmethod
    def _sample_count(quant: str | None, rng: DeterministicRNG) -> int:
        if not quant:
            return 1
        if quant == "?":
            return rng.randint(0, 1)
        if quant == "*":
            return rng.randint(0, 4)
        if quant == "+":
            return rng.randint(1, 5)
        if quant.startswith("{") and quant.endswith("}"):
            inner = quant[1:-1]
            if "," in inner:
                lo_s, hi_s = inner.split(",", 1)
                return rng.randint(int(lo_s), int(hi_s))
            return int(inner)
        return 1

    @staticmethod
    def _sample_atom(atom: str, rng: DeterministicRNG) -> str:
        if atom == r"\d":
            return str(rng.randint(0, 9))
        if atom == r"\w":
            return rng.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
        if atom.startswith("[") and atom.endswith("]"):
            body = atom[1:-1]
            pool: list[str] = []
            i = 0
            while i < len(body):
                if i + 2 < len(body) and body[i + 1] == "-":
                    start_c, end_c = ord(body[i]), ord(body[i + 2])
                    pool.extend(chr(c) for c in range(start_c, min(end_c + 1, start_c + 128)))
                    i += 3
                else:
                    pool.append(body[i])
                    i += 1
            return rng.choice(pool or ["a"])
        return atom


class ColumnValueSynthesizer:
    """Synthesizes realistic and adversarial edge-case values for any ColumnDef."""

    def __init__(
        self,
        rng: DeterministicRNG,
        *,
        null_probability: float = 0.08,
        adversarial_rate: float = 0.12,
    ) -> None:
        self.rng = rng
        self.null_probability = null_probability
        self.adversarial_rate = adversarial_rate
        self._seq_counters: dict[str, int] = {}

    def next_sequence(self, key: str, start: int = 1) -> int:
        """Return monotonically increasing sequence ID per (table, column)."""
        val = self._seq_counters.get(key, start)
        self._seq_counters[key] = val + 1
        return val

    def generate_value(
        self,
        table: TableDef,
        col: ColumnDef,
        row_index: int,
        *,
        force_non_null: bool = False,
        allow_adversarial: bool = True,
    ) -> Any:
        """Synthesize a single cell value respecting type, constraints, and semantic domain."""
        if (col.auto_increment or col.identity) and col.data_type.category == TypeCategory.INTEGER:
            return self.next_sequence(f"{table.name}.{col.name}")

        if not force_non_null and col.nullable and self.rng.rand_bool(self.null_probability):
            return None

        inject_adv = allow_adversarial and self.rng.rand_bool(self.adversarial_rate)
        dtype = col.data_type
        cat = dtype.category

        if cat == TypeCategory.INTEGER:
            return self._gen_int(table, col, dtype, row_index, adversarial=inject_adv)
        if cat == TypeCategory.FLOAT:
            return self._gen_float(col, dtype, adversarial=inject_adv)
        if cat == TypeCategory.DECIMAL:
            return self._gen_decimal(col, dtype, adversarial=inject_adv)
        if cat == TypeCategory.BOOLEAN:
            return self.rng.rand_bool(0.5)
        if cat == TypeCategory.STRING:
            return self._gen_string(col, dtype, row_index, adversarial=inject_adv)
        if cat == TypeCategory.BINARY:
            n = min(32, dtype.length or 16)
            return bytes.fromhex(self.rng.hex_bytes(max(1, n)))
        if cat == TypeCategory.DATE:
            return self._gen_date(adversarial=inject_adv)
        if cat == TypeCategory.TIME:
            return f"{self.rng.randint(0, 23):02d}:{self.rng.randint(0, 59):02d}:{self.rng.randint(0, 59):02d}"
        if cat == TypeCategory.TIMESTAMP:
            return self._gen_timestamp(dtype, row_index, adversarial=inject_adv)
        if cat == TypeCategory.UUID:
            return self.rng.uuid4_str()
        if cat == TypeCategory.JSON:
            return self._gen_json(col, row_index, adversarial=inject_adv)
        if cat == TypeCategory.ENUM:
            vals = dtype.enum_values or _STATUS_WORDS
            return self.rng.choice(vals)
        if cat == TypeCategory.ARRAY and dtype.element_type is not None:
            k = 0 if inject_adv else self.rng.randint(1, 4)
            elem_col = ColumnDef(name=f"{col.name}_elem", data_type=dtype.element_type, nullable=False)
            return [self.generate_value(table, elem_col, row_index + i, force_non_null=True, allow_adversarial=False) for i in range(k)]
        return f"val_{row_index}"

    def _gen_int(
        self,
        table: TableDef,
        col: ColumnDef,
        dtype: DataType,
        row_index: int,
        *,
        adversarial: bool,
    ) -> int:
        pk_cols = {c.lower() for c in table.primary_key_columns()}
        if col.name.lower() in pk_cols:
            return self.next_sequence(f"{table.name}.{col.name}")

        lo, hi = dtype.numeric_bounds() or (-(1 << 31), (1 << 31) - 1)
        lname = col.name.lower()
        if adversarial:
            candidates = [0, 1, max(lo, -1), min(hi, 32767), min(hi, 2_147_483_647)]
            if hi > (1 << 32):
                candidates.extend([min(hi, 9_999_999_999), min(hi, 1 << 40)])
            return self.rng.choice([c for c in candidates if lo <= c <= hi])

        if any(k in lname for k in ("age", "qty", "quantity", "count", "retry", "rank")):
            return max(0, min(hi, self.rng.randint(1, 100)))
        if any(k in lname for k in ("cents", "amount", "price", "balance")):
            return max(lo, min(hi, int(round(self.rng.lognormal(8.5, 1.4)))))
        if "year" in lname:
            return max(lo, min(hi, self.rng.randint(1995, 2027)))
        # Default realistic skewed positive integer range
        return max(lo, min(hi, int(self.rng.zipf_index(min(10_000, max(10, hi)), skew=1.1)) + 1))

    def _gen_float(self, col: ColumnDef, dtype: DataType, *, adversarial: bool) -> float:
        if adversarial:
            return self.rng.choice([0.0, -0.0001, 0.123456789012345, 1e12, -1e12])
        lname = col.name.lower()
        if any(k in lname for k in ("rate", "ratio", "score", "prob", "pct")):
            return round(self.rng.uniform(0.0, 1.0), 6)
        return round(self.rng.lognormal(4.0, 1.5), 4)

    def _gen_decimal(self, col: ColumnDef, dtype: DataType, *, adversarial: bool) -> decimal.Decimal:
        p, s = dtype.effective_decimal_digits()
        int_digits = max(1, p - s)
        # Keep typical values realistic while adversarial rows stress full precision & scale
        if adversarial:
            max_int = (10 ** min(int_digits, 14)) - 1
            frac_str = ("9" * s) if s > 0 else ""
            raw = f"{max_int}.{frac_str}" if s > 0 else str(max_int)
            if int_digits >= 4 and self.rng.rand_bool(0.5):
                tiny_frac = "0" * max(0, s - 1) + "1" if s > 0 else "1"
                raw = f"12.{tiny_frac}" if s > 0 else "12"
            return decimal.Decimal(raw)

        eff_int = min(int_digits, 5)
        magnitude = self.rng.uniform(0.01, float(10 ** eff_int - 1))
        quant = decimal.Decimal(1).scaleb(-s) if s > 0 else decimal.Decimal(1)
        val = decimal.Decimal(str(magnitude)).quantize(quant, rounding=decimal.ROUND_HALF_UP)
        if any(k in col.name.lower() for k in ("amount", "price", "total", "balance", "fee")):
            return abs(val)
        return val

    def _gen_string(
        self,
        col: ColumnDef,
        dtype: DataType,
        row_index: int,
        *,
        adversarial: bool,
    ) -> str:
        max_len = dtype.length if (not dtype.is_unbounded and dtype.length is not None) else 256
        lname = col.name.lower()

        if adversarial and max_len >= 1:
            # Generate values that expose truncation, charset downgrade, and escaping bugs
            adv_choices = [
                "",
                "X" * max_len,
                "Café 🚀🔥" if (dtype.charset_rank() >= 3) else "Plain_Ascii_Edge",
                "O'Reilly \"Quoted\" \\ Edge",
                "  leading_and_trailing  ",
            ]
            pick = self.rng.choice(adv_choices)
            return pick[:max_len]

        if "email" in lname:
            fn = self.rng.choice(_FIRST_NAMES).lower().replace("'", "")
            ln = self.rng.choice(_LAST_NAMES).lower().replace("'", "")
            dom = self.rng.choice(_DOMAINS)
            val = f"{fn}.{ln}.{row_index}@{dom}"
            return val[:max_len]

        if "phone" in lname:
            return MiniRegexGenerator.generate(r"\+1-\d{3}-\d{3}-\d{4}", self.rng, max_len=max_len)

        if "uuid" in lname or "guid" in lname:
            return self.rng.uuid4_str()[:max_len]

        if "country" in lname:
            return self.rng.choice(_COUNTRIES)[:max_len]

        if "currency" in lname:
            return self.rng.choice(_CURRENCIES)[:max_len]

        if "status" in lname or "state" in lname:
            return self.rng.choice(_STATUS_WORDS)[:max_len]

        if "tier" in lname or "plan" in lname:
            return self.rng.choice(_TIERS)[:max_len]

        if "city" in lname:
            return self.rng.choice(_CITIES)[:max_len]

        if "name" in lname:
            full = f"{self.rng.choice(_FIRST_NAMES)} {self.rng.choice(_LAST_NAMES)}"
            return full[:max_len]

        if "code" in lname or "sku" in lname:
            return MiniRegexGenerator.generate(r"[A-Z]{3}-\d{5}", self.rng, max_len=max_len)

        if "ip" in lname:
            return f"10.{self.rng.randint(0, 255)}.{self.rng.randint(0, 255)}.{self.rng.randint(1, 254)}"[:max_len]

        target_len = min(max_len, max(4, min(32, max_len // 2 or 8)))
        token = f"{lname[:6]}_{row_index}_{self.rng.hex_bytes(4)}"
        return token[:target_len]

    def _gen_date(self, *, adversarial: bool) -> str:
        if adversarial:
            return self.rng.choice(["1970-01-01", "2024-02-29", "2099-12-31"])
        base = datetime.date(2024, 1, 1)
        delta = self.rng.randint(0, 1000)
        return (base + datetime.timedelta(days=delta)).isoformat()

    def _gen_timestamp(self, dtype: DataType, row_index: int, *, adversarial: bool) -> str:
        if adversarial:
            if dtype.with_timezone:
                return self.rng.choice([
                    "2026-11-01T01:30:00-04:00",
                    "2026-11-01T01:30:00-05:00",
                    "2024-02-29T23:59:59.999999+05:30",
                ])
            return self.rng.choice(["1970-01-01T00:00:00", "2024-02-29T23:59:59"])

        base = datetime.datetime(2025, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc if dtype.with_timezone else None)
        offset_secs = self.rng.randint(0, 60 * 60 * 24 * 365)
        dt = base + datetime.timedelta(seconds=offset_secs, microseconds=self.rng.randint(0, 999999))
        return dt.isoformat()

    def _gen_json(self, col: ColumnDef, row_index: int, *, adversarial: bool) -> dict[str, Any]:
        if adversarial:
            return {
                "id": row_index,
                "tier": self.rng.choice(_TIERS),
                "unicode": "🚀 café",
                "nested": {"flags": [True, False, None], "deep": {"v": 999999}},
            }
        return {
            "source": col.name,
            "tier": self.rng.choice(_TIERS),
            "seq": row_index,
            "active": self.rng.rand_bool(0.8),
        }
