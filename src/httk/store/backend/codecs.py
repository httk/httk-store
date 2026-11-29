"""Value codecs: exact, round-trippable encodings of rich Python values into scalar columns.

A :class:`ValueCodec` describes how one field value of a given Python type is
stored across one or more scalar columns and recovered exactly. The registry
(:func:`register_value_codec` / :func:`codec_for` / :func:`codec_named`)
mirrors the leaf-codec registry idiom in :mod:`httk.core.vectors`: a frozen
dataclass plus module-level registration functions, with built-in codecs
registered at import time.

A plain ``float`` (and each float sequence element) is one ``DOUBLE``
column with no text companion: the column itself is the binary64 value.
Signed zero is not content, so ``-0.0`` is stored as ``0.0`` (as content
identity hashes it). Equality and ``NaN`` handling follow the backend; SQLite
cannot store ``NaN`` and rejects it on write.

Rational values are stored **losslessly**: a query/index column holds the
nearest ``float`` (comparisons on it are documented float-approximate), while a
companion ``*_exact`` text column holds a canonical exact form that is the
round-trip source of truth. The canonical text formats are:

- :data:`FRACTION_EXACT_FORMAT` — a reduced fraction as ``"p/q"``, always with
  the ``/q`` part (``"1/1"`` for one), denominator positive. Used for
  :class:`fractions.Fraction` and :class:`~httk.core.FracScalar`.
- :data:`SURD_EXACT_FORMAT` — a :class:`~httk.core.SurdScalar` as its canonical
  radicand map: ``"r1:p1/q1;r2:p2/q2;..."`` sorted by squarefree radicand
  (``"0"`` for zero), e.g. ``"1:1/2;2:3/4"`` for ``1/2 + (3/4)*sqrt(2)``.
- :data:`FRACVECTOR_EXACT_FORMAT` — a :class:`~httk.core.FracVector` tensor as
  ``"d;n0,n1,n2,..."``: the least positive common denominator ``d`` followed by
  the integer numerators flattened row-major. Used by the schema layer for
  fixed-shape (``Shape``) fields and per-row child-table storage. The empty
  string is a sentinel: every element is the shortest-decimal exact value of
  its stored float companion (``0.25`` for the float ``0.25``), so the text
  would be redundant.

The CIF decimals ``DecimalScalar`` and ``DecimalVector`` (:mod:`httk.core`)
are stored as their tokens in one text column, with no float companion (a gap
has no float, and the token, not the value, is the content): a scalar as its
token (``"1.2345(6)"``), a vector as the compact JSON of its nested token lists
(``[["0.50","?"],["007","."]]``; a scalar in a vector field as a JSON
string). Both are exact-type only, like their content identity, and decoding
rejects non-canonical text. Only equality filtering is meaningful there.

httk-core is a hard dependency of httk-store, so the httk.core vector types are
imported unconditionally; nothing in this module needs sqlalchemy.
"""

import datetime
import decimal
import fractions
import json
import math
import reprlib
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

from httk.core import DecimalScalar, DecimalVector, FracScalar, FracVector, SurdScalar, SurdVector
from httk.core.exactmath import any_to_fraction
from httk.core.storage import register_canonical_encoder
from httk.core.storage.rational_text import fraction_to_text

if TYPE_CHECKING:
    import httk.store.backend.codecs

__all__ = [
    "FRACTION_EXACT_FORMAT",
    "FRACVECTOR_EXACT_FORMAT",
    "SURD_EXACT_FORMAT",
    "ScalarKind",
    "ValueCodec",
    "codec_for",
    "codec_named",
    "decode_fraction_exact",
    "decode_fracvector_exact",
    "decode_surdscalar_exact",
    "encode_fraction_exact",
    "encode_fracvector_exact",
    "encode_fracvector_floats",
    "encode_surdscalar_exact",
    "known_value_codecs",
    "register_value_codec",
]

type ScalarKind = Literal["int", "float", "str", "bool", "bytes"]
"""The five scalar column kinds a storage backend must provide."""

FRACTION_EXACT_FORMAT: Final = "p/q"
"""The canonical exact text of a rational — reduced ``"p/q"``, always with the ``/q`` part."""

SURD_EXACT_FORMAT: Final = "r1:p1/q1;r2:p2/q2;..."
"""The canonical exact text of a surd scalar — ``radicand:coefficient`` terms sorted by radicand."""

FRACVECTOR_EXACT_FORMAT: Final = "d;n0,n1,n2,..."
"""The canonical exact text of a rational tensor — common denominator, then numerators row-major."""


@dataclass(frozen=True)
class ValueCodec:
    """An exact encoding of one Python value type across one or more scalar columns.

    The ``columns`` tuple gives ``(suffix, kind)`` pairs: the empty suffix names
    the field's own column (by convention the query column), non-empty suffixes
    are appended to the field name by the schema layer (e.g. ``"_exact"``).
    ``encode`` and ``decode`` map a value to and from the column-value tuple, in
    ``columns`` order, and must round-trip exactly.

    :param name: The registry name of the codec.
    :param python_type: The Python type stored by the codec.
    :param columns: The column suffix and scalar-kind pairs encoded by the codec.
    :param encode: The function that encodes a value into column values.
    :param decode: The function that reconstructs a value from column values.
    :param query_suffix: The suffix of the query and index column.
    """

    name: str
    """Registry name of the codec (e.g. ``"fraction"``)."""

    python_type: type
    """The Python type this codec stores; matched exactly first, then by subclass."""

    columns: "tuple[tuple[str, httk.store.backend.codecs.ScalarKind], ...]"
    """The ``(column name suffix, scalar kind)`` pairs the codec encodes into."""

    encode: Callable[[Any], tuple[Any, ...]]
    """Encode a value into one scalar per entry of ``columns``, in order."""

    decode: Callable[[tuple[Any, ...]], Any]
    """Recover the exact value from the tuple produced by ``encode``."""

    query_suffix: str = ""
    """Suffix of the column used for querying/indexing (normally the empty suffix)."""


_codecs_by_name: dict[str, ValueCodec] = {}
_codecs_by_type: dict[type, ValueCodec] = {}
_CORE_CANONICAL_TYPES = frozenset(
    {
        bool,
        bytes,
        datetime.date,
        datetime.datetime,
        decimal.Decimal,
        DecimalScalar,
        DecimalVector,
        float,
        fractions.Fraction,
        FracScalar,
        FracVector,
        int,
        str,
        SurdScalar,
        SurdVector,
    }
)
# Core-canonical types whose content identity is exact-type: subclasses are not storable.
_EXACT_TYPE_ONLY = frozenset({DecimalScalar, DecimalVector})


def register_value_codec(codec: ValueCodec) -> None:
    """Register ``codec`` in the value-codec registry.

    :param codec: The codec to register.
    :return: None.
    :raises ValueError: If the codec name or Python type is already registered.
    """
    if codec.name in _codecs_by_name:
        raise ValueError(f"a value codec named {codec.name!r} is already registered")
    if codec.python_type in _codecs_by_type:
        existing = _codecs_by_type[codec.python_type].name
        raise ValueError(
            f"a value codec for type {codec.python_type.__name__!r} is already registered (as {existing!r})"
        )
    _codecs_by_name[codec.name] = codec
    _codecs_by_type[codec.python_type] = codec
    try:
        if codec.python_type not in _CORE_CANONICAL_TYPES:
            register_canonical_encoder(codec.python_type, lambda value: _canonical_codec_value(codec, value))
    except BaseException:
        del _codecs_by_name[codec.name]
        del _codecs_by_type[codec.python_type]
        raise


def _canonical_codec_value(codec: ValueCodec, value: Any) -> list[Any]:
    return [
        part.hex() if kind == "bytes" else part
        for part, (_, kind) in zip(codec.encode(value), codec.columns, strict=True)
    ]


def known_value_codecs() -> list[str]:
    """Return the registered value-codec names in registration order.

    :return: The registered codec names.
    """
    return list(_codecs_by_name)


def codec_for(python_type: Any) -> ValueCodec | None:
    """Return the codec for ``python_type``, or None if no codec covers it.

    An exact type match wins. Subclasses reuse only codecs for core-native
    canonical types other than the exact-type CIF decimals; custom codec registrations are exact-type only so SQL
    encoding and content identity cannot disagree.

    :param python_type: The Python type to look up.
    :return: The matching codec, or ``None`` when no codec covers the type.
    """
    if not isinstance(python_type, type):
        return None
    exact = _codecs_by_type.get(python_type)
    if exact is not None:
        return exact
    for codec in _codecs_by_name.values():
        if codec.python_type in _CORE_CANONICAL_TYPES - _EXACT_TYPE_ONLY and issubclass(python_type, codec.python_type):
            return codec
    return None


def codec_named(name: str) -> ValueCodec:
    """Return the codec registered as ``name``.

    :param name: The registered codec name.
    :return: The matching value codec.
    :raises ValueError: If no codec has that name.
    """
    try:
        return _codecs_by_name[name]
    except KeyError:
        raise ValueError(f"unknown value codec {name!r}; known codecs: {known_value_codecs()}") from None


# --------------------------------------------------------------------- exact text helpers


def encode_fraction_exact(value: fractions.Fraction) -> str:
    """Encode a fraction in the canonical exact text format.

    :param value: The fraction to encode.
    :return: The canonical ``p/q`` text.
    """
    return fraction_to_text(value)


def decode_fraction_exact(text: str) -> fractions.Fraction:
    """Decode canonical exact fraction text.

    :param text: The fraction text to parse.
    :return: The exact fraction.
    :raises ValueError: If the text is malformed.
    :raises ZeroDivisionError: If the denominator is zero.
    """
    numerator_text, _, denominator_text = text.partition("/")
    if not denominator_text:
        raise ValueError(f"invalid exact rational text {text!r}; expected {FRACTION_EXACT_FORMAT!r}")
    return fractions.Fraction(int(numerator_text), int(denominator_text))


def encode_surdscalar_exact(value: SurdScalar) -> str:
    """The canonical :data:`SURD_EXACT_FORMAT` text of ``value`` (``"0"`` for zero).

    The terms are the canonical radicand map of the surd — squarefree radicands
    in increasing order, each with its reduced rational coefficient — so the
    text is unique per value and round-trips exactly.

    :param value: The surd scalar to encode.
    :return: The canonical surd text.
    """
    radicands = value.radicands
    if not radicands:
        return "0"
    terms = (f"{radicand}:{encode_fraction_exact(value.coefficient(radicand).to_fraction())}" for radicand in radicands)
    return ";".join(terms)


def decode_surdscalar_exact(text: str) -> SurdScalar:
    """Decode canonical exact surd text.

    :param text: The surd text to parse.
    :return: The exact surd scalar.
    :raises ValueError: If the text is malformed.
    :raises ZeroDivisionError: If a coefficient denominator is zero.
    """
    if text == "0":
        return SurdScalar._of({}, ())
    components: dict[int, FracVector] = {}
    for term in text.split(";"):
        radicand_text, _, coefficient_text = term.partition(":")
        if not coefficient_text:
            raise ValueError(f"invalid exact surd text {text!r}; expected {SURD_EXACT_FORMAT!r}")
        coefficient = decode_fraction_exact(coefficient_text)
        components[int(radicand_text)] = FracVector._of(coefficient.numerator, coefficient.denominator)
    return SurdScalar._of(components, ())


def _flat_fractions(value: FracVector) -> list[fractions.Fraction]:
    """The elements of ``value`` as a flat row-major list of :class:`fractions.Fraction`."""
    flat: list[fractions.Fraction] = []

    def walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for element in node:
                walk(element)
        else:
            flat.append(node)

    walk(value.to_fractions())
    return flat


def encode_fracvector_exact(value: FracVector, *, always: bool = False) -> str:
    """The canonical :data:`FRACVECTOR_EXACT_FORMAT` text of a rational tensor.

    The tensor is flattened row-major and normalized through
    :meth:`~httk.core.vectors.fracvector.FracVectorBase.to_fractions`: ``d`` is the least positive
    common denominator of the (reduced) elements and the numerators are the
    elements scaled by ``d``. The text is therefore canonical — independent of
    the internal denominator the input happened to carry — and lossless at
    arbitrary precision. The shape itself is not encoded; fixed-shape schema
    fields carry it in their declaration.

    Unless ``always`` is set, a tensor whose every element ``e`` satisfies
    ``any_to_fraction(float(e)) == e`` encodes as the empty-string sentinel: its
    :func:`encode_fracvector_floats` companions already determine it exactly, and
    :func:`decode_fracvector_exact` rebuilds it from them.

    :param value: The rational tensor to encode.
    :param always: Return the full text even when the float companions determine the value.
    :return: The canonical exact tensor text, or ``""`` when it is redundant.
    """
    flat = _flat_fractions(FracVector(value))
    if not always and all(any_to_fraction(float(element)) == element for element in flat):
        return ""
    denominator = math.lcm(*(element.denominator for element in flat)) if flat else 1
    numerators = ",".join(str(element.numerator * (denominator // element.denominator)) for element in flat)
    return f"{denominator};{numerators}"


def decode_fracvector_exact(text: str, rows: int, cols: int, floats: Sequence[float] | None = None) -> FracVector:
    """Parse :data:`FRACVECTOR_EXACT_FORMAT` text into a ``rows`` x ``cols`` :class:`~httk.core.FracVector`.

    The numerators are laid out row-major into a tensor of shape
    ``(rows, cols)``; their count must equal ``rows * cols``. The empty-string
    sentinel written by :func:`encode_fracvector_exact` rebuilds every element as
    ``any_to_fraction`` of its row-major stored float in ``floats``. Raises
    :class:`ValueError` on malformed text or a count/shape mismatch.

    :param text: The exact tensor text to parse.
    :param rows: The expected row count.
    :param cols: The expected column count.
    :param floats: The stored float companions, row-major; required for the ``""`` sentinel.
    :return: The reconstructed rational tensor.
    :raises ValueError: If the text or requested shape is invalid, or the sentinel lacks its floats.
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"decode_fracvector_exact requires rows >= 1 and cols >= 1, got {rows}x{cols}")
    if text == "":
        if floats is None:
            raise ValueError("the empty exact tensor sentinel needs its stored float columns")
        elements = [any_to_fraction(part) for part in floats]
        denominator = math.lcm(*(element.denominator for element in elements))
        numerators = [element.numerator * (denominator // element.denominator) for element in elements]
    else:
        denominator_text, _, numerators_text = text.partition(";")
        denominator = int(denominator_text)
        if denominator < 1:
            raise ValueError(f"invalid exact tensor text {text!r}; denominator must be positive")
        numerators = [int(part) for part in numerators_text.split(",")] if numerators_text else []
    if len(numerators) != rows * cols:
        raise ValueError(f"exact tensor text {text!r} holds {len(numerators)} elements; expected {rows}x{cols}")
    noms = tuple(tuple(numerators[row * cols : (row + 1) * cols]) for row in range(rows))
    return FracVector._of(noms, denominator)


def encode_fracvector_floats(value: FracVector) -> tuple[float, ...]:
    """The elements of a rational tensor as a flat row-major tuple of nearest floats.

    This is the (documented approximate) companion of
    :func:`encode_fracvector_exact`, used to fill the per-element float
    query/index columns of fixed-shape fields.

    :param value: The rational tensor to convert.
    :return: The row-major floating-point values.
    """
    return tuple(float(element) for element in _flat_fractions(FracVector(value)))


def _float_tensor_rows(value: Any, rows: int, cols: int, field: str) -> list[tuple[float, ...]]:
    """Validate a canonical float-tensor value and return its rows ready to bind (``-0.0`` as ``0.0``).

    The writer does not convert other sequences or arrays: content identity was
    already computed from the value, so it must be the canonical form.

    :param value: The field value, a ``tuple[tuple[float, ...], ...]``.
    :param rows: The declared row count; ``0`` accepts any number of rows.
    :param cols: The declared row width.
    :param field: The ``Class.field`` name for the diagnostic.
    :return: The rows as tuples of plain Python floats.
    :raises ValueError: If the value is not the canonical form of the declared shape.
    """
    if (
        not isinstance(value, tuple)
        or (rows and len(value) != rows)
        or not all(
            isinstance(row, tuple) and len(row) == cols and all(isinstance(x, float) for x in row) for row in value
        )
    ):
        raise ValueError(
            f"{field}: expected {rows or 'any number of'} rows of {cols} floats as tuple[tuple[float, ...], ...] "
            f"(normalise with httk.core.storage.float_matrix), got {reprlib.repr(value)}"
        )
    return [tuple(float(x) + 0.0 for x in row) for row in value]


def _float_tensor(floats: Sequence[float], cols: int) -> tuple[tuple[float, ...], ...]:
    """Regroup row-major stored floats into a float-tensor value of ``cols``-wide rows."""
    return tuple(tuple(floats[i : i + cols]) for i in range(0, len(floats), cols))


_LARGE_LEVEL: Final = 1
"""zlib level of ``Large`` field chunks: writer throughput over the last ~30% of disk."""

_LARGE_CHUNK: Final = 65536
"""Maximum bytes per stored ``Large`` chunk row, bounding every row regardless of the value."""


def _large_blob(value: Any, python_type: type, field: str) -> bytes:
    """Compress a ``Large`` field value (UTF-8 for ``str``) into one zlib blob, never empty.

    :param value: The field value.
    :param python_type: The declared ``str`` or ``bytes`` type.
    :param field: The ``Class.field`` name for the diagnostic.
    :return: The compressed bytes.
    :raises ValueError: If the value is ``None`` (callers skip ``None`` for an optional field).
    :raises TypeError: If the value is not of the declared type.
    :raises UnicodeEncodeError: If a ``str`` value is not encodable as UTF-8 (a lone surrogate).
    """
    if value is None:
        raise ValueError(f"{field} cannot be None")
    if not isinstance(value, python_type) or not isinstance(value, str | bytes):
        raise TypeError(f"{field} is declared Large {python_type.__name__}, got {type(value).__name__}")
    return zlib.compress(value.encode("utf-8") if isinstance(value, str) else value, _LARGE_LEVEL)


def _large_chunks(value: Any, python_type: type, field: str) -> list[bytes]:
    """Compress a ``Large`` field value and split it into ordered chunks of at most 64 KiB.

    :param value: The field value.
    :param python_type: The declared ``str`` or ``bytes`` type.
    :param field: The ``Class.field`` name for the diagnostic.
    :return: At least one chunk, so empty values round-trip.
    :raises ValueError: If the value is ``None``.
    :raises TypeError: If the value is not of the declared type.
    """
    data = _large_blob(value, python_type, field)
    return [data[start : start + _LARGE_CHUNK] for start in range(0, len(data), _LARGE_CHUNK)]


def _large_value(chunks: Sequence[bytes], python_type: type, field: str) -> str | bytes:
    """Rejoin ``Large`` chunks (in index order) and decompress them to the declared ``str`` or ``bytes``.

    :param chunks: The stored chunks in index order.
    :param python_type: The declared ``str`` or ``bytes`` type.
    :param field: The field (and record) named in the diagnostic.
    :return: The decoded value.
    :raises ValueError: If no chunk is stored, which a present value always has.
    """
    if not chunks:
        raise ValueError(f"{field}: the stored Large value has no chunks; the record is damaged")
    data = zlib.decompress(b"".join(chunks))
    return data.decode("utf-8") if python_type is str else data


# --------------------------------------------------------------------- built-in codecs


def _encode_fraction(value: Any) -> tuple[Any, ...]:
    return (float(value), encode_fraction_exact(value))


def _decode_fraction(values: tuple[Any, ...]) -> Any:
    return decode_fraction_exact(values[1])


def _encode_fracscalar(value: Any) -> tuple[Any, ...]:
    exact = value.to_fraction()
    return (float(exact), encode_fraction_exact(exact))


def _decode_fracscalar(values: tuple[Any, ...]) -> Any:
    exact = decode_fraction_exact(values[1])
    return FracScalar(exact)


def _encode_surdscalar(value: Any) -> tuple[Any, ...]:
    return (value.to_float(), encode_surdscalar_exact(value))


def _decode_surdscalar(values: tuple[Any, ...]) -> Any:
    return decode_surdscalar_exact(values[1])


def _encode_float(value: Any) -> tuple[Any, ...]:
    # Signed zero is not content: + 0.0 folds -0.0 to 0.0 (and keeps NaN) under round-to-nearest.
    return (float(value) + 0.0,)


def _decode_float(values: tuple[Any, ...]) -> Any:
    return values[0]


def _encode_datetime(value: Any) -> tuple[Any, ...]:
    if value.tzinfo is not None and value.utcoffset() is not None:
        value = value.astimezone(datetime.UTC)
    return (value.isoformat(),)


def _decode_datetime(values: tuple[Any, ...]) -> Any:
    return datetime.datetime.fromisoformat(values[0])


def _encode_decimalvector(value: Any) -> tuple[Any, ...]:
    return (json.dumps(value.tokens, separators=(",", ":")),)


def _decode_decimalvector(values: tuple[Any, ...]) -> Any:
    # A JSON string is a DecimalScalar stored in a DecimalVector field (identity is by runtime type).
    tokens = json.loads(values[0])
    try:
        value = DecimalScalar(tokens) if isinstance(tokens, str) else DecimalVector(tokens)
    except TypeError as exc:
        raise ValueError(f"invalid stored DecimalVector text {reprlib.repr(values[0])}") from exc
    if _encode_decimalvector(value) != (values[0],):
        raise ValueError(f"non-canonical stored DecimalVector text {reprlib.repr(values[0])}")
    return value


def _decode_decimalscalar(values: tuple[Any, ...]) -> Any:
    value = DecimalScalar(values[0])
    if value.token != values[0]:
        raise ValueError(f"non-canonical stored DecimalScalar text {reprlib.repr(values[0])}")
    return value


_EXACT_COLUMNS: Final[tuple[tuple[str, ScalarKind], ...]] = (("", "float"), ("_exact", "str"))

register_value_codec(
    ValueCodec(
        name="float",
        python_type=float,
        columns=(("", "float"),),
        encode=_encode_float,
        decode=_decode_float,
    )
)
register_value_codec(
    ValueCodec(
        name="fraction",
        python_type=fractions.Fraction,
        columns=_EXACT_COLUMNS,
        encode=_encode_fraction,
        decode=_decode_fraction,
    )
)
register_value_codec(
    ValueCodec(
        name="fracscalar",
        python_type=FracScalar,
        columns=_EXACT_COLUMNS,
        encode=_encode_fracscalar,
        decode=_decode_fracscalar,
    )
)
register_value_codec(
    ValueCodec(
        name="surdscalar",
        python_type=SurdScalar,
        columns=_EXACT_COLUMNS,
        encode=_encode_surdscalar,
        decode=_decode_surdscalar,
    )
)
register_value_codec(
    ValueCodec(
        name="datetime",
        python_type=datetime.datetime,
        columns=(("", "str"),),
        encode=_encode_datetime,
        decode=_decode_datetime,
    )
)
register_value_codec(
    ValueCodec(
        name="decimal_scalar",
        python_type=DecimalScalar,
        columns=(("", "str"),),
        encode=lambda value: (value.token,),
        decode=_decode_decimalscalar,
    )
)
register_value_codec(
    ValueCodec(
        name="decimal_vector",
        python_type=DecimalVector,
        columns=(("", "str"),),
        encode=_encode_decimalvector,
        decode=_decode_decimalvector,
    )
)
