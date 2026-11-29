"""Encoding and decoding of MongoStore record documents."""

import inspect
import itertools
import typing
from collections.abc import Callable, Mapping
from typing import Any

from bson import encode as bson_encode
from httk.core import FracVector
from httk.core.storage import Shape, project_storage_record

from httk.store.backend.codecs import (
    _float_tensor,
    _float_tensor_rows,
    _large_blob,
    _large_value,
    codec_named,
    decode_fracvector_exact,
    encode_fracvector_exact,
    encode_fracvector_floats,
)
from httk.store.backend.schema import (
    FieldSpec,
    TableSchema,
    _bounded_identifier,
    _exact_column,
    _is_float_tensor,
)

from .mapping import document_fields_for

__all__ = ["RecordTooLargeError", "decode_record", "encode_record", "preflight_document"]


class RecordTooLargeError(ValueError):
    """A record document exceeds the connected MongoDB BSON limit."""


def _as_fixed_tensor(schema: TableSchema, spec: FieldSpec, shape: Shape, value: Any) -> FracVector:
    tensor = FracVector(value)
    if tensor.dim == (shape.rows, shape.cols):
        return tensor
    if shape.rows == 1 and tensor.dim == (shape.cols,):
        return FracVector._of((tensor.noms,), tensor.denom)
    raise ValueError(
        f"{schema.cls.__name__}.{spec.field}: expected a FracVector of shape "
        f"({shape.rows}, {shape.cols}), got {tensor.dim}"
    )


def _tensor_rows(schema: TableSchema, spec: FieldSpec, shape: Shape, value: Any) -> list[FracVector]:
    if value is None:
        return []
    tensor = FracVector(value)
    if tensor.dim in {(), (0,)}:
        return []
    if len(tensor.dim) != 2 or tensor.dim[1] != shape.cols:
        raise ValueError(
            f"{schema.cls.__name__}.{spec.field}: expected a FracVector with {shape.cols} columns per row, "
            f"got shape {tensor.dim}"
        )
    rows = typing.cast(tuple[tuple[int, ...], ...], tensor.noms)
    return [FracVector._of(row, tensor.denom) for row in rows]


def _value(record_type: type, source: Any, projected: Mapping[str, object], spec: FieldSpec) -> Any:
    if spec.field in projected:
        return projected[spec.field]
    if spec.derived:
        try:
            return getattr(source, spec.field)
        except AttributeError:
            raise TypeError(
                f"projecting {type(source).__name__} as {record_type.__name__} requires the source "
                f"to expose derived stored property {spec.field!r}"
            ) from None
    raise ValueError(f"projection for {type(source).__name__} omitted stored field {spec.field!r}")


def _resolve_reference(callback: Callable[..., int], target: type, value: Any, field: str) -> int:
    """Call both the public two-argument and store-internal path-aware forms."""
    if len(inspect.signature(callback).parameters) >= 3:
        return callback(target, value, field)
    return callback(target, value)


def encode_record(
    schema: TableSchema,
    projected: Mapping[str, object],
    source: Any,
    record_type: type,
    resolve_reference: Callable[..., int],
    *,
    validate: bool = False,
) -> dict[str, Any]:
    """Encode projected field values into the record's ``f`` document.

    An ``Inline`` field becomes an array of element subdocuments, each encoded
    exactly as this function encodes a record's own fields.

    :param schema: The resolved record schema.
    :param projected: The backend-neutral storage projection.
    :param source: The source object used for derived stored properties.
    :param record_type: The record representation being encoded.
    :param resolve_reference: Callback saving a reference and returning its sid.
    :param validate: Whether each ``Inline`` element's own ``__httk_validate__`` runs.
    :return: The embedded ``f`` document.
    """
    fields = {item.field: item for item in document_fields_for(schema)}
    result: dict[str, Any] = {}
    for spec in schema.fields:
        plan = fields[spec.field]
        value = _value(record_type, source, projected, spec)
        large = spec.child is not None and spec.child.large
        if value is None:
            if spec.role == "child" and not spec.optional and not large:
                value = ()
            elif not spec.optional and not large:
                raise ValueError(f"{record_type.__name__}.{spec.field} cannot be None")
            elif spec.optional:
                continue
        if large:
            # One compressed binData value in the document, bounded only by the BSON limit (preflight_document).
            result[spec.field] = _large_blob(value, spec.python_type, f"{record_type.__name__}.{spec.field}")
        elif spec.role == "child":
            assert spec.child is not None
            elements: list[Any] = []
            if _is_float_tensor(spec):
                assert spec.shape is not None
                for float_row in _float_tensor_rows(value, 0, spec.shape.cols, f"{record_type.__name__}.{spec.field}"):
                    elements.append(dict(zip(plan.element_keys, float_row, strict=True)))
            elif spec.shape is not None:
                assert spec.shape is not None
                for row in _tensor_rows(schema, spec, spec.shape, value):
                    parts = encode_fracvector_floats(row)
                    elements.append(
                        {
                            key: part
                            for key, part in zip(
                                (key for key in plan.element_keys if not key.endswith("_exact")), parts, strict=True
                            )
                        }
                        | {_exact_column(spec.field): encode_fracvector_exact(row)}
                    )
            elif spec.child.inline is not None:
                inline = spec.child.inline
                for element in typing.cast(typing.Iterable[Any], value):
                    if element is None:
                        raise ValueError(
                            f"{record_type.__name__}.{spec.field}[{len(elements)}] cannot be None; "
                            f"Inline elements are dataclass instances"
                        )
                    # Like a record's own save: only an exact instance is validated, never a projection source.
                    validator = vars(inline.cls).get("__httk_validate__") if validate else None
                    if validator is not None and type(element) is inline.cls:
                        validator.__get__(None, inline.cls)(element)
                    projected_element = project_storage_record(inline.cls, element)
                    elements.append(encode_record(inline, projected_element, element, inline.cls, resolve_reference))
            else:
                codec = codec_named(spec.codec_name) if spec.codec_name is not None else None
                for element in typing.cast(typing.Iterable[Any], value):
                    if spec.target is not None:
                        elements.append(
                            {
                                plan.element_keys[0]: _resolve_reference(
                                    callback=resolve_reference,
                                    target=spec.target,
                                    value=element,
                                    field=f"{spec.field}[{len(elements)}]",
                                )
                            }
                        )
                    elif element is None:
                        if not spec.child.element_columns[0].nullable:
                            raise ValueError(
                                f"{record_type.__name__}.{spec.field}[{len(elements)}] cannot be None; "
                                f"declare the element type as 'T | None' to store None elements"
                            )
                        elements.append(dict.fromkeys(plan.element_keys))
                    elif codec is not None:
                        elements.append(
                            {key: part for key, part in zip(plan.element_keys, codec.encode(element), strict=True)}
                        )
                    else:
                        elements.append({plan.element_keys[0]: element})
            result[spec.field] = elements
        elif spec.role == "scalar":
            result[plan.keys[0]] = value
        elif spec.role == "encoded":
            assert spec.codec_name is not None
            result.update(dict(zip(plan.keys, codec_named(spec.codec_name).encode(value), strict=True)))
        elif spec.role == "fixed_array" and _is_float_tensor(spec):
            assert spec.shape is not None
            float_rows = _float_tensor_rows(
                value, spec.shape.rows, spec.shape.cols, f"{record_type.__name__}.{spec.field}"
            )
            result.update(zip(plan.keys, itertools.chain.from_iterable(float_rows), strict=True))
        elif spec.role == "fixed_array":
            assert spec.shape is not None
            tensor = _as_fixed_tensor(schema, spec, spec.shape, value)
            result.update(
                {
                    _bounded_identifier(spec.field, f"_{index}"): part
                    for index, part in enumerate(encode_fracvector_floats(tensor))
                }
            )
            # Keep the full text where the exact key is compared: by_value matches (a sentinel
            # would miss documents written before it existed) and indexes (distinct "" would collide).
            exact = spec.columns[-1]
            always = schema.dedup == "by_value" or exact.unique or exact.indexed
            result[exact.name] = encode_fracvector_exact(tensor, always=always)
        else:
            assert spec.target is not None
            result[plan.keys[0]] = _resolve_reference(
                callback=resolve_reference, target=spec.target, value=value, field=spec.field
            )
    return result


def _decode_child(spec: FieldSpec, value: Any, resolve_reference: Callable[[type, int], Any]) -> Any:
    if value is None:
        return None
    assert spec.child is not None
    if spec.child.large:
        return _large_value((value,), spec.python_type, spec.field)
    if _is_float_tensor(spec):
        return tuple(tuple(element[column.name] for column in spec.child.element_columns) for element in value)
    if spec.shape is not None:
        names = [column.name for column in spec.child.element_columns[:-1]]
        rows = [
            decode_fracvector_exact(
                element[_exact_column(spec.field)], 1, spec.shape.cols, [element[name] for name in names]
            ).to_fractions()[0]
            for element in value
        ]
        return FracVector(rows)
    if spec.child.inline is not None:
        elements = [decode_record(spec.child.inline, {"f": element}, resolve_reference) for element in value]
    elif spec.target is not None:
        elements = [
            resolve_reference(spec.target, int(element[spec.child.element_columns[0].name])) for element in value
        ]
    elif spec.codec_name is not None:
        codec = codec_named(spec.codec_name)
        nullable = spec.child.element_columns[0].nullable
        elements = []
        for element in value:
            parts = tuple(element[column.name] for column in spec.child.element_columns)
            elements.append(None if nullable and all(part is None for part in parts) else codec.decode(parts))
    else:
        elements = [element[spec.child.element_columns[0].name] for element in value]
    return tuple(elements) if typing.get_origin(spec.python_type) is tuple else elements


def decode_record(
    schema: TableSchema,
    document: Mapping[str, Any],
    resolve_reference: Callable[[type, int], Any],
    *,
    record_class: type | None = None,
) -> Any:
    """Decode a MongoDB record document into its concrete storable instance.

    :param schema: The resolved record schema.
    :param document: The complete MongoDB record document.
    :param resolve_reference: Callback hydrating a referenced sid.
    :param record_class: An alternate (store-bound) subclass of ``schema.cls`` to construct instead of ``schema.cls``.
    :return: A concrete record instance.
    """
    fields = {item.field: item for item in document_fields_for(schema)}
    embedded = document.get("f", {})
    values: dict[str, Any] = {}
    for spec in schema.fields:
        if spec.derived:
            continue
        plan = fields[spec.field]
        if spec.role == "child":
            values[spec.field] = _decode_child(spec, embedded.get(spec.field), resolve_reference)
        elif spec.role == "scalar":
            values[spec.field] = embedded.get(plan.keys[0])
        elif spec.role == "encoded":
            assert spec.codec_name is not None
            parts = tuple(embedded.get(key) for key in plan.keys)
            values[spec.field] = (
                None if all(part is None for part in parts) else codec_named(spec.codec_name).decode(parts)
            )
        elif spec.role == "fixed_array" and _is_float_tensor(spec):
            assert spec.shape is not None
            floats = [embedded.get(key) for key in plan.keys]
            values[spec.field] = None if floats[0] is None else _float_tensor(floats, spec.shape.cols)
        elif spec.role == "fixed_array":
            assert spec.shape is not None
            exact = embedded.get(_exact_column(spec.field))
            values[spec.field] = (
                None
                if exact is None
                else decode_fracvector_exact(
                    exact, spec.shape.rows, spec.shape.cols, [embedded.get(column.name) for column in spec.columns[:-1]]
                )
            )
        else:
            assert spec.target is not None
            sid = embedded.get(plan.keys[0])
            values[spec.field] = None if sid is None else resolve_reference(spec.target, int(sid))
    return (record_class or schema.cls)(**values)


def preflight_document(document: Mapping[str, Any], max_bson_size: int, record_type: type) -> None:
    """Raise when ``document`` cannot be accepted by MongoDB's BSON limit.

    :param document: Candidate record document.
    :param max_bson_size: The server BSON limit read at store construction.
    :param record_type: The record class used in the diagnostic.
    :return: None.
    :raises RecordTooLargeError: If BSON encoding exceeds the server limit.
    """
    size = len(bson_encode(dict(document)))
    if size > max_bson_size:
        raise RecordTooLargeError(
            f"{record_type.__name__} document is {size} bytes, exceeding MongoDB's {max_bson_size}-byte BSON limit"
        )
