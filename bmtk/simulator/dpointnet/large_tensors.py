"""Joining many tensors into results beyond 2**31 elements.

TensorFlow's GPU concatenation silently writes only part of its output when it joins 16 or
more inputs into a result of more than 2**31 - 1 elements: the result keeps the first
``n mod 2**32`` elements when that is positive, the rest are left unwritten, and no error is
raised (verified with TensorFlow 2.21 on SM75, SM86 and SM90 GPUs). ``ConcatV2``, ``Pack``
(``tf.stack``), ``TensorListStack``, ``TensorListGather`` and ``TensorListConcat`` share
it, so stacking a [time, batch, neurons] recording from one tensor per step is affected.
Joining at most 15 inputs is correct beyond 2**32 elements.

These helpers keep TensorFlow's single op when the result is known to fit and otherwise
gather parts below the limit and concatenate at most ``MAX_INPUTS`` tensors per op. Where
sizes are not static they check the size at run time and raise instead of returning a
partly written tensor.
"""

import math

import tensorflow as tf

MAX_ELEMENTS = 2**31 - 1
MAX_INPUTS = 15

_LIMIT_MESSAGE = (
    "Result exceeds 2**31 - 1 elements, which TensorFlow's GPU concatenation does not "
    "join correctly from many parts; use a shorter sequence or a smaller batch, or give "
    "the parts static shapes so they can be joined in bounded groups."
)


def _static_elements(shape):
    shape = tf.TensorShape(shape)
    if not shape.is_fully_defined():
        return None
    return math.prod(shape.as_list())


def _static_int(value):
    if value is None:
        return None
    if isinstance(value, int):
        return value
    static = tf.get_static_value(value)
    return None if static is None else int(static)


def _checked(value, count, elements):
    """``value`` after a run-time check that ``count * elements`` fits."""
    total = tf.cast(count, tf.int64) * tf.cast(elements, tf.int64)
    with tf.control_dependencies([
        tf.debugging.assert_less_equal(total, tf.constant(MAX_ELEMENTS, tf.int64), message=_LIMIT_MESSAGE)
    ]):
        return tf.identity(value)


def require_stackable(count, per_item, what):
    """Raise if a stack of ``count`` statically known items of ``per_item`` elements is too large."""
    if count is not None and per_item is not None and count * per_item > MAX_ELEMENTS:
        raise ValueError(f"{what} would stack {count * per_item} elements. {_LIMIT_MESSAGE}")


def time_segments(length, per_step_sizes):
    """Static ``(start, stop)`` step ranges whose recordings each stay below the limit.

    A loop that records ``per_step_sizes`` elements per step per output can run once per
    range and stack each range's list as soon as it ends, so at most two copies of the
    recording coexist (instead of a full list, its gathered parts and the joined result).
    Returns ``[(0, None)]`` when the length or a size is not static.
    """
    sizes = list(per_step_sizes)
    if length is None or None in sizes:
        return [(0, None)]
    largest = max(sizes, default=0)
    if length * largest <= MAX_ELEMENTS:
        return [(0, length)]
    if largest > MAX_ELEMENTS:
        raise ValueError(f"A single step of {largest} values exceeds 2**31 - 1 elements.")
    step = MAX_ELEMENTS // largest
    return [(start, min(length, start + step)) for start in range(0, length, step)]


def _concat_op(values, axis):
    """``tf.concat``; int32 parts join as float32 bit views on the device.

    TensorFlow's int32 GPU concatenation keeps its data in host memory, which would
    round-trip a large result (for example packed spike words) through the host.
    """
    dtype = values[0].dtype
    if dtype == tf.int32:
        return tf.bitcast(tf.concat([tf.bitcast(value, tf.float32) for value in values], axis), dtype)
    return tf.concat(values, axis)


def concat(values, axis=0):
    """``tf.concat`` that never joins more than ``MAX_INPUTS`` tensors into a large result."""
    values = list(values)
    if len(values) == 1:
        return values[0]
    sizes = [_static_elements(value.shape) for value in values]
    if None not in sizes and sum(sizes) <= MAX_ELEMENTS:
        return tf.concat(values, axis)
    if None in sizes and len(values) <= MAX_INPUTS:
        return tf.concat(values, axis)
    while len(values) > MAX_INPUTS:
        values = [
            _concat_op(group, axis) if len(group) > 1 else group[0]
            for group in (values[i:i + MAX_INPUTS] for i in range(0, len(values), MAX_INPUTS))
        ]
    return _concat_op(values, axis)


def _chunk_bounds(count, per_item):
    if per_item > MAX_ELEMENTS:
        raise ValueError(f"A single element of {per_item} values exceeds 2**31 - 1 elements.")
    step = max(1, MAX_ELEMENTS // max(1, per_item))
    return [(start, min(count, start + step)) for start in range(0, count, step)]


def stack_list(handle, element_shape, element_dtype, length=None, list_shape=None, num_elements=-1):
    """``TensorListStack`` of ``handle`` that is correct beyond 2**31 elements.

    ``element_shape`` is the static element shape and ``length`` the number of elements when
    known statically; ``list_shape`` is the element-shape tensor passed to the list ops
    (defaults to ``element_shape``).
    """
    if list_shape is None:
        list_shape = tf.constant(
            [-1 if size is None else size for size in tf.TensorShape(element_shape).as_list()], tf.int32
        )
    count, per_item = _static_int(length), _static_elements(element_shape)

    def stacked():
        return tf.raw_ops.TensorListStack(
            input_handle=handle, element_shape=list_shape, element_dtype=element_dtype,
            num_elements=num_elements,
        )

    if count is not None and per_item is not None:
        if count * per_item <= MAX_ELEMENTS:
            return stacked()
        return concat([
            tf.raw_ops.TensorListGather(
                input_handle=handle, indices=tf.range(start, stop), element_shape=list_shape,
                element_dtype=element_dtype,
            )
            for start, stop in _chunk_bounds(count, per_item)
        ])
    value = stacked()
    return _checked(value, tf.shape(value, out_type=tf.int64)[0], tf.reduce_prod(tf.shape(value, out_type=tf.int64)[1:]))


def stack_array(array, length=None, element_shape=None):
    """``TensorArray.stack()`` that is correct beyond 2**31 elements.

    ``element_shape`` overrides an array created without a static element shape.
    """
    count = _static_int(length if length is not None else array.size())
    per_item = _static_elements(element_shape if element_shape is not None else array.element_shape)
    if count is not None and per_item is not None:
        if count * per_item <= MAX_ELEMENTS:
            return array.stack()
        return concat([array.gather(tf.range(start, stop)) for start, stop in _chunk_bounds(count, per_item)])
    value = array.stack()
    return _checked(value, tf.shape(value, out_type=tf.int64)[0], tf.reduce_prod(tf.shape(value, out_type=tf.int64)[1:]))


def concat_array(array, count=None):
    """``TensorArray.concat()`` that is correct beyond 2**31 elements.

    With a static ``count`` the elements are read and joined in bounded groups; otherwise
    the joined size is checked at run time.
    """
    count = _static_int(count if count is not None else array.size())
    if count == 0:
        # TensorFlow's eager TensorArray.concat() cannot join zero elements.
        shape = array.element_shape
        if shape.rank is not None and shape[1:].is_fully_defined():
            return tf.zeros([0] + shape[1:].as_list(), array.dtype)
        return array.concat()
    if count is not None:
        return concat([array.read(index) for index in range(count)])
    value = array.concat()
    return _checked(value, 1, tf.size(value, out_type=tf.int64))
