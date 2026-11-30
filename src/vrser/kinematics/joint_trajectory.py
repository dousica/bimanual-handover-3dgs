"""Continuous S-curve profiles from PiperLab harness/workbench/trajectory.py.

The original six-axis math is unchanged. The input also accepts seven axes.
"""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise
import math
from numbers import Real
from typing import Callable


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _s_curve_profile(distance, vmax, amax, jmax, *, minimum_s=0.5):
    distance = _finite("distance", distance)
    vmax = _finite("vmax", vmax)
    amax = _finite("amax", amax)
    jmax = _finite("jmax", jmax)
    minimum_s = _finite("minimum_s", minimum_s)
    if distance < 0 or min(vmax, amax, jmax, minimum_s) <= 0:
        raise ValueError("distance must be nonnegative and motion limits must be positive")
    if not distance:
        return minimum_s, lambda _elapsed: 0., (0., 0., 0.)

    # A half-cosine acceleration ramp of length r keeps its jerk zero
    # at both ends. r = pi*A/(2*J) sets the peak jerk to J.
    ramp_per_accel = math.pi / (2. * jmax)
    ramp = min(ramp_per_accel * amax, math.sqrt(ramp_per_accel * vmax))
    acceleration = ramp / ramp_per_accel
    speed = vmax
    if distance < speed * (ramp + speed / acceleration):
        # For short moves, solve for the peak speed with zero cruise.
        if distance < 2. * acceleration * ramp**2:
            ramp = math.cbrt(distance * ramp_per_accel / 2.)
            acceleration = ramp / ramp_per_accel
            speed = acceleration * ramp
        else:
            speed = 2. * distance / (ramp + math.sqrt(ramp**2 + 4. * distance / acceleration))
    accel_time = ramp + speed / acceleration
    cruise_time = max(0., distance / speed - accel_time)
    natural_duration = 2. * accel_time + cruise_time
    if not math.isfinite(natural_duration):
        raise ValueError("duration exceeds the numeric range")
    duration = max(minimum_s, natural_duration)

    def ramp_distance(t):
        sine = math.sin(math.pi * t / (2. * ramp))
        return acceleration * (t**2 / 4. - (sine * ramp / math.pi)**2)

    ramp_end = ramp_distance(ramp)
    accel_end = speed * accel_time / 2.

    def outbound(t):
        if t <= ramp:
            return ramp_distance(t)
        if t < accel_time - ramp:
            dt = t - ramp
            return ramp_end + acceleration * dt * (ramp + dt) / 2.
        if t < accel_time:
            remaining = accel_time - t
            return accel_end - speed * remaining + ramp_distance(remaining)
        return accel_end + speed * (t - accel_time)

    time_scale = natural_duration / duration

    def sample(elapsed_s):
        elapsed_s = _finite("elapsed_s", elapsed_s)
        if elapsed_s <= 0.:
            return 0.
        if elapsed_s >= duration:
            return distance
        t = elapsed_s * time_scale
        if t <= natural_duration / 2.:
            return outbound(t)
        return distance - outbound(natural_duration - t)

    return duration, sample, (speed * time_scale, acceleration * time_scale**2, jmax * time_scale**3)


def _difference(first, last):
    return tuple(b - a for a, b in zip(first, last, strict=True))


def _shared_slope(incoming, outgoing):
    if incoming * outgoing <= 0.:
        return 0.
    # This bound keeps every Bézier control point between its two waypoint angles.
    magnitude = min(abs(incoming + outgoing) / 2., 1.25 * min(abs(incoming), abs(outgoing)))
    return math.copysign(magnitude, incoming)


def _controls(first, last, tangent_in, tangent_out, length):
    start_step = tuple(slope * length / 5. for slope in tangent_in)
    end_step = tuple(slope * length / 5. for slope in tangent_out)
    return (
        first,
        tuple(value + step for value, step in zip(first, start_step, strict=True)),
        tuple(value + 2. * step for value, step in zip(first, start_step, strict=True)),
        tuple(value - 2. * step for value, step in zip(last, end_step, strict=True)),
        tuple(value - step for value, step in zip(last, end_step, strict=True)),
        last,
    )


def _bezier_halves(controls):
    left, right = [controls[0]], [controls[-1]]
    while len(controls) > 1:
        controls = tuple(tuple((a + b) / 2. for a, b in zip(first, last, strict=True))
                         for first, last in pairwise(controls))
        left.append(controls[0])
        right.append(controls[-1])
    return tuple(left), tuple(reversed(right))


def _derivative_bounds(controls, length):
    # Subdivision tightens the convex hull bounds without changing the curve.
    bounds = []
    for order in (5, 4, 3):
        controls = tuple(tuple(order * value / length for value in _difference(a, b))
                         for a, b in pairwise(controls))
        intervals = (controls,)
        for _ in range(3):
            intervals = tuple(half for interval in intervals for half in _bezier_halves(interval))
        bounds.append(tuple(tuple(max(map(abs, axis)) for axis in zip(*interval, strict=True))
                            for interval in intervals))
    return tuple(zip(*bounds, strict=True))


@dataclass(frozen=True)
class _JointSpan:
    controls: tuple
    path_distances: tuple[float, ...]
    joint_speed_bounds: tuple[float, ...]
    path_distance_at: Callable[[float], float]
    duration_s: float

    def position(self, elapsed_s):
        distance = self.path_distance_at(elapsed_s)
        index = min(bisect_right(self.path_distances, distance) - 1, len(self.controls) - 1)
        start, end = self.path_distances[index:index + 2]
        phase = (distance - start) / (end - start)
        left = 1. - phase
        weights = (left**5, 5. * phase * left**4, 10. * phase**2 * left**3,
                   10. * phase**3 * left**2, 5. * phase**4 * left, phase**5)
        joints = []
        for axis in zip(*self.controls[index], strict=True):
            lower, upper = sorted((axis[0], axis[-1]))
            value = sum(weight * angle for weight, angle in zip(weights, axis, strict=True))
            # Roundoff in the weighted sum cannot push a boundary angle out of range.
            joints.append(min(upper, max(lower, value)))
        return joints

    def time_at(self, distance):
        if distance <= 0.:
            return 0.
        if distance >= self.path_distances[-1]:
            return self.duration_s
        low, high = 0., self.duration_s
        for _ in range(44):
            middle = (low + high) / 2.
            if self.path_distance_at(middle) < distance:
                low = middle
            else:
                high = middle
        return (low + high) / 2.


@dataclass(frozen=True)
class ContinuousJointProfile:
    """A joint curve that passes through each input waypoint at its knot time."""

    duration_s: float
    knot_times_s: tuple[float, ...]
    _first: tuple[float, ...]
    _last: tuple[float, ...]
    _span_times: tuple[float, ...]
    _spans: tuple[_JointSpan, ...]

    def position(self, elapsed_s):
        elapsed_s = _finite("elapsed_s", elapsed_s)
        if elapsed_s <= 0.:
            return list(self._first)
        if elapsed_s >= self.duration_s:
            return list(self._last)
        index = bisect_right(self._span_times, elapsed_s) - 1
        return self._spans[index].position(elapsed_s - self._span_times[index])

    def sample_times(self, max_step_deg=.5):
        """Include all knots and bound distance along each joint curve between samples."""
        max_step_deg = _finite("max_step_deg", max_step_deg)
        if max_step_deg <= 0.:
            raise ValueError("sample step must be positive")
        samples = [0.]
        for start, span in zip(self._span_times[:-1], self._spans, strict=True):
            for (first, last), speed_bound in zip(pairwise(span.path_distances), span.joint_speed_bounds, strict=True):
                count = max(1, math.ceil((last - first) * speed_bound / max_step_deg))
                samples.extend(start + span.time_at(first + (last - first) * index / count)
                               for index in range(1, count))
                samples.append(start + span.time_at(last))
        return tuple(samples)


def _joint_span(points, offsets, lengths, vmax, amax, jmax):
    secants = tuple(tuple(change / length for change in offset)
                    for offset, length in zip(offsets, lengths, strict=True))
    tangents = [secants[0], *(tuple(_shared_slope(a, b) for a, b in zip(first, last, strict=True))
                             for first, last in pairwise(secants)), secants[-1]]
    controls = tuple(_controls(first, last, tangent_in, tangent_out, length)
                     for (first, last), (tangent_in, tangent_out), length
                     in zip(pairwise(points), pairwise(tangents), lengths, strict=True))
    bounds = tuple(_derivative_bounds(curve, length) for curve, length in zip(controls, lengths, strict=True))
    joint_speed_bounds = tuple(max(value for first, _, _ in interval for value in first) for interval in bounds)
    distances = [0.]
    for length in lengths:
        distances.append(distances[-1] + length)
    # Apply the chain rule on each subinterval and axis so their unrelated
    # derivative peaks do not multiply into an artificially slow span.
    # Lower scalar cruise speeds can require less whole-span stretching on bends.
    best_duration = math.inf
    for cruise_fraction in (1., .85, .70, .55, .40):
        duration, sample, (speed, accel, jerk) = _s_curve_profile(distances[-1], vmax * cruise_fraction, amax, jmax)
        stretch = 1.
        for interval in bounds:
            for derivatives in interval:
                for first, second, third in zip(*derivatives, strict=True):
                    stretch = max(stretch, first * speed / vmax,
                                  math.sqrt((first * accel + second * speed**2) / amax),
                                  math.cbrt((first * jerk + 3. * second * speed * accel + third * speed**3) / jmax))
        if duration * stretch < best_duration:
            best_duration, best_sample, best_stretch = duration * stretch, sample, stretch
    return _JointSpan(controls, tuple(distances), joint_speed_bounds,
                      lambda elapsed: best_sample(elapsed / best_stretch), best_duration)


def continuous_joint_profile(points, vmax, amax, jmax):
    """Build a C2 joint path, with no dwell at internal waypoints.

    Nearly aligned joint moves share the same smooth distance profile. Sharp
    turns slow to zero for an instant at the knot so they can retain their
    exact waypoint without taking a wide blend.
    """
    vmax, amax, jmax = (_finite(name, limit) for name, limit in
                        zip(("vmax", "amax", "jmax"), (vmax, amax, jmax), strict=True))
    if min(vmax, amax, jmax) <= 0.:
        raise ValueError("motion limits must be positive")
    waypoints, original_indices = [], []
    joint_count = None
    for point in points:
        axes = tuple(_finite("joint angle", value) for value in point)
        if joint_count is None:
            joint_count = len(axes)
        if joint_count not in (6, 7) or len(axes) != joint_count:
            raise ValueError("waypoints must have a consistent count of six or seven joints")
        if not waypoints or axes != waypoints[-1]:
            waypoints.append(axes)
        original_indices.append(len(waypoints) - 1)
    if not waypoints:
        raise ValueError("at least one waypoint is required")

    offsets = tuple(_difference(first, last) for first, last in pairwise(waypoints))
    lengths = tuple(max(map(abs, offset)) for offset in offsets)
    boundaries = [0]
    for index, (first, last) in enumerate(pairwise(offsets), start=1):
        directions = (tuple(value / scale for value in step)
                      for step, scale in zip((first, last), lengths[index - 1:index + 1], strict=True))
        before, after = directions
        if sum(a * b for a, b in zip(before, after, strict=True)) < .8 * math.hypot(*before) * math.hypot(*after):
            boundaries.append(index)
    if offsets:
        boundaries.append(len(waypoints) - 1)

    spans, span_times, knot_times = [], [0.], [0.]
    for first, last in pairwise(boundaries):
        span = _joint_span(waypoints[first:last + 1], offsets[first:last], lengths[first:last], vmax, amax, jmax)
        start_time = span_times[-1]
        knot_times.extend(start_time + span.time_at(distance) for distance in span.path_distances[1:])
        span_times.append(start_time + span.duration_s)
        spans.append(span)
    return ContinuousJointProfile(span_times[-1], tuple(knot_times[index] for index in original_indices),
                                  waypoints[0], waypoints[-1], tuple(span_times), tuple(spans))
