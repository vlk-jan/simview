from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from simview.columnar import STATE_FIELD_WIDTHS
from simview.model import OptionalBodyStateAttribute, _encode_blob

# Accepted array-like input types for authoring calls: torch tensors and numpy
# arrays are both supported so callers don't need torch just to build a scene.
ArrayLike = torch.Tensor | np.ndarray

# Accepted input types for a body's constant 7-element `local_transform`;
# unlike ArrayLike, a plain sequence of floats works too.
LocalTransformLike = torch.Tensor | np.ndarray | Sequence[float]

# Maps a BodyTrajectory field name to the wire key used in each state's body dict.
# These are the numeric per-body fields that add_trajectory can pack as binary
# float32 blobs; contacts are ragged integer lists and stay as JSON.
TRAJECTORY_VECTOR_FIELDS = {
    "velocity": OptionalBodyStateAttribute.VELOCITY.value,
    "angular_velocity": OptionalBodyStateAttribute.ANGULAR_VELOCITY.value,
    "force": OptionalBodyStateAttribute.FORCE.value,
    "torque": OptionalBodyStateAttribute.TORQUE.value,
}


@dataclass
class BodyTrajectory:
    """A whole-timeline pose (and optional vectors) for one body.

    Shapes are `(T, B, k)` — T timesteps, B batches — or `(T, k)` when the
    scene has a single batch. Orientations are `[w, x, y, z]` (scalar-first),
    matching the rest of SimView. Pass a list of these to
    `SimulationScene.add_trajectory` to append an entire time-series in one
    call instead of building a `SimViewBodyState` per frame.

    `name` may be a list of body names instead of a single string, to cover
    several bodies that move rigidly together (e.g. links welded to the same
    parent). All named bodies must already exist in the model, and the
    transform/vectors here are applied identically to each of them, avoiding
    the need to duplicate the same data per body.

    If the named body has a `parent` set in the model (see
    `SimulationScene.create_body`), `positions`/`orientations` here are
    interpreted as local to that parent's current-frame pose instead of world
    space. A body with a constant `local_transform` on the model instead
    must never appear in a `BodyTrajectory` at all.
    """

    name: str | list[str]
    positions: ArrayLike  # (T, B, 3) or (T, 3)
    orientations: ArrayLike  # (T, B, 4) or (T, 4), [w, x, y, z]
    velocity: ArrayLike | None = None  # (T, B, 3) or (T, 3)
    angular_velocity: ArrayLike | None = None
    force: ArrayLike | None = None
    torque: ArrayLike | None = None
    # Optional per-timestep contacts: a sequence of length T, where each entry is
    # anything SimViewBodyState._process_contacts accepts for one frame (a (B, N)
    # boolean/float mask, a (B, N) integer index tensor/array, or a list of
    # per-batch index lists). Kept separate from the numeric vector fields above
    # since contacts are ragged and always shipped as plain JSON, never binary.
    contacts: list | None = None


class SimViewBodyState:
    """One body's pose (and optional attributes) in a single state, for
    `SimulationScene.add_state`."""

    def __init__(
        self,
        body_name: str | list[str],
        position: ArrayLike,
        orientation: ArrayLike,
        optional_attributes: dict | None = None,
        binary: bool = True,
    ):
        """Validate and store one body's state.

        `position` is `(3,)` or `(B, 3)`, `orientation` `(4,)` or `(B, 4)`
        (`[w, x, y, z]`). `optional_attributes` maps
        `OptionalBodyStateAttribute` names to per-batch values.

        `body_name` may be a list of body names sharing this exact
        transform (and any optional attributes), for bodies that move
        rigidly together — see `BodyTrajectory` for the same idea
        applied to whole trajectories.

        If the named body has a `parent` set in the model, `position`/
        `orientation` here are interpreted as local to that parent's
        current-frame pose instead of world space (see
        `SimulationScene.create_body`).

        With `binary=True` (the default, matching
        `SimulationScene.add_trajectory`), `bodyTransform` and any
        provided vector attributes (velocity/angularVelocity/force/torque)
        are packed as float32 ``__b64__`` blobs, shrinking the output file;
        the viewer and `merge_simulation_files` decode these
        transparently. Set `binary=False` to emit plain JSON lists."""
        self.body_name = body_name
        pos_shape, ori_shape = tuple(position.shape), tuple(orientation.shape)
        if (
            len(pos_shape) not in (1, 2)
            or pos_shape[-1] != 3
            or len(ori_shape) not in (1, 2)
            or ori_shape[-1] != 4
            or pos_shape[:-1] != ori_shape[:-1]
        ):
            raise ValueError(
                f"Body '{body_name}': position must be (3,) or (B, 3) and "
                f"orientation (4,) or (B, 4) with the same B; got {pos_shape} "
                f"and {ori_shape}."
            )
        # Number of per-batch rows this state carries (1 for a flat vector);
        # SimulationScene.add_state checks it against the model's batch size.
        self.batch_rows = pos_shape[0] if len(pos_shape) == 2 else 1
        self.position = position.tolist()
        self.orientation = orientation.tolist()
        self.binary = binary
        self._set_optional_attributes(optional_attributes or {})

    def __repr__(self) -> str:
        return f"SimViewBodyState(name={self.body_name}, position={self.position}, orientation={self.orientation}, optional_attrs={self.optional_attrs})"

    def _set_optional_attributes(self, attrs):
        self.optional_attrs = {}
        for key, value in attrs.items():
            try:
                key = OptionalBodyStateAttribute(key)
            except ValueError:
                raise ValueError(f"Unknown optional attribute: {key}")
            if key == OptionalBodyStateAttribute.CONTACTS:
                value = self._process_contacts(value)
            elif isinstance(value, (torch.Tensor, np.ndarray)):
                value = value.tolist()
            elif isinstance(value, list):
                if all(isinstance(v, (torch.Tensor, np.ndarray)) for v in value):
                    value = [v.tolist() for v in value]
                elif all(isinstance(v, list) for v in value):
                    pass
                else:
                    raise ValueError("Unknown list format")
            else:
                raise ValueError(f"Unknown attribute type for {key}: {type(value)}")
            self.optional_attrs[key.value] = value

    @staticmethod
    def _process_contacts(contacts: ArrayLike | list):
        if isinstance(contacts, torch.Tensor):
            if contacts.dtype.is_complex:
                raise ValueError(f"Unsupported contact tensor dtype: {contacts.dtype}")
            if contacts.dtype.is_floating_point:
                contacts = contacts != 0  # also covers dtypes numpy lacks (bf16)
            contacts = contacts.detach().cpu().numpy()
        if isinstance(contacts, np.ndarray):
            if np.issubdtype(contacts.dtype, np.complexfloating):
                raise ValueError(f"Unsupported contact tensor dtype: {contacts.dtype}")
            if contacts.ndim == 1:
                # A single batch's mask/indices: the wire shape is always
                # per-batch, so wrap it rather than emit a flat list.
                contacts = contacts[None]
            if contacts.dtype == np.bool_ or np.issubdtype(contacts.dtype, np.floating):
                # Boolean mask (floats treated as a mask of non-zero entries)
                return [np.nonzero(c)[0].tolist() for c in contacts]
            return contacts.tolist()  # integer dtype: assume indices
        else:  # list of tensors/arrays or list of lists
            if not contacts:
                return []
            first = contacts[0]
            if isinstance(first, (torch.Tensor, np.ndarray)):
                # One tensor per batch: each processes to a single row.
                rows = [SimViewBodyState._process_contacts(c) for c in contacts]
                if any(len(r) != 1 for r in rows):
                    raise ValueError(
                        "A list of contact tensors needs one 1-D mask/index "
                        "tensor per batch."
                    )
                return [r[0] for r in rows]
            elif isinstance(first, list):
                return contacts
            else:
                raise ValueError("Unknown contact format")

    def to_json(self):
        """Return this state's wire-format body dict."""
        # Merge position and orientation into bodyTransform
        # position: [x, y, z] or [[x, y, z], ...]
        # orientation: [w, x, y, z] or [[w, x, y, z], ...]
        if len(self.position) > 0 and isinstance(self.position[0], list):
            # Batched
            body_transform = [p + o for p, o in zip(self.position, self.orientation)]
        else:
            # Single
            body_transform = self.position + self.orientation

        fields = {"bodyTransform": body_transform, **self.optional_attrs}
        if self.binary:
            fields = {
                key: (
                    _encode_blob(np.array(value, dtype=np.float32))
                    if key in STATE_FIELD_WIDTHS
                    else value
                )
                for key, value in fields.items()
            }
        return {"name": self.body_name, **fields}
