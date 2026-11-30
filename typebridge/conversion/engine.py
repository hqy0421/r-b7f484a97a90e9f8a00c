"""Lossless version conversion through a canonical hub object."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from ..errors import Invalid
from ..model import (
    ConversionReceipt,
    deep_copy,
    delete_pointer,
    digest_json,
    flatten_fields,
    get_pointer,
    pointer_escape,
    set_pointer,
    split_pointer,
    strip_server_fields,
)
from ..registry import RegistrySnapshot, VersionDefinition


MISSING = object()


@dataclass(slots=True, frozen=True)
class PatchIntent:
    """Apply intent expressed on canonical paths.

    ``fields`` maps every explicitly provided leaf to its real value, which
    may be JSON null or an empty container.  A path absent from this mapping
    means the client omitted it and therefore carries no ownership claim; an
    omitted field can never be confused with an explicit null.
    """

    canonical: dict[str, Any]
    fields: dict[str, Any]
    explicit_nulls: frozenset[str]
    empty_containers: frozenset[str]
    warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "fields": {path: deep_copy(value) for path, value in sorted(self.fields.items())},
            "explicitNulls": sorted(self.explicit_nulls),
            "emptyContainers": sorted(self.empty_containers),
            "warnings": list(self.warnings),
        }


@dataclass(slots=True, frozen=True)
class ProjectedObject:
    object: dict[str, Any]
    receipt: ConversionReceipt


class ConversionEngine:
    """Converts objects without treating a lossy public version as storage.

    A public version is first decoded into canonical paths.  Fields unknown to
    the source schema are carried in a sidecar keyed by their original version
    and JSON pointer.  A target projection consumes fields it understands and
    keeps the remainder in the sidecar, so a v1 client update cannot erase a
    v2-only strategy value.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._path_cache: dict[tuple[int, str, str], tuple[str, ...]] = {}

    def clear_revision(self, revision: int) -> None:
        with self._lock:
            keys = [key for key in self._path_cache if key[0] == revision]
            for key in keys:
                del self._path_cache[key]

    def plan(self, snapshot: RegistrySnapshot, source: str, target: str) -> tuple[str, ...]:
        key = (snapshot.revision, source, target)
        with self._lock:
            cached = self._path_cache.get(key)
            if cached is not None:
                return cached
        path = snapshot.plan(source, target)
        with self._lock:
            self._path_cache[key] = path
        return path

    def convert(
        self,
        body: Mapping[str, Any],
        source_version: str,
        target_version: str,
        snapshot: RegistrySnapshot,
        *,
        apply_defaults: bool = True,
    ) -> ProjectedObject:
        source = snapshot.version(source_version)
        target = snapshot.version(target_version)
        path = self.plan(snapshot, source_version, target_version)
        clean = strip_server_fields(body)
        hub, warnings = self.decode(clean, source, apply_defaults=apply_defaults)
        output, encode_warnings = self.encode(hub, target, apply_defaults=apply_defaults)
        receipt = ConversionReceipt(
            source_version=source_version,
            target_version=target_version,
            registry_revision=snapshot.revision,
            path=path,
            input_hash=digest_json(clean),
            output_hash=digest_json(output),
            warnings=tuple(warnings + encode_warnings),
        )
        return ProjectedObject(output, receipt)

    def canonicalize(
        self,
        body: Mapping[str, Any],
        version: str,
        snapshot: RegistrySnapshot,
        *,
        apply_defaults: bool = True,
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        definition = snapshot.version(version)
        clean = strip_server_fields(body)
        hub, warnings = self.decode(clean, definition, apply_defaults=apply_defaults)
        return hub, tuple(warnings)

    def project_canonical(
        self,
        hub: Mapping[str, Any],
        version: str,
        snapshot: RegistrySnapshot,
        *,
        apply_defaults: bool = True,
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        definition = snapshot.version(version)
        result, warnings = self.encode(hub, definition, apply_defaults=apply_defaults)
        return result, tuple(warnings)

    def apply_intent(
        self,
        desired_external: Mapping[str, Any],
        version: str,
        snapshot: RegistrySnapshot,
    ) -> PatchIntent:
        """Capture server-side apply intent on canonical paths.

        The three possible per-field intentions stay distinguishable end to
        end:

        * omitted  -> the external pointer is absent, so the canonical path is
          absent from ``fields`` and no default is synthesized;
        * explicit null -> the external pointer exists with JSON null, so the
          canonical path maps to ``None`` and joins conflict detection;
        * empty container -> kept as a leaf pointing at ``{}``/``[]`` so it
          cannot be pruned into an omission.

        No schema defaults are applied, and required fields are not enforced
        here; an incremental apply must be able to name a single field.
        """
        definition = snapshot.version(version)
        clean = strip_server_fields(desired_external)
        hub, warnings = self.decode(clean, definition, apply_defaults=False)
        external_leaves = flatten_fields(clean)
        fields: dict[str, Any] = {}
        explicit_nulls: set[str] = set()
        empty_containers: set[str] = set()
        for external_path, value in external_leaves.items():
            # Identity coordinates name the resource; they are never owned
            # apply fields and must not take part in conflicts or claims.
            if self._is_identity_pointer(external_path):
                continue
            canonical_path, mapped = self._external_intent_path(external_path, definition)
            if not mapped:
                warnings.append(f"unmapped apply field {external_path}")
            fields[canonical_path] = deep_copy(value)
            if value is None:
                explicit_nulls.add(canonical_path)
            if isinstance(value, Mapping) and not value:
                empty_containers.add(canonical_path)
        return PatchIntent(
            canonical=hub,
            fields=fields,
            explicit_nulls=frozenset(explicit_nulls),
            empty_containers=frozenset(empty_containers),
            warnings=tuple(warnings),
        )

    @staticmethod
    def _external_intent_path(external_path: str, definition: VersionDefinition) -> tuple[str, bool]:
        mapping = definition.external_to_canonical
        canonical = ConversionEngine._best_mapping(external_path, mapping)
        if canonical is not None:
            return canonical, True
        # Unknown-to-this-version field: keep its identity in the sidecar
        # namespace, mirroring decode's sidecar bucketing.
        return f"/unknown/{definition.name}{external_path}", False

    @staticmethod
    def _is_identity_pointer(external_path: str) -> bool:
        if not external_path.startswith("/metadata/"):
            return False
        return external_path.split("/")[-1] in {
            "name",
            "namespace",
            "uid",
            "generation",
            "resourceVersion",
            "creationTimestamp",
            "managedFields",
            "storageVersion",
        }

    def decode(
        self,
        source: Mapping[str, Any],
        definition: VersionDefinition,
        *,
        apply_defaults: bool = True,
    ) -> tuple[dict[str, Any], list[str]]:
        """Decode an external object into the canonical hub.

        When ``apply_defaults`` is False the input is treated as a server-side
        apply intent: omitted schema fields stay absent (no default ownership),
        required checks are deferred to full-replacement writes, and an explicit
        JSON null is preserved as the real value null rather than coerced.
        """
        hub: dict[str, Any] = {"metadata": {}, "spec": {}, "status": {}, "_unknown": {}}
        warnings: list[str] = []
        consumed: set[str] = set()
        for rule in definition.fields:
            value = get_pointer(source, rule.external, MISSING)
            if value is MISSING:
                if apply_defaults and rule.required:
                    raise Invalid(
                        "required field is missing",
                        version=definition.name,
                        field=rule.external,
                    )
                if apply_defaults and rule.has_default:
                    value = deep_copy(rule.default)
                    warnings.append(f"defaulted {rule.external}")
                else:
                    # Omitted: the field carries no intent at all.
                    continue
            if value is not None:
                value = self._normalize_to_canonical(rule.canonical, value, definition.name)
            set_pointer(hub, rule.canonical, value)
            consumed.add(rule.external)

        sidecar = get_pointer(source, definition.unknown_field_path, {})
        if sidecar is not None:
            if not isinstance(sidecar, Mapping):
                raise Invalid(
                    "unknown field sidecar must be an object",
                    version=definition.name,
                    path=definition.unknown_field_path,
                )
            for origin_version, fields in sidecar.items():
                if not isinstance(fields, Mapping):
                    raise Invalid("unknown field version bucket must be an object", version=origin_version)
                if origin_version == "canonical":
                    for pointer, value in fields.items():
                        if not isinstance(pointer, str) or not pointer.startswith("/"):
                            raise Invalid("canonical sidecar key must be a JSON pointer", path=pointer)
                        set_pointer(hub, pointer, value)
                    continue
                bucket = hub["_unknown"].setdefault(str(origin_version), {})
                for pointer, value in fields.items():
                    if not isinstance(pointer, str) or not pointer.startswith("/"):
                        raise Invalid("unknown field key must be a JSON pointer", path=pointer)
                    bucket[pointer] = deep_copy(value)
        consumed.add(definition.unknown_field_path)

        for pointer, value in flatten_fields(source).items():
            if pointer.startswith("/metadata/") and pointer.split("/")[-1] in {
                "name",
                "namespace",
                "uid",
                "generation",
                "resourceVersion",
                "creationTimestamp",
                "managedFields",
            }:
                continue
            if any(self._contains_pointer(root, pointer) for root in consumed):
                continue
            # Empty root containers are conversion scaffold that encode itself
            # emits, never client intent; do not bucket them as unknown fields.
            if pointer in {"/metadata", "/spec", "/status"} and isinstance(value, Mapping) and not value:
                continue
            bucket = hub["_unknown"].setdefault(definition.name, {})
            bucket[pointer] = deep_copy(value)
        return hub, warnings

    def encode(
        self,
        hub: Mapping[str, Any],
        definition: VersionDefinition,
        *,
        apply_defaults: bool = True,
    ) -> tuple[dict[str, Any], list[str]]:
        output: dict[str, Any] = {"metadata": {}, "spec": {}, "status": {}}
        warnings: list[str] = []
        rendered_canonical: set[str] = set()
        protected_empty: set[str] = set()
        for rule in definition.fields:
            value = get_pointer(hub, rule.canonical, MISSING)
            if value is MISSING:
                if apply_defaults and rule.required:
                    raise Invalid(
                        "canonical object cannot satisfy target required field",
                        version=definition.name,
                        field=rule.external,
                    )
                if apply_defaults and rule.has_default:
                    value = deep_copy(rule.default)
                    warnings.append(f"defaulted {rule.external}")
                else:
                    # Absent intent must not be turned into a present default.
                    continue
            if isinstance(value, Mapping) and not value:
                protected_empty.add(rule.external)
            if value is not None:
                value = self._normalize_from_canonical(rule.canonical, value, definition.name)
            set_pointer(output, rule.external, value)
            rendered_canonical.add(rule.canonical)

        unknown: dict[str, dict[str, Any]] = {}
        raw_unknown = hub.get("_unknown", {})
        if raw_unknown:
            if not isinstance(raw_unknown, Mapping):
                raise Invalid("canonical unknown sidecar must be an object")
            for origin_version, fields in raw_unknown.items():
                if not isinstance(fields, Mapping):
                    raise Invalid("canonical unknown version bucket must be an object")
                for pointer, value in fields.items():
                    is_empty_container = isinstance(value, Mapping) and not value
                    if origin_version == definition.name and not self._conflicts_with_rendered(pointer, definition):
                        if is_empty_container:
                            # An explicit empty container rendered back into
                            # its own version is a real leaf, not scaffolding.
                            protected_empty.add(str(pointer))
                        set_pointer(output, str(pointer), value)
                    else:
                        unknown.setdefault(str(origin_version), {})[str(pointer)] = deep_copy(value)
                        if is_empty_container:
                            # The empty leaf lands inside the sidecar output,
                            # keyed by its full escaped JSON pointer; protect
                            # that physical destination so pruning cannot erase
                            # the intent back into an omission.
                            destination = (
                                f"{definition.unknown_field_path}/"
                                f"{pointer_escape(str(origin_version))}/"
                                f"{pointer_escape(str(pointer))}"
                            )
                            protected_empty.add(destination)

        known_canonical = {rule.canonical for rule in definition.fields}
        scaffold_roots = {"/metadata", "/spec", "/status"}
        for root in ("metadata", "spec", "status"):
            part = hub.get(root, {})
            for pointer, value in flatten_fields(part, (root,)).items():
                if any(self._contains_pointer(known, pointer) for known in known_canonical):
                    continue
                unknown.setdefault("canonical", {})[pointer] = deep_copy(value)
                if isinstance(value, Mapping) and not value and pointer not in scaffold_roots:
                    # A genuinely declared nested empty container is intent;
                    # the always-seeded empty hub roots stay prunable scaffold.
                    protected_empty.add(
                        f"{definition.unknown_field_path}/canonical/{pointer_escape(str(pointer))}"
                    )
        if unknown:
            set_pointer(output, definition.unknown_field_path, unknown)
        self._prune_empty(output, protected=protected_empty)
        return output, warnings

    def translate_paths(
        self,
        paths: Iterable[str],
        source_version: str,
        target_version: str,
        snapshot: RegistrySnapshot,
    ) -> tuple[frozenset[str], tuple[str, ...]]:
        source = snapshot.version(source_version)
        target = snapshot.version(target_version)
        external_to_canonical = source.external_to_canonical
        canonical_to_external = target.canonical_to_external
        rendered: set[str] = set()
        warnings: list[str] = []
        for path in paths:
            canonical = self._best_mapping(path, external_to_canonical)
            if canonical is None:
                canonical = f"/unknown/{source_version}{path}"
                warnings.append(f"unmapped source field {path}")
            external = self._best_mapping(canonical, canonical_to_external)
            if external is None:
                rendered.add(canonical)
                warnings.append(f"target {target_version} cannot render {canonical}")
            else:
                rendered.add(external)
        return frozenset(rendered), tuple(warnings)

    def external_to_canonical_paths(
        self, paths: Iterable[str], version: str, snapshot: RegistrySnapshot
    ) -> tuple[frozenset[str], tuple[str, ...]]:
        definition = snapshot.version(version)
        mapping = definition.external_to_canonical
        result: set[str] = set()
        warnings: list[str] = []
        for path in paths:
            translated = self._best_mapping(path, mapping)
            if translated is None:
                translated = f"/unknown/{version}{path}"
                warnings.append(f"unmapped source field {path}")
            result.add(translated)
        return frozenset(result), tuple(warnings)

    def canonical_to_external_paths(
        self, paths: Iterable[str], version: str, snapshot: RegistrySnapshot
    ) -> tuple[frozenset[str], tuple[str, ...]]:
        definition = snapshot.version(version)
        mapping = definition.canonical_to_external
        result: set[str] = set()
        warnings: list[str] = []
        for path in paths:
            if path.startswith("/unknown/"):
                warnings.append(f"target {version} cannot render {path}")
                result.add(path)
                continue
            translated = self._best_mapping(path, mapping)
            if translated is None:
                warnings.append(f"target {version} cannot render {path}")
                result.add(path)
            else:
                result.add(translated)
        return frozenset(result), tuple(warnings)

    @staticmethod
    def _best_mapping(path: str, mapping: Mapping[str, str]) -> str | None:
        candidates = [root for root in mapping if path == root or path.startswith(root + "/")]
        if not candidates:
            return None
        root = max(candidates, key=len)
        return mapping[root] + path[len(root) :]

    @staticmethod
    def _contains_pointer(root: str, candidate: str) -> bool:
        return candidate == root or candidate.startswith(root + "/")

    @staticmethod
    def _conflicts_with_rendered(pointer: str, definition: VersionDefinition) -> bool:
        return any(
            pointer == rule.external
            or pointer.startswith(rule.external + "/")
            or rule.external.startswith(pointer + "/")
            for rule in definition.fields
        )

    @staticmethod
    def _prune_empty(value: MutableMapping[str, Any], *, protected: set[str] | None = None, prefix: str = "") -> None:
        """Remove empty structural containers while keeping intentional leaves.

        Only maps that exist purely as conversion scaffolding are removed.  An
        explicit empty container at a protected JSON pointer is the declared
        value and stays in place, so an empty object can never be trimmed into
        an omitted field.  A protected pointer also shields every ancestor
        container, including sidecar buckets keyed by full pointer strings.
        """
        protected = protected if protected is not None else set()
        for key in list(value):
            child = value[key]
            if not isinstance(child, MutableMapping):
                continue
            pointer = f"{prefix}/{pointer_escape(str(key))}"
            ConversionEngine._prune_empty(child, protected=protected, prefix=pointer)
            if child:
                continue
            if any(target == pointer or target.startswith(pointer + "/") for target in protected):
                continue
            del value[key]

    @staticmethod
    def _normalize_to_canonical(path: str, value: Any, version: str) -> Any:
        if path == "/spec/exposure":
            if version == "v1":
                if not isinstance(value, bool):
                    raise Invalid("v1 spec.public must be boolean")
                return "Public" if value else "Private"
            if value not in {"Public", "Private", "Cluster"}:
                raise Invalid("invalid v2 exposure", value=value)
        if path in {"/spec/replicas", "/status/readyReplicas"}:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise Invalid("replica field must be a non-negative integer", field=path)
        if path == "/spec/image" and (not isinstance(value, str) or not value.strip()):
            raise Invalid("image must be a non-empty string")
        return deep_copy(value)

    @staticmethod
    def _normalize_from_canonical(path: str, value: Any, version: str) -> Any:
        if path == "/spec/exposure" and version == "v1":
            return value == "Public"
        return deep_copy(value)
