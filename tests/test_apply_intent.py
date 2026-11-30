"""Regression coverage for the server-side apply patch-intent model.

The intent model keeps three wire-level situations that used to collapse into
one another strictly separate:

* an omitted field only withdraws the applying manager's prior claim;
* an explicit JSON null is a real value that takes part in conflicts;
* an empty container is a leaf value and is never pruned into an omission.

Schema defaults are never claimed by an apply, v1/v2 intents converge on the
same canonical paths, and ordinary PUT replacement keeps defaulting and its
whole-object semantics.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from typebridge.conversion import ConversionEngine
from typebridge.errors import Conflict
from typebridge.model import ResourceKey
from typebridge.registry import Registry, default_registry_mapping
from typebridge.service import TypeBridgeService


class IntentModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = Registry.from_mapping(default_registry_mapping())
        self.snapshot = self.registry.current()
        self.engine = ConversionEngine()

    def test_omitted_field_carries_no_intent_and_no_default_ownership(self) -> None:
        intent = self.engine.apply_intent(
            {"metadata": {"name": "x"}, "spec": {"image": "img:1"}}, "v1", self.snapshot
        )
        self.assertNotIn("/spec/replicas", intent.fields)
        self.assertNotIn("/spec/exposure", intent.fields)
        hub, _ = self.engine.canonicalize(
            {"metadata": {"name": "x"}, "spec": {"image": "img:1"}},
            "v1",
            self.snapshot,
            apply_defaults=False,
        )
        self.assertNotIn("replicas", hub["spec"])

    def test_full_replacement_still_applies_defaults(self) -> None:
        hub, warnings = self.engine.canonicalize(
            {"metadata": {"name": "x"}, "spec": {"image": "img:1"}}, "v1", self.snapshot
        )
        self.assertEqual(hub["spec"]["replicas"], 1)
        self.assertTrue(any("defaulted" in warning for warning in warnings))

    def test_explicit_null_is_distinct_from_omission(self) -> None:
        omitted = self.engine.apply_intent(
            {"metadata": {"name": "x"}, "spec": {"image": "i"}}, "v1", self.snapshot
        )
        nulled = self.engine.apply_intent(
            {"metadata": {"name": "x"}, "spec": {"image": "i", "size": None}},
            "v1",
            self.snapshot,
        )
        self.assertNotIn("/spec/replicas", omitted.fields)
        self.assertIsNone(nulled.fields["/spec/replicas"])
        self.assertEqual(nulled.explicit_nulls, frozenset({"/spec/replicas"}))

    def test_null_survives_cross_version_projection_without_default(self) -> None:
        nulled = self.engine.apply_intent(
            {"metadata": {"name": "x"}, "spec": {"image": "i", "size": None}},
            "v1",
            self.snapshot,
        )
        v2, _ = self.engine.project_canonical(
            nulled.canonical, "v2", self.snapshot, apply_defaults=False
        )
        self.assertIsNone(v2["spec"]["replicas"])
        back = self.engine.convert(v2, "v2", "v1", self.snapshot, apply_defaults=False).object
        self.assertIsNone(back["spec"]["size"])

    def test_empty_container_is_a_leaf_that_survives_pruning(self) -> None:
        intent = self.engine.apply_intent(
            {"metadata": {"name": "x", "labels": {}}, "spec": {"image": "i"}},
            "v1",
            self.snapshot,
        )
        self.assertEqual(intent.fields["/metadata/labels"], {})
        self.assertEqual(intent.empty_containers, frozenset({"/metadata/labels"}))
        output, _ = self.engine.encode(
            intent.canonical, self.snapshot.version("v1"), apply_defaults=False
        )
        self.assertEqual(output["metadata"]["labels"], {})

    def test_empty_parent_container_round_trips_through_the_sidecar(self) -> None:
        body = {
            "metadata": {"name": "x"},
            "spec": {"container": {"image": "i"}, "strategy": {}},
        }
        v1 = self.engine.convert(body, "v2", "v1", self.snapshot, apply_defaults=False).object
        v2 = self.engine.convert(v1, "v1", "v2", self.snapshot, apply_defaults=False).object
        self.assertEqual(v2["x-typebridge-unknown"]["v2"]["/spec/strategy"], {})

    def test_v1_and_v2_intents_converge_on_canonical_paths(self) -> None:
        v1 = self.engine.apply_intent(
            {"metadata": {"name": "x"}, "spec": {"size": 9, "image": "i", "public": False}},
            "v1",
            self.snapshot,
        )
        v2 = self.engine.apply_intent(
            {
                "metadata": {"name": "x"},
                "spec": {
                    "replicas": 9,
                    "container": {"image": "i"},
                    "network": {"exposure": "Private"},
                },
            },
            "v2",
            self.snapshot,
        )
        self.assertEqual(set(v1.fields), set(v2.fields))
        hub_v1, _ = self.engine.canonicalize(
            {"metadata": {"name": "x"}, "spec": {"size": 9, "image": "i", "public": False}},
            "v1",
            self.snapshot,
            apply_defaults=False,
        )
        hub_v2, _ = self.engine.canonicalize(
            {
                "metadata": {"name": "x"},
                "spec": {
                    "replicas": 9,
                    "container": {"image": "i"},
                    "network": {"exposure": "Private"},
                },
            },
            "v2",
            self.snapshot,
            apply_defaults=False,
        )
        self.assertEqual(hub_v1["spec"], hub_v2["spec"])

    def test_identity_metadata_is_never_an_owned_field(self) -> None:
        intent = self.engine.apply_intent(
            {"metadata": {"name": "x", "namespace": "default"}}, "v1", self.snapshot
        )
        self.assertNotIn("/metadata/name", intent.fields)
        self.assertNotIn("/metadata/namespace", intent.fields)


class ApplyServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.service = TypeBridgeService.open(Path(self.temp.name) / "db.sqlite")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _stored(self, name: str) -> dict:
        with self.service.database.read() as tx:
            return tx.require_resource(ResourceKey("default", name)).object

    def _owners(self, result) -> dict[str, set[str]]:
        return {
            entry["manager"]: set(entry["fields"])
            for entry in result.object["metadata"]["managedFields"]
        }

    def test_omission_withdraws_claim_without_taking_default_ownership(self) -> None:
        self.service.apply(
            "v1",
            "default",
            "w",
            {
                "metadata": {"name": "w"},
                "spec": {"size": 3, "image": "img:1", "public": True},
            },
            field_manager="alice",
        )
        shrunk = self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w"}, "spec": {"image": "img:1"}},
            field_manager="alice",
        )
        self.assertEqual(self._owners(shrunk)["alice"], {"/spec/image"})
        stored = self._stored("w")
        self.assertNotIn("replicas", stored["spec"])
        self.assertNotIn("exposure", stored["spec"])

    def test_explicit_null_conflicts_then_persists_after_force(self) -> None:
        self.service.apply(
            "v2",
            "default",
            "w",
            {"metadata": {"name": "w"}, "spec": {"replicas": 5}},
            field_manager="bob",
        )
        with self.assertRaises(Conflict) as ctx:
            self.service.apply(
                "v1",
                "default",
                "w",
                {"metadata": {"name": "w"}, "spec": {"image": "i", "size": None}},
                field_manager="alice",
            )
        conflict_fields = {item["field"] for item in ctx.exception.details["conflicts"]}
        self.assertIn("/spec/replicas", conflict_fields)
        forced = self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w"}, "spec": {"image": "i", "size": None}},
            field_manager="alice",
            force=True,
        )
        self.assertIsNone(forced.object["spec"]["size"])
        self.assertIsNone(self.service.get("v2", "default", "w")["spec"]["replicas"])

    def test_empty_container_is_retained_and_owned(self) -> None:
        result = self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w", "labels": {}}, "spec": {"image": "i"}},
            field_manager="carol",
        )
        self.assertEqual(result.object["metadata"]["labels"], {})
        self.assertIn("/metadata/labels", self._owners(result)["carol"])

    def test_empty_container_transitions_to_value_and_back(self) -> None:
        self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w", "labels": {}}, "spec": {"image": "i"}},
            field_manager="alice",
        )
        populated = self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w", "labels": {"tier": "fe"}}, "spec": {"image": "i"}},
            field_manager="alice",
        )
        self.assertEqual(populated.object["metadata"]["labels"], {"tier": "fe"})
        emptied = self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w", "labels": {}}, "spec": {"image": "i"}},
            field_manager="alice",
        )
        self.assertEqual(emptied.object["metadata"]["labels"], {})

    def test_omission_leaves_other_managers_fields_intact(self) -> None:
        self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w", "labels": {"a": "b"}}, "spec": {"image": "i", "size": 2}},
            field_manager="alice",
        )
        self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w"}, "spec": {"image": "i"}},
            field_manager="bob",
            force=True,
        )
        self.service.apply(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w"}, "spec": {"size": 2}},
            field_manager="alice",
        )
        stored = self._stored("w")
        self.assertNotIn("labels", stored.get("metadata", {}))
        self.assertEqual(stored["spec"]["image"], "i")

    def test_put_keeps_whole_object_replacement_and_defaulting(self) -> None:
        created = self.service.create(
            "v1",
            namespace="default",
            body={
                "metadata": {"name": "w", "labels": {"team": "a"}},
                "spec": {"size": 3, "image": "img:1", "public": True},
            },
        )
        rv = int(created.object["metadata"]["resourceVersion"])
        replaced = self.service.replace(
            "v1",
            "default",
            "w",
            {"metadata": {"name": "w", "resourceVersion": str(rv)}, "spec": {"image": "only:1"}},
            expected_resource_version=rv,
        )
        self.assertEqual(replaced.object["spec"]["size"], 1)
        self.assertFalse(replaced.object["spec"]["public"])
        self.assertNotIn("labels", replaced.object["metadata"])


if __name__ == "__main__":
    unittest.main()
