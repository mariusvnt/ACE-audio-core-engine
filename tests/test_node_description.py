"""The Operators panel's descriptions: one paragraph per output, following the node's mode."""

import unittest

from module_loader import load_module

ace_vars = load_module("vars")


class TestNodeDescription(unittest.TestCase):
    def test_every_output_of_every_node_is_described_in_every_mode(self):
        for category, cat_def in ace_vars.ACE_NODES.items():
            for node_type, nd in cat_def["nodes"].items():
                kind = (category, node_type)
                if kind == ace_vars.SPLITTER_KIND:
                    expected = ["Bands"]  # as many outputs as the node has bands
                else:
                    expected = [name for _type, name in nd["outputs"]] or [""]
                self.assertEqual(list(nd["description"]), expected, kind)
                modes = [m[0] for m in ace_vars.node_modes(*kind)]
                modes = modes or list(nd.get("menus", {}).get(nd.get("mode_menu", ""), []))
                for output, text in nd["description"].items():
                    if isinstance(text, dict):
                        self.assertEqual(list(text), modes, (kind, output))

    def test_only_the_selected_mode_is_described(self):
        rms = ace_vars.node_description("audio", "loudness", "rms")
        lufs = ace_vars.node_description("audio", "loudness", "lufs")
        self.assertEqual((len(rms), len(lufs)), (1, 1))
        self.assertTrue(rms[0].startswith("Loudness: ") and "RMS" in rms[0] and "LUFS" not in rms[0], rms)
        self.assertIn("LUFS", lufs[0])
        spring = ace_vars.node_description("controllers", "envelope", "Spring")
        self.assertTrue(len(spring) == 1 and "spring" in spring[0] and "Release" not in spring[0], spring)

    def test_an_unknown_mode_describes_each_one(self):
        lines = ace_vars.node_description("controllers", "envelope", None)  # a linked Mode menu
        self.assertEqual([line.split(":")[0] for line in lines], ["Envelope (Follow)", "Envelope (Spring)"])

    def test_one_paragraph_per_output(self):
        self.assertEqual([line.split(":")[0] for line in ace_vars.node_description("controllers", "gate")],
                         ["Open", "Hit", "Count"])
        self.assertTrue(ace_vars.node_description("output", "preview_sink")[0].startswith("No outputs."))


if __name__ == "__main__":
    unittest.main()
