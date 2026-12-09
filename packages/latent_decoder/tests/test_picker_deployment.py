"""Smoke tests that need only the picker's production dependencies, not training."""

import importlib.util
import unittest


class PickerDeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("dash") is None:
            raise unittest.SkipTest("Install requirements-picker.txt to test the hosted picker")

        from weathergen.latent_decoder.pick_cells import create_server

        cls.server = create_server()
        cls.server.config["TESTING"] = True

    def test_render_health_check(self):
        response = self.server.test_client().get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Cell picker", response.get_data(as_text=True))

    def test_dash_layout(self):
        response = self.server.test_client().get("/_dash-layout")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.is_json)
        self.assertEqual(response.get_json()["props"]["className"], "cell-picker")

    def test_dash_callbacks(self):
        response = self.server.test_client().get("/_dash-dependencies")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.is_json)
        self.assertTrue(response.get_json())

    def test_bundled_stylesheet(self):
        with self.server.test_client().get("/picker-assets/picker.css") as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "text/css")
            self.assertIn(".cell-picker", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()