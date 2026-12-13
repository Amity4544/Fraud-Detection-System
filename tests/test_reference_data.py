"""Offline unit tests for catalog validation and optional Gazetteer import."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile
from src.reference_data import load_catalog, census_places, valid_coords, clean_text


class ReferenceTests(unittest.TestCase):
    def test_catalog_roundtrip_and_invalid_coordinates(self):
        data = {'schema_version': 1, 'categories': {'merchant': ['A', 'a'], 'category': ['x'],
                'job': ['J'], 'gender': ['F', 'M']}, 'locations': [
                {'label': 'City, NY', 'lat': 42.0, 'lon': -74.0, 'population': 5000,
                 'source': 'training_city_average'}]}
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'catalog.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            self.assertEqual(load_catalog(path), data)
            data['locations'][0]['lat'] = 91
            path.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_catalog(path)

    def test_gazetteer_zip_and_text(self):
        data = 'USPS\tNAME\tINTPTLAT\tINTPTLONG   \nNY\tExample city\t42.1\t-74.2\n'
        with TemporaryDirectory() as folder:
            plain = Path(folder) / 'places.txt'
            plain.write_text(data, encoding='utf-8')
            compressed = Path(folder) / 'places.zip'
            with zipfile.ZipFile(compressed, 'w') as archive:
                archive.writestr('places.txt', data)
            result = census_places(plain)
            self.assertEqual(result, census_places(compressed))
            self.assertEqual(result[0]['label'], 'Example city, NY')
            self.assertIsNone(result[0]['population'])

    def test_validation_helpers(self):
        self.assertEqual(clean_text(b'  A  '), 'A')
        self.assertTrue(valid_coords(0, -180))
        self.assertFalse(valid_coords(True, 0))
        self.assertFalse(valid_coords(float('nan'), 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
