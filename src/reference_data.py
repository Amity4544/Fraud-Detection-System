"""Build and load local form options without changing the ML feature pipeline.

Run once: python -m src.reference_data
Optional US Census places: python -m src.reference_data --gazetteer path/to/places.zip
Only the chronological training partition is queried. No test records or labels.
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import zipfile
from datetime import datetime, timezone

from src.config import ROOT, CATALOG_PATH
CATEGORICAL_FIELDS = ('merchant', 'category', 'gender', 'job')
SCHEMA_VERSION = 1


def valid_coords(lat, lon):
    return (not isinstance(lat, bool) and not isinstance(lon, bool)
            and isinstance(lat, (int, float)) and isinstance(lon, (int, float))
            and math.isfinite(lat) and math.isfinite(lon)
            and -90 <= lat <= 90 and -180 <= lon <= 180)


def load_catalog(path=CATALOG_PATH):
    """Validate the local artifact before returning it to the browser."""
    with Path(path).open(encoding='utf-8') as handle:
        data = json.load(handle)
    if data.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported reference catalog schema.')
    categories = data['categories']
    if set(categories) != set(CATEGORICAL_FIELDS):
        raise ValueError('Invalid categorical fields.')
    for values in categories.values():
        if (not isinstance(values, list) or not values or
                any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError('Invalid category values.')
    if not isinstance(data['locations'], list):
        raise ValueError('Invalid locations.')
    for place in data['locations']:
        if (not isinstance(place['label'], str) or not place['label'].strip()
                or not valid_coords(place['lat'], place['lon'])
                or place['source'] not in ('training_city_average', 'census_place')):
            raise ValueError('Invalid location entry.')
        pop = place['population']
        if pop is not None and (type(pop) is not int or not 0 <= pop <= 9007199254740991):
            raise ValueError('Invalid population.')
    for key, bounds in data.get('training_ranges', {}).items():
        if key not in ('amt', 'city_pop') or not isinstance(bounds, list) or len(bounds) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds) or not 0 <= bounds[0] <= bounds[1]:
            raise ValueError('Invalid training range.')
    return data


def clean_text(value):
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    return str(value).strip() if value is not None else ''


def census_places(path):
    """Read official Gazetteer tab-separated places (ZIP or extracted TXT)."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith('.txt')]
            if len(names) != 1:
                raise ValueError('Expected a national places Gazetteer ZIP with one TXT file.')
            if archive.getinfo(names[0]).file_size > 50_000_000:
                raise ValueError('Gazetteer file exceeds 50 MB.')
            raw = archive.read(names[0])
    else:
        raw = path.read_bytes()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('cp1252')
    reader = csv.DictReader(io.StringIO(text), delimiter='\t')
    reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
    if not {'USPS', 'NAME', 'INTPTLAT', 'INTPTLONG'}.issubset(reader.fieldnames):
        raise ValueError('Expected Gazetteer places columns USPS, NAME, INTPTLAT, INTPTLONG.')
    places = []
    for row in reader:
        lat, lon = float(row['INTPTLAT']), float(row['INTPTLONG'])
        name, state = row['NAME'].strip(), row['USPS'].strip()
        if name and state and valid_coords(lat, lon):
            places.append({'label': f'{name}, {state}', 'lat': lat, 'lon': lon,
                           'population': None, 'source': 'census_place'})
    if not places:
        raise ValueError('No valid Gazetteer places found.')
    return places


def build_catalog(gazetteer=None):
    """Extract distinct categories and optional city references using bounded SQL results."""
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.engine import URL
    from src.data_loader import DataLoader

    loader = DataLoader()
    engine = create_engine(URL.create(**loader.db_config), connect_args={'connect_timeout': 10})
    try:
        with engine.connect() as conn:
            columns = {c['name'] for c in inspect(conn).get_columns('train_table')}
            required = set(CATEGORICAL_FIELDS) | {'trans_date_trans_time', 'lat', 'long', 'city_pop', 'amt'}
            if not required.issubset(columns):
                raise ValueError('Required training columns missing: ' + ', '.join(sorted(required - columns)))
            # Match DataLoader: floor(80% of train_table), keep cutoff ties out of training.
            total = conn.execute(text('SELECT COUNT(*) FROM train_table')).scalar_one()
            if total < 2:
                raise ValueError('Training table too small.')
            cutoff = conn.execute(text('SELECT trans_date_trans_time FROM train_table '
                                       'ORDER BY trans_date_trans_time LIMIT 1 OFFSET :offset'),
                                  {'offset': int(total * 0.8)}).scalar_one()
            if cutoff is None:
                raise ValueError('Invalid chronological cutoff.')
            params = {'cutoff': cutoff}
            where = 'trans_date_trans_time < :cutoff'
            train_rows = conn.execute(text(f'SELECT COUNT(*) FROM train_table WHERE {where}'), params).scalar_one()
            lo_amt, hi_amt, lo_pop, hi_pop = conn.execute(text(f'SELECT MIN(amt), MAX(amt), MIN(city_pop), MAX(city_pop) FROM train_table WHERE {where}'), params).one()
            ranges = {'amt': [float(lo_amt), float(hi_amt)], 'city_pop': [int(lo_pop), int(hi_pop)]}
            categories = {}
            for col in CATEGORICAL_FIELDS:
                # Binary DISTINCT preserves case differences even under MySQL's usual case-insensitive collation.
                query = text(f'SELECT DISTINCT CAST(`{col}` AS BINARY) FROM train_table WHERE {where}')
                values = {clean_text(v) for v in conn.execute(query, params).scalars()}
                categories[col] = sorted(values - {''}, key=lambda v: (v.casefold(), v))
            locations = []
            if {'city', 'state'}.issubset(columns):
                # Aggregate distinct coordinate/population tuples rather than weighting by transaction frequency.
                # No customer identifiers, raw transactions or fraud labels are exported.
                query = text(f'''SELECT city, state, AVG(lat), AVG(lon),
                                       MIN(pop), COUNT(DISTINCT pop), COUNT(*)
                                FROM (SELECT DISTINCT TRIM(city) AS city, TRIM(state) AS state,
                                             lat, `long` AS lon, city_pop AS pop
                                      FROM train_table WHERE {where}
                                        AND city IS NOT NULL AND state IS NOT NULL
                                        AND lat BETWEEN -90 AND 90 AND `long` BETWEEN -180 AND 180) AS points
                                GROUP BY city, state''')
                for city, state, lat, lon, pop, n_pop, n_points in conn.execute(query, params):
                    city, state = clean_text(city), clean_text(state)
                    if not city or not state or lat is None or lon is None:
                        continue
                    lat, lon = float(lat), float(lon)
                    if not valid_coords(lat, lon):
                        continue
                    population = None
                    if n_pop == 1 and pop is not None and 0 <= pop <= 9007199254740991 and int(pop) == pop:
                        population = int(pop)
                    locations.append({'label': f'{city}, {state}', 'lat': lat, 'lon': lon,
                                      'population': population, 'source': 'training_city_average'})
            if gazetteer:
                locations.extend(census_places(gazetteer))
            locations.sort(key=lambda p: (p['label'].casefold(), p['source']))
            return {'schema_version': SCHEMA_VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'source': 'train_table chronological training partition', 'training_rows': int(train_rows),
                    'cutoff_exclusive': str(cutoff), 'categories': categories, 'locations': locations, 'training_ranges': ranges}
    finally:
        engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gazetteer', type=Path, help='Optional US Census national places ZIP or TXT.')
    args = parser.parse_args()
    data = build_catalog(args.gazetteer)
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CATALOG_PATH.with_suffix('.tmp')
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        load_catalog(temporary)
        os.replace(temporary, CATALOG_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Training rows: {data["training_rows"]:,} | cutoff: {data["cutoff_exclusive"]}')
    for col, values in data['categories'].items():
        print(f'{col}: {len(values):,} unique values')
    print(f'Location choices: {len(data["locations"]):,}')
    if not data['locations']:
        print('City/state not available in train_table. Map pin input remains available; '
              'optionally rerun with --gazetteer for offline US place search.')
    print(f'Saved: {CATALOG_PATH}')


if __name__ == '__main__':
    main()
