"""Builds acled/erv.csv.gz from ACLED yearly exports (Data Export Tool, all event types, 2022-2025).
ACLED terms of use do not allow redistribution of the raw data; obtain the exports from https://acleddata.com
and place them as ACLED_tum_olaylar_<year>.csv in the working directory.
"""
import pandas as pd
cols = ['event_id_cnty', 'event_date', 'year', 'time_precision', 'event_type', 'sub_event_type', 'actor2', 'assoc_actor_1',
        'assoc_actor_2', 'inter1', 'inter2', 'interaction', 'civilian_targeting', 'iso', 'region', 'country', 'latitude',
        'longitude', 'geo_precision', 'source', 'source_scale', 'fatalities']
parts = []
for y in [2022, 2023, 2024, 2025]:
    for ch in pd.read_csv(f'ACLED_tum_olaylar_{y}.csv', usecols=cols, chunksize=200000, low_memory=False):
        parts.append(ch[ch.event_type == 'Explosions/Remote violence'])
d = pd.concat(parts)
d['n_sources'] = d.source.fillna('').str.count(';') + 1
d['has_actor2'] = d.actor2.notna().astype(int); d['has_assoc1'] = d.assoc_actor_1.notna().astype(int)
d['has_assoc2'] = d.assoc_actor_2.notna().astype(int)
d = d.drop(columns=['source', 'actor2', 'assoc_actor_1', 'assoc_actor_2', 'event_type'])
d.to_csv('acled/erv.csv.gz', index=False, compression='gzip')
