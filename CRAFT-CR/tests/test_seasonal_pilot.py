from pathlib import Path
import csv
import importlib.util
import pytest

ROOT=Path(__file__).resolve().parents[1]

def test_selected_scenes_are_author_training_scenes():
    source=ROOT/'external/UnCRtainTS/data/dataLoader.py'
    if not source.exists(): pytest.skip('authors loader checkout unavailable')
    spec=importlib.util.spec_from_file_location('seasonal_fetch',ROOT/'scripts/fetch_seasonal_pilot.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    splits=module.upstream_splits();selected=set()
    for split,seasons in module.SOURCES.items():
        for season,scenes in seasons.items():
            for scene in scenes:
                key=f'{module.PREFIX[season]}_{season}_s1/s1_{scene}'
                assert key in splits['train'] and key not in splits['val'] and key not in splits['test']
                assert key not in selected
                selected.add(key)


def test_seasonal_manifest_if_present():
    manifest=ROOT/'data/seasonal_pilot/manifest.csv'
    if not manifest.exists(): pytest.skip('seasonal subset not downloaded')
    with manifest.open(newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==80 and len({r['id'] for r in rows})==80
    for season in ('spring','summer','fall','winter'):
        assert sum(r['season']==season and r['split']=='train' for r in rows)==16
        assert sum(r['season']==season and r['split']=='val' for r in rows)==4
    assert not ({r['roi'] for r in rows if r['split']=='train'} & {r['roi'] for r in rows if r['split']=='val'})
